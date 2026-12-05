#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fusion_push.py : fusionner la LoRA dans les poids BF16, les pousser dans SGLang, PROUVER qu'ils ont pris.

Dossier n° 13, E7/E8. Un seul fichier, sept commandes :

  python fusion_push.py selftest                                   # CPU, modele jouet + faux serveur SGLang : ~1-2 min
  python fusion_push.py merge  --model DIR --lora lora_final.safetensors --out overlay/ [--round rn|sr] [--gain 1]
  python fusion_push.py push   --url http://127.0.0.1:30000 --overlay overlay/ [--chunk_mb 256]
  python fusion_push.py push   --url ... --overlay overlay/ --rollback_model DIR     # remet les poids de BASE (meme noms)
  python fusion_push.py logprobs --url ... --probe probe_hf.json --out avant.json    # logprobs d'entree, teacher forcing
  python fusion_push.py compare  --probe probe_hf.json --before avant.json --after apres.json [--rollback rb.json]
  python fusion_push.py spec   --url ... --probe probe_hf.json --out spec.json       # debit + longueur d'acceptation MTP
  python fusion_push.py verify --url ... --model DIR --lora L.safetensors --probe probe_hf.json   # tout le cycle

POURQUOI ce script (ce qui est verifie dans les sources, ce qui ne l'est pas) :
  * FUSION. W' = arrondi_bf16(W + gain * (alpha/r) * B @ A), calculee en fp32. Simulation numpy (rang 16, W ~ N(0, 0.02) sur la
    grille bf16, rho = ||dW||/||W||) : l'arrondi AU PLUS PROCHE (rn, defaut) garde mieux le delta que l'arrondi stochastique (sr) :
    cosinus du delta effectif avec le delta ideal 0,95 contre 0,91 a rho = 0,5 % ; 0,81 contre 0,70 a rho = 0,2 % ; les deux
    >= 0,97 a rho >= 1 %. La « zone morte » du rn est reelle (en dessous de ~0,2 % le delta est largement perdu, par l'un ou
    l'autre) mais elle porte surtout sur les gros poids ; l'arrondi stochastique est sans biais, pas meilleur. Le rapport
    (merge_report.json) donne rho et le cosinus effectif de CHAQUE tenseur ; le test de comportement (verify) tranche.
  * ENVOI. SGLang 0.5.19 (amont, lu dans la roue) : POST /update_weights_from_tensor, charge utile = liste (une par rang TP) de
    MultiprocessingSerializer.serialize([(nom, tenseur CUDA), ...], output_str=True) : seuls des pointeurs CUDA-IPC transitent par
    HTTP. Le client ne doit PAS tourner avec PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (export IPC impossible) ; ce script
    l'enleve. Le tenseur doit rester vivant tant que la requete n'est pas revenue. load_format=None => model.load_weights(...) :
    gere les noms fusionnes (qkv_proj...). Des noms inconnus peuvent etre SAUTES SANS ERREUR : seul un test de comportement prouve.
    Si un brouillon speculatif (MTP/EAGLE) est charge, la mise a jour passe d'abord par le brouillon puis par la cible, et un echec
    du brouillon arrete tout : disable_draft_model=true (defaut ici) ne touche que la cible (la couche MTP a ses propres poids).
    flush_cache=true dans la requete declenche une ASSERTION du scheduler si des requetes sont en cours : on met false et on appelle
    ensuite /flush_cache (HTTP 400 sans dommage si le serveur n'est pas au repos).
  * PREUVE. /get_weights_by_name n'est implemente que pour llama, granite, opt, exaone4 (« TODO : Qwen »), donc ne sert probablement
    pas ici : la preuve est un test de COMPORTEMENT a trois voies. Logprobs d'entree (teacher forcing) de sequences fixes :
    HF avec LoRA, HF sans LoRA (probe_hf.json, ecrit par `train_lora.py train --probe_ids`), SGLang avant poussee, SGLang apres.
    L'effet de la LoRA vu par HF (d_hf) et celui vu par SGLang (d_sg) doivent s'aligner (cosinus, pente). Puis retour aux poids de
    base et nouvelle mesure : l'ecart a « avant » doit etre nul (le chemin d'ecriture est reversible).
  * Si le harnais embarque sgl.Engine plutot qu'un serveur HTTP : engine.update_weights_from_tensor(liste de (nom, tenseur CUDA),
    flush_cache=False) puis engine.flush_cache() ; cette API n'a pas disable_draft_model (le brouillon est mis a jour d'abord).
  * DECODAGE. Le test a trois voies lit des logprobs d'ENTREE (preremplissage). Or les reponses de l'agent sortent du DECODAGE
    (graphes CUDA, brouillon speculatif). verify compare donc aussi, sur un meme serveur, les logprobs des jetons de sortie
    (decodage) a ceux des memes jetons repasses en entree (preremplissage) : l'ecart ne doit pas bouger apres la poussee.
    Si le serveur ne rend pas les logprobs de sortie (brouillon speculatif), le test dit « non mesurable » sans faire echouer verify.
  * NON VERIFIE ICI (pas de GPU, pas de SGLang Pennyroyal) : le comportement reel de load_weights du modele Qwen4Exp de SGLang
    (noms in_proj_qkv / in_proj_z / shared_expert), l'acceptation MTP, la duree de la poussee. verify en rend compte.
"""
import os

# Le client exporte des tenseurs CUDA par IPC : expandable_segments l'interdit. A faire AVANT d'importer torch.
_alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
if "expandable_segments:True" in _alloc:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(x for x in _alloc.split(",") if "expandable_segments" not in x)

import argparse
import base64
import collections
import glob
import io
import json
import math
import pickle
import re
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

import torch

T0 = time.time()


def log(*a):
    print("[%7.1f s] %s" % (time.time() - T0, " ".join(str(x) for x in a)), flush=True)


def _ok(nom, cond, detail=""):
    log(("PASS " if cond else "FAIL ") + nom + ((" : " + str(detail)[:600]) if detail != "" else ""))
    if not cond:
        raise AssertionError(nom + " " + str(detail)[:2000])


# ====================================================================================================================
# 1. ARRONDI ET FUSION
# ====================================================================================================================
def arrondi_sr(x32, gen):
    """Arrondi stochastique fp32 -> bf16, sans biais (en amplitude, pour les deux signes) : on ajoute un entier aleatoire de 16 bits au
    motif binaire puis on tronque les 16 bits bas. Une valeur deja representable en bf16 reste inchangee."""
    xi = x32.contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, xi.shape, dtype=torch.int32, generator=gen)
    return ((xi + r) & -65536).view(torch.float32).to(torch.bfloat16)


def arrondi_bf16(x32, mode, gen=None):
    if mode == "rn":
        return x32.to(torch.bfloat16)  # au plus proche, egalite -> pair
    if mode == "sr":
        return arrondi_sr(x32, gen)
    raise ValueError("mode d'arrondi inconnu : %r" % mode)


def fusionne_tenseur(W, A, B, s, mode, gen):
    """W [out,in] (bf16 du checkpoint), A [r,in], B [out,r] (fp32), s = gain * alpha / r. Renvoie (W', metriques)."""
    W32 = W.float()
    dW = s * (B @ A)
    Wn32 = W32 + dW
    if W.dtype == torch.bfloat16:
        Wn = arrondi_bf16(Wn32, mode, gen)
    else:
        Wn = Wn32.to(W.dtype)
    eff = Wn.float() - W32
    nW, nd, ne = W32.norm().item(), dW.norm().item(), eff.norm().item()
    dot = float((eff * dW).sum())
    met = {"rho": nd / max(nW, 1e-30),
           "frac_changee": float((Wn != W).float().mean()),
           "cos_effectif": dot / max(nd * ne, 1e-30) if ne > 0 else 0.0,
           "pente_effective": dot / max(nd * nd, 1e-30),
           "err_rel": float((eff - dW).norm()) / max(nd, 1e-30)}
    return Wn, met


def lit_checkpoint(model_dir):
    """nom de tenseur -> fichier safetensors, d'apres l'index (ou l'en-tete du fichier unique)."""
    from safetensors import safe_open
    ip = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(ip):
        wm = json.load(open(ip))["weight_map"]
        return {k: os.path.join(model_dir, v) for k, v in wm.items()}
    fich = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not fich:
        raise SystemExit("aucun .safetensors dans %s" % model_dir)
    out = {}
    for f in fich:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def charge_lora(chemin):
    """-> ({module: {"A","B"}}, scaling, metadonnees). Les cles sont `<module>.lora_A` / `<module>.lora_B` (train_lora.py)."""
    from safetensors import safe_open
    mods = {}
    with safe_open(chemin, "pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            if k.endswith(".lora_A"):
                mods.setdefault(k[:-7], {})["A"] = f.get_tensor(k).float()
            elif k.endswith(".lora_B"):
                mods.setdefault(k[:-7], {})["B"] = f.get_tensor(k).float()
    inc = [m for m, d in mods.items() if "A" not in d or "B" not in d]
    if inc:
        raise SystemExit("LoRA incomplete (A ou B manquant) : %s" % inc[:5])
    if not mods:
        raise SystemExit("aucune cle *.lora_A / *.lora_B dans %s" % chemin)
    if "scaling" in meta:
        sc = float(meta["scaling"])
    elif "alpha" in meta and "r" in meta:
        sc = float(meta["alpha"]) / float(meta["r"])
    else:
        raise SystemExit("metadonnees 'scaling' (ou alpha et r) absentes de %s : exportez avec train_lora.py" % chemin)
    return mods, sc, meta


def resume_metriques(rapport):
    def q(cle, f):
        v = sorted(m[cle] for m in rapport.values())
        return round(f(v), 5)
    return {c: {"min": q(c, lambda v: v[0]), "mediane": q(c, lambda v: v[len(v) // 2]), "max": q(c, lambda v: v[-1])}
            for c in ("rho", "frac_changee", "cos_effectif", "pente_effective", "err_rel")}


def commande_merge(a):
    from safetensors import safe_open
    from safetensors.torch import save_file
    mods, sc, meta = charge_lora(a.lora)
    carte = lit_checkpoint(a.model)
    ex = re.compile(a.exclude) if a.exclude else None
    cibles, manquants = {}, []
    for m in sorted(mods):
        if ex and ex.search(m):
            continue
        nom = m + ".weight"
        if nom not in carte:
            manquants.append(nom)
        else:
            cibles[nom] = m
    if manquants:
        raise SystemExit("%d modules LoRA sans tenseur dans le checkpoint (noms differents ?) : %s" % (len(manquants), manquants[:5]))
    if not cibles:
        raise SystemExit("rien a fusionner (tout exclu ?)")
    os.makedirs(a.out, exist_ok=True)
    gen = torch.Generator().manual_seed(a.seed)
    par_fichier = collections.defaultdict(list)
    for nom in sorted(cibles):
        par_fichier[carte[nom]].append(nom)
    etat = {"shard": {}, "octets": 0, "n": 0}
    index, rapport = {}, {}

    def ecrit():
        if not etat["shard"]:
            return
        fn = "overlay-%05d.safetensors" % etat["n"]
        save_file(etat["shard"], os.path.join(a.out, fn), metadata={"format": "pt"})
        for k in etat["shard"]:
            index[k] = fn
        etat["shard"], etat["octets"], etat["n"] = {}, 0, etat["n"] + 1

    total = 0
    for fich, noms in par_fichier.items():
        with safe_open(fich, "pt") as h:
            for nom in noms:
                W = h.get_tensor(nom)
                d = mods[cibles[nom]]
                A, B = d["A"], d["B"]
                if W.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    raise SystemExit("%s : dtype %s non gere" % (nom, W.dtype))
                if W.dim() != 2 or tuple(W.shape) != (B.shape[0], A.shape[1]) or A.shape[0] != B.shape[1]:
                    raise SystemExit("%s : formes incompatibles W%s, A%s, B%s" % (nom, tuple(W.shape), tuple(A.shape), tuple(B.shape)))
                Wn, met = fusionne_tenseur(W, A, B, sc * a.gain, a.round, gen)
                rapport[nom] = met
                etat["shard"][nom] = Wn.contiguous()
                etat["octets"] += Wn.numel() * Wn.element_size()
                total += Wn.numel() * Wn.element_size()
                if etat["octets"] >= a.shard_gb * 1e9:
                    ecrit()
    ecrit()
    res = resume_metriques(rapport)
    morts = sorted(n for n, m in rapport.items() if m["rho"] < 0.002)
    info = {"n_tenseurs": len(rapport), "octets": total, "scaling": sc, "gain": a.gain, "round": a.round, "seed": a.seed,
            "lora": os.path.basename(a.lora), "exclude": a.exclude}
    json.dump({"metadata": {"total_size": total, **{k: str(v) for k, v in info.items()}}, "weight_map": index},
              open(os.path.join(a.out, "overlay.index.json"), "w"), indent=0)
    json.dump({"info": info, "resume": res, "tenseurs_rho_sous_0.2pct": morts, "par_tenseur": rapport},
              open(os.path.join(a.out, "merge_report.json"), "w"), indent=1)
    log("FUSION : %d tenseurs, %.2f Go, arrondi %s, gain %g, scaling %g -> %s (%.0f s)" %
        (len(rapport), total / 1e9, a.round, a.gain, sc, a.out, time.time() - T0))
    for c, v in res.items():
        log("  %-16s min %-9s mediane %-9s max %-9s" % (c, v["min"], v["mediane"], v["max"]))
    if morts:
        log("ATTENTION : %d tenseurs ont rho < 0,2 %% (delta en grande partie perdu par l'arrondi bf16) : %s ..." % (len(morts), morts[:3]))
    return a.out


# ====================================================================================================================
# 2. HTTP, SERIALISATION, POUSSEE
# ====================================================================================================================
def http(url, chemin, corps=None, methode=None, timeout=600, essais=2):
    data = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(url.rstrip("/") + chemin, data=data, method=methode or ("POST" if data is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    for k in range(essais):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if k + 1 == essais:
                raise
            time.sleep(2)


def serialiseur():
    """(fonction, origine). Vrai serialiseur de SGLang s'il est importable (avec le correctif des reductions CUDA), sinon secours."""
    try:
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
        monkey_patch_torch_reductions()
        return (lambda named: MultiprocessingSerializer.serialize(named, output_str=True)), "sglang"
    except Exception as e:
        log("sglang non importable (%s : %s) : serialisation de secours (ForkingPickler + base64)" % (type(e).__name__, str(e)[:120]))
        from multiprocessing.reduction import ForkingPickler

        def ser(named):
            buf = io.BytesIO()
            ForkingPickler(buf).dump(named)
            return base64.b64encode(buf.getvalue()).decode()
        return ser, "secours"


def tenseurs_overlay(dossier):
    """Itere (nom, tenseur cpu) sur les fichiers de l'overlay, dans l'ordre des fichiers."""
    from safetensors import safe_open
    idx = json.load(open(os.path.join(dossier, "overlay.index.json")))["weight_map"]
    par = collections.OrderedDict()
    for nom, fn in sorted(idx.items(), key=lambda kv: (kv[1], kv[0])):
        par.setdefault(fn, []).append(nom)
    for fn, noms in par.items():
        with safe_open(os.path.join(dossier, fn), "pt") as h:
            for nom in noms:
                yield nom, h.get_tensor(nom)


def tenseurs_base(model_dir, noms):
    """Itere (nom, tenseur cpu) des poids de BASE du checkpoint pour les noms donnes (retour arriere)."""
    from safetensors import safe_open
    carte = lit_checkpoint(model_dir)
    par = collections.defaultdict(list)
    for n in noms:
        par[carte[n]].append(n)
    for fich, ns in par.items():
        with safe_open(fich, "pt") as h:
            for n in ns:
                yield n, h.get_tensor(n)


def attend_repos_et_vide(url, delai=60):
    """/flush_cache renvoie 400 (sans dommage) tant que des requetes sont en cours : on reessaie jusqu'a `delai` s."""
    t = time.time()
    while True:
        st, txt = http(url, "/flush_cache", methode="POST", timeout=120)
        if st == 200:
            return True, txt.strip()[:80]
        if time.time() - t > delai:
            return False, "HTTP %s : %s" % (st, txt.strip()[:160])
        time.sleep(2)


def pousse(url, flux, chunk_mb=256, device="cuda:0", disable_draft=True, tp=1, version=None, dry_run=False):
    """Envoie les (nom, tenseur) par morceaux de ~chunk_mb Mo. flush_cache=false pendant la poussee, puis /flush_cache."""
    ser, origine = serialiseur()
    log("poussee vers %s ; serialiseur : %s ; morceaux de %d Mo ; peripherique %s ; disable_draft_model=%s ; tp=%d" %
        (url, origine, chunk_mb, device, disable_draft, tp))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device %s demande mais CUDA est indisponible dans ce processus" % device)
    lot, octets = [], 0
    stat = {"morceaux": 0, "tenseurs": 0, "octets": 0}
    t0 = time.time()

    def envoie():
        nonlocal lot, octets
        if not lot:
            return
        if dry_run:
            log("  [dry_run] morceau de %d tenseurs, %.0f Mo" % (len(lot), octets / 1e6))
        else:
            named = [(n, t.to(device)) for n, t in lot]
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            corps = {"serialized_named_tensors": [ser(named)] * tp, "load_format": None, "flush_cache": False,
                     "abort_all_requests": False, "disable_draft_model": bool(disable_draft)}
            if version:
                corps["weight_version"] = str(version)
            st, txt = http(url, "/update_weights_from_tensor", corps, timeout=900)
            try:
                rep = json.loads(txt)
            except Exception:
                rep = {"success": False, "message": txt[:300]}
            if st != 200 or not rep.get("success"):
                raise RuntimeError("poussee refusee (HTTP %s) au morceau %d (%s ...) : %s" % (st, stat["morceaux"], lot[0][0], rep.get("message", txt)[:500]))
            del named
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        stat["morceaux"] += 1
        stat["tenseurs"] += len(lot)
        stat["octets"] += octets
        log("  morceau %d : %d tenseurs, %.0f Mo (total %.2f Go, %.0f s)" % (stat["morceaux"], len(lot), octets / 1e6, stat["octets"] / 1e9, time.time() - t0))
        lot, octets = [], 0

    def couche(nom):
        m = re.search(r"layers\.(\d+)\.", nom)
        return int(m.group(1)) if m else -1
    prec = None
    for nom, t in flux:
        # on ne coupe qu'entre deux couches : les tenseurs freres (in_proj_qkv / in_proj_z, q/k/v...) arrivent ensemble, au cas ou
        # le chargeur du serveur aurait besoin des deux pour ranger une projection fusionnee
        if lot and octets >= chunk_mb * 1e6 and couche(nom) != prec:
            envoie()
        lot.append((nom, t))
        octets += t.numel() * t.element_size()
        prec = couche(nom)
    envoie()
    if not dry_run:
        ok, msg = attend_repos_et_vide(url)
        stat["cache_vide"] = ok
        log("cache de prefixes vide : %s (%s)" % (ok, msg))
        if not ok:
            log("ATTENTION : cache NON vide (requetes en cours ?) : du KV calcule avec les anciens poids peut etre servi. Relancez /flush_cache au repos.")
    log("POUSSEE terminee : %d tenseurs, %.2f Go, %d morceaux, %.0f s" % (stat["tenseurs"], stat["octets"] / 1e9, stat["morceaux"], time.time() - t0))
    return stat


def commande_push(a):
    if a.rollback_model:
        noms = list(json.load(open(os.path.join(a.overlay, "overlay.index.json")))["weight_map"])
        flux = tenseurs_base(a.rollback_model, noms)
        log("RETOUR ARRIERE : %d tenseurs de base relus depuis %s" % (len(noms), a.rollback_model))
    else:
        flux = tenseurs_overlay(a.overlay)
    return pousse(a.url, flux, a.chunk_mb, a.device, not a.no_disable_draft, a.tp, a.weight_version, a.dry_run)


# ====================================================================================================================
# 3. LOGPROBS D'ENTREE, COMPARAISON A TROIS VOIES, DEBIT / ACCEPTATION MTP
# ====================================================================================================================
def logprobs_serveur(url, ids_list, repeat=1):
    """[repeat][seq] -> liste de logprobs de longueur n-1 (element i = logprob du jeton i+1 sachant les jetons <= i), teacher forcing."""
    sorties = []
    for _ in range(repeat):
        runs = []
        for ids in ids_list:
            corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                     "return_logprob": True, "logprob_start_len": 0}
            st, txt = http(url, "/generate", corps, timeout=900)
            if st != 200:
                raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:400]))
            j = json.loads(txt)
            m = (j[0] if isinstance(j, list) else j)["meta_info"]
            il = m["input_token_logprobs"]
            if [x[1] for x in il] != list(ids):
                raise RuntimeError("le serveur a vu d'autres jetons que ceux envoyes (retokenisation ? troncature ?)")
            runs.append([float(x[0]) for x in il[1:]])
        sorties.append(runs)
    return sorties


def _plat(L):
    return torch.tensor([x for s in L for x in s], dtype=torch.float64)


def metriques_logprobs(probe, avant, apres):
    lp_lora, lp_base = _plat([p["lp_lora"] for p in probe]), _plat([p["lp_base"] for p in probe])
    d_hf = lp_lora - lp_base
    a0, b0 = _plat(avant[0]), _plat(apres[0])
    d_sg = b0 - a0
    n_hf, n_sg = d_hf.norm().item(), d_sg.norm().item()
    cos = float((d_hf * d_sg).sum()) / max(n_hf * n_sg, 1e-30)
    pente = float((d_hf * d_sg).sum()) / max(n_hf ** 2, 1e-30)
    residu = d_sg - pente * d_hf
    bruit_rep = float((_plat(avant[1]) - a0).abs().mean()) if len(avant) > 1 else None
    m = {"n_jetons": int(d_hf.numel()),
         "effet_hf_moy_abs": float(d_hf.abs().mean()), "effet_serveur_moy_abs": float(d_sg.abs().mean()),
         "cosinus": cos, "pente": pente, "ecart_type_residu": float(residu.std()),
         "base_hf_vs_serveur_moy_abs": float((lp_base - a0).abs().mean()),
         "bruit_repetition_serveur_moy_abs": bruit_rep,
         "gain_probe_hf": sorted({p.get("gain", 1.0) for p in probe})}
    return m


def verdict_prise(m):
    """Seuils ECRITS A L'AVANCE : PRIS si cosinus >= 0,9 et pente dans [0,7 ; 1,3] ; INCONCLUANT si l'effet HF < 0,01 nat par jeton ;
    NON PRIS si le serveur a a peine bouge ; PARTIEL si la pente est < 0,7 avec un cosinus >= 0,4 (une partie des tenseurs n'a pas pris)."""
    if m["effet_hf_moy_abs"] < 0.01:
        return "INCONCLUANT : l'effet de la LoRA vu par HF est < 0,01 nat par jeton, invisible sous le bruit ; refaites la probe avec --probe_gain 4 et merge --gain 4"
    if m["effet_serveur_moy_abs"] < 0.1 * m["effet_hf_moy_abs"] and m["cosinus"] < 0.3:
        return "NON PRIS : le serveur n'a presque pas change (noms sautes ? mauvais processus ? disable_draft_model a tester dans l'autre sens)"
    if m["cosinus"] >= 0.9 and 0.7 <= m["pente"] <= 1.3:
        return "PRIS"
    if m["cosinus"] >= 0.4 and m["pente"] < 0.7:
        return ("PARTIEL : pente %.2f, cosinus %.2f : une partie seulement des tenseurs a pris ; refaites avec merge --exclude 'shared_expert', "
                "puis par familles de modules, pour isoler celle que load_weights ignore" % (m["pente"], m["cosinus"]))
    if m["cosinus"] >= 0.6:
        return "BRUITE : cosinus %.2f, pente %.2f ; augmentez --gain / le nombre de sequences de la probe avant de conclure" % (m["cosinus"], m["pente"])
    return "INCOHERENT : le serveur a change mais pas comme HF (cosinus %.2f) ; comparez d'abord la base HF et la base serveur" % m["cosinus"]


def banc_spec(url, prompts, max_new=192, temperature=0.6):
    t0 = time.time()
    ct = sv = 0
    for ids in prompts:
        corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": temperature, "ignore_eos": True}}
        st, txt = http(url, "/generate", corps, timeout=1800)
        if st != 200:
            raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:400]))
        j = json.loads(txt)
        m = (j[0] if isinstance(j, list) else j)["meta_info"]
        ct += int(m.get("completion_tokens", 0))
        sv += int(m.get("spec_verify_ct") or 0)
    dt = time.time() - t0
    return {"jetons_generes": ct, "secondes": round(dt, 2), "jetons_par_s": round(ct / dt, 1),
            "longueur_acceptation": round(ct / sv, 3) if sv else None, "verifications": sv}


def decode_vs_prefill(url, ids, n_new=48):
    """Coherence DECODAGE / PREREMPLISSAGE d'un meme serveur, a un meme etat de poids.
    (1) generation gloutonne avec return_logprob : les logprobs des jetons de SORTIE sont calcules pendant le decodage (chemin des
        graphes CUDA, du brouillon speculatif...) ; (2) les memes jetons repasses en ENTREE (logprob_start_len=0) : logprobs de
    PREREMPLISSAGE. On compare les jetons de sortie d'indice >= 1 (le premier sort du preremplissage du prompt). Si la mise a jour
    n'a atteint que le chemin de preremplissage (poids remplaces hors place, graphe CUDA reste sur les anciens), l'ecart saute de
    environ l'effet de la LoRA. C'est le DECODAGE qui produit les reponses de l'agent : le test a trois voies seul ne le couvre pas."""
    corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": n_new, "temperature": 0.0, "ignore_eos": True}, "return_logprob": True}
    st, txt = http(url, "/generate", corps, timeout=900)
    if st != 200:
        raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:300]))
    j = json.loads(txt)
    ol = (j[0] if isinstance(j, list) else j)["meta_info"].get("output_token_logprobs") or []
    if len(ol) < 4:
        raise RuntimeError("le serveur ne renvoie pas les logprobs des jetons de sortie (%d recus ; brouillon speculatif ?)" % len(ol))
    sortie = [int(x[1]) for x in ol]
    lp_dec = [float(x[0]) for x in ol]
    lp_pre = logprobs_serveur(url, [list(ids) + sortie], 1)[0][0]
    lp_pre = lp_pre[len(ids) - 1: len(ids) - 1 + len(sortie)]
    ecarts = [abs(a - b) for a, b in zip(lp_dec[1:], lp_pre[1:])]
    return sum(ecarts) / max(len(ecarts), 1), len(ecarts)


def coherence_decodage(url, prompts, n_new=48):
    """Mediane, sur quelques prompts, de l'ecart moyen |logprob decodage - logprob preremplissage|. Ne leve jamais : « non mesurable »."""
    vals = []
    try:
        for ids in prompts:
            e, _ = decode_vs_prefill(url, ids, n_new)
            vals.append(e)
    except Exception as e_:
        return {"erreur": "%s: %s" % (type(e_).__name__, str(e_)[:300])}
    vals.sort()
    return {"ecart_median": vals[len(vals) // 2], "ecarts": [round(v, 5) for v in vals]}


def verdict_decodage(avant, apres, effet_hf):
    """Seuil ECRIT A L'AVANCE : COHERENT si l'ecart apres <= max(3 x l'ecart avant, ecart avant + 0,25 x l'effet de la LoRA vu par HF).
    Un chemin de decodage reste sur les anciens poids donnerait un ecart de l'ordre de l'effet entier."""
    if not avant or not apres or "erreur" in avant or "erreur" in apres:
        return "NON MESURABLE : %s" % ((avant or {}).get("erreur") or (apres or {}).get("erreur") or "pas de mesure")
    if effet_hf < 0.01:
        return "INCONCLUANT : effet de la LoRA < 0,01 nat par jeton, invisible sous le bruit (refaites avec --probe_gain 4 / merge --gain 4)"
    seuil = max(3 * avant["ecart_median"], avant["ecart_median"] + 0.25 * effet_hf)
    if apres["ecart_median"] <= seuil:
        return "DECODAGE COHERENT (ecart %.4f <= seuil %.4f ; avant la poussee : %.4f)" % (apres["ecart_median"], seuil, avant["ecart_median"])
    return ("DECODAGE INCOHERENT : l'ecart decodage/preremplissage passe de %.4f a %.4f (seuil %.4f) : le chemin de decodage "
            "(graphe CUDA ? brouillon ?) n'utilise probablement pas les nouveaux poids" % (avant["ecart_median"], apres["ecart_median"], seuil))


def commande_logprobs(a):
    probe = json.load(open(a.probe))
    r = logprobs_serveur(a.url, [p["ids"] for p in probe], a.repeat)
    json.dump(r, open(a.out, "w"))
    log("logprobs ecrits : %s (%d repetitions x %d sequences)" % (a.out, len(r), len(probe)))


def commande_compare(a):
    probe = json.load(open(a.probe))
    avant, apres = json.load(open(a.before)), json.load(open(a.after))
    m = metriques_logprobs(probe, avant, apres)
    m["verdict"] = verdict_prise(m)
    if a.rollback:
        rb = json.load(open(a.rollback))
        e = (_plat(rb[0]) - _plat(avant[0])).abs()
        m["retour_arriere_ecart_moy_abs"], m["retour_arriere_ecart_max"] = float(e.mean()), float(e.max())
        m["retour_arriere_reversible"] = bool(e.max() < 1e-3 + 3 * (m["bruit_repetition_serveur_moy_abs"] or 0.0))
    log("COMPARAISON :", json.dumps(m, indent=1))
    return m


def commande_spec(a):
    probe = json.load(open(a.probe))
    prompts = [p["ids"][: a.prompt_len] for p in probe[: a.n]]
    r = banc_spec(a.url, prompts, a.max_new, a.temperature)
    json.dump(r, open(a.out, "w"))
    log("DEBIT / ACCEPTATION :", r)


def commande_verify(a):
    """Cycle complet : avant (x2) -> fusion -> poussee -> apres -> retour arriere -> apres retour. Laisse le serveur en etat de BASE
    (sauf --keep_lora)."""
    probe = json.load(open(a.probe))
    ids_list = [p["ids"] for p in probe]
    st, _ = http(a.url, "/health", timeout=30)
    if st != 200:
        raise SystemExit("serveur non pret (/health -> %s)" % st)
    overlay = a.overlay
    if not overlay:
        overlay = os.path.join(a.work or tempfile.mkdtemp(prefix="overlay_"), "overlay")
        ma = argparse.Namespace(model=a.model, lora=a.lora, out=overlay, round=a.round, gain=a.gain, exclude=a.exclude, seed=0, shard_gb=4.0)
        commande_merge(ma)
    gains = sorted({p.get("gain", 1.0) for p in probe})
    if not a.overlay and gains != [a.gain]:
        log("ATTENTION : gain de la probe HF %s != gain de la fusion %s : la comparaison sera fausse" % (gains, a.gain))
    rep = {"overlay": overlay}
    prompts = [p["ids"][: a.prompt_len] for p in probe[: a.n]]
    log("--- 1. mesures AVANT (serveur en etat de base) ---")
    avant = logprobs_serveur(a.url, ids_list, 2)
    rep["spec_avant"] = banc_spec(a.url, prompts, a.max_new, a.temperature) if a.n else None
    prompts_dec = [p["ids"][: a.prompt_len] for p in probe[: a.n_decode]]
    dec_avant = coherence_decodage(a.url, prompts_dec, a.n_new_decode) if a.n_decode else None
    log("--- 2. POUSSEE ---")
    rep["poussee"] = pousse(a.url, tenseurs_overlay(overlay), a.chunk_mb, a.device, not a.no_disable_draft, a.tp, a.weight_version)
    log("--- 3. mesures APRES ---")
    apres = logprobs_serveur(a.url, ids_list, 1)
    rep["spec_apres"] = banc_spec(a.url, prompts, a.max_new, a.temperature) if a.n else None
    dec_apres = coherence_decodage(a.url, prompts_dec, a.n_new_decode) if a.n_decode else None
    m = metriques_logprobs(probe, avant, apres)
    m["verdict"] = verdict_prise(m)
    rep["trois_voies"] = m
    if a.n_decode:
        rep["decodage"] = {"avant": dec_avant, "apres": dec_apres, "verdict": verdict_decodage(dec_avant, dec_apres, m["effet_hf_moy_abs"])}
        log("CHEMIN DE DECODAGE :", rep["decodage"]["verdict"])
    if not a.keep_lora:
        log("--- 4. RETOUR ARRIERE (poids de base relus du checkpoint) ---")
        noms = list(json.load(open(os.path.join(overlay, "overlay.index.json")))["weight_map"])
        pousse(a.url, tenseurs_base(a.model, noms), a.chunk_mb, a.device, not a.no_disable_draft, a.tp, a.weight_version)
        rb = logprobs_serveur(a.url, ids_list, 1)
        e = (_plat(rb[0]) - _plat(avant[0])).abs()
        rep["retour_arriere"] = {"ecart_moy_abs": float(e.mean()), "ecart_max": float(e.max()),
                                 "reversible": bool(e.max() < 1e-3 + 3 * (m["bruit_repetition_serveur_moy_abs"] or 0.0))}
    if rep["spec_avant"] and rep["spec_apres"] and rep["spec_avant"]["longueur_acceptation"] and rep["spec_apres"]["longueur_acceptation"]:
        rel = rep["spec_apres"]["longueur_acceptation"] / rep["spec_avant"]["longueur_acceptation"] - 1
        rep["acceptation_mtp_variation_relative"] = round(rel, 4)
        rep["acceptation_mtp_verdict"] = "OK (baisse < 8 %)" if rel > -0.08 else "BAISSE > 8 % : envisager de distiller le brouillon (methode D) ou de fusionner moins fort"
    json.dump(rep, open(a.report, "w"), indent=1)
    log("RAPPORT :", json.dumps(rep, indent=1))
    log("VERDICT (preremplissage, trois voies) : %s" % m["verdict"])
    if "decodage" in rep:
        log("VERDICT (decodage) : %s" % rep["decodage"]["verdict"])
    return rep


# ====================================================================================================================
# 4. SELFTEST (CPU) : arrondis, fusion sur un checkpoint jouet, FAUX serveur SGLang, cycle verify complet
# ====================================================================================================================
class FauxSGLang:
    """Serveur HTTP minimal imitant les routes utilisees : /health, /flush_cache, /update_weights_from_tensor (copie en place dans le modele
    jouet, noms inconnus SAUTES comme load_weights), /generate (logprobs d'entree calcules par le modele jouet)."""

    def __init__(self, modele, calc_logprobs, saute=None, decode=None):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        self.m, self.calc = modele, calc_logprobs
        self.decode = decode          # decode(ids, n) -> [(logprob, jeton)] ; peut utiliser d'autres poids (imite un graphe CUDA perime)
        self.params = dict(modele.named_parameters())
        self.saute = saute            # motif de noms que le faux serveur ignore (imite un load_weights incomplet)
        self.journal = []
        self.occupe = False
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _rep(self, code, obj=None, texte=None):
                b = (texte if texte is not None else json.dumps(obj)).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._rep(200, texte="ok") if self.path.startswith("/health") else self._rep(404, texte="?")

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                corps = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/flush_cache":
                    srv.journal.append({"route": "flush"})
                    return self._rep(400, texte="busy") if srv.occupe else self._rep(200, texte="Cache flushed.")
                if self.path == "/update_weights_from_tensor":
                    named = pickle.loads(base64.b64decode(corps["serialized_named_tensors"][0]))
                    inconnus, sautes = 0, 0
                    with torch.no_grad():
                        for nom, t in named:
                            if nom not in srv.params:
                                inconnus += 1
                            elif srv.saute and re.search(srv.saute, nom):
                                sautes += 1
                            else:
                                srv.params[nom].copy_(t.to(srv.params[nom].dtype))
                    srv.journal.append({"route": "update", "n": len(named), "flush": corps["flush_cache"], "draft": corps["disable_draft_model"],
                                        "inconnus": inconnus, "sautes": sautes})
                    return self._rep(200, {"success": True, "message": "Success"})
                if self.path == "/generate":
                    ids = corps["input_ids"]
                    sp = corps["sampling_params"]
                    if corps.get("return_logprob") and "logprob_start_len" not in corps and srv.decode and int(sp["max_new_tokens"]) > 1:
                        out = srv.decode(ids, int(sp["max_new_tokens"]))
                        return self._rep(200, {"text": "x", "meta_info": {"output_token_logprobs": [[o[0], o[1], None] for o in out],
                                                                         "completion_tokens": len(out), "spec_verify_ct": 0}})
                    if corps.get("return_logprob"):
                        lp = srv.calc(ids)
                        il = [[None, ids[0], None]] + [[lp[i], ids[i + 1], None] for i in range(len(ids) - 1)]
                        return self._rep(200, {"text": "", "meta_info": {"input_token_logprobs": il, "completion_tokens": 1, "spec_verify_ct": 0}})
                    k = int(sp["max_new_tokens"])
                    return self._rep(200, {"text": "x", "meta_info": {"completion_tokens": k, "spec_verify_ct": max(1, k // 2)}})
                self._rep(404, texte="?")

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.th.start()

    def url(self):
        return "http://127.0.0.1:%d" % self.port

    def stop(self):
        self.httpd.shutdown()


def commande_selftest(a):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    # ---- T1 : arrondis
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(100000, generator=g) * 0.02)
    _ok("T1 rn == conversion bf16 de torch", torch.equal(arrondi_bf16(x, "rn"), x.to(torch.bfloat16)))
    xb = x.to(torch.bfloat16).float()
    _ok("T1 sr laisse inchangee une valeur deja en bf16", torch.equal(arrondi_sr(xb, g).float(), xb))
    ulp = 2.0 ** -7
    y = torch.full((400000,), 1.0 + 0.25 * ulp)
    moy = arrondi_sr(y, g).float().mean().item()
    _ok("T1 sr sans biais (+0,25 ulp attendu)", abs((moy - 1.0) - 0.25 * ulp) < 4 * ulp * 0.5 / math.sqrt(400000), (moy - 1.0) / ulp)
    yn = -y
    moyn = arrondi_sr(yn, g).float().mean().item()
    _ok("T1 sr sans biais pour les valeurs negatives", abs((moyn + 1.0) + 0.25 * ulp) < 4 * ulp * 0.5 / math.sqrt(400000), (moyn + 1.0) / ulp)
    z = arrondi_sr(torch.full((1000,), 1.0 + 0.3 * ulp), g).float()
    _ok("T1 sr ne produit que les deux voisins bf16", set(z.unique().tolist()) <= {1.0, 1.0 + ulp}, z.unique().tolist())
    _ok("T1 rn perd un delta < 1/2 ulp (zone morte, attendu)", arrondi_bf16(torch.tensor([1.0 + 0.3 * ulp]), "rn").item() == 1.0)

    # ---- T2 : verdicts (seuils ecrits a l'avance) sur des donnees synthetiques
    def fabrique(coef, bruit, effet=0.2, n=4000):
        gg = torch.Generator().manual_seed(5)
        dh = torch.randn(n, generator=gg, dtype=torch.float64) * effet
        base = -torch.rand(n, generator=gg, dtype=torch.float64) * 3
        probe = [{"ids": list(range(n + 1)), "lp_lora": (base + dh).tolist(), "lp_base": base.tolist(), "gain": 1.0}]
        av = [[base.tolist()], [(base + 1e-4 * torch.randn(n, generator=gg, dtype=torch.float64)).tolist()]]
        ap = [[(base + coef * dh + bruit * torch.randn(n, generator=gg, dtype=torch.float64)).tolist()]]
        return probe, av, ap
    for coef, bruit, effet, attendu in ((0.95, 0.02, 0.2, "PRIS"), (0.0, 0.0, 0.2, "NON PRIS"), (0.35, 0.02, 0.2, "PARTIEL"),
                                         (1.0, 0.0, 0.001, "INCONCLUANT"), (0.0, 0.3, 0.2, "INCOHERENT")):
        pr, av, ap = fabrique(coef, bruit, effet)
        v = verdict_prise(metriques_logprobs(pr, av, ap))
        _ok("T2 verdict %-11s (coef %.2f, bruit %.2f)" % (attendu, coef, bruit), v.startswith(attendu), v[:80])

    # ---- T3 : fusion sur un checkpoint jouet bf16 + faux serveur + cycle verify complet
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import train_lora as TL
    TL.installe_indexeur_rapide()
    dev = torch.device("cpu")
    d = tempfile.mkdtemp(prefix="fusion_selftest_")
    base = TL.modele_jouet(0, dtype=torch.bfloat16)
    ck = os.path.join(d, "ckpt")
    base.save_pretrained(ck)
    _ok("T3 checkpoint jouet bf16 ecrit", any(f.endswith(".safetensors") for f in os.listdir(ck)), os.listdir(ck))
    # modele « entraineur » : meme poids + LoRA non nulle (B aleatoire, gain visible)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Q4
    tr = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
    tr.eval()
    for p in tr.parameters():
        p.requires_grad_(False)
    TL.injecte_lora(tr, "attn+shared", r=4, alpha=8, min_layer=0, seed=1)
    gb = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for n_, p in tr.named_parameters():
            if n_.endswith(".lora_B"):
                p.copy_(torch.randn(p.shape, generator=gb) * 0.3)
    lora_path = os.path.join(d, "lora.safetensors")
    TL.exporte_safetensors(TL.etat_lora(tr), lora_path, 4, 8)
    gg = torch.Generator().manual_seed(2)
    seqs = [torch.randint(10, 290, (n,), generator=gg).tolist() for n in (48, 64, 56)]
    probe_path = os.path.join(d, "probe_hf.json")
    TL.ecrit_probe(tr, seqs, dev, probe_path, gain=1.0)
    probe = json.load(open(probe_path))
    effet = float(_plat([[x - y for x, y in zip(p["lp_lora"], p["lp_base"])] for p in probe]).abs().mean())
    _ok("T3 la LoRA de test a un effet net (HF, |delta logprob| moyen)", effet > 0.02, effet)

    # fusion (rn et sr) vers un overlay
    ma = argparse.Namespace(model=ck, lora=lora_path, out=os.path.join(d, "ov_rn"), round="rn", gain=1.0, exclude=None, seed=0, shard_gb=0.0001)
    commande_merge(ma)
    rap = json.load(open(os.path.join(ma.out, "merge_report.json")))
    n_lora = len([k for k in TL.etat_lora(tr) if k.endswith(".lora_A")])
    _ok("T3 un tenseur fusionne par module LoRA", rap["info"]["n_tenseurs"] == n_lora, (rap["info"]["n_tenseurs"], n_lora))
    _ok("T3 plusieurs fichiers d'overlay (decoupage par taille)", len(glob.glob(os.path.join(ma.out, "overlay-*.safetensors"))) > 1)
    _ok("T3 cosinus effectif median eleve (delta non negligeable devant l'ulp)", rap["resume"]["cos_effectif"]["mediane"] > 0.9, rap["resume"]["cos_effectif"])
    ma2 = argparse.Namespace(model=ck, lora=lora_path, out=os.path.join(d, "ov_sr"), round="sr", gain=1.0, exclude=None, seed=0, shard_gb=4.0)
    commande_merge(ma2)
    ma3 = argparse.Namespace(model=ck, lora=lora_path, out=os.path.join(d, "ov_ex"), round="rn", gain=1.0, exclude="shared_expert", seed=0, shard_gb=4.0)
    commande_merge(ma3)
    rap3 = json.load(open(os.path.join(ma3.out, "merge_report.json")))
    _ok("T3 --exclude retire les modules shared_expert", 0 < rap3["info"]["n_tenseurs"] < n_lora and not any("shared_expert" in k for k in rap3["par_tenseur"]))
    # un nom inconnu doit etre refuse
    bad = os.path.join(d, "bad.safetensors")
    from safetensors.torch import save_file
    save_file({"model.language_model.layers.0.mlp.nexiste_pas.lora_A": torch.zeros(4, 8), "model.language_model.layers.0.mlp.nexiste_pas.lora_B": torch.zeros(8, 4)},
              bad, metadata={"scaling": "2.0"})
    try:
        commande_merge(argparse.Namespace(model=ck, lora=bad, out=os.path.join(d, "ov_bad"), round="rn", gain=1.0, exclude=None, seed=0, shard_gb=4.0))
        _ok("T3 module LoRA sans tenseur => refus", False)
    except SystemExit as e:
        _ok("T3 module LoRA sans tenseur => refus", "sans tenseur" in str(e), str(e)[:100])

    # modele « serveur » : poids de base, sans LoRA ; le faux serveur calcule les logprobs avec lui
    srv_model = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
    srv_model.eval()
    TL.LORA_ACTIF[0] = False

    def calc(ids):
        return TL.logprobs_sequence(srv_model, ids, dev)
    torch.multiprocessing.set_sharing_strategy("file_system")
    import copy as _copy
    vieux_modele = _copy.deepcopy(srv_model)       # poids de base figes : imite un chemin de decodage (graphe CUDA) reste sur les anciens
    etat_dec = {"perime": False}

    def decode_glouton(ids, n):
        mod = vieux_modele if etat_dec["perime"] else srv_model
        suite, sortie = list(ids), []
        for _ in range(n):
            with torch.no_grad():
                lg = mod(input_ids=torch.tensor([suite]), use_cache=False).logits[0, -1].float()
            lp = torch.log_softmax(lg, -1)
            t_ = int(lp.argmax())
            sortie.append((float(lp[t_]), t_))
            suite.append(t_)
        return sortie
    faux = FauxSGLang(srv_model, calc, decode=decode_glouton)
    try:
        rep = commande_verify(argparse.Namespace(url=faux.url(), model=ck, lora=lora_path, overlay=None, work=d, probe=probe_path, round="rn", gain=1.0,
                                                 exclude=None, chunk_mb=0.02, device="cpu", no_disable_draft=False, tp=1, weight_version=None,
                                                 keep_lora=False, n=2, prompt_len=32, max_new=16, temperature=0.0, report=os.path.join(d, "verify.json"),
                                                 n_decode=2, n_new_decode=10))
        m = rep["trois_voies"]
        _ok("T3 verify : chemin de decodage coherent (meme poids pour decoder et preremplir)", rep["decodage"]["verdict"].startswith("DECODAGE COHERENT"),
            rep["decodage"])
        _ok("T3 verify : la LoRA a « pris » (verdict)", m["verdict"] == "PRIS", m)
        _ok("T3 verify : cosinus >= 0,9 et pente ~ 1", m["cosinus"] >= 0.9 and 0.7 <= m["pente"] <= 1.3, (m["cosinus"], m["pente"]))
        _ok("T3 verify : la base de HF et celle du serveur coincident (meme modele)", m["base_hf_vs_serveur_moy_abs"] < 0.05, m["base_hf_vs_serveur_moy_abs"])
        _ok("T3 verify : retour arriere reversible", rep["retour_arriere"]["reversible"], rep["retour_arriere"])
        ups = [j for j in faux.journal if j["route"] == "update"]
        _ok("T3 verify : plusieurs morceaux, flush_cache=false, disable_draft_model=true", len(ups) >= 4 and all(not j["flush"] and j["draft"] for j in ups), ups[:3])
        _ok("T3 verify : aucun nom inconnu du serveur", all(j["inconnus"] == 0 for j in ups))
        _ok("T3 verify : cache vide apres chaque poussee", sum(1 for j in faux.journal if j["route"] == "flush") >= 2)
        _ok("T3 verify : acceptation MTP mesuree", rep["spec_avant"]["longueur_acceptation"] == 2.0 and rep["acceptation_mtp_variation_relative"] == 0.0, rep["spec_avant"])
        # un serveur qui SAUTE les shared_expert : verdict degrade
        faux.saute = r"shared_expert"      # le serveur ignorera ces noms, sans erreur, comme un load_weights incomplet
        rep2 = commande_verify(argparse.Namespace(url=faux.url(), model=ck, lora=None, overlay=ma.out, work=d, probe=probe_path, round="rn", gain=1.0,
                                                  exclude=None, chunk_mb=0.02, device="cpu", no_disable_draft=False, tp=1, weight_version=None,
                                                  keep_lora=False, n=0, prompt_len=32, max_new=16, temperature=0.0, report=os.path.join(d, "verify2.json"),
                                                  n_decode=0, n_new_decode=10))
        m2 = rep2["trois_voies"]
        _ok("T3 serveur qui saute les shared_expert : cosinus plus faible", m2["cosinus"] < m["cosinus"], (m2["cosinus"], m["cosinus"]))
        _ok("T3 ... et le verdict dit PARTIEL", m2["verdict"].startswith("PARTIEL"), m2["verdict"][:90])
        # un serveur dont le DECODAGE reste sur les anciens poids alors que le preremplissage a pris : le test a trois voies dit PRIS,
        # le test de coherence decodage/preremplissage doit dire INCOHERENT
        faux.saute = None
        etat_dec["perime"] = True
        rep3 = commande_verify(argparse.Namespace(url=faux.url(), model=ck, lora=None, overlay=ma.out, work=d, probe=probe_path, round="rn", gain=1.0,
                                                  exclude=None, chunk_mb=0.02, device="cpu", no_disable_draft=False, tp=1, weight_version=None,
                                                  keep_lora=False, n=0, prompt_len=32, max_new=16, temperature=0.0, report=os.path.join(d, "verify3.json"),
                                                  n_decode=2, n_new_decode=10))
        _ok("T3 decodage perime : le preremplissage dit PRIS...", rep3["trois_voies"]["verdict"] == "PRIS", rep3["trois_voies"]["verdict"][:80])
        _ok("T3 ... et le test de decodage dit INCOHERENT", rep3["decodage"]["verdict"].startswith("DECODAGE INCOHERENT"), rep3["decodage"])
        etat_dec["perime"] = False
        # un serveur qui ne rend pas les logprobs de sortie : « non mesurable », verify ne plante pas
        faux.decode = None
        rep4 = commande_verify(argparse.Namespace(url=faux.url(), model=ck, lora=None, overlay=ma.out, work=d, probe=probe_path, round="rn", gain=1.0,
                                                  exclude=None, chunk_mb=0.02, device="cpu", no_disable_draft=False, tp=1, weight_version=None,
                                                  keep_lora=False, n=0, prompt_len=32, max_new=16, temperature=0.0, report=os.path.join(d, "verify4.json"),
                                                  n_decode=2, n_new_decode=10))
        _ok("T3 sans logprobs de sortie : NON MESURABLE, sans exception", rep4["decodage"]["verdict"].startswith("NON MESURABLE"), rep4["decodage"]["verdict"][:100])
        faux.occupe = True
        ok_, msg_ = attend_repos_et_vide(faux.url(), delai=1)
        _ok("T3 /flush_cache refuse (400) tant que le serveur est occupe : detecte", ok_ is False, msg_)
    finally:
        faux.stop()
    log("SELFTEST fusion_push : TOUT PASSE")


# ====================================================================================================================
# 5. CLI
# ====================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")

    def srv(p):
        p.add_argument("--url", default="http://127.0.0.1:30000")
        p.add_argument("--chunk_mb", type=int, default=256)
        p.add_argument("--device", default="cuda:0", help="cuda:0 (IPC, recommande) ou cpu (tests)")
        p.add_argument("--no_disable_draft", action="store_true", help="laisse SGLang mettre aussi a jour le brouillon speculatif (defaut : cible seule)")
        p.add_argument("--tp", type=int, default=1)
        p.add_argument("--weight_version", default=None)

    m = sp.add_parser("merge")
    m.add_argument("--model", required=True)
    m.add_argument("--lora", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--round", choices=["rn", "sr"], default="rn")
    m.add_argument("--gain", type=float, default=1.0, help="multiplie la LoRA (ex. 4 pour un test d'effet amplifie : la probe HF doit avoir le MEME gain)")
    m.add_argument("--exclude", default=None, help="regex de modules a ne pas fusionner (ex. shared_expert)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--shard_gb", type=float, default=4.0)

    p = sp.add_parser("push")
    srv(p)
    p.add_argument("--overlay", required=True)
    p.add_argument("--rollback_model", default=None, help="dossier du checkpoint : pousse les poids de BASE des memes tenseurs")
    p.add_argument("--dry_run", action="store_true")

    lg = sp.add_parser("logprobs")
    lg.add_argument("--url", default="http://127.0.0.1:30000")
    lg.add_argument("--probe", required=True)
    lg.add_argument("--out", required=True)
    lg.add_argument("--repeat", type=int, default=2)

    c = sp.add_parser("compare")
    c.add_argument("--probe", required=True)
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--rollback", default=None)

    s = sp.add_parser("spec")
    s.add_argument("--url", default="http://127.0.0.1:30000")
    s.add_argument("--probe", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=6)
    s.add_argument("--prompt_len", type=int, default=1024)
    s.add_argument("--max_new", type=int, default=192)
    s.add_argument("--temperature", type=float, default=0.6)

    v = sp.add_parser("verify")
    srv(v)
    v.add_argument("--model", required=True)
    v.add_argument("--lora", default=None)
    v.add_argument("--overlay", default=None)
    v.add_argument("--work", default=None)
    v.add_argument("--probe", required=True)
    v.add_argument("--round", choices=["rn", "sr"], default="rn")
    v.add_argument("--gain", type=float, default=1.0)
    v.add_argument("--exclude", default=None)
    v.add_argument("--keep_lora", action="store_true")
    v.add_argument("--n", type=int, default=6, help="prompts du banc de debit/acceptation (0 = non)")
    v.add_argument("--n_decode", type=int, default=3, help="prompts du test de coherence decodage/preremplissage (0 = non)")
    v.add_argument("--n_new_decode", type=int, default=48)
    v.add_argument("--prompt_len", type=int, default=1024)
    v.add_argument("--max_new", type=int, default=192)
    v.add_argument("--temperature", type=float, default=0.6)
    v.add_argument("--report", default="verify_report.json")

    a = ap.parse_args()
    if a.cmd == "verify" and not (a.lora or a.overlay):
        ap.error("verify : donnez --lora ou --overlay")
    {"selftest": commande_selftest, "merge": commande_merge, "push": commande_push, "logprobs": commande_logprobs,
     "compare": commande_compare, "spec": commande_spec, "verify": commande_verify}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        log("EXCEPTION NON GEREE :\n" + traceback.format_exc())
        raise
