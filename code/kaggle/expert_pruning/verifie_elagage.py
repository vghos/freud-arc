#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verifie_elagage.py : controles GPU d'un serveur SGLang elague. Que de la bibliotheque standard (HTTP /generate + journaux).

Deroulement (le meme jeu de sequences des deux cotes, memes drapeaux de serveur, SEULES les variables d'environnement
FREUD_ELAGAGE_PLAN / PYTHONPATH changent) :

  1. serveur de REFERENCE (sans plan)     : python verifie_elagage.py logprobs --url http://127.0.0.1:8000 --sequences seq.json --out base.json --top1
                                            (a refaire une 2e fois, --out base_bis.json : plancher de bruit du serveur)
  2. serveur ELAGUE (avec FREUD_ELAGAGE_PLAN) : python verifie_elagage.py logprobs --url ... --sequences seq.json --out elague.json --top1
  3. comparaison                          : python verifie_elagage.py compare --avant base.json --apres elague.json [--avant2 base_bis.json]
  4. memoire et cache KV (journaux)       : python verifie_elagage.py journal --avant serveur_base.log --apres serveur_elague.log [--json j.json]
  5. debit et longueur d'acceptation MTP  : python verifie_elagage.py debit --url ... --sequences seq.json --out debit.json [--concurrence 8]
  6. etat du moteur par l'API             : python verifie_elagage.py etat --url ... [--out etat.json]  (poids, cache KV, acceptation cumulee)

--sequences : JSON, liste de listes d'identifiants de jetons, ou liste d'objets {"ids": [...]} (c'est le format de
probe_hf.json de train_lora.py). Champs facultatifs d'un objet : "groupe" (etiquette du jeu de contextes), "id", "n_prompt"
(debut de la cible : `debit` ne donne au modele que ids[:n_prompt]), "positions_cible" (indices des jetons de SORTIE du
modele : l'ecart de NLL y est mesure a part, c'est ce qui commande l'agent), "lp_base" (logprobs de reference HF) et "informatif"
(vrai : la sequence est mesuree et rapportee par groupe, mais ne compte NI dans le verdict NI dans les ecarts d'ensemble, par exemple
la sonde HF, dont les 2 048 premiers jetons sont le debut commun de contextes vus par la calibration du plan).
Prendre de VRAIS contextes de jeu (traces), 20 a 40 sequences de 2 000 a 8 000 jetons.
Les logprobs sont ceux de l'ENTREE (teacher forcing, logprob_start_len=0), comme fusion_push.py logprobs.

SEUILS ECRITS A L'AVANCE (a ajuster apres la premiere mesure ; le juge final reste le banc de jeu) :
  ecart de NLL (apres - avant) en nats par jeton : <= 0,03 BON ; <= 0,08 ACCEPTABLE ; <= 0,15 DEGRADE ; au-dela TROP DEGRADE ;
  accord du jeton le plus probable (top-1) : >= 95 % pour BON. Le verdict retient le PIRE de l'ecart sur tous les jetons et
  de l'ecart sur les jetons de sortie (quand les positions de sortie sont connues).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SEUIL_BON, SEUIL_ACCEPTABLE, SEUIL_DEGRADE = 0.03, 0.08, 0.15
ACCORD_TOP1_BON = 0.95
NOMS_VERDICT = ("BON", "ACCEPTABLE", "DEGRADE", "TROP DEGRADE")

# Phrases lues dans SGLang 0.5.19 : model_runner.py l.1207 "Load weight end. elapsed=..., avail mem=..., mem usage=...",
# mem_cache/memory_pool.py l.1853 "[<label> ]KV Cache is allocated. dtype: ..., #tokens: N, K size: ..." (ou "VA upper bound"
# en mode post-capture), l.868 "Mamba Cache is allocated", kv_cache_configurator.py l.296 "Memory pool end. avail mem=...",
# scheduler.py l.1109 "max_total_num_tokens=...", metrics_reporter.py l.857/892 "accept len: ..." et "gen throughput (token/s)".
PHRASES_JOURNAL = (
    ("[elagage]", "crochets d'elagage"),
    ("Load weight end", "fin du chargement des poids"),
    ("mem usage", "memoire des poids"),
    ("KV Cache is allocated", "cache KV alloue"),
    ("VA upper bound", "cache KV (mode post-capture)"),
    ("Mamba Cache is allocated", "pool d'etats Mamba / GDN"),
    ("max_total_num_tokens", "jetons KV maximum"),
    ("Memory pool end", "fin du pool memoire"),
    ("avail mem", "memoire libre"),
    ("accept len", "longueur d'acceptation MTP"),
    ("gen throughput", "debit"),
)


def log(msg):
    sys.stderr.write("%s\n" % msg)
    sys.stderr.flush()


def http(url, chemin, corps=None, timeout=900):
    data = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(url.rstrip("/") + chemin, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def ecrire_json(chemin, obj):
    """Ecriture atomique : un fichier lu pendant qu'on l'ecrit n'est jamais tronque."""
    tmp = chemin + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, chemin)


# ---------------------------------------------------------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------------------------------------------------------
def charger_sequences(chemin, max_seq=None, max_len=None):
    """Liste de dicts {ids, groupe, id, n_prompt, positions_cible, informatif, ref_lp} (voir l'en-tete). Le tri d'origine est conserve."""
    with open(chemin, "r", encoding="utf-8") as f:
        brut = json.load(f)
    if isinstance(brut, dict):
        brut = brut.get("sequences", [])
    out = []
    for i, s in enumerate(brut):
        d = s if isinstance(s, dict) else {"ids": s}
        ids = [int(t) for t in d["ids"]]
        if max_len:
            ids = ids[:max_len]
        n = len(ids)
        if n < 2:
            continue
        pos = d.get("positions_cible")
        pos = [int(p) for p in pos if 1 <= int(p) < n] if pos else None
        ref = d.get("lp_base") or d.get("ref_lp")
        out.append({"ids": ids, "groupe": d.get("groupe") or "defaut", "id": d.get("id", "s%d" % i),
                    "n_prompt": d.get("n_prompt"), "positions_cible": pos or None, "informatif": bool(d.get("informatif")),
                    "ref_lp": [float(x) for x in ref[: n - 1]] if ref else None})
    return out[:max_seq] if max_seq else out


def empreinte_sequences(seqs):
    """Empreinte d'un jeu de sequences (listes d'ids ou dicts) : deux fichiers comparables ont la meme."""
    h = hashlib.sha1(usedforsecurity=False)
    for s in seqs:
        ids = s["ids"] if isinstance(s, dict) else s
        h.update(("%d:%s;" % (len(ids), ",".join(map(str, ids[:64])))).encode())
    return h.hexdigest()[:16]


def interroger(url, ids, top1, timeout=900):
    """(logprobs des jetons 1..n-1 sachant les precedents, ids top-1 aux memes positions ou None)."""
    corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
             "return_logprob": True, "logprob_start_len": 0}
    if top1:
        corps["top_logprobs_num"] = 1
    st, txt = http(url, "/generate", corps, timeout)
    if st != 200:
        raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:400]))
    j = json.loads(txt)
    m = (j[0] if isinstance(j, list) else j)["meta_info"]
    il = m["input_token_logprobs"]
    if [x[1] for x in il] != list(ids):
        raise RuntimeError("le serveur a vu d'autres jetons que ceux envoyes (retokenisation ? troncature ?)")
    lp = [round(float(x[0]), 5) for x in il[1:]]
    tops = None
    if top1:
        it = m.get("input_top_logprobs")
        if it and len(it) == len(il):
            tops = [(t[0][1] if t else None) for t in it[1:]]
    return lp, tops


def commande_logprobs(a):
    """Ne leve pas quand le serveur flanche en cours de route : ecrit ce qu'on a (point de reprise toutes les 5 sequences),
    note les erreurs, et rend 3 s'il n'y a rien. `i` = place de la sequence dans la liste demandee (alignement entre passes)."""
    tous = charger_sequences(a.sequences, None, a.max_len)
    if not tous:
        raise SystemExit("aucune sequence exploitable dans %s" % a.sequences)
    seqs = tous[: a.max_seq] if a.max_seq else tous
    res = {"version": 2, "url": a.url, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "empreinte": empreinte_sequences(tous),
           "n_demandees": len(seqs), "n_sequences": 0, "complete": False, "top1": bool(a.top1), "budget_s": a.budget_s,
           "sequences": [], "erreurs": []}
    for _ in range(max(0, a.warmup)):  # echauffement (compilation a la volee des noyaux de logprobs...) : non enregistre
        try:
            interroger(a.url, seqs[0]["ids"][:512], False, a.timeout)
        except Exception as e:
            log("echauffement ignore : %s: %s" % (type(e).__name__, str(e)[:200]))
    top1, i, de_suite, t0 = bool(a.top1), 0, 0, time.time()
    while i < len(seqs):
        if a.budget_s and time.time() - t0 > a.budget_s:
            res["erreurs"].append("budget de %g s atteint apres %d sequences" % (a.budget_s, len(res["sequences"])))
            break
        s = seqs[i]
        try:
            lp, tops = interroger(a.url, s["ids"], top1, a.timeout)
        except Exception as e:
            msg = "%s: %s" % (type(e).__name__, str(e)[:300])
            if top1 and not res["sequences"]:  # le serveur refuse peut-etre top_logprobs_num : on reessaie sans, on continue sans
                top1, res["top1"] = False, False
                res["erreurs"].append("top-1 abandonne (%s)" % msg)
                continue
            res["erreurs"].append("sequence %d : %s" % (i, msg))
            de_suite += 1
            i += 1
            if de_suite >= 2:
                break
            continue
        de_suite = 0
        e = {"i": i, "n": len(s["ids"]), "lp": lp, "top1": tops, "groupe": s["groupe"], "id": s["id"]}
        if s["positions_cible"]:
            e["positions_cible"] = s["positions_cible"]
        if s["ref_lp"]:
            e["ref_lp"] = s["ref_lp"]
        if s["informatif"]:
            e["informatif"] = True
        res["sequences"].append(e)
        i += 1
        if len(res["sequences"]) % 5 == 0:
            res["n_sequences"] = len(res["sequences"])
            ecrire_json(a.out, res)
            log("  %d/%d sequences (%.0f s)" % (len(res["sequences"]), len(seqs), time.time() - t0))
    res["n_sequences"] = len(res["sequences"])
    res["complete"] = res["n_sequences"] == len(seqs)
    res["duree_s"] = round(time.time() - t0, 1)
    ecrire_json(a.out, res)
    n_tok = sum(len(s["lp"]) for s in res["sequences"])
    nll = -sum(sum(s["lp"]) for s in res["sequences"]) / max(1, n_tok)
    log("logprobs ecrits : %s (%d/%d sequences%s, %d jetons, NLL moyenne %.4f nat/jeton, %.0f s%s)" % (
        a.out, res["n_sequences"], len(seqs), "" if res["complete"] else " : INCOMPLET", n_tok, nll, res["duree_s"],
        "" if not res["erreurs"] else " ; erreurs : " + " | ".join(res["erreurs"][:3])))
    return 0 if res["n_sequences"] else 3


# ---------------------------------------------------------------------------------------------------------------------
# comparaison
# ---------------------------------------------------------------------------------------------------------------------
def _quantile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


class _Cumul(object):
    """Cumul des ecarts de logprob entre deux passes sur les memes jetons."""

    def __init__(self):
        self.n = 0
        self.nll_a = 0.0
        self.nll_b = 0.0
        self.plus_1 = 0
        self.d_seq = []
        self.n_top = 0
        self.accord = 0

    def ajoute(self, la, lb, ta=None, tb=None, idx=None):
        rng = range(len(la)) if idx is None else idx
        if not len(rng):
            return
        sa = sb = 0.0
        plus = 0
        for j in rng:
            x, y = la[j], lb[j]
            sa += x
            sb += y
            if y - x < -1.0:
                plus += 1
            if ta is not None and tb is not None and ta[j] is not None and tb[j] is not None:
                self.n_top += 1
                self.accord += int(ta[j] == tb[j])
        n = len(rng)
        self.n += n
        self.nll_a -= sa
        self.nll_b -= sb
        self.plus_1 += plus
        self.d_seq.append((sa - sb) / n)  # ecart de NLL de la sequence : positif = degrade

    def metriques(self):
        if not self.n:
            return None
        d = self.d_seq
        return {
            "n_jetons": self.n, "n_sequences": len(d),
            "nll_avant": self.nll_a / self.n, "nll_apres": self.nll_b / self.n, "delta_nll": (self.nll_b - self.nll_a) / self.n,
            "delta_nll_sem_sequences": (statistics.stdev(d) / math.sqrt(len(d))) if len(d) > 1 else None,
            "delta_nll_sequence_mediane": statistics.median(d), "delta_nll_sequence_p90": _quantile(d, 0.9),
            "delta_nll_sequence_max": max(d),
            "part_jetons_perdant_plus_1_nat": self.plus_1 / self.n,
            "accord_top1": (self.accord / self.n_top) if self.n_top else None,
        }


def _par_index(res):
    return {s.get("i", k): s for k, s in enumerate(res["sequences"])}


def comparer(avant, apres, avant2=None):
    """Metriques d'ecart entre deux passes de logprobs sur les memes sequences (celles qu'elles ont en commun).
    Leve ValueError si elles different."""
    if avant.get("empreinte") != apres.get("empreinte"):
        raise ValueError("les deux fichiers ne portent pas sur les memes sequences (empreintes %s / %s)" % (
            avant.get("empreinte"), apres.get("empreinte")))
    A, B = _par_index(avant), _par_index(apres)
    communs = sorted(set(A) & set(B))
    if not communs:
        raise ValueError("aucune sequence commune aux deux fichiers")
    tout, cible, groupes = _Cumul(), _Cumul(), {}
    hf = {"n": 0, "nll": 0.0, "a": 0.0, "b": 0.0, "ecart_a": 0.0, "ecart_b": 0.0}
    # les sequences "informatives" ne comptent pas dans les ecarts d'ensemble ni dans le verdict (elles restent dans leur groupe et
    # dans la comparaison a HF) ; si TOUTES le sont, on les compte (rien d'autre ne permettrait de conclure)
    informatives = set(k for k in communs if A[k].get("informatif"))
    if len(informatives) == len(communs):
        informatives = set()
    for k in communs:
        sa, sb = A[k], B[k]
        la, lb = sa["lp"], sb["lp"]
        if len(la) != len(lb):
            raise ValueError("longueurs differentes pour une meme sequence")
        ta, tb = sa.get("top1"), sb.get("top1")
        g = groupes.setdefault(sa.get("groupe") or "defaut", {"tout": _Cumul(), "cible": _Cumul()})
        if k not in informatives:
            tout.ajoute(la, lb, ta, tb)
        g["tout"].ajoute(la, lb, ta, tb)
        if sa.get("positions_cible"):
            idx = [p - 1 for p in sa["positions_cible"] if 1 <= p <= len(la)]  # lp[j] = logprob du jeton j+1
            if k not in informatives:
                cible.ajoute(la, lb, ta, tb, idx)
            g["cible"].ajoute(la, lb, ta, tb, idx)
        ref = sa.get("ref_lp")
        if ref and len(ref) == len(la):
            hf["n"] += len(la)
            hf["nll"] -= sum(ref)
            hf["a"] -= sum(la)
            hf["b"] -= sum(lb)
            hf["ecart_a"] += sum(abs(x - r) for x, r in zip(la, ref))
            hf["ecart_b"] += sum(abs(y - r) for y, r in zip(lb, ref))
    m = tout.metriques()
    m["n_sequences_comparees"] = len(communs)
    m["n_sequences_informatives"] = len(informatives)
    m["cible"] = cible.metriques()
    m["par_groupe"] = {g: {"tout": c["tout"].metriques(), "cible": c["cible"].metriques()} for g, c in sorted(groupes.items())}
    m["hf"] = None if not hf["n"] else {
        "n_jetons": hf["n"], "nll_hf": hf["nll"] / hf["n"], "nll_avant": hf["a"] / hf["n"], "nll_apres": hf["b"] / hf["n"],
        "ecart_abs_avant_vs_hf": hf["ecart_a"] / hf["n"], "ecart_abs_apres_vs_hf": hf["ecart_b"] / hf["n"]}
    m["bruit_repetition_moy_abs"] = None
    m["bruit_delta_nll"] = None
    if avant2 is not None:
        if avant2.get("empreinte") != avant.get("empreinte"):
            raise ValueError("le 2e fichier de reference ne porte pas sur les memes sequences")
        C = _par_index(avant2)
        bruit, ecarts = _Cumul(), []
        for k in sorted(set(A) & set(C)):
            if len(A[k]["lp"]) == len(C[k]["lp"]):
                bruit.ajoute(A[k]["lp"], C[k]["lp"])
                ecarts.extend(abs(y - x) for x, y in zip(A[k]["lp"], C[k]["lp"]))
        if ecarts:
            m["bruit_repetition_moy_abs"] = sum(ecarts) / len(ecarts)
            m["bruit_delta_nll"] = bruit.metriques()["delta_nll"]
    m["verdict_tout"] = _verdict_niveau(m["delta_nll"], m["accord_top1"])
    m["verdict_cible"] = _verdict_niveau(m["cible"]["delta_nll"], None) if m["cible"] else None
    m["verdict"] = verdict(m)
    return m


def _rang(delta):
    return 0 if delta <= SEUIL_BON else 1 if delta <= SEUIL_ACCEPTABLE else 2 if delta <= SEUIL_DEGRADE else 3


def _verdict_niveau(delta, accord):
    nom = NOMS_VERDICT[_rang(delta)]
    if nom == "BON" and accord is not None and accord < ACCORD_TOP1_BON:
        nom = "ACCEPTABLE (accord top-1 %.1f %% < %.0f %%)" % (100 * accord, 100 * ACCORD_TOP1_BON)
    return nom


def verdict(m):
    """Le pire de l'ecart sur tous les jetons et de l'ecart sur les jetons de sortie (si connus)."""
    rang = _rang(m["delta_nll"])
    if m.get("cible"):
        rang = max(rang, _rang(m["cible"]["delta_nll"]))
    nom = NOMS_VERDICT[rang]
    if nom == "BON" and m.get("accord_top1") is not None and m["accord_top1"] < ACCORD_TOP1_BON:
        nom = "ACCEPTABLE (accord top-1 %.1f %% < %.0f %%)" % (100 * m["accord_top1"], 100 * ACCORD_TOP1_BON)
    return nom


def est_degrade(verdict_texte):
    """Vrai pour DEGRADE et TROP DEGRADE (pas pour BON ni ACCEPTABLE)."""
    return verdict_texte is not None and verdict_texte.startswith(("DEGRADE", "TROP DEGRADE"))


def _ligne_nll(titre, d):
    sem = "" if d.get("delta_nll_sem_sequences") is None else " +/- %.4f" % d["delta_nll_sem_sequences"]
    acc = "" if d.get("accord_top1") is None else " ; top-1 %.1f %%" % (100 * d["accord_top1"])
    return "  %-30s : NLL %.4f -> %.4f ; ecart %+.4f%s (%d seq., %d jetons)%s" % (
        titre, d["nll_avant"], d["nll_apres"], d["delta_nll"], sem, d["n_sequences"], d["n_jetons"], acc)


def texte_comparaison(m):
    out = ["COMPARAISON (%d sequences, %d jetons%s)" % (
        m["n_sequences"], m["n_jetons"],
        "" if not m.get("n_sequences_informatives") else " ; + %d sequence(s) informative(s) hors verdict, vues par groupe" % m["n_sequences_informatives"]),
           _ligne_nll("tous les jetons", m)]
    if m.get("cible"):
        out.append(_ligne_nll("jetons de SORTIE du modele", m["cible"]))
    for g, c in (m.get("par_groupe") or {}).items():
        if len(m["par_groupe"]) > 1:
            out.append(_ligne_nll("groupe %s (tous)" % g, c["tout"]))
            if c.get("cible"):
                out.append(_ligne_nll("groupe %s (sortie)" % g, c["cible"]))
    out.append("  ecart par sequence : mediane %+.4f / p90 %+.4f / max %+.4f" % (
        m["delta_nll_sequence_mediane"], m["delta_nll_sequence_p90"], m["delta_nll_sequence_max"]))
    out.append("  jetons qui perdent plus de 1 nat : %.2f %%" % (100 * m["part_jetons_perdant_plus_1_nat"]))
    if m.get("hf"):
        h = m["hf"]
        out.append("  contre la reference HF (%d jetons) : |ecart| moyen serveur de base %.4f -> serveur modifie %.4f" % (
            h["n_jetons"], h["ecart_abs_avant_vs_hf"], h["ecart_abs_apres_vs_hf"]))
    if m.get("bruit_repetition_moy_abs") is not None:
        out.append("  plancher de bruit (2 passes de la reference) : |ecart| moyen %.4f nat/jeton ; ecart de NLL %+.5f" % (
            m["bruit_repetition_moy_abs"], m["bruit_delta_nll"]))
    out.append("  VERDICT : %s (seuils : bon <= %.2f, acceptable <= %.2f, degrade <= %.2f nat/jeton)" % (
        verdict(m), SEUIL_BON, SEUIL_ACCEPTABLE, SEUIL_DEGRADE))
    return "\n".join(out)


def commande_compare(a):
    def lire(chemin):
        with open(chemin, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        m = comparer(lire(a.avant), lire(a.apres), lire(a.avant2) if a.avant2 else None)
    except ValueError as e:
        sys.stderr.write("ERREUR : %s\n" % e)
        return 2
    print(texte_comparaison(m))
    if a.json:
        ecrire_json(a.json, m)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# debit et acceptation MTP
# ---------------------------------------------------------------------------------------------------------------------
def _generer(url, ids, max_new, temperature, timeout):
    corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": temperature, "ignore_eos": True}}
    t0 = time.time()
    st, txt = http(url, "/generate", corps, timeout)
    if st != 200:
        raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:300]))
    j = json.loads(txt)
    m = (j[0] if isinstance(j, list) else j)["meta_info"]
    return {"prompt": len(ids), "jetons": int(m.get("completion_tokens", 0)), "verifications": int(m.get("spec_verify_ct") or 0),
            "brouillons_corrects": int(m.get("spec_num_correct_drafts") or 0), "brouillons_proposes": int(m.get("spec_num_proposed_drafts") or 0),
            "latence_s": round(time.time() - t0, 3)}


def debit(url, prompts, max_new=256, temperature=0.0, concurrence=1, timeout=600):
    """Meme mesure que fusion_push.py spec (jetons generes / verifications = longueur d'acceptation), avec des requetes
    concurrentes facultatives. `jetons_par_s` = total des jetons / duree murale. Une requete en echec est notee, pas fatale."""
    t0 = time.time()
    res, erreurs = [], []

    def une(ids):
        try:
            return _generer(url, ids, max_new, temperature, timeout)
        except Exception as e:
            erreurs.append("%s: %s" % (type(e).__name__, str(e)[:200]))
            return None

    if concurrence > 1:
        with ThreadPoolExecutor(max_workers=concurrence) as ex:
            res = [r for r in ex.map(une, prompts) if r]
    else:
        res = [r for r in (une(p) for p in prompts) if r]
    dt = max(time.time() - t0, 1e-9)
    ct = sum(r["jetons"] for r in res)
    sv = sum(r["verifications"] for r in res)
    prop = sum(r["brouillons_proposes"] for r in res)
    return {"requetes": len(res), "demandees": len(prompts), "concurrence": concurrence, "temperature": temperature,
            "max_new": max_new, "jetons_generes": ct, "secondes": round(dt, 2), "jetons_par_s": round(ct / dt, 1),
            "longueur_acceptation": round(ct / sv, 3) if sv else None, "verifications": sv,
            "taux_acceptation": round(sum(r["brouillons_corrects"] for r in res) / prop, 4) if prop else None,
            "par_requete": res, "erreurs": erreurs}


def commande_debit(a):
    seqs = charger_sequences(a.sequences, None, None)
    if a.groupes:  # de vrais contextes (avec n_prompt) plutot que la sonde HF coupee a 2 000 jetons ; tous si aucun ne correspond
        voulus = set(g for g in a.groupes.split(",") if g)
        seqs = [s for s in seqs if s["groupe"] in voulus] or seqs
    prompts = []
    for s in seqs[: a.n]:
        n = s.get("n_prompt") or a.prompt_len
        prompts.append(s["ids"][: max(2, min(int(n), a.max_prompt))])
    if not prompts:
        raise SystemExit("aucun prompt dans %s" % a.sequences)
    r = debit(a.url, prompts, a.max_new, a.temperature, a.concurrence, a.timeout)
    ecrire_json(a.out, r)
    log("DEBIT : %d/%d requetes, %d jetons en %.1f s = %.1f jetons/s ; longueur d'acceptation %s, taux %s (concurrence %d, T=%g)" % (
        r["requetes"], r["demandees"], r["jetons_generes"], r["secondes"], r["jetons_par_s"], r["longueur_acceptation"],
        r["taux_acceptation"], r["concurrence"], r["temperature"]))
    return 0 if r["requetes"] else 3


# ---------------------------------------------------------------------------------------------------------------------
# etat du moteur lu par l'API (redondant avec les journaux)
# ---------------------------------------------------------------------------------------------------------------------
# scheduler.py get_internal_state l.4421-4458 (renvoye dans `internal_states` par http_server.py /server_info l.802, et par
# /get_server_info l.792 qui en est l'ancien nom) : memory_usage = {weight, kvcache, startup_available, token_capacity,
# token_capacity_swa, graph{...}} (scheduler_components/memory_usage.py), last_gen_throughput, avg_spec_accept_length (cumul
# depuis le demarrage : acceptes / verifications, present seulement apres une 1re verification MTP), startup_time.
CLES_ETAT_SERVEUR = ("version", "max_total_num_tokens", "max_req_input_len", "context_length", "speculative_algorithm",
                     "kv_cache_dtype", "mem_fraction_static", "max_running_requests", "tp_size")
CLES_ETAT_INTERNE = ("memory_usage", "last_gen_throughput", "avg_spec_accept_length", "startup_time",
                     "effective_max_running_requests_per_dp")


def etat_serveur(url, timeout=15):
    """Etat du moteur par l'API (GET /server_info, sinon /get_server_info) : memoire des poids, cache KV, capacite en jetons,
    longueur d'acceptation MTP cumulee. Ne leve jamais : {"erreur": ...} quand l'API ne repond pas ou n'a pas le bon format."""
    derniere = "aucune reponse"
    for chemin in ("/server_info", "/get_server_info"):
        try:
            st, txt = http(url, chemin, None, timeout)
            if st != 200:
                derniere = "%s : HTTP %s" % (chemin, st)
                continue
            j = json.loads(txt)
            if not isinstance(j, dict):
                derniere = "%s : reponse inattendue (%s)" % (chemin, type(j).__name__)
                continue
            out = {"chemin": chemin}
            out.update({c: j[c] for c in CLES_ETAT_SERVEUR if c in j})
            etats = j.get("internal_states")
            if isinstance(etats, dict):
                etats = [etats]
            if isinstance(etats, list) and etats and isinstance(etats[0], dict):
                out.update({c: etats[0][c] for c in CLES_ETAT_INTERNE if c in etats[0]})
            if len(json.dumps(out)) > 6000:  # un format inattendu ne doit pas gonfler le resume
                return {"erreur": "etat trop gros pour le resume (%d caracteres)" % len(json.dumps(out)), "chemin": chemin}
            return out
        except Exception as e:
            derniere = "%s : %s: %s" % (chemin, type(e).__name__, str(e)[:160])
    return {"erreur": derniere}


def _valeur_etat(etat, cle):
    if not isinstance(etat, dict) or "erreur" in etat:
        return None
    if cle in ("weight", "kvcache", "token_capacity", "startup_available"):
        m = etat.get("memory_usage")
        return m.get(cle) if isinstance(m, dict) else None
    return etat.get(cle)


def comparer_etats(avant, apres):
    """{cle: [avant, apres, apres - avant]} entre deux lectures de l'API (None quand une des deux manque)."""
    out = {}
    for cle in ("weight", "kvcache", "token_capacity", "avg_spec_accept_length"):
        a, b = _valeur_etat(avant, cle), _valeur_etat(apres, cle)
        ok = isinstance(a, (int, float)) and isinstance(b, (int, float))
        out[cle] = [a, b, (b - a) if ok else None]
    return out


def commande_etat(a):
    e = etat_serveur(a.url, a.timeout)
    if a.out:
        ecrire_json(a.out, e)
    print(json.dumps(e, indent=1))
    return 3 if "erreur" in e else 0


# ---------------------------------------------------------------------------------------------------------------------
# journaux de serveur
# ---------------------------------------------------------------------------------------------------------------------
def lignes_cles(texte):
    """{phrase: [lignes]} pour les phrases de PHRASES_JOURNAL (lignes tronquees a 220 caracteres)."""
    out = {p: [] for p, _ in PHRASES_JOURNAL}
    for ligne in texte.splitlines():
        for phrase, _ in PHRASES_JOURNAL:
            if phrase in ligne:
                out[phrase].append(re.sub(r"\s+", " ", ligne.strip())[:220])
    return out


def _nombre(motif, ligne):
    m = re.search(motif, ligne)
    return float(m.group(1)) if m else None


def extraire_journal(texte):
    """Chiffres utiles d'un journal de serveur SGLang : memoire des poids, cache KV, acceptation MTP, debit, lignes [elagage].
    Les cles absentes valent None (le journal n'a pas la phrase)."""
    d = {"mem_usage_gb": None, "charge_poids_s": None, "avail_mem_apres_poids_gb": None, "kv_tokens": None, "kv_k_gb": None,
         "kv_v_gb": None, "kv_tokens_brouillon": None, "max_total_num_tokens": None, "avail_mem_pool_gb": None,
         "accept_len_moy": None, "accept_len_n": 0, "gen_throughput_moy": None, "elagage": [], "alertes": [],
         "mem_usage_gb_liste": []}
    accept, debit_gen = [], []
    for ligne in texte.splitlines():
        if "Load weight end" in ligne:
            mu = _nombre(r"mem usage=([\d.]+)", ligne)
            if mu is not None:
                d["mem_usage_gb_liste"].append(mu)
                if d["mem_usage_gb"] is None:  # la 1re ligne est celle de la cible, la suivante celle du brouillon
                    d["mem_usage_gb"] = mu
                    d["charge_poids_s"] = _nombre(r"elapsed=([\d.]+)", ligne)
                    d["avail_mem_apres_poids_gb"] = _nombre(r"avail mem=([\d.]+)", ligne)
        elif "KV Cache is allocated" in ligne or "KV Cache VA upper bound" in ligne:
            tokens = _nombre(r"#tokens: (\d+)", ligne)
            # journal reel (Kaggle, 24/10) : la ligne du brouillon n'a PAS d'etiquette, c'est la 2e "KV Cache is allocated"
            brouillon = "raft" in ligne.split("KV Cache")[0][-12:] or d["kv_tokens"] is not None
            if brouillon:
                if d["kv_tokens_brouillon"] is None:
                    d["kv_tokens_brouillon"] = tokens
            elif d["kv_tokens"] is None:
                d["kv_tokens"] = tokens
                d["kv_k_gb"] = _nombre(r"K size: ([\d.]+) GB", ligne)
                d["kv_v_gb"] = _nombre(r"V size: ([\d.]+) GB", ligne)
        elif "Memory pool end" in ligne and d["avail_mem_pool_gb"] is None:
            d["avail_mem_pool_gb"] = _nombre(r"avail mem=([\d.]+)", ligne)
        if "max_total_num_tokens=" in ligne and d["max_total_num_tokens"] is None:
            d["max_total_num_tokens"] = _nombre(r"max_total_num_tokens=(\d+)", ligne)
        if "accept len:" in ligne:
            v = _nombre(r"accept len: ([\d.]+)", ligne)
            if v is not None:
                accept.append(v)
        if "gen throughput" in ligne:
            run = _nombre(r"#running-req: (\d+)", ligne)
            v = _nombre(r"gen throughput \(token/s\): ([\d.]+)", ligne)
            if v is not None and (run is None or run >= 1):
                debit_gen.append(v)
        if ligne.startswith("[elagage]") and len(d["elagage"]) < 30:
            d["elagage"].append(ligne.strip()[:300])
        if ("Traceback (most recent call last)" in ligne or "CUDA out of memory" in ligne or "OutOfMemoryError" in ligne
                or ligne.startswith(("[elagage] ERREUR", "[elagage] ATTENTION"))) and len(d["alertes"]) < 6:
            d["alertes"].append(ligne.strip()[:240])
    if accept:
        d["accept_len_moy"] = sum(accept) / len(accept)
        d["accept_len_n"] = len(accept)
    if debit_gen:
        d["gen_throughput_moy"] = sum(debit_gen) / len(debit_gen)
    return d


def comparer_journaux(avant, apres):
    """Ecarts memoire / cache KV / acceptation entre deux extractions (None quand une des deux manque)."""
    def diff(cle):
        a, b = avant.get(cle), apres.get(cle)
        return None if a is None or b is None else b - a

    return {"mem_usage_gb": [avant.get("mem_usage_gb"), apres.get("mem_usage_gb"), diff("mem_usage_gb")],
            "kv_tokens": [avant.get("kv_tokens"), apres.get("kv_tokens"), diff("kv_tokens")],
            "max_total_num_tokens": [avant.get("max_total_num_tokens"), apres.get("max_total_num_tokens"), diff("max_total_num_tokens")],
            "accept_len_moy": [avant.get("accept_len_moy"), apres.get("accept_len_moy"), diff("accept_len_moy")],
            "gen_throughput_moy": [avant.get("gen_throughput_moy"), apres.get("gen_throughput_moy"), diff("gen_throughput_moy")],
            "charge_poids_s": [avant.get("charge_poids_s"), apres.get("charge_poids_s"), diff("charge_poids_s")]}


def _abreger(lignes):
    """Les 2 premieres et les 2 dernieres lignes quand il y en a beaucoup."""
    return lignes if len(lignes) <= 4 else lignes[:2] + ["..."] + lignes[-2:]


def commande_journal(a):
    textes = {}
    for nom in ("avant", "apres"):
        chemin = getattr(a, nom)
        if chemin:
            with open(chemin, "r", encoding="utf-8", errors="replace") as f:
                textes[nom] = f.read()
    cles = {nom: lignes_cles(t) for nom, t in textes.items()}
    for phrase, titre in PHRASES_JOURNAL:
        print("== %s  [%s]" % (titre, phrase))
        for nom, lignes in cles.items():
            ls = lignes[phrase]
            print("  %-5s (%d lignes)%s" % (nom, len(ls), "" if ls else " : AUCUNE"))
            for l in _abreger(ls):
                print("    " + l)
    ext = {nom: extraire_journal(t) for nom, t in textes.items()}
    if len(ext) == 2:
        ext["ecarts"] = comparer_journaux(ext["avant"], ext["apres"])
    if a.json:
        ecrire_json(a.json, ext)
    print("A lire : 'mem usage' doit BAISSER d'environ 14,6 Gio (K=384) apres elagage, et le nombre de jetons du cache KV "
          "alloue AUGMENTER d'autant (a ~14 Ko par jeton en fp8).")
    return 0


def construire_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("logprobs", help="logprobs d'entree d'un jeu de sequences fixes (teacher forcing)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--sequences", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top1", action="store_true", help="enregistre aussi le jeton le plus probable a chaque position (abandonne seul si le serveur refuse)")
    p.add_argument("--max_seq", type=int, default=None, help="ne prend que les N premieres sequences (meme N a chaque passe)")
    p.add_argument("--max_len", type=int, default=None, help="tronque chaque sequence a ce nombre de jetons")
    p.add_argument("--budget_s", type=float, default=0, help="ne lance plus de sequence apres ce nombre de secondes (0 : sans limite)")
    p.add_argument("--warmup", type=int, default=0, help="requetes d'echauffement non enregistrees avant la mesure")
    p.add_argument("--timeout", type=int, default=900, help="delai d'une requete, en secondes")
    p.set_defaults(fn=commande_logprobs)
    p = sp.add_parser("compare", help="ecart de NLL et accord top-1 entre deux fichiers de logprobs")
    p.add_argument("--avant", required=True)
    p.add_argument("--apres", required=True)
    p.add_argument("--avant2", default=None, help="2e passe de la reference : plancher de bruit")
    p.add_argument("--json", default=None, help="ecrit aussi les metriques")
    p.set_defaults(fn=commande_compare)
    p = sp.add_parser("journal", help="lignes utiles des journaux de serveur (memoire, cache KV, acceptation MTP, elagage)")
    p.add_argument("--avant", default=None)
    p.add_argument("--apres", default=None)
    p.add_argument("--json", default=None, help="ecrit aussi les chiffres extraits (et leurs ecarts)")
    p.set_defaults(fn=commande_journal)
    p = sp.add_parser("debit", help="jetons/s et longueur d'acceptation MTP sur les prompts d'un jeu de sequences")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--sequences", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6, help="nombre de prompts")
    p.add_argument("--groupes", default="", help="groupes de sequences admis, separes par des virgules (tous si vide ou sans correspondance)")
    p.add_argument("--prompt_len", type=int, default=2000, help="longueur du prompt quand la sequence n'a pas de n_prompt")
    p.add_argument("--max_prompt", type=int, default=8000)
    p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrence", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    p.set_defaults(fn=commande_debit)
    p = sp.add_parser("etat", help="etat du moteur par l'API (/server_info : memoire des poids, cache KV, acceptation MTP cumulee)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--out", default=None, help="ecrit aussi l'etat en JSON")
    p.add_argument("--timeout", type=int, default=15)
    p.set_defaults(fn=commande_etat)
    return ap


def main(argv=None):
    a = construire_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
