#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sonde_nll_serveur.py (26/10, nuit) : la LoRA fusionnee aide-t-elle le modele SERVI ? Mesure directe, sur le serveur SGLang.

Pourquoi. Le banc rep-par3l v2 s'est arrete sur le verdict « PARTIEL » du test a trois voies de fusion_push.py (pente 0,48,
cosinus 0,48). Ce test lit les 4 x 512 premiers jetons de la sonde : consigne systeme et definitions d'outils, des jetons que la
LoRA n'apprend pas a predire, et la ou le serveur est le plus bruite (0,41 nat par jeton d'une passe a l'autre, autant que l'ecart
HF / serveur). Ici on mesure ce que l'entrainement a optimise : la NLL des jetons de REPONSE (reflexion = code 1, appels = code 2)
des 60 exemples reserves (eval_petit_texte.jsonl : jeux cd82, ft09, lp85, sp80, vc33, jamais vus a l'entrainement), ponderee
comme dans train_lora.py (reflexion 0,5, appels 1,0, fois le poids de l'exemple). HF a mesure -8,03 % sur ce jeu (avec images).

Etapes (chacune ecrite dans resultats.json des qu'elle finit) :
  base_1, base_2     poids de base, deux fois (le bruit du serveur sur ces jetons) ;
  lora               toute la LoRA fusionnee (overlay de fusion_push.py merge) ;
  lora_gdn           LoRA sur l'attention lineaire seule (attention complete remise a la base) ;
  lora_attn          LoRA sur l'attention complete seule (attention lineaire remise a la base) ;
  base_3             tout remis a la base (le chemin d'ecriture est-il reversible ?) ;
  temoin_gdn / temoin_attn : poids de BASE de la famille multiplies par 0,9 : si la NLL ne bouge pas, le serveur IGNORE ce que
                     l'on pousse pour cette famille (noms sautes par load_weights, copie empaquetee figee...) ; puis retour a la base.
  spec_base / spec_lora : debit et longueur d'acceptation du brouillon MTP (information).

Lance par le notebook genere par genere_sonde_nll.py, avec le Python du moteur (torch CUDA, serialiseur de SGLang).
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

T0 = time.time()
POIDS_CODE = (0.0, 0.5, 1.0, 1.0)


def log(*a):
    print("[sonde %7.1f s] %s" % (time.time() - T0, " ".join(str(x) for x in a)), flush=True)


def charge_fp(chemin):
    spec = importlib.util.spec_from_file_location("fusion_push", chemin)
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    return fp


def charge_eval(chemin, n_max):
    exs = []
    for ligne in open(chemin, encoding="utf-8"):
        if ligne.strip():
            d = json.loads(ligne)
            pos = [p for p in range(1, len(d["ids"])) if d["mask"][p] > 0]
            if pos:
                exs.append({"ids": d["ids"], "mask": d["mask"], "w": float(d.get("w", 1.0)), "pos": pos,
                            "game": d.get("game"), "id": d.get("id")})
    return exs[:n_max]


def logprobs_cibles(fp, url, ex):
    """Logprobs des jetons cibles (teacher forcing), demandees a partir de la premiere cible seulement."""
    k = ex["pos"][0] - 1
    corps = {"input_ids": ex["ids"], "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
             "return_logprob": True, "logprob_start_len": k}
    st, txt = fp.http(url, "/generate", corps, timeout=1800)
    if st != 200:
        raise RuntimeError("/generate HTTP %s : %s" % (st, txt[:300]))
    j = json.loads(txt)
    il = (j[0] if isinstance(j, list) else j)["meta_info"]["input_token_logprobs"]
    jetons = [x[1] for x in il]
    # entree i = jeton (debut + i) ; on accepte un debut en k ou en k + 1 (les deux contiennent toutes les cibles, >= k + 1)
    for debut in (k, k + 1):
        if jetons == ex["ids"][debut:]:
            break
    else:
        raise RuntimeError("jetons rendus differents des jetons envoyes (exemple %s : %d rendus pour %d envoyes depuis %d)"
                           % (ex["id"], len(jetons), len(ex["ids"]) - k, k))
    par_pos = {debut + i: x[0] for i, x in enumerate(il)}
    return [float(par_pos[p]) for p in ex["pos"]]


def mesure(fp, url, exs, nom, fils=2):
    t = time.time()
    with ThreadPoolExecutor(max_workers=fils) as pool:
        lps = list(pool.map(lambda e: logprobs_cibles(fp, url, e), exs))
    tot = wt = 0.0
    code = {1: [0.0, 0], 2: [0.0, 0]}
    for e, lp in zip(exs, lps):
        for p, l in zip(e["pos"], lp):
            c = e["mask"][p]
            w = POIDS_CODE[c] * e["w"]
            tot += -l * w
            wt += w
            if c in code:
                code[c][0] += -l
                code[c][1] += 1
    r = {"nll": tot / max(wt, 1e-9), "nll_reflexion": code[1][0] / max(code[1][1], 1), "nll_appels": code[2][0] / max(code[2][1], 1),
         "n_exemples": len(exs), "n_cibles": sum(len(e["pos"]) for e in exs), "secondes": round(time.time() - t, 1)}
    log("MESURE %-12s NLL %.4f (reflexion %.4f, appels %.4f) sur %d cibles, %.0f s" %
        (nom, r["nll"], r["nll_reflexion"], r["nll_appels"], r["n_cibles"], r["secondes"]))
    return r, lps


def ecart_moy(a, b):
    v = [abs(x - y) for la, lb in zip(a, b) for x, y in zip(la, lb)]
    return sum(v) / max(len(v), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--fusion_push", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--overlay", required=True, help="dossier de sortie de fusion_push.py merge")
    ap.add_argument("--fusion_terminee", required=True, help="fichier ecrit par le notebook quand la fusion est finie (son code)")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--fils", type=int, default=1, help="requetes de front (27/10 : 1 ; les logprobs d'entree pesent sur la marge de la carte)")
    ap.add_argument("--n_spec", type=int, default=3)
    ap.add_argument("--court", action="store_true", help="27/10 : base x2, LoRA et debit seulement (sans familles ni temoins)")
    ap.add_argument("--base_dir", default="/tmp/sgl/sonde_nll_base", help="copie locale des poids de base (5,35 Go ; 27/10 : plus dans /kaggle/working)")
    ap.add_argument("--device", default="cuda:0", help="peripherique des tenseurs pousses (cuda:0 sur Kaggle ; cpu pour le faux serveur)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"etapes": {}, "ecarts_par_jeton": {}, "erreurs": []}
    sortie = os.path.join(a.out, "resultats.json")

    def ecrit():
        res["ecrit_a_s"] = round(time.time() - T0, 1)
        json.dump(res, open(sortie + ".tmp", "w"), indent=1)
        os.replace(sortie + ".tmp", sortie)

    fp = charge_fp(a.fusion_push)
    exs = charge_eval(a.eval, a.n)
    log("%d exemples reserves, %d cibles, jeux %s" % (len(exs), sum(len(e["pos"]) for e in exs), sorted({e["game"] for e in exs})))
    lps = {}

    def etape(nom):
        r, lp = mesure(fp, a.url, exs, nom, a.fils)
        res["etapes"][nom] = r
        lps[nom] = lp
        if nom != "base_1" and "base_1" in lps:
            res["ecarts_par_jeton"][nom + "_vs_base_1"] = round(ecart_moy(lp, lps["base_1"]), 4)
        ecrit()

    def spec(nom):
        try:
            prompts = [e["ids"][:e["pos"][0]] for e in exs[:a.n_spec]]
            res["etapes"][nom] = fp.banc_spec(a.url, prompts)
            log("SPEC %s" % res["etapes"][nom])
        except Exception as e:
            res["erreurs"].append("%s : %s" % (nom, e))
        ecrit()

    try:
        etape("base_1")
        etape("base_2")
        spec("spec_base")
        log("attente de la fusion ...")
        while not os.path.exists(a.fusion_terminee):
            time.sleep(5)
        code = open(a.fusion_terminee).read().strip()
        if code != "0":
            raise RuntimeError("la fusion a echoue (code %s) : voir fusion.log" % code)
        idx = json.load(open(os.path.join(a.overlay, "overlay.index.json")))["weight_map"]
        noms = sorted(idx)
        gdn = [n for n in noms if ".linear_attn." in n]
        attn = [n for n in noms if ".self_attn." in n]
        res["familles"] = {"gdn": len(gdn), "attn": len(attn), "autres": len(noms) - len(gdn) - len(attn)}
        log("overlay : %d tenseurs %s" % (len(noms), res["familles"]))
        if a.court:                                          # 27/10 : base x2, LoRA, debit ; ni familles ni temoins
            st = fp.pousse(a.url, fp.tenseurs_overlay(a.overlay), chunk_mb=128, device=a.device)
            res.setdefault("poussees", {})["lora"] = st
            etape("lora")
            spec("spec_lora")
            raise StopIteration("sonde courte : fin apres la LoRA")
        # poids de base des memes tenseurs, copies UNE fois du checkpoint (disque reseau lent) vers le disque local, par famille :
        # pas plus de ~4 Go en memoire a la fois (la table n-grammes du serveur en occupe deja 102)
        from safetensors import safe_open
        from safetensors.torch import save_file
        t = time.time()
        fichiers_base = {}
        for fam, choix in (("gdn", gdn), ("attn", attn)):
            fichiers_base[fam] = os.path.join(a.base_dir, fam + ".safetensors")      # hors de /kaggle/working : pas une sortie
            os.makedirs(os.path.dirname(fichiers_base[fam]), exist_ok=True)
            save_file({n: t_.contiguous() for n, t_ in fp.tenseurs_base(a.model, choix)}, fichiers_base[fam])
        log("poids de base copies sur le disque local (%.0f s)" % (time.time() - t))

        def lit_base(choix, facteur=None):
            par = {}
            for n in choix:
                par.setdefault("gdn" if ".linear_attn." in n else "attn", []).append(n)
            for fam, ns in par.items():
                with safe_open(fichiers_base[fam], "pt") as h:
                    for n in ns:
                        x = h.get_tensor(n)
                        yield n, (x if facteur is None else (x.float() * facteur).to(x.dtype))

        def lit_lora(choix):
            garde = set(choix)
            return ((n, x) for n, x in fp.tenseurs_overlay(a.overlay) if n in garde)

        def pousse(flux, nom):
            st = fp.pousse(a.url, flux, chunk_mb=128, device=a.device)
            res.setdefault("poussees", {})[nom] = st
            if not st.get("cache_vide"):
                res["erreurs"].append("cache non vide apres %s" % nom)
            ecrit()

        pousse(lit_lora(noms), "lora")
        etape("lora")
        spec("spec_lora")
        pousse(lit_base(attn), "attn_base")
        etape("lora_gdn")
        pousse(lit_lora(attn), "attn_lora")
        pousse(lit_base(gdn), "gdn_base")
        etape("lora_attn")
        pousse(lit_base(attn), "attn_base_2")
        etape("base_3")
        for fam, choix in (("gdn", gdn), ("attn", attn)):
            pousse(lit_base(choix, 0.9), "temoin_" + fam)
            etape("temoin_" + fam)
            pousse(lit_base(choix), "retour_" + fam)
        etape("base_4")
    except StopIteration as e:
        log(str(e))
    except BaseException:                                    # SystemExit compris (fusion_push en leve)
        res["erreurs"].append(traceback.format_exc()[-3000:])
        log("ERREUR", traceback.format_exc()[-1500:])
    # synthese
    E = res["etapes"]
    if "base_1" in E and "base_2" in E:
        b = E["base_1"]["nll"]
        res["bruit_relatif"] = abs(E["base_2"]["nll"] - b) / b
        syn = {}
        for nom in ("lora", "lora_gdn", "lora_attn", "base_3", "temoin_gdn", "temoin_attn", "base_4"):
            if nom in E:
                syn[nom] = {"nll": round(E[nom]["nll"], 5), "gain_relatif": round((b - E[nom]["nll"]) / b, 5),
                            "reflexion": round((E["base_1"]["nll_reflexion"] - E[nom]["nll_reflexion"]) / E["base_1"]["nll_reflexion"], 5),
                            "appels": round((E["base_1"]["nll_appels"] - E[nom]["nll_appels"]) / E["base_1"]["nll_appels"], 5)}
        res["synthese"] = syn
        log("SYNTHESE (gain relatif de NLL contre base_1 ; bruit base_2/base_1 = %.4f) :" % res["bruit_relatif"])
        for nom, s in syn.items():
            log("   %-12s %s" % (nom, s))
    ecrit()
    log("fin", "erreurs : %d" % len(res["erreurs"]))


if __name__ == "__main__":
    main()
