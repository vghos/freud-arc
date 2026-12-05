#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plan_elagage.py : plan d'elagage des experts (facon REAP, Lasby et al. 2025) a partir de stats_experts.json.

Entree : le JSON que `stats_experts` (kaggle/lora/train_lora.py, option --stats_experts N) ecrit sur GPU :
  {"jetons": N, "exemples": M, "couches": {"<couche>": {"n": [E comptes de jetons routes], "g": [E masses de routage],
   "f_moy": [...], "score": [E scores REAP approches = E[g] * E[||f||]], ...}}}
Sortie : un plan JSON lu au chargement par freud_elagage.py (variable FREUD_ELAGAGE_PLAN) :
  {"version": 1, "n_experts": 512, "garder": 384, "top_k": 10, "n_couches": 48, "critere": "score",
   "couches": {"0": [ids d'origine gardes, tries], ...}, "rapport": {...}, "empreinte": "..."}
K (--garder) est le MEME pour toutes les couches : le modele est construit avec un seul num_experts. L'ordre des ids dans
la liste definit la renumerotation (nouvel id = position). On n'elague jamais sous le top-k (10) : K >= top_k est exige.

  python plan_elagage.py stats_experts.json --garder 384 --critere score --config config.json --sortie plan_elagage.json
  python plan_elagage.py --verifier plan_elagage.json --config config.json        # controle seul, sans stats

Criteres (--critere) : score (celui de stats_experts, pondere par la frequence), reap (g_moy * f_moy = moyenne sur les jetons
routes de g * ||f||, la definition de l'article), g (masse de routage), n (jetons routes).
Departage deterministe : (critere decroissant, masse g decroissante, jetons n decroissants, id croissant).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freud_elagage as fe  # noqa: E402

CRITERES = ("score", "reap", "g", "n")
# cles de stats_experts necessaires a chaque critere (n et g servent toujours : rapport et departage)
REQUIS = {"score": ("n", "g", "score"), "reap": ("n", "g", "g_moy", "f_moy"), "g": ("n", "g"), "n": ("n", "g")}


class ErreurStats(ValueError):
    """stats_experts.json inutilisable (cle manquante, longueurs incoherentes, couches absentes)."""


def charger_stats(chemin):
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            stats = json.load(f)
    except (OSError, ValueError) as e:
        raise ErreurStats("stats illisibles %s : %s" % (chemin, e))
    if not isinstance(stats, dict) or not isinstance(stats.get("couches"), dict) or not stats["couches"]:
        raise ErreurStats("%s : champ 'couches' absent ou vide (est-ce bien la sortie de stats_experts ?)" % chemin)
    return stats


def _fini(x):
    """Cle de tri : un nombre non fini passe en dernier (-inf)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("-inf")
    return x if math.isfinite(x) else float("-inf")


def _nombre(x):
    """Pour les sommes : un nombre non fini ou negatif compte pour 0."""
    x = _fini(x)
    return x if x > 0 and x != float("inf") else 0.0


def _produit(a, b):
    a, b = _fini(a), _fini(b)
    return a * b if math.isfinite(a) and math.isfinite(b) else float("-inf")


def _vecteur(entree, cle, couche):
    v = entree.get(cle)
    if not isinstance(v, list) or not v:
        raise ErreurStats("couche %s : cle %r absente ou vide" % (couche, cle))
    return v


def analyser_stats(stats, criteres_requis=("n", "g")):
    """-> (liste triee des couches, n_experts). Verifie que toutes les couches ont les memes longueurs."""
    try:
        ids = sorted(int(c) for c in stats["couches"])
    except ValueError:
        raise ErreurStats("cles de couche non entieres : %s" % list(stats["couches"])[:5])
    n_experts = None
    for c in ids:
        entree = stats["couches"][str(c)] if str(c) in stats["couches"] else stats["couches"][c]
        for cle in criteres_requis:
            v = _vecteur(entree, cle, c)
            if n_experts is None:
                n_experts = len(v)
            elif len(v) != n_experts:
                raise ErreurStats("couche %d : cle %r de longueur %d, attendu %d" % (c, cle, len(v), n_experts))
    return ids, n_experts


def classer_experts(entree, critere="score"):
    """Les ids d'experts du meilleur au moins bon, departage deterministe.

    score : celui de stats_experts, E[g] * E[||f||] avec E[g] = masse de routage / jetons TOTAUX (pondere par la frequence) ;
    reap  : la definition de l'article, moyenne SUR LES JETONS ROUTES de g * ||f||, approchee par g_moy * f_moy (un expert
            rare mais fort quand il parle est garde) ; g : masse de routage ; n : jetons routes."""
    n = [_nombre(x) for x in entree["n"]]
    g = [_nombre(x) for x in entree["g"]]
    if critere == "score":
        crit = [_fini(x) for x in entree["score"]]
    elif critere == "reap":
        crit = [_produit(a, b) for a, b in zip(entree["g_moy"], entree["f_moy"])]
        if not any(x > 0 for x in crit):
            raise ErreurStats("critere reap : g_moy * f_moy est nul partout (normes de sortie des experts non mesurees ? "
                              "utiliser --critere g ou score)")
    else:
        crit = g if critere == "g" else n
    return sorted(range(len(n)), key=lambda i: (-crit[i], -g[i], -n[i], i))


def choisir(entree, garder, critere="score"):
    """Les `garder` meilleurs experts de la couche, en ids d'origine TRIES."""
    return sorted(classer_experts(entree, critere)[:garder])


def rapport_couche(entree, gardes):
    n = [_nombre(x) for x in entree["n"]]
    g = [_nombre(x) for x in entree["g"]]
    sg, sn = sum(g), sum(n)
    return {
        "masse_gardee": (sum(g[i] for i in gardes) / sg) if sg > 0 else None,
        "affectations_gardees": (sum(n[i] for i in gardes) / sn) if sn > 0 else None,
        "jamais_choisis": sum(1 for x in n if x == 0),
        "jamais_choisis_gardes": sum(1 for i in gardes if n[i] == 0),
    }


def _resume_serie(valeurs):
    v = [x for x in valeurs if x is not None]
    if not v:
        return None
    return {"min": min(v), "mediane": statistics.median(v), "moyenne": sum(v) / len(v), "max": max(v)}


def construire_plan(stats, garder, critere="score", top_k=10, modele=None, source="<stats>"):
    """Plan (dict) pret a etre ecrit ; re-valide par freud_elagage.plan_depuis_dict avant de sortir."""
    if critere not in CRITERES:
        raise ErreurStats("critere %r inconnu (choix : %s)" % (critere, ", ".join(CRITERES)))
    ids, n_experts = analyser_stats(stats, REQUIS[critere])
    modele = dict(modele or {})
    if modele.get("num_experts") not in (None, n_experts):
        raise ErreurStats("les stats ont %d experts par couche, la config en annonce %d" % (n_experts, modele["num_experts"]))
    n_couches = modele.get("num_hidden_layers") or len(ids)
    if not 1 <= top_k <= garder <= n_experts:
        raise ErreurStats("il faut 1 <= top_k (%d) <= garder (%d) <= n_experts (%d) : on n'elague jamais sous le top-k" % (
            top_k, garder, n_experts))
    couches, details = {}, {}
    for c in ids:
        entree = stats["couches"][str(c)] if str(c) in stats["couches"] else stats["couches"][c]
        couches[str(c)] = choisir(entree, garder, critere)
        details[str(c)] = rapport_couche(entree, couches[str(c)])
    masses = [d["masse_gardee"] for d in details.values()]
    affect = [d["affectations_gardees"] for d in details.values()]
    pires = sorted((d["masse_gardee"], int(c)) for c, d in details.items() if d["masse_gardee"] is not None)[:5]
    s_aff = _resume_serie(affect)
    plan = {
        "version": fe.VERSION_PLAN,
        "n_experts": n_experts, "garder": garder, "top_k": top_k, "n_couches": n_couches, "critere": critere,
        "stats": {"source": source, "jetons": stats.get("jetons"), "exemples": stats.get("exemples")},
        "modele": {k: modele[k] for k in ("hidden_size", "moe_intermediate_size") if k in modele},
        "couches": couches,
        "rapport": {
            "masse_gardee": _resume_serie(masses),
            "affectations_gardees": s_aff,
            # nombre moyen de places du top-k (par jeton) qui visaient un expert ecarte : elles seront reprises par les
            # suivants du classement du routeur (poids renormalises, norm_topk_prob=True)
            "places_top_k_deplacees_par_jeton": None if s_aff is None else (1.0 - s_aff["moyenne"]) * top_k,
            "jamais_choisis": _resume_serie([d["jamais_choisis"] for d in details.values()]),
            "pires_couches_masse": [{"couche": c, "masse_gardee": m} for m, c in pires],
            "par_couche": details,
        },
    }
    plan["empreinte"] = fe._empreinte({int(c): ids_ for c, ids_ in couches.items()})
    fe.plan_depuis_dict(plan, source)  # le plan produit doit etre chargeable tel quel
    return plan


def texte_rapport(plan):
    """Le rapport lisible (francais sans accents) d'un plan produit par construire_plan."""
    r = plan["rapport"]
    out = ["PLAN D'ELAGAGE : garder %d experts sur %d (%.1f %%) dans chacune des %d couches, critere %s, empreinte %s" % (
        plan["garder"], plan["n_experts"], 100.0 * plan["garder"] / plan["n_experts"], plan["n_couches"], plan["critere"],
        plan.get("empreinte", "?"))]
    st = plan.get("stats") or {}
    out.append("  mesure sur %s jetons, %s exemples (%s)" % (st.get("jetons"), st.get("exemples"), st.get("source")))
    for cle, titre in (("masse_gardee", "masse de routage gardee"), ("affectations_gardees", "affectations (jeton, place) gardees")):
        s = r.get(cle)
        if s:
            out.append("  %-38s : min %.4f / mediane %.4f / moyenne %.4f / max %.4f" % (
                titre, s["min"], s["mediane"], s["moyenne"], s["max"]))
    if r.get("places_top_k_deplacees_par_jeton") is not None:
        out.append("  places du top-%d deplacees par jeton (moyenne) : %.3f" % (plan["top_k"], r["places_top_k_deplacees_par_jeton"]))
    jc = r.get("jamais_choisis")
    if jc:
        out.append("  experts jamais choisis par couche : min %d / mediane %d / max %d (ils partent en premier)" % (
            jc["min"], jc["mediane"], jc["max"]))
    pires = r.get("pires_couches_masse") or []
    if pires:
        out.append("  couches les plus touchees (masse gardee) : " + ", ".join("%d: %.4f" % (p["couche"], p["masse_gardee"]) for p in pires))
    if plan["garder"] < 4 * plan["top_k"]:
        out.append("  ATTENTION : K=%d est proche du top-%d, le routeur n'a presque plus de choix" % (plan["garder"], plan["top_k"]))
    return "\n".join(out)


def lire_config(chemin):
    """Les champs utiles de la config du modele (text_config) -> dict."""
    with open(chemin, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    cles = ("num_experts", "num_hidden_layers", "num_experts_per_tok", "hidden_size", "moe_intermediate_size")
    return {k: tc[k] for k in cles if k in tc}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stats", nargs="?", help="stats_experts.json (sortie de train_lora.py --stats_experts N)")
    ap.add_argument("--garder", type=int, default=384, help="experts gardes par couche (defaut 384 sur 512)")
    ap.add_argument("--critere", choices=CRITERES, default="score",
                    help="classement des experts : score (stats_experts, defaut), reap (g_moy * f_moy, definition de l'article), "
                         "g (masse de routage) ou n (jetons routes)")
    ap.add_argument("--sortie", default=None, help="plan JSON (defaut : plan_elagage_K<garder>.json a cote des stats)")
    ap.add_argument("--top_k", type=int, default=None, help="places du top-k (defaut : num_experts_per_tok de --config, sinon 10)")
    ap.add_argument("--config", default=None, help="config.json du modele : controle les formes et ecrit hidden/moe_intermediate")
    ap.add_argument("--verifier", metavar="PLAN", default=None, help="controle un plan existant (avec --config : contre le modele)")
    a = ap.parse_args(argv)
    try:
        modele = lire_config(a.config) if a.config else {}
        if a.verifier:
            plan = fe.charger_plan(a.verifier)
            if modele:
                fe.verifier_config(plan, SimpleNamespace(**modele))
            print("PLAN VALIDE : %s" % plan.resume())
            return 0
        if not a.stats:
            ap.error("chemin de stats_experts.json requis (ou --verifier PLAN)")
        top_k = a.top_k or modele.get("num_experts_per_tok") or 10
        stats = charger_stats(a.stats)
        plan = construire_plan(stats, a.garder, a.critere, top_k, modele, os.path.basename(a.stats))
    except (ErreurStats, fe.ErreurPlan, fe.ErreurElagage, OSError) as e:
        sys.stderr.write("ERREUR : %s\n" % e)
        return 2
    sortie = a.sortie or os.path.join(os.path.dirname(os.path.abspath(a.stats)), "plan_elagage_K%d.json" % a.garder)
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    print(texte_rapport(plan))
    print("ecrit : %s" % sortie)
    return 0


if __name__ == "__main__":
    sys.exit(main())
