# -*- coding: utf-8 -*-
"""COMPARER DES BRAS D'ENDURANCE DE 2 H (17/10), selon les protocoles de la vague de samedi (CONCEPTION.md), avec
l'ecart APPARIE PAR JEU et son intervalle bootstrap (relecture n° 6 de Sonnet : avec 25 jeux et un essai, un ecart de
moins de ~20 % se noie dans le bruit ; on le dit au lieu de le lire comme un gain). Complete compare_bras.py (criteres
v57/v58, audit de fouille), qui reste tel quel.

Par bras : niveaux et score de la feuille de la passerelle, appels, part des niveaux franchis dans la 2e moitie des
appels de chaque jeu, sortie mediane par appel, entree mediane et 90e centile, sortie mediane du 1er appel de chaque
etape, rendement (niveaux pour 100 appels) par anciennete sur le niveau, compactions, relances.

    python analyse/compare_endurance.py <dossier temoin> <dossier bras> [<dossier bras> ...]
    (chaque dossier : la sortie d'un notebook de bras -- feuilles.jsonl et journal/*.jsonl)
"""
import glob
import json
import os
import random
import statistics
import sys


def feuille(d):
    f = os.path.join(d, "feuilles.jsonl")
    if not os.path.exists(f):
        return None
    c = None
    for l in open(f, encoding="utf-8"):
        c = json.loads(l)
    return c


def par_jeu(c):
    """niveaux franchis par jeu (cle : nom court du jeu)."""
    out = {}
    for e in (c or {}).get("environments", []):
        runs = e.get("runs") or []
        out[e["id"].split("-")[0]] = max([r.get("levels_completed", 0) for r in runs] or [0])
    return out


def mesure(d):
    c = feuille(d)
    m = dict(dossier=os.path.basename(d.rstrip("/\\")), niveaux=(c or {}).get("total_levels_completed"),
             score=(c or {}).get("score"), inactivite=bool((c or {}).get("_inactivite")), jeux=par_jeu(c))
    appels, sorties, entrees, premiers, prem, deux, compactions, relances = 0, [], [], [], 0, 0, 0, 0
    anc = {}                                     # tranche d'anciennete sur le niveau -> [appels, niveaux franchis]
    for jf in sorted(glob.glob(os.path.join(d, "journal", "*.jsonl"))):
        L = [json.loads(l) for l in open(jf, encoding="utf-8")]
        compactions += sum(1 for x in L if "compaction" in x)
        relances += sum(1 for x in L if "relance" in x)
        C = [x for x in L if "jetons_sortie" in x]
        appels += len(C)
        sorties += [int(x.get("jetons_sortie") or 0) for x in C]
        entrees += [int(x.get("jetons_entree") or 0) for x in C if x.get("jetons_entree")]
        etape_vue = None
        for x in C:
            if x.get("etape") != etape_vue:
                etape_vue = x.get("etape")
                premiers.append(int(x.get("jetons_sortie") or 0))
        niv = [int(x["niveau"]) for x in C]
        if len(niv) >= 2:
            h = len(niv) // 2
            prem += niv[h - 1] - niv[0]
            deux += niv[-1] - niv[h - 1]
        depuis = 0
        for i, x in enumerate(C):
            a = anc.setdefault(min(depuis // 40, 3), [0, 0])
            a[0] += 1
            if i + 1 < len(C) and C[i + 1]["niveau"] > x["niveau"]:
                a[1] += 1
                depuis = 0
            else:
                depuis += 1

    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None
    m.update(appels=appels, part_2e_moitie=(deux / float(prem + deux)) if (prem + deux) else None,
             sortie_mediane=statistics.median(sorties) if sorties else None,
             entree_mediane=statistics.median(entrees) if entrees else None, entree_p90=q(entrees, 0.9),
             premier_appel_etape=statistics.median(premiers) if premiers else None,
             compactions=compactions, relances=relances,
             rendement={("%d-%d" % (40 * t, 40 * t + 39) if t < 3 else "120+"): round(100.0 * v[1] / v[0], 2)
                        for t, v in sorted(anc.items()) if v[0]})
    return m


def apparie(a, b, tirages=4000, graine=17):
    """ecart de niveaux b - a, apparie par jeu, et intervalle bootstrap a 90 % (tirage des jeux avec remise)."""
    jeux = sorted(set(a) | set(b))
    diff = [b.get(j, 0) - a.get(j, 0) for j in jeux]
    rnd = random.Random(graine)
    tot = sorted(sum(diff[rnd.randrange(len(diff))] for _ in diff) for _ in range(tirages))
    return (sum(diff), tot[int(0.05 * tirages)], tot[int(0.95 * tirages)], sum(1 for x in diff if x > 0),
            sum(1 for x in diff if x < 0))


def main():
    ms = [mesure(d) for d in sys.argv[1:]]
    for m in ms:
        print("%-10s niveaux %s | score %s | appels %d | 2e moitie %s | sortie med %s | entree med %s, p90 %s | "
              "1er appel d'etape %s | compactions %d | relances %d%s" % (
                  m["dossier"], m["niveaux"], ("%.2f" % m["score"]) if m["score"] is not None else None, m["appels"],
                  ("%.0f %%" % (100 * m["part_2e_moitie"])) if m["part_2e_moitie"] is not None else None,
                  m["sortie_mediane"], m["entree_mediane"], m["entree_p90"], m["premier_appel_etape"],
                  m["compactions"], m["relances"], " | FERMEE POUR INACTIVITE" if m["inactivite"] else ""))
        print("           rendement (niveaux / 100 appels) par anciennete sur le niveau : %s" % m["rendement"])
    t = ms[0]
    for m in ms[1:]:
        s, lo, hi, plus, moins = apparie(t["jeux"], m["jeux"])
        print("%s - %s : %+d niveaux (IC 90 %% bootstrap sur les jeux : %+d a %+d) ; mieux sur %d jeux, moins bien "
              "sur %d" % (m["dossier"], t["dossier"], s, lo, hi, plus, moins))
    return ms


if __name__ == "__main__":
    main()
