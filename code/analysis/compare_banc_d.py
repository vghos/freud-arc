# -*- coding: utf-8 -*-
"""COMPARER DEUX BRAS DU BANC D (18/10 ; protocole dans CONCEPTION.md, ecrit avant l'essai).

Une tentative = une copie du jeu ; elle reussit si sa feuille porte plus de niveaux que le niveau cible (indice).
Critere primaire : le taux de reussite sur les 14 niveaux BLOQUANTS, ecart apparie par niveau (bras B - bras A) et son
intervalle bootstrap a 90 % sur les niveaux. Puis : niveaux de developpement / retenus, temoins, et les processus
(appels par tentative, refus, appels longs, reponses forcees, NameError, clignotements, coups gagnants decrits).

    python analyse/compare_banc_d.py <dossier bras A (d0)> <dossier bras B (d1)> [--banc kaggle/banc_d/banc.json]
"""
import glob
import json
import os
import random
import statistics
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)


def feuille(d):
    c = None
    for l in open(os.path.join(d, "feuilles.jsonl"), encoding="utf-8"):
        x = json.loads(l)
        if c is None or not x.get("_inactivite"):
            c = x
    return c


def niveaux(d):
    out = {}
    for e in feuille(d).get("environments", []):
        runs = e.get("runs") or []
        out[e["id"].split("-")[0]] = max([r.get("levels_completed", 0) for r in runs] or [0])
    return out


def processus(d, copie):
    f = glob.glob(os.path.join(d, "journal", copie + "-*.jsonl"))
    p = dict(appels=0, refus=0, longs=0, forcees=0, nameerror=0, flashed=0, coup=0, jetons=0)
    if not f:
        return p
    for l in open(f[0], encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            p["appels"] += 1
            j = int(x.get("jetons_sortie") or 0)
            p["jetons"] += j
            p["longs"] += j >= 6000
            p["forcees"] += "forced answer" in (x.get("raisonnement") or "")
        elif "sortie" in x:
            s = x.get("sortie") or ""
            p["refus"] += "REFUSED" in s
            p["nameerror"] += "NameError" in s
            p["flashed"] += "FLASHED" in s
            p["coup"] += "winning action did" in s
    return p


def main():
    a, b = sys.argv[1], sys.argv[2]
    chemin = sys.argv[sys.argv.index("--banc") + 1] if "--banc" in sys.argv else os.path.join(RACINE, "kaggle", "banc_d",
                                                                                              "banc.json")
    banc = json.load(open(chemin, encoding="utf-8"))
    na, nb = niveaux(a), niveaux(b)
    par = {}
    for copie, e in sorted(banc.items()):
        cle = (e["jeu"], e["cible"], e["lot"])
        r = par.setdefault(cle, dict(A=[], B=[], pA=[], pB=[]))
        r["A"].append(int(na.get(copie, 0) > e["cible"]))
        r["B"].append(int(nb.get(copie, 0) > e["cible"]))
        r["pA"].append(processus(a, copie))
        r["pB"].append(processus(b, copie))
    print("%-6s %-4s %-14s %8s %8s" % ("jeu", "niv", "lot", "A", "B"))
    for (jeu, cible, lot), r in sorted(par.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        print("%-6s n%-3d %-14s %4d / %d %4d / %d" % (jeu, cible + 1, lot, sum(r["A"]), len(r["A"]), sum(r["B"]), len(r["B"])))

    def ecart(lots):
        cles = [k for k in par if k[2] in lots]
        d = [statistics.mean(par[k]["B"]) - statistics.mean(par[k]["A"]) for k in cles]
        if not d:
            return None
        rng = random.Random(7)
        boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(20000))
        ta = statistics.mean(statistics.mean(par[k]["A"]) for k in cles)
        tb = statistics.mean(statistics.mean(par[k]["B"]) for k in cles)
        return ta, tb, statistics.mean(d), boots[1000], boots[19000], len(cles)

    for nom, lots in (("BLOQUANTS (critere primaire)", ("developpement", "retenu")), ("  developpement", ("developpement",)),
                      ("  retenus (jamais lus)", ("retenu",)), ("TEMOINS", ("temoin",))):
        r = ecart(lots)
        if r:
            print("%-30s A %.0f %%, B %.0f %% ; B - A %+.0f points (IC 90 %% %+.0f a %+.0f) sur %d niveaux" % (
                nom, 100 * r[0], 100 * r[1], 100 * r[2], 100 * r[3], 100 * r[4], r[5]))
    for bras, cle in (("A", "pA"), ("B", "pB")):
        tous = [p for r in par.values() for p in r[cle]]
        s = {k: sum(p[k] for p in tous) for k in tous[0]}
        reussies = [p for r in par.values() for p, ok in zip(r[cle], r[bras]) if ok]
        print("bras %s : %d appels (%.1f par tentative), %d refus, %d appels >= 6000 jetons, %d reponses forcees, "
              "%d NameError, %d FLASHED, %d coups gagnants decrits ; appels medians d'une reussite : %s" % (
                  bras, s["appels"], s["appels"] / max(1, len(tous)), s["refus"], s["longs"], s["forcees"],
                  s["nameerror"], s["flashed"], s["coup"],
                  statistics.median([p["appels"] for p in reussies]) if reussies else "-"))


if __name__ == "__main__":
    main()
