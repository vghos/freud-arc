# -*- coding: utf-8 -*-
"""SCORE APPARIE PAR JEU ENTRE BRAS DE 2 H (18/10, apres S4b = 7,75 au classement). compare_endurance.py donne l'ecart
en NIVEAUX ; le classement note le SCORE, ou chaque niveau pese son rang. Ici : l'ecart de score apparie par jeu, son
intervalle bootstrap a 90 %, et l'ecart-type d'une difference entre deux essais d'esperance voisine (l73, l74).

    python analyse/score_par_jeu.py
"""
import json, os, random, statistics, sys
sys.path.insert(0, r"E:\arc-agi-3\analyse")
from compare_endurance import feuille
R = r"E:\arc-agi-3\resultats_kaggle\vague_samedi"

def scores(b):
    c = feuille(os.path.join(R, b))
    out = {}
    for e in c["environments"]:
        out[e["id"].split("-")[0]] = float(e.get("score") or 0.0)
    return c.get("score"), out

S = {b: scores(b) for b in ["l58a", "l71", "l72", "l73", "l74"]}
for b, (tot, d) in S.items():
    print("%s score feuille %.2f ; moyenne des jeux %.2f ; jeux a score > 0 : %d" % (b, tot, statistics.mean(d.values()), sum(1 for v in d.values() if v > 0)))

def compare(a, b, n=20000):
    da, db = S[a][1], S[b][1]
    jeux = sorted(set(da) & set(db))
    diff = [db[j] - da[j] for j in jeux]
    base = statistics.mean(da[j] for j in jeux)
    m = statistics.mean(diff)
    rng = random.Random(7)
    boots = sorted(statistics.mean(rng.choice(diff) for _ in diff) for _ in range(n))
    lo, hi = boots[int(0.05 * n)], boots[int(0.95 * n)]
    sd = statistics.stdev(diff)
    print("%s - %s : %+.2f points (%+.0f %%), IC 90 %% [%+.0f %% ; %+.0f %%] ; e.t. par jeu %.1f ; mieux %d, moins bien %d" % (
        b, a, m, 100 * m / base, 100 * lo / base, 100 * hi / base, sd,
        sum(1 for x in diff if x > 0), sum(1 for x in diff if x < 0)))
    return sd, base

compare("l58a", "l71")
compare("l58a", "l74")
compare("l71", "l74")
sd, base = compare("l73", "l74")
compare("l72", "l73")
# bruit d'un ecart entre deux essais "identiques en esperance" (l73, l74), ramene en relatif
print("e.t. relatif d'un ecart entre deux essais sur 25 jeux (l73/l74) : %.0f %%" % (100 * sd * 5 / (base * 25)))
for j in sorted(S["l74"][1]):
    print("%-5s " % j + " ".join("%6.1f" % S[b][1].get(j, 0) for b in S))
