# -*- coding: utf-8 -*-
"""economie_actions.py (31/10, E136) : le modele economise-t-il des actions au prix de jetons ?

Le prompt systeme demande le moins d'actions possible et d'appeler python sans compter. Or le score ne punit rien sous a/h = 1 et les jetons sont la ressource rare.
Mesure, sur les niveaux franchis, a meme (jeu, niveau) entre bras (effets fixes par niveau) :
  - les bras ou le modele agit plus par jeton franchissent-ils en moins de jetons ?
  - jetons, actions et echanges par niveau franchi ; part du budget d'actions gratuit inutilise ;
  - echanges avec et sans action, jetons par action, longueur des series de calcul pur.

    python analyse/economie_actions.py
"""
import json
import math
import os
import random
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultats_kaggle", "banc_31")
BRAS = ["f5", "temoin", "eb", "ebv", "r448n28eb", "r448n22ebv", "mem", "r416n22ebv"]


def niveaux(g):
    """Pour chaque niveau franchi : jetons, actions, base humaine. history : une entree par action, jetons generes depuis l'action precedente."""
    fins, c = [], 0
    for a in g["actions_per_level"][:g["levels_completed"]]:
        c += a
        fins.append(c)
    out, n, cum, debut, i = [], 0, 0, 0, 0
    for h in g["history"][1:]:
        cum += h.get("generated_tokens") or 0
        if not h["action"]["id"].startswith("RESET"):
            n += 1
        while i < len(fins) and n >= fins[i]:
            base = g["base_actions_per_level"][i]
            out.append(dict(niveau=i + 1, jetons=cum - debut, actions=g["actions_per_level"][i], base=base))
            debut = cum
            i += 1
    return out


L = []
for b in BRAS:
    for g in json.load(open(os.path.join(R, "banc-" + b, "benchmark.json"), encoding="utf-8"))["game_runs"]:
        for n in niveaux(g):
            if n["jetons"] > 0 and n["actions"] > 0 and n["base"]:
                n.update(bras=b, jeu=g["game_id"][:4], cle=g["game_id"][:4] + "-%d" % n["niveau"])
                L.append(n)
print("niveaux franchis : %d sur %d bras" % (len(L), len(BRAS)))
print("par niveau franchi : jetons mediane %.0f, moyenne %.0f ; actions mediane %.0f ; base humaine mediane %.0f ; a/h mediane %.2f ; jetons par action mediane %.0f" % (
    statistics.median(x["jetons"] for x in L), statistics.mean(x["jetons"] for x in L), statistics.median(x["actions"] for x in L), statistics.median(x["base"] for x in L),
    statistics.median(x["actions"] / x["base"] for x in L), statistics.median(x["jetons"] / x["actions"] for x in L)))
tot_a, tot_h = sum(x["actions"] for x in L), sum(x["base"] for x in L)
print("somme des actions %d contre base humaine %d : a/h global %.2f ; actions gratuites inutilisees sur ces niveaux : %.0f %%" % (tot_a, tot_h, tot_a / tot_h, 100 * (1 - tot_a / tot_h)))

# effets fixes : pour un meme (jeu, niveau) franchi par au moins 3 bras, ecart au log moyen
grp = {}
for x in L:
    grp.setdefault(x["cle"], []).append(x)
P = []
for k, v in grp.items():
    if len(v) >= 3:
        mt = statistics.mean(math.log(x["jetons"]) for x in v)
        ma = statistics.mean(math.log(x["actions"]) for x in v)
        for x in v:
            P.append((math.log(x["actions"]) - ma, math.log(x["jetons"]) - mt, k))
print("paires intra-niveau : %d points, %d niveaux" % (len(P), len({p[2] for p in P})))


def pente(pts):
    sx = sum(p[0] ** 2 for p in pts)
    return sum(p[0] * p[1] for p in pts) / sx


b0 = pente(P)
cor = sum(p[0] * p[1] for p in P) / math.sqrt(sum(p[0] ** 2 for p in P) * sum(p[1] ** 2 for p in P))
random.seed(5)
cles = sorted({p[2] for p in P})
par = {c: [p for p in P if p[2] == c] for c in cles}
tirs = sorted(pente([q for c in random.choices(cles, k=len(cles)) for q in par[c]]) for _ in range(4000))
print("a meme niveau : d log(jetons) / d log(actions) = %.2f (IC 95 %% %.2f a %.2f), correlation %.2f" % (b0, tirs[100], tirs[3900], cor))
print("   lecture : pente < 1 : un niveau pris avec plus d'actions coute moins de jetons par action ; pente > 1 : plus d'actions va avec encore plus de jetons")
# densite d'action : les passages rapides en jetons sont-ils plus denses en actions ?
D = []
for k, v in grp.items():
    if len(v) >= 3:
        for x in v:
            D.append((x["jetons"] / statistics.median(y["jetons"] for y in v), (x["actions"] / x["jetons"]) / statistics.median(y["actions"] / y["jetons"] for y in v)))
for bas, haut in ((0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 99)):
    q = [d[1] for d in D if bas <= d[0] < haut]
    if q:
        print("   passages a %.1f-%.1f x la mediane de jetons du niveau : densite d'action relative mediane %.2f (n = %d)" % (bas, haut, statistics.median(q), len(q)))
