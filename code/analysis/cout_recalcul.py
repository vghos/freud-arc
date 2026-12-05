# -*- coding: utf-8 -*-
"""Combien coute un jeton recalcule (non repris du cache) ? Regression de la duree d'un appel sur ses jetons de sortie
et ses jetons d'entree recalcules, sur les journaux des bras a 25 jeux ; puis ce que couterait, a 110 jeux, un
recalcul COMPLET du contexte au debut de chaque etape (le jeu a ete evince du cache pendant son attente)."""
import glob
import json
import os
import sys

import numpy as np

lignes = []
etapes = {}
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, "journal", "*.jsonl")):
        prec_etape = None
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if "jetons_entree" not in x or not x.get("jetons_entree") or x.get("duree_s") is None:
                continue
            ent, rep = int(x["jetons_entree"]), int(x.get("jetons_repris") or 0)
            sor, dur = int(x.get("jetons_sortie") or 0), float(x["duree_s"])
            debut = x.get("etape") != prec_etape
            prec_etape = x.get("etape")
            lignes.append((sor, ent - rep, ent, dur, debut))
            k = (f, x.get("etape"))
            etapes.setdefault(k, []).append(ent)
A = np.array([(1.0, s, u) for s, u, e, d, deb in lignes])
y = np.array([d for s, u, e, d, deb in lignes])
coef, *_ = np.linalg.lstsq(A, y, rcond=None)
a, b, c = coef
print("%d appels : duree = %.1f s + %.4f s par jeton de sortie (%.0f jetons/s) + %.5f s par jeton recalcule (%.0f jetons/s)" % (
    len(lignes), a, b, 1 / b if b > 0 else 0, c, 1 / c if c > 0 else 0))
tot_dur = y.sum()
appels_par_etape = len(lignes) / len(etapes)
ctx_debut = np.mean([v[0] for v in etapes.values()])
deja = np.mean([u for s, u, e, d, deb in lignes if deb])
print("appels par etape %.2f ; contexte au debut d'une etape %.0f jetons ; recalcules aujourd'hui au debut d'une etape "
      "%.0f" % (appels_par_etape, ctx_debut, deja))
surcout = (ctx_debut - deja) * c * len(etapes)
print("si CHAQUE debut d'etape recalculait tout son contexte : +%.0f s sur %.0f s d'appels (+%.0f %%), soit %.0f %% "
      "d'appels en moins dans le meme temps" % (surcout, tot_dur, 100 * surcout / tot_dur,
                                                 100 * (1 - tot_dur / (tot_dur + surcout))))
