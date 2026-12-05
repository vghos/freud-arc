# -*- coding: utf-8 -*-
"""L'APPRENANT SUR LES NIVEAUX BLOQUANTS (18/10, relecture n° 8, Sonnet, mecanisme M5 : test prealable SANS GPU).
« Rejouer les journaux et mesurer sa precision sur les trois premieres transitions de chaque cas bloquant. Sous 20 %,
l'abandonner. »

Pour chacun des 14 niveaux bloquants du banc D : on rejoue le prefixe, puis les gestes de l74 sur ce niveau ; a chaque
transition k (k >= 2), l'apprenant (freud_arc/apprenant.py, sans modele de langage), ajuste sur les transitions 1..k-1
du niveau, predit l'image suivante ; exacte ou non. Reperes : « rien ne change » (g1 = g0).

    python analyse/apprenant_bloquants.py
"""
import json
import logging
import os
import sys

import numpy as np

logging.disable(logging.WARNING)
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)
from banc_d import BLOQUANTS, DEVELOPPEMENT, journal                 # noqa: E402
from freud_arc.apprenant import Apprenant                            # noqa: E402
from rejoue_journal import arcade, joue, lit, prefixe                 # noqa: E402

CODES = {"ACTION%d" % i: i for i in range(1, 8)}


def transitions_du_niveau(arc, jeu, niveau, essai="l74"):
    appels = lit(journal(essai, jeu))
    gestes, i = prefixe(appels, niveau)
    env = arc.make(jeu)
    fd = env.reset()
    for g in gestes:
        fd = joue(env, g)
    T, t = [], 0
    for a in appels[i:]:
        if a["niveau"] != niveau:
            break
        for g in a["gestes"]:
            g0 = np.asarray(fd.frame[-1], dtype=np.int16)
            fd = joue(env, g)
            if g[0] == "RESET":
                t = 0
                continue
            g1 = np.asarray(fd.frame[-1], dtype=np.int16)
            fini = fd.state.name in ("GAME_OVER", "WIN") or int(fd.levels_completed or 0) > niveau
            T.append(dict(t=t, g0=g0, a=CODES[g[0]], x=int(g[1]) if g[0] == "ACTION6" else -1,
                          y=int(g[2]) if g[0] == "ACTION6" else -1, g1=g1, fin=fini))
            t = 0 if fd.state.name == "GAME_OVER" else t + 1
            if int(fd.levels_completed or 0) > niveau:
                return T
    return T


def main():
    arc = arcade()
    tot = dict(prem=[0, 0], tout=[0, 0], rien=[0, 0])
    print("%-6s %-4s %-13s %6s %14s %14s %14s" % ("jeu", "niv", "lot", "trans.", "3 premieres", "toutes k>=2", "rien ne change"))
    for jeu, niveau in BLOQUANTS:
        T = transitions_du_niveau(arc, jeu, niveau)
        prem = tout = rien = 0
        n_prem = n_tout = 0
        for k in range(1, len(T)):
            if T[k]["fin"]:
                continue                       # une mort ou un niveau franchi : l'image suivante n'est pas une regle
            try:
                A = Apprenant().ajuste([dict(t) for t in T[:k] if not t["fin"]])
                p = A.predit(T[k]["g0"], T[k]["a"], T[k]["x"], T[k]["y"], T[k]["t"])
                ok = p is not None and np.array_equal(np.asarray(p), T[k]["g1"])
            except Exception:
                ok = False
            n_tout += 1
            tout += ok
            rien += bool(np.array_equal(T[k]["g0"], T[k]["g1"]))
            if n_prem < 3:
                n_prem += 1
                prem += ok
        tot["prem"][0] += prem
        tot["prem"][1] += n_prem
        tot["tout"][0] += tout
        tot["tout"][1] += n_tout
        tot["rien"][0] += rien
        tot["rien"][1] += n_tout
        print("%-6s n%-3d %-13s %6d %9d / %-3d %9d / %-3d %9d / %-3d" % (
            jeu, niveau + 1, "developpement" if jeu in DEVELOPPEMENT else "retenu", len(T), prem, n_prem, tout, n_tout,
            rien, n_tout))
    for cle, nom in (("prem", "3 premieres transitions predictibles"), ("tout", "toutes (k >= 2)"),
                     ("rien", "repere : rien ne change")):
        a, b = tot[cle]
        print("%-40s %d / %d = %.0f %%" % (nom, a, b, 100.0 * a / max(1, b)))


if __name__ == "__main__":
    main()
