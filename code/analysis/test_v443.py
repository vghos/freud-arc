# -*- coding: utf-8 -*-
"""TEST v4.43 (20/10) : l'ordonnanceur « voiN » (FREUD_ORDO=voi40 ; relecture n° 11, GPT L9).

La cle de PartieV4._cle_ordo (plus petite = servie d'abord), sur des etats de jeu construits a la main :
  - un jeu qui n'a pas recu ses 40 appels passe avant tout autre, le moins servi d'abord ;
  - ensuite : chance mesuree (selon les appels sur le niveau) x poids du niveau x elan ;
  - les appels du niveau franchi sont retenus (_vitesses) quand le niveau change.

    python analyse/test_v443.py
"""
import os
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

echecs = []


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


def jeu(appels, niveau, au_niveau, vitesses=(), niveaux=7, ordo="voi40"):
    p = types.SimpleNamespace(ordo=ordo, appels_modele=appels, niveau=niveau, frame=types.SimpleNamespace(win_levels=niveaux),
                              _appels_niveau=(niveau, au_niveau - 1 if au_niveau else 0), _vitesses=list(vitesses))
    p._appels_au_niveau = lambda: PartieV4._appels_au_niveau(p)
    p._classe = lambda: 0
    return PartieV4._cle_ordo(p)


print("1. la mise en route")
verifie("un jeu a 12 appels passe avant un jeu a 30, et avant tout jeu servi (40 et plus)",
        jeu(12, 0, 12) < jeu(30, 0, 30) < jeu(80, 2, 5), (jeu(12, 0, 12), jeu(30, 0, 30), jeu(80, 2, 5)))
print("2. apres 40 appels")
a = jeu(60, 1, 25)            # niveau 2, 25 appels dessus : chance haute (tranche 20-30)
b = jeu(60, 1, 70)            # niveau 2, 70 appels dessus : chance basse
verifie("a niveau egal, 25 appels sur le niveau passent avant 70", a < b, (a, b))
c = jeu(60, 3, 25)            # niveau 4 : poids plus grand
verifie("a appels egaux sur le niveau, le niveau 4 passe avant le niveau 2 (poids)", c < a, (c, a))
d = jeu(60, 3, 25, vitesses=(8, 12))
verifie("l'elan : deux niveaux franchis en 15 appels ou moins passent devant", d < c, (d, c))
e = jeu(60, 7, 3, niveaux=7)
verifie("un jeu fini (tous ses niveaux) ne passe plus devant personne", e[1] == 0 and a < e, e)
print("3. sans l'option, gain40 inchange")
verifie("gain40 : meme cle qu'avant", jeu(60, 1, 25, ordo="gain40") == (1, -((1 + 0.5) / (60 + 25.0)) * (2 / 28.0)),
        jeu(60, 1, 25, ordo="gain40"))
print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
