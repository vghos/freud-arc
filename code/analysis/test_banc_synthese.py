# -*- coding: utf-8 -*-
"""ESSAI A BLANC DU BANC DE SYNTHESE (sans modele) : un raisonneur de paille ecrit le predicteur IDENTITE puis conclut.
Valide la plomberie (REPL charge de l'historique, check, juge sur les retenues) et donne le PLANCHER de la vraie
metrique (cases d'interface ignorees) ; plus un predicteur qui triche par memoire, pour verifier que le juge ne le
recompense que sur l'historique.

    python analyse/test_banc_synthese.py [jeux...]
"""
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from freud_arc.banc_synthese import banc_jeu                     # noqa: E402

DONNEES = os.path.join(RACINE, "resultats", "banc_synthese")


class Paille(object):
    def __init__(self, code):
        self.code, self.n = code, 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        if self.n == 1:
            return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
                "id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": self.code})}}])
        return dict(texte="rule found", raisonnement="", fin="stop", appels=[])


IDENTITE = "def predict(g, a, r, c):\n    return g.copy()\nprint(check(predict)[:2])\n"
MEMOIRE = ("_m = {(t['g0'].tobytes(), t['action'], t['row'], t['col']): t['g1'] for t in H}\n"
           "def predict(g, a, r, c):\n    return _m.get((g.tobytes(), a, r, c), g).copy()\nprint(check(predict)[:2])\n")
jeux = sys.argv[1:] or ["ls20", "ft09", "tu93"]
echecs = []
for jeu in jeux:
    chemin = os.path.join(DONNEES, jeu + "_n1.npz")
    b1 = banc_jeu(chemin, Paille(IDENTITE), appels_max=3)
    b2 = banc_jeu(chemin, Paille(MEMOIRE), appels_max=3)
    print("%s : identite historique %d/%d, retenues %d/%d | memoire historique %d/%d, retenues %d/%d | %.0f s" % (
        jeu, b1["historique_exact"], b1["historique"], b1["retenues_exactes"], b1["retenues"],
        b2["historique_exact"], b2["historique"], b2["retenues_exactes"], b2["retenues"], b1["secondes"] + b2["secondes"]))
    if not (b2["historique_exact"] == b2["historique"]):
        echecs.append(jeu + " : la memoire devrait rejouer tout l'historique")
    if not (b1["conclu"] and b1["appels"] == 2):
        echecs.append(jeu + " : la conversation de paille n'a pas abouti")
print("ECHECS : %s" % ("; ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
