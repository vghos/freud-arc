# -*- coding: utf-8 -*-
"""CHRONOLOGIES COMPACTES (dossier n° 11) : pour quelques niveaux de l74, un appel par ligne : actions jouees, effet
visible, jetons ecrits, et le debut de la reflexion (ce que le modele croit en commencant l'appel). Le debut de la
reflexion, tronque, est un extrait brut : on le donne pour voir combien de temps une croyance dure.

    python analyse/chronologies_n11.py > relectures/n11/annexe_C_chronologies.md
"""
import glob
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from signaux_metacognition import appels, effet_visible                 # noqa: E402

CAS = [("bp35", 0, "la croyance « l'eau monte » (fausse) des appels 3 a 14 ; niveau jamais franchi"),
       ("sk48", 0, "« un serpent dont les blocs s'attachent » ; niveau jamais franchi"),
       ("wa30", 2, "« l'avatar doit traverser le mur » ; niveau jamais franchi"),
       ("tr87", 1, "niveau 2 : 42 appels sans le franchir ; l'agent public l'a franchi en 3 appels"),
       ("sb26", 4, "niveau 5 : 50 appels sans le franchir ; l'agent public l'a franchi en 2 appels")]


def extrait(t, n=230):
    t = " ".join((t or "").split())
    return t[:n] + ("..." if len(t) > n else "")


def main():
    print("# Annexe C — chronologies de cinq niveaux non franchis (l74 = S4d, banc de 2 h)")
    print()
    print("Une ligne par appel au modele, dans l'ordre : nombre d'actions jouees, effet visible (un geste dont le rapport")
    print("n'est ni « nothing changed » ni « only the INTERFACE »), jetons ecrits, debut brut de la reflexion (tronque).")
    for jeu, niv, titre in CAS:
        f = glob.glob(os.path.join(R, jeu + "-*.jsonl"))[0]
        A = [a for a in appels(f) if a["niveau"] == niv]
        print()
        print("## %s, niveau %d — %s (%d appels)" % (jeu, niv + 1, titre, len(A)))
        print()
        for k, a in enumerate(A, 1):
            print("- appel %d : %d action(s), effet %s, %d jetons — « %s »" % (
                k, len(a["gestes"]), "oui" if effet_visible(a["sortie"]) else "non", a["jetons"], extrait(a["raison"])))


if __name__ == "__main__":
    main()
