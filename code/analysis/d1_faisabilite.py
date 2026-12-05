# -*- coding: utf-8 -*-
"""TEST PREALABLE DU LEVIER D1 (relecture n° 9, Sonnet : « synthese de modele du monde orchestree par le harnais »).

Question : sur les 14 niveaux bloquants du banc D, notre modele sait-il ecrire un MODELE DU MONDE ABSTRAIT exact,
quand on lui montre les transitions observees ? Critere de Sonnet, ecrit avant : PROMU si, pour au moins 25 % des
niveaux, au moins 1 tirage sur 8 est exact ; ABANDONNE sinon.

Le modele ecrit deux fonctions : abstract(grid) -> un petit etat hachable (ce que les actions changent),
step(state, action, row, col) -> l'etat suivant. Le CODE les verifie sur TOUTES les transitions du niveau, dont les 2
dernieres que l'invite ne montre pas (generalisation). Garde-fou contre le modele trivial (etat constant) : sur les
transitions ou le plateau change hors de l'interface, abstract(g0) != abstract(g1) dans au moins 80 % des cas.

    python analyse/d1_faisabilite.py prepare                      (local : rejoue l74, ecrit les donnees)
    python analyse/d1_faisabilite.py verifie <fichier .py>        (local : verifie un modele ecrit a la main)
    python analyse/d1_faisabilite.py run --serveur http://127.0.0.1:8000/v1 --sortie d1.json   (Kaggle, GPU)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)
DONNEES = os.path.join(RACINE, "freud_arc", "donnees", "d1_transitions.json")
NOMS = {1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT", 5: "SPACE", 6: "CLICK", 7: "UNDO"}
HEX = "0123456789abcdef"
GARDEES = 2


def grille_txt(g):
    return [("".join(HEX[int(v) % 16] for v in ligne)) for ligne in g]


def prepare():
    sys.path.insert(0, ICI)
    sys.path.insert(0, RACINE)
    import numpy as np
    from apprenant_bloquants import transitions_du_niveau
    from banc_d import BLOQUANTS
    from rejoue_journal import arcade
    from freud_arc.repl import travailleur as T
    arc = arcade()
    out = []
    for jeu, niveau in BLOQUANTS:
        tr = [t for t in transitions_du_niveau(arc, jeu, niveau) if not t["fin"]]
        if len(tr) < 4:
            print("%s n%d : %d transitions, ecarte" % (jeu, niveau + 1, len(tr)))
            continue
        lignes = []
        for i, t in enumerate(tr):
            try:
                ph = T.changes(t["g0"], t["g1"], limit=4)
            except Exception:
                ph = []
            a = NOMS[t["a"]]
            nom = "%s(row %d, col %d)" % (a, t["y"], t["x"]) if a == "CLICK" else a
            lignes.append("%d. %s: %s" % (i, nom, "; ".join(ph) if ph else "nothing changed"))
        out.append(dict(jeu=jeu, niveau=niveau, depart=grille_txt(tr[0]["g0"]), resumes=lignes,
                        transitions=[dict(g0=grille_txt(t["g0"]), g1=grille_txt(t["g1"]), action=NOMS[t["a"]],
                                          row=(t["y"] if t["a"] == 6 else None), col=(t["x"] if t["a"] == 6 else None))
                                     for t in tr]))
        print("%s n%d : %d transitions" % (jeu, niveau + 1, len(tr)))
    os.makedirs(os.path.dirname(DONNEES), exist_ok=True)
    json.dump(out, open(DONNEES, "w", encoding="utf-8"))
    print("%d niveaux -> %s (%d Ko)" % (len(out), DONNEES, os.path.getsize(DONNEES) // 1024))


from freud_arc.d1 import invite, verifie_code, code_de, run  # noqa: E402,F401


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "verifie":
        niveaux = json.load(open(DONNEES, encoding="utf-8"))
        code = open(sys.argv[2], encoding="utf-8").read()
        for niv in niveaux:
            if len(sys.argv) > 3 and niv["jeu"] != sys.argv[3]:
                continue
            print(niv["jeu"], niv["niveau"] + 1, verifie_code(code, niv))
    elif sys.argv[1] == "run":
        a = sys.argv
        run(a[a.index("--serveur") + 1], a[a.index("--sortie") + 1])
