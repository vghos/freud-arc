# -*- coding: utf-8 -*-
"""TEST du banc metamorphique (analyse/jeux_perturbes.py) : chaque copie est ISOMORPHE a son jeu.

Pour les 25 jeux : on joue la meme partie au hasard (60 gestes, fleches, espace, clics, annulation) dans le jeu
d'origine et dans sa copie, en traduisant chaque geste (fleche montree, case montree) ; a chaque pas, l'image de la
copie doit etre EXACTEMENT l'image d'origine permutee et tournee, et l'etat, les niveaux et les actions disponibles
doivent correspondre. Puis la partie gagnante de ls20 (niveau 1), jouee dans la copie avec les fleches montrees,
doit franchir le niveau.

    python analyse/test_jeux_perturbes.py
"""
import glob
import json
import logging
import os
import random
import sys
import tempfile

import numpy as np

logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from arc_agi import Arcade, OperationMode                        # noqa: E402
from arcengine import GameAction, GameState                      # noqa: E402
from jeux_perturbes import geometrie, perturbe                   # noqa: E402

SOURCE = os.path.join(RACINE, "data", "competition", "environment_files")
GAGNANTE = ["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP", "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]
NOMS = {"UP": 1, "DOWN": 2, "LEFT": 3, "RIGHT": 4}
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


sortie = tempfile.mkdtemp(prefix="meta_")
fiches = {}
for m in sorted(glob.glob(os.path.join(SOURCE, "*", "*", "metadata.json"))):
    d = os.path.dirname(m)
    nom = os.path.basename(os.path.dirname(d))
    fiches[nom] = perturbe(d, sortie, random.Random("%s-2026" % nom))
orig = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=SOURCE)
meta = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=sortie)


def vue(f, fiche):
    g = np.asarray(f).copy()
    perm = np.array(fiche["perm"])
    msk = (g >= 0) & (g < 16)
    g[msk] = perm[g[msk]]
    if fiche["miroir"]:
        g = g[:, ::-1]
    return np.rot90(g, fiche["k"])


def derniere(fd):
    return np.asarray(fd.frame[-1]) if fd is not None and fd.frame else None


print("ISOMORPHISME : 60 gestes au hasard dans chaque jeu et dans sa copie")
for nom, fiche in sorted(fiches.items()):
    VR, VC, vers_origine = geometrie(fiche["k"], fiche["miroir"])
    montre = {o: m for m, o in vers_origine.items()}
    position = {(int(VR[i, j]), int(VC[i, j])): (i, j) for i in range(64) for j in range(64)}
    eo, em = orig.make(nom), meta.make(nom + "m")
    fo, fm = eo.reset(), em.reset()
    rnd = random.Random(nom)
    ok, detail, pas = True, "", 0
    if derniere(fo) is None or derniere(fm) is None or not np.array_equal(vue(derniere(fo), fiche), derniere(fm)):
        ok, detail = False, "image initiale"
    for pas in range(60):
        if not ok:
            break
        dispo_o = [int(a) for a in (fo.available_actions or [])]
        if sorted(montre.get(a, a) for a in dispo_o) != sorted(int(a) for a in (fm.available_actions or [])):
            ok, detail = False, "actions disponibles au pas %d" % pas
            break
        if not dispo_o:
            break
        a = rnd.choice(dispo_o)
        if a == 6:
            y, x = rnd.randrange(64), rnd.randrange(64)
            ym, xm = position[(y, x)]
            fo = eo.step(GameAction.ACTION6, data={"x": x, "y": y})
            fm = em.step(GameAction.ACTION6, data={"x": xm, "y": ym})
        else:
            fo = eo.step(GameAction.from_id(a))
            fm = em.step(GameAction.from_id(montre.get(a, a)))
        if fo is None or fm is None:
            ok, detail = False, "pas de reponse au pas %d" % pas
            break
        if fo.state != fm.state or (fo.levels_completed or 0) != (fm.levels_completed or 0):
            ok, detail = False, "etat ou niveaux au pas %d" % pas
            break
        if len(fo.frame) != len(fm.frame) or any(not np.array_equal(vue(a_, fiche), np.asarray(b_))
                                                 for a_, b_ in zip(fo.frame, fm.frame)):
            ok, detail = False, "image au pas %d" % pas
            break
        if fo.state in (GameState.GAME_OVER, GameState.WIN):
            fo, fm = eo.reset(), em.reset()
    verifie("%s -> %s (k=%d, miroir %s)" % (nom, fiche["copie"], fiche["k"], fiche["miroir"]), ok,
            detail or "%d gestes" % (pas + 1))

print("LA PARTIE GAGNANTE DE ls20, jouee dans la copie avec les fleches montrees")
fiche = fiches["ls20"]
_, _, vers_origine = geometrie(fiche["k"], fiche["miroir"])
montre = {o: m for m, o in vers_origine.items()}
em = meta.make("ls20m")
f = em.reset()
for g in GAGNANTE:
    f = em.step(GameAction.from_id(montre[NOMS[g]]))
verifie("le niveau 1 est franchi", f is not None and (f.levels_completed or 0) >= 1,
        "niveaux %s" % (f.levels_completed if f is not None else None))
json.dump(list(fiches.values()), open(os.path.join(sortie, "perturbations.json"), "w"), indent=1)
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
