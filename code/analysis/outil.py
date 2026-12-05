"""Outils pour jouer localement aux jeux ARC-AGI-3 et lire les trames.

Usage : depuis un script, `from outil import *` (lancer avec ce dossier dans sys.path).
"""
import logging
import sys

logging.disable(logging.INFO)

import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine.enums import GameAction

ENV_DIR = "E:/arc-agi-3/data/competition/environment_files"
HEX = "0123456789abcdef"
NOMS = {0: "blanc", 1: "gris clair", 2: "gris", 3: "gris fonce", 4: "gris tres fonce", 5: "noir",
        6: "magenta", 7: "rose", 8: "rouge", 9: "bleu", 10: "bleu clair", 11: "jaune",
        12: "orange", 13: "bordeaux", 14: "vert", 15: "violet"}

_arc = None


def arcade():
    global _arc
    if _arc is None:
        _arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=ENV_DIR)
    return _arc


class Partie:
    """Enveloppe : garde la derniere grille, compte les actions, affiche les differences."""

    def __init__(self, gid):
        self.env = arcade().make(gid)
        self.gid = gid
        self.n = 0
        f = self.env.reset()
        self.f = f
        self.g = np.array(f.frame[-1], copy=True)  # copie : certaines trames sont des alias de tampons internes (bp35 apres undo)
        self.hist = []

    def act(self, a, x=None, y=None, quiet=False):
        """a : entier 0..7 (0 = RESET) ; x = colonne, y = ligne pour ACTION6."""
        ga = GameAction.from_id(a) if a else GameAction.RESET
        if a == 6:
            f = self.env.step(ga, data={"x": int(x), "y": int(y)})
        else:
            f = self.env.step(ga)
        prev = self.g
        self.f = f
        if f.frame:
            self.g = np.array(f.frame[-1], copy=True)  # copie : certaines trames sont des alias de tampons internes (bp35 apres undo)
        self.n += 1
        nf = len(f.frame) if f.frame else 0
        d = diff_txt(prev, self.g)
        self.hist.append((a, x, y, str(f.state), f.levels_completed, d))
        if not quiet:
            lab = f"A{a}" + (f"({x},{y})" if a == 6 else "")
            print(f"#{self.n} {lab}: state={f.state.name} lv={f.levels_completed}/{f.win_levels} frames={nf} {d}")
        return f

    def show(self, region=None):
        show(self.g, region)


def diff_txt(a, b):
    if a.shape != b.shape:
        return "forme differente"
    m = a != b
    k = int(m.sum())
    if k == 0:
        return "aucun changement"
    ys, xs = np.where(m)
    return f"{k} px changes, boite x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]"


def show(g, region=None):
    g = np.asarray(g)
    if region:
        x0, y0, x1, y1 = region
    else:
        x0, y0, x1, y1 = 0, 0, g.shape[1] - 1, g.shape[0] - 1
    print("    " + "".join(str((x // 10) % 10) for x in range(x0, x1 + 1)))
    print("    " + "".join(str(x % 10) for x in range(x0, x1 + 1)))
    for y in range(y0, y1 + 1):
        print(f"{y:3d} " + "".join(HEX[int(v)] for v in g[y, x0:x1 + 1]))


def comptes(g):
    v, c = np.unique(np.asarray(g), return_counts=True)
    return {int(a): int(b) for a, b in zip(v, c)}


def changes(a, b, maxn=40):
    """Liste des pixels changes (x, y, avant, apres)."""
    ys, xs = np.where(np.asarray(a) != np.asarray(b))
    out = [(int(x), int(y), int(a[y, x]), int(b[y, x])) for y, x in zip(ys, xs)]
    return out[:maxn]
