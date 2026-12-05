# -*- coding: utf-8 -*-
"""BANC METAMORPHIQUE (17/10, relecture n° 6 : Argon et Sonnet) : des copies ISOMORPHES des jeux publics, couleurs
permutees, plateau tourne d'un quart de tour (0 a 3 fois) et eventuellement en miroir. Les fleches sont remappees pour
garder leur sens a l'ecran (UP fait monter ce qui montait, dans la vue tournee), les clics sont ramenes aux cases
d'origine, et les actions disponibles suivent. Meme jeu, memes niveaux, memes actions humaines de reference : seul ce
que l'agent VOIT change.

POURQUOI. S2 gagnait sur nos 25 jeux et perdait au classement (5,86 contre 7,88) : nos aides de perception ont pu
s'ajuster a ces 25 jeux (un fond toujours de la meme couleur, une jauge toujours en bas...). Une aide generale doit
rapporter autant sur les jeux perturbes que sur les originaux. Le proxy n'est valable que s'il retrouve l'ordre connu
du classement (solution publique >> S1 > S2) ; c'est ce que ses premiers essais doivent montrer.

COMMENT. Chaque copie est un dossier de jeu ordinaire (metadata.json + source) : la source d'origine, puis une
sous-classe qui enveloppe perform_action (la seule porte du moteur vers l'exterieur) ; le cadre officiel, la
passerelle et n'importe quel agent la jouent sans le savoir. Le jeu s'appelle <nom>m-<version> (classe <Nom>Meta).

    python analyse/jeux_perturbes.py <dossier des jeux> <dossier de sortie> [--graine 2026]
"""
import argparse
import glob
import json
import os
import random

import numpy as np

N = 64
# vecteur (ligne, colonne) des fleches d'origine : ACTION1 haut, ACTION2 bas, ACTION3 gauche, ACTION4 droite
FLECHES = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}

ENVELOPPE = '''

# ---------------------------------------------------------------------------------------------------------------
# FREUD-ARC, BANC METAMORPHIQUE (genere par analyse/jeux_perturbes.py) : le meme jeu, vu autrement.
# Couleurs permutees, plateau tourne de %(k)d quart(s) de tour%(miroir_txt)s ; fleches remappees, clics ramenes.
import numpy as _fnp
from arcengine import ActionInput as _FAI, GameAction as _FGA

_F_PERM = _fnp.array(%(perm)r, dtype=_fnp.int64)          # couleur d'origine -> couleur montree
_F_K, _F_MIROIR = %(k)d, %(miroir)r
_F_VERS_ORIGINE = %(vers_origine)r                       # fleche montree -> fleche d'origine


def _f_geo(a):
    a = _fnp.asarray(a)
    if _F_MIROIR:
        a = a[:, ::-1]
    return _fnp.rot90(a, _F_K)


def _f_vue(f):
    f = _fnp.asarray(f)
    g = f.copy()
    m = (f >= 0) & (f < 16)
    g[m] = _F_PERM[f[m]]
    return _fnp.ascontiguousarray(_f_geo(g))


_F_R, _F_C = _fnp.indices((%(n)d, %(n)d))
_F_VR, _F_VC = _f_geo(_F_R), _f_geo(_F_C)               # case montree (ligne, col) -> case d'origine


class %(classe)s(%(base)s):
    def perform_action(self, action_input, raw=False):
        aid, data = action_input.id, dict(action_input.data or {})
        v = int(aid.value) if hasattr(aid, "value") else int(aid)
        if v in _F_VERS_ORIGINE:
            aid = _FGA.from_id(_F_VERS_ORIGINE[v])
        if v == 6 and "x" in data and "y" in data:
            x, y = int(data["x"]), int(data["y"])
            if 0 <= x < %(n)d and 0 <= y < %(n)d:
                data["x"], data["y"] = int(_F_VC[y, x]), int(_F_VR[y, x])
        fd = super().perform_action(_FAI(id=aid, data=data, reasoning=action_input.reasoning), raw)
        fd.frame = [(_f_vue(f) if raw else _f_vue(f).tolist()) for f in (fd.frame or [])]
        fd.action_input = action_input
        dispo = list(fd.available_actions or [])
        montre = {o: m for m, o in _F_VERS_ORIGINE.items()}
        fd.available_actions = sorted(montre.get(int(a), int(a)) for a in dispo)
        return fd
'''


def geometrie(k, miroir):
    """case montree -> case d'origine (deux tableaux), et fleche montree -> fleche d'origine."""
    def geo(a):
        a = a[:, ::-1] if miroir else a
        return np.rot90(a, k)
    R, C = np.indices((N, N))
    VR, VC = geo(R), geo(C)
    position = {(int(VR[i, j]), int(VC[i, j])): (i, j) for i in range(N) for j in range(N)}
    p = (32, 32)
    vers_origine = {}
    for a, (dr, dc) in FLECHES.items():
        q0, q1 = position[p], position[(p[0] + dr, p[1] + dc)]
        vu = (q1[0] - q0[0], q1[1] - q0[1])               # ce que la fleche d'origine fait a l'ecran
        montree = next(b for b, d in FLECHES.items() if d == vu)
        vers_origine[montree] = a
    return VR, VC, vers_origine


def perturbe(dossier_jeu, sortie, rnd):
    meta = json.load(open(os.path.join(dossier_jeu, "metadata.json"), encoding="utf-8"))
    nom, version = meta["game_id"].split("-", 1)
    base = meta.get("class_name") or (nom[0].upper() + nom[1:])
    source = open(os.path.join(dossier_jeu, base.lower() + ".py"), encoding="utf-8").read()
    perm = list(range(16))
    while perm == list(range(16)):
        rnd.shuffle(perm)
    k, miroir = rnd.randrange(4), rnd.random() < 0.5
    if k == 0 and not miroir:
        k = 1 + rnd.randrange(3)                          # jamais la geometrie d'origine
    _, _, vers_origine = geometrie(k, miroir)
    classe = base + "Meta"
    code = source + ENVELOPPE % dict(k=k, miroir=miroir, miroir_txt=", puis en miroir" if miroir else "", perm=perm,
                                     vers_origine=vers_origine, n=N, classe=classe, base=base)
    nouveau = nom + "m"
    dst = os.path.join(sortie, nouveau, version)
    os.makedirs(dst, exist_ok=True)
    open(os.path.join(dst, classe.lower() + ".py"), "w", encoding="utf-8").write(code)
    meta = dict(meta, game_id=nouveau + "-" + version, class_name=classe, title=meta.get("title", nom) + " (meta)",
                local_dir=None)
    meta.pop("local_dir", None)
    json.dump(meta, open(os.path.join(dst, "metadata.json"), "w", encoding="utf-8"), indent=2)
    return dict(jeu=nom, copie=meta["game_id"], k=k, miroir=miroir, perm=perm, vers_origine=vers_origine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("sortie")
    ap.add_argument("--graine", type=int, default=2026)
    a = ap.parse_args()
    fiches = []
    for m in sorted(glob.glob(os.path.join(a.source, "*", "*", "metadata.json"))):
        d = os.path.dirname(m)
        nom = os.path.basename(os.path.dirname(d))
        fiches.append(perturbe(d, a.sortie, random.Random("%s-%d" % (nom, a.graine))))
    json.dump(fiches, open(os.path.join(a.sortie, "perturbations.json"), "w", encoding="utf-8"), indent=1)
    print("%d jeux perturbes dans %s" % (len(fiches), a.sortie))
    for f in fiches:
        print("  %-16s quarts de tour %d, miroir %s, fleches montrees -> origine %s" % (
            f["copie"], f["k"], f["miroir"], f["vers_origine"]))


if __name__ == "__main__":
    main()
