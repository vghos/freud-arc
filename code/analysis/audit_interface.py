# -*- coding: utf-8 -*-
"""AUDIT DU DETECTEUR DE JAUGE (interface() du REPL) sur les 25 jeux (16/10).

Sur sb26, le rapport d'un clic disait « only the INTERFACE changed (20 cells in rows 56-61) : a counter or energy
bar » alors qu'un ANNEAU DE SELECTION venait d'apparaitre (la regle que Sonnet a trouvee, et que Qwen n'a jamais vue).
interface() retient les lignes et colonnes qui changent a ~70 % des actions, pres d'un bord (bande de 8) : une zone
de jeu proche du bord y passe pour une jauge. Une vraie jauge (Sonnet, Argon : « row 53, 1 cell per costly action »)
est une BARRE MINCE qui avance d'un pas regulier, toujours dans le meme sens.

Pour chaque jeu (transitions du banc de synthese, niveau 1) : ce que retient interface() (lignes, colonnes), et ce
qu'une regle « barre mince et monotone » retiendrait.

    python analyse/audit_interface.py
"""
import glob
import os

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDE = 8


def interface_actuelle(T):
    """Copie de interface() (travailleur.py, v4.1) sur une liste de (g0, cle d'action, g1)."""
    h, w = T[0][0].shape
    lig, col, n = np.zeros(h), np.zeros(w), 0
    act_l = [set() for _ in range(h)]
    act_c = [set() for _ in range(w)]
    for g0, k, g1 in T:
        m = g0 != g1
        ml, mc = m.any(axis=1), m.any(axis=0)
        lig += ml; col += mc; n += 1
        for r in np.nonzero(ml)[0]:
            act_l[r].add(k)
        for c in np.nonzero(mc)[0]:
            act_c[c].add(k)
    if n < 2:
        return [], []
    seuil = 0.7 if n >= 4 else 0.999
    rows = [int(r) for r in np.nonzero(lig / n > seuil)[0] if len(act_l[r]) >= 2 and (r < BANDE or r >= h - BANDE)]
    cols = [int(c) for c in np.nonzero(col / n > seuil)[0] if len(act_c[c]) >= 2 and (c < BANDE or c >= w - BANDE)]
    return (rows if len(rows) <= h // 4 else []), (cols if len(cols) <= w // 4 else [])


def bandes(idx):
    """[3,4,5,9] -> [(3,5),(9,9)]"""
    out = []
    for i in sorted(idx):
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def mince_monotone(T, rows, cols):
    """Parmi les bandes retenues, celles qui ressemblent a une jauge : epaisseur <= 2, et dont les cases changees
    ne reviennent jamais a leur valeur d'avant (la barre avance dans un sens), hors remise a zero."""
    garde_r, garde_c = [], []
    for (a, b), axe in [(x, "r") for x in bandes(rows)] + [(x, "c") for x in bandes(cols)]:
        if b - a + 1 > 2:
            continue
        retours = 0
        vu = {}
        for g0, k, g1 in T:
            zone0 = g0[a:b + 1, :] if axe == "r" else g0[:, a:b + 1]
            zone1 = g1[a:b + 1, :] if axe == "r" else g1[:, a:b + 1]
            for p in zip(*np.nonzero(zone0 != zone1)):
                cle = (int(p[0]), int(p[1]))
                v0, v1 = int(zone0[p]), int(zone1[p])
                if cle in vu and vu[cle] == (v1, v0):
                    retours += 1
                vu[cle] = (v0, v1)
        if retours <= 1:
            (garde_r if axe == "r" else garde_c).extend(range(a, b + 1))
    return garde_r, garde_c


for f in sorted(glob.glob(os.path.join(RACINE, "resultats", "banc_synthese", "*_n1.npz"))):
    d = np.load(f)
    T = [(d["g0"][i].astype(int), tuple(int(v) for v in d["action"][i]), d["g1"][i].astype(int))
         for i in range(len(d["g0"])) if not d["retenue"][i]]
    rows, cols = interface_actuelle(T)
    r2, c2 = mince_monotone(T, rows, cols)
    jeu = os.path.basename(f)[:4]
    signe = "" if (rows, cols) == (r2, c2) else "   <-- zone de jeu prise pour une jauge"
    print("%s  interface() : lignes %s cols %s | barre mince et monotone : lignes %s cols %s%s" % (
        jeu, bandes(rows), bandes(cols), bandes(r2), bandes(c2), signe))
