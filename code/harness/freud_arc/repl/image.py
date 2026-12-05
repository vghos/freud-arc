# -*- coding: utf-8 -*-
"""
L'IMAGE DU PLATEAU — CE QUE LE RAISONNEUR « VOIT » (agent v4)

POURQUOI : les meilleurs harnais joignent a chaque tour une image de la grille. Un
modele de vision lit d'un coup d'oeil la disposition (un couloir, un objet unique, une
symetrie) que 4 096 chiffres hexadecimaux lui cachent. Ici, un encodeur PNG minimal
(zlib + struct, aucune dependance : la machine de la competition n'a pas internet),
la palette officielle d'ARC-AGI-3, et un agrandissement par pixels entiers.
"""

import base64
import struct
import zlib

import numpy as np

PALETTE = {0: (255, 255, 255), 1: (204, 204, 204), 2: (153, 153, 153), 3: (102, 102, 102), 4: (51, 51, 51),
           5: (0, 0, 0), 6: (229, 58, 163), 7: (255, 123, 204), 8: (249, 60, 49), 9: (30, 147, 255),
           10: (136, 216, 241), 11: (255, 220, 0), 12: (255, 133, 27), 13: (146, 18, 49), 14: (79, 204, 48),
           15: (163, 86, 214)}
_LUT = np.array([PALETTE[i] for i in range(16)], dtype=np.uint8)


def _bloc(type_, donnees):
    return struct.pack(">I", len(donnees)) + type_ + donnees + struct.pack(">I", zlib.crc32(type_ + donnees) & 0xFFFFFFFF)


def png(grille, agrandi=4):
    """La grille (entiers 0-15) en PNG RVB, chaque case agrandie en carre de `agrandi` pixels."""
    g = np.asarray(grille, dtype=np.int64) % 16
    rgb = _LUT[g]
    if agrandi > 1:
        rgb = rgb.repeat(agrandi, axis=0).repeat(agrandi, axis=1)
    h, w, _ = rgb.shape
    brut = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))      # filtre 0 sur chaque ligne
    return (b"\x89PNG\r\n\x1a\n" + _bloc(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _bloc(b"IDAT", zlib.compress(brut, 6)) + _bloc(b"IEND", b""))


def url_png(grille, agrandi=4):
    return "data:image/png;base64," + base64.b64encode(png(grille, agrandi)).decode("ascii")


def png_diff(avant, apres, agrandi=4):
    """L'etat APRES, ou les cases qui n'ont pas change sont estompees vers le blanc (80 %) : le changement saute aux
    yeux sans perdre le contexte (v4.10, les images de differences des solutions publiques, a notre facon)."""
    a = np.asarray(avant, dtype=np.int64) % 16
    b = np.asarray(apres, dtype=np.int64) % 16
    rgb = _LUT[b].astype(np.float64)
    pareil = (a == b)
    rgb[pareil] = rgb[pareil] * 0.2 + 255.0 * 0.8
    rgb = rgb.astype(np.uint8)
    if agrandi > 1:
        rgb = rgb.repeat(agrandi, axis=0).repeat(agrandi, axis=1)
    h, w, _ = rgb.shape
    brut = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))
    return (b"\x89PNG\r\n\x1a\n" + _bloc(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _bloc(b"IDAT", zlib.compress(brut, 6)) + _bloc(b"IEND", b""))


def url_png_diff(avant, apres, agrandi=4):
    return "data:image/png;base64," + base64.b64encode(png_diff(avant, apres, agrandi)).decode("ascii")


# ---------------------------------------------------------------- le plateau en TEXTE (modeles sans vision, v4.9)
HEX = "0123456789abcdef"


def _uniformes(g, k, dr, dc):
    h, w = g.shape
    nr, nc = (h - dr) // k, (w - dc) // k
    if nr < 2 or nc < 2:
        return 0.0, None, None
    t = g[dr:dr + nr * k, dc:dc + nc * k].reshape(nr, k, nc, k).transpose(0, 2, 1, 3).reshape(nr, nc, k * k)
    uni = (t == t[:, :, :1]).all(axis=2)
    return float(uni.mean()), t[:, :, 0], uni


def texte_plateau(grille):
    """Le plateau pour un modele qui ne voit pas d'image : une case par tuile quand le jeu est dessine en tuiles de
    k x k (k de 8 a 2, >= 90 % de tuiles unies), sinon une case sur deux (32 x 32). Un chiffre hexadecimal par case
    ('?' = tuile mixte), avec la correspondance vers les vraies coordonnees."""
    g = np.asarray(grille, dtype=np.int64) % 16
    choix = None
    for k in (8, 6, 5, 4, 3, 2):
        essais = [(_uniformes(g, k, dr, dc), dr, dc) for dr in range(k) for dc in range(k)]
        (p, red, uni), dr, dc = max(essais, key=lambda e: e[0][0])
        if red is not None and p >= 0.9:
            choix = (k, dr, dc, red, uni)
            break
    if choix is None:                                  # dessine case par case : une case sur deux
        k, dr, dc = 2, 0, 0
        red = g[::2, ::2]
        uni = np.ones(red.shape, dtype=bool)
        tete = "BOARD (text, every 2nd cell; cell (i, j) = row 2*i, col 2*j):"
    else:
        k, dr, dc, red, uni = choix
        tete = ("BOARD (text, one character per %dx%d tile; tile (i, j) covers rows %d+%d*i.., cols %d+%d*j..; "
                "'?' = mixed tile):" % (k, k, dr, k, dc, k))
    nr, nc = red.shape
    lignes = [tete, "     " + "".join(str((j // 10) % 10) for j in range(nc)),
              "     " + "".join(str(j % 10) for j in range(nc))]
    for i in range(nr):
        lignes.append("%3d  " % i + "".join(HEX[int(red[i, j])] if uni[i, j] else "?" for j in range(nc)))
    return chr(10).join(lignes)
