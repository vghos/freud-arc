# -*- coding: utf-8 -*-
"""
PERCEPTION — CE QUE L'AGENT VOIT D'UNE IMAGE

Une image d'ARC-AGI-3 est une grille d'au plus 64 x 64 cases, chaque case un
entier de 0 a 15 (une couleur). L'objet `frame` du moteur en porte une LISTE
(plusieurs grilles quand une action declenche une animation) : seule la
DERNIERE decrit l'etat ou l'agent decide.

Trois outils, et rien de plus a ce stade :
  - une EMPREINTE de l'etat (identifier un etat deja vu : c'est la memoire de
    l'explorateur, comme le hachage d'etat de Go-Explore) ;
  - les OBJETS : composantes connexes d'une meme couleur, hors fond. C'est le
    premier prior de l'humain (« objectness ») et c'est ce qui rend le clic
    (ACTION6) jouable : 4 096 cases a cliquer, mais seulement quelques dizaines
    d'objets distincts ;
  - la DIFFERENCE entre deux images : ce qu'une action a change. Une action qui
    ne change rien est, dans cet etat, une action perdue — et chaque action
    perdue coute au score comme un frais (score par niveau au CARRE).
"""

import hashlib

import numpy as np


def grille(frame):
    """La derniere grille de l'image, en tableau numpy (H, W) d'entiers."""
    g = getattr(frame, "frame", None)
    if g is None or len(g) == 0:
        return np.zeros((1, 1), dtype=np.int8)
    return np.asarray(g[-1], dtype=np.int8)


def empreinte(g, niveau=0):
    """Identifiant d'etat : contenu de la grille + niveau en cours.
    Le niveau entre dans la cle : deux niveaux peuvent partager une image."""
    h = hashlib.blake2b(g.tobytes(), digest_size=12)
    h.update(bytes([niveau % 256]))
    return h.hexdigest()


def couleur_de_fond(g):
    """La couleur la plus frequente : en pratique, le fond."""
    valeurs, comptes = np.unique(g, return_counts=True)
    return int(valeurs[np.argmax(comptes)])


def objets(g, fond=None, taille_max=None):
    """Composantes connexes (4-voisinage) de chaque couleur, hors fond.

    Rend une liste de dicts {couleur, taille, cases (N, 2) en (ligne, col),
    centre (ligne, col) entier, boite (l0, c0, l1, c1)}. `taille_max` ecarte
    les tres grosses composantes (murs, cadres) quand on cherche des cibles de
    clic : cliquer un mur coute une action et n'apprend presque rien.
    """
    if fond is None:
        fond = couleur_de_fond(g)
    h, w = g.shape
    vu = np.zeros((h, w), dtype=bool)
    out = []
    for l in range(h):
        for c in range(w):
            if vu[l, c] or g[l, c] == fond:
                continue
            col = g[l, c]
            pile = [(l, c)]
            vu[l, c] = True
            cases = []
            while pile:
                a, b = pile.pop()
                cases.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and not vu[x, y] and g[x, y] == col:
                        vu[x, y] = True
                        pile.append((x, y))
            cases = np.asarray(cases)
            if taille_max is not None and len(cases) > taille_max:
                continue
            l0, c0 = cases.min(axis=0)
            l1, c1 = cases.max(axis=0)
            # centre = la case de l'objet la plus proche du barycentre (toujours SUR l'objet)
            bary = cases.mean(axis=0)
            centre = cases[np.argmin(((cases - bary) ** 2).sum(axis=1))]
            out.append(dict(couleur=int(col), taille=int(len(cases)), cases=cases,
                            centre=(int(centre[0]), int(centre[1])),
                            boite=(int(l0), int(c0), int(l1), int(c1))))
    return out


def difference(g0, g1):
    """Masque des cases changees et leur nombre (formes differentes = tout change)."""
    if g0.shape != g1.shape:
        return np.ones(g1.shape, dtype=bool), int(g1.size)
    m = g0 != g1
    return m, int(m.sum())
