# -*- coding: utf-8 -*-
"""
DESCRIPTION — CE QUE LE RAISONNEUR LIT D'UNE IMAGE ET D'UNE TRANSITION

POURQUOI UN TEXTE COMPACT, ET PAS LA GRILLE BRUTE
--------------------------------------------------
Une grille de 64 x 64 en chiffres, c'est ~4 000 jetons : le tokeniseur de Qwen
coupe chaque chiffre a part. Avec l'historique, une invite deborderait en
quelques tours, et chaque jeton coute du temps, donc des jeux joues en moins
(9 h pour ~110 jeux). Le code sait trouver les objets, leurs couleurs, leurs
boites et ce qui a bouge : c'est son travail, pas celui du raisonneur.
Le raisonneur recoit donc :
  1. un EN-TETE : niveau, actions depensees, actions disponibles ;
  2. une MINI-CARTE 32 x 32 (cases de 2 x 2, couleur dominante hors fond) : la
     disposition d'ensemble en ~400 jetons ;
  3. la LISTE DES OBJETS, numerotes O1, O2... : couleur, taille, boite, centre.
     Les numeros ne valent que pour CETTE image : une macro qui les cite est
     resolue sur cette image, tout de suite ;
  4. la TRANSITION : ce que la derniere action a change — objets deplaces (et de
     combien), apparus, disparus, nombre de cases changees, niveau franchi ou
     partie perdue. C'est la matiere des hypotheses : on ne devine pas une
     regle, on la lit dans les effets.
"""

import numpy as np

from .. import perception as P

HEX = "0123456789abcdef"
MAX_OBJETS = 40


def mini_carte(g, fond, pas=2):
    """Grille reduite : chaque bloc pas x pas -> couleur dominante HORS fond, '.' si vide."""
    h, w = g.shape
    lignes = []
    for l in range(0, h, pas):
        rangee = []
        for c in range(0, w, pas):
            bloc = g[l:l + pas, c:c + pas].ravel()
            bloc = bloc[bloc != fond]
            if bloc.size == 0:
                rangee.append(".")
            else:
                v, n = np.unique(bloc, return_counts=True)
                rangee.append(HEX[int(v[np.argmax(n)]) % 16])
        lignes.append("".join(rangee))
    return chr(10).join(lignes)


def liste_objets(g, fond):
    """Objets hors fond, les plus petits d'abord (les cibles sont rarement les murs)."""
    obs = P.objets(g, fond)
    obs.sort(key=lambda o: (o["taille"], o["boite"]))
    return obs[:MAX_OBJETS], max(0, len(obs) - MAX_OBJETS)


def decrit_objets(obs, reste):
    lignes = []
    for i, o in enumerate(obs, 1):
        l0, c0, l1, c1 = o["boite"]
        lignes.append("O%d color=%s size=%d box=(r%d-%d, c%d-%d) center=(r%d, c%d)"
                      % (i, HEX[o["couleur"] % 16], o["taille"], l0, l1, c0, c1, o["centre"][0], o["centre"][1]))
    if reste:
        lignes.append("(+%d larger objects not listed: walls, frames, floors)" % reste)
    return chr(10).join(lignes)


def _correspondances(obs0, obs1):
    """Associe chaque objet d'avant a un objet d'apres de meme couleur et meme taille
    (le plus proche). Rend (deplaces, apparus, disparus)."""
    libres = list(range(len(obs1)))
    deplaces, disparus = [], []
    for a in obs0:
        cand = [j for j in libres if obs1[j]["couleur"] == a["couleur"] and obs1[j]["taille"] == a["taille"]]
        if not cand:
            disparus.append(a)
            continue
        j = min(cand, key=lambda k: abs(obs1[k]["centre"][0] - a["centre"][0]) + abs(obs1[k]["centre"][1] - a["centre"][1]))
        libres.remove(j)
        b = obs1[j]
        d = (b["boite"][0] - a["boite"][0], b["boite"][1] - a["boite"][1])
        if d != (0, 0):
            deplaces.append((a, b, d))
    apparus = [obs1[j] for j in libres]
    return deplaces, apparus, disparus


def decrit_transition(g0, g1, action_txt, niveau0, niveau1, etat1):
    """Ce que l'action a change, en clair. Rend (texte, nombre de cases changees)."""
    if niveau1 > niveau0:
        return "After %s: LEVEL COMPLETED (now level %d). The board was replaced." % (action_txt, niveau1 + 1), -1
    if etat1 == "GAME_OVER":
        return "After %s: GAME OVER (the level must be reset)." % action_txt, -1
    m, n = P.difference(g0, g1)
    if n == 0:
        return "After %s: NOTHING changed (a wasted action in this state)." % action_txt, 0
    fond = P.couleur_de_fond(g1)
    o0, _ = liste_objets(g0, fond)
    o1, _ = liste_objets(g1, fond)
    dep, app, dis = _correspondances(o0, o1)
    morceaux = ["After %s: %d cells changed." % (action_txt, n)]
    for a, b, (dl, dc) in dep[:8]:
        morceaux.append("moved: color=%s size=%d from (r%d,c%d) to (r%d,c%d) [dr=%+d, dc=%+d]"
                        % (HEX[a["couleur"] % 16], a["taille"], a["boite"][0], a["boite"][1],
                           b["boite"][0], b["boite"][1], dl, dc))
    for b in app[:6]:
        morceaux.append("appeared: color=%s size=%d at (r%d,c%d)" % (HEX[b["couleur"] % 16], b["taille"], b["boite"][0], b["boite"][1]))
    for a in dis[:6]:
        morceaux.append("disappeared: color=%s size=%d from (r%d,c%d)" % (HEX[a["couleur"] % 16], a["taille"], a["boite"][0], a["boite"][1]))
    rows, cols = np.nonzero(m)
    morceaux.append("changed region: rows %d-%d, cols %d-%d" % (rows.min(), rows.max(), cols.min(), cols.max()))
    return chr(10).join(morceaux), n


def decrit_etat(g, niveau, actions_dispo, actions_niveau, etat_jeu):
    """L'etat complet : en-tete, mini-carte, objets. Rend (texte, objets numerotes)."""
    fond = P.couleur_de_fond(g)
    obs, reste = liste_objets(g, fond)
    entete = ("Level %d | actions spent on this level: %d | state: %s | available actions: %s | grid %dx%d, background color %s"
              % (niveau + 1, actions_niveau, etat_jeu, ", ".join(actions_dispo), g.shape[0], g.shape[1], HEX[fond % 16]))
    texte = (entete + chr(10) + chr(10) + "MAP (each char = 2x2 cells, '.' = background, rows top->bottom):" + chr(10)
             + mini_carte(g, fond) + chr(10) + chr(10) + "OBJECTS (ids valid for this frame only):" + chr(10)
             + decrit_objets(obs, reste))
    return texte, obs
