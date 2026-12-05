# -*- coding: utf-8 -*-
"""ORACLE DE PLANIFICATION : LE VRAI MOTEUR COMME MODELE DU MONDE PARFAIT, UN PARCOURS EN LARGEUR SUR CPU (14/10/2026)

Relecture « Intelligence fluide », levier 3 : « Si le BFS reussit, le goulot est la synthese du modele ; sinon, c'est
la recherche ou la definition du but. » Le rapport proposait d'ecrire a la main le modele de quelques jeux ; on fait
mieux : le MOTEUR lui-meme sert de modele (exact), ses actions valides (_get_valid_actions : les fleches, et pour un
jeu a clics les cases cliquables) d'actions, et le franchissement du niveau de test de but. C'est un PLAFOND : aucun
agent n'a ces informations. Il dit si, avec un modele juste et un but connu, une recherche naive sur CPU suffit.

Methode (sans copie d'etat : level_reset() puis rejeu du chemin redonne exactement l'etat, verifie sur 8 jeux) :
  - parcours en largeur niveau par niveau, etats deja vus reconnus par le plateau dont on masque la JAUGE (les cases
    qui changent a chaque action, contre un bord), plus l'etat cache que le jeu declare ;
  - budget par niveau (etats et secondes) ; un niveau resolu donne le depart du suivant ;
  - par niveau : resolu ou non, actions de la solution trouvee (la plus courte), actions humaines, etats explores.

    python analyse/oracle_bfs.py [--jeux ls20,ft09] [--etats 3000] [--secondes 120] [--fils 3] [--sortie oracle.json]
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JEUX = os.path.join(RACINE, "data", "competition", "environment_files")


def _grille(fr):
    return np.asarray(fr.frame[-1], dtype=np.int16) if fr is not None and fr.frame else None


def _joue(game, a):
    from arcengine import ActionInput
    return game.perform_action(ActionInput(id=a[0], data=dict(a[1]) if a[1] else {}), raw=True)


def _rejoue(game, chemin):
    game.level_reset()
    fr = None
    for a in chemin:
        fr = _joue(game, a)
    return fr


def _actions(game):
    """Les actions valides, en tuples hashables (id, ((cle, valeur), ...))."""
    out = []
    for a in game._get_valid_actions():
        out.append((a.id, tuple(sorted((a.data or {}).items()))))
    return out


def _composante(g, r, c, plafond=400):
    """Boite (r0, c0, r1, c1) de la composante 4-connexe de meme couleur contenant (r, c), ou None si trop grande."""
    h, w = g.shape
    v, vus, pile = g[r, c], {(r, c)}, [(r, c)]
    while pile:
        a, b = pile.pop()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if 0 <= x < h and 0 <= y < w and (x, y) not in vus and g[x, y] == v:
                vus.add((x, y))
                pile.append((x, y))
                if len(vus) > plafond:
                    return None
    rr = [p[0] for p in vus]
    cc = [p[1] for p in vus]
    return min(rr), min(cc), max(rr), max(cc)


def _masque_jauge(game, grille0, chemin0):
    """La JAUGE : les cases qui changent pour TOUTE action depuis le depart du niveau et touchent un bord ; on masque
    la boite de la barre qui les porte (composante de meme couleur), pas des lignes entieres : celles-ci cachaient
    aussi les panneaux du bord (l'objet porte, par exemple) et confondaient des etats differents (ls20 n2, tu93 n3)."""
    changees = None
    for a in _actions(game)[:12]:
        _rejoue(game, chemin0)
        fr = _joue(game, a)
        g = _grille(fr)
        if g is None or grille0 is None or g.shape != grille0.shape:
            continue
        d = g != grille0
        changees = d if changees is None else (changees & d)
    masque = np.zeros_like(grille0, dtype=bool) if grille0 is not None else None
    if changees is None or masque is None or not changees.any():
        return masque
    h, w = grille0.shape
    for r, c in zip(*np.nonzero(changees)):
        if not (r <= 4 or r >= h - 5 or c <= 4 or c >= w - 5):
            continue
        boite = _composante(grille0, int(r), int(c))
        if boite is None:
            masque[r, c] = True
        else:
            r0, c0, r1, c1 = boite
            masque[r0:r1 + 1, c0:c1 + 1] = True
    return masque


_IGNORES = {"_action_count", "_full_reset", "_action", "_action_complete", "_step_counter_ui"}


def _signature(game):
    """L'etat INTERNE du jeu (oracle : information privilegiee) : attributs simples du jeu, puis chaque objet du niveau
    (position, couche, orientation, echelle, pixels). sc25 change un drapeau cache a chaque action sans rien changer a
    l'ecran : un oracle perceptif y confond tous les etats."""
    sig = {}
    for k, v in vars(game).items():
        if k in _IGNORES:
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            sig[("a", k)] = v
        elif isinstance(v, (list, tuple)) and len(v) <= 200 and all(isinstance(x, (int, float, str, bool)) for x in v):
            sig[("a", k)] = tuple(v)
    try:
        for i, sp in enumerate(game.current_level._sprites):
            px = np.asarray(sp.pixels) if getattr(sp, "pixels", None) is not None else np.zeros(1)
            sig[("s", i, sp._name)] = (sp._x, sp._y, sp._layer, sp.rotation, sp._mirror_ud, sp._mirror_lr, sp._scale,
                                       hashlib.blake2b(px.tobytes(), digest_size=8).digest())
    except Exception:
        pass
    return sig


def _compteurs(game, chemin0):
    """Les elements de la signature qui changent a CHAQUE pas (deux pas de suite, pour toute action testee) : des
    compteurs, des jauges -> exclus de l'identite d'un etat. Un drapeau qui bascule une fois (sc25) n'en est pas un."""
    change = None
    for a in _actions(game)[:8]:
        _rejoue(game, chemin0)
        s0 = _signature(game)
        _joue(game, a)
        s1 = _signature(game)
        if game._state.name != "NOT_FINISHED":
            continue
        _joue(game, a)
        s2 = _signature(game)
        d = {k for k in set(s0) | set(s1) | set(s2) if s0.get(k) != s1.get(k) and s1.get(k) != s2.get(k)}
        change = d if change is None else (change & d)
    return change or set()


def _cle(game, g, masque, exclus=frozenset()):
    m = g.copy()
    if masque is not None and masque.shape == m.shape:
        m[masque] = -1
    try:
        cache = np.asarray(game._get_hidden_state()).tobytes()
    except Exception:
        cache = b""
    interne = repr(sorted((repr(k), repr(v)) for k, v in _signature(game).items() if k not in exclus)).encode()
    return hashlib.blake2b(m.tobytes() + cache + interne, digest_size=16).digest()


def bfs_niveau(game, budget_etats, budget_s, g0):
    """Plus court chemin qui franchit le niveau courant ; g0 = le plateau de depart du niveau (celui que le jeu a
    montre en y entrant)."""
    niv0 = game._current_level_index
    masque = _masque_jauge(game, g0, [])
    exclus = frozenset(_compteurs(game, []))
    _rejoue(game, [])
    vus = {_cle(game, g0, masque, exclus)}
    _rejoue(game, [])
    file = deque([([], _actions(game))])                  # (chemin, actions valides a ce noeud) : un rejeu de moins
    t0 = time.time()
    etats = 0
    while file:
        if etats >= budget_etats or time.time() - t0 > budget_s:
            return None, etats, "budget"
        chemin, actions = file.popleft()
        etats += 1
        for a in actions:
            _rejoue(game, chemin)
            fr = _joue(game, a)
            if game._current_level_index > niv0 or game._state.name == "WIN":
                return chemin + [a], etats, "resolu"
            if game._state.name == "GAME_OVER":
                continue
            g = _grille(fr)
            if g is None:
                continue
            k = _cle(game, g, masque, exclus)
            if k in vus:
                continue
            vus.add(k)
            file.append((chemin + [a], _actions(game)))
    return None, etats, "epuise"


def oracle_jeu(args):
    jeu, budget_etats, budget_s = args
    logging.disable(logging.WARNING)
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=JEUX)
    info = next(e for e in arc.available_environments if e.game_id.startswith(jeu))
    env = arc.make(info.game_id)
    g0 = _grille(env.reset())
    game = env._game
    humain = list(info.baseline_actions or [])
    niveaux = []
    t_jeu = time.time()
    for L in range(len(humain)):
        t = time.time()
        chemin, etats, raison = bfs_niveau(game, budget_etats, budget_s, g0)
        niveaux.append(dict(niveau=L + 1, resolu=chemin is not None, actions=len(chemin) if chemin else None,
                            humain=humain[L], etats=etats, secondes=round(time.time() - t, 1), raison=raison))
        if chemin is None:
            break
        fr = _rejoue(game, chemin)                         # franchit le niveau : depart du suivant
        g0 = _grille(fr)
        if game._state.name == "WIN":
            break
    return dict(jeu=jeu, niveaux_total=len(humain), niveaux=niveaux, secondes=round(time.time() - t_jeu, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeux", default="", help="prefixes separes par des virgules (defaut : les 25 jeux publics)")
    ap.add_argument("--etats", type=int, default=3000, help="etats explores au plus par niveau")
    ap.add_argument("--secondes", type=float, default=120.0, help="secondes au plus par niveau")
    ap.add_argument("--fils", type=int, default=3)
    ap.add_argument("--sortie", default="")
    a = ap.parse_args()
    jeux = [j for j in a.jeux.split(",") if j] or sorted(os.listdir(JEUX))
    with Pool(a.fils) as p:
        res = p.map(oracle_jeu, [(j, a.etats, a.secondes) for j in jeux])
    for r in res:
        print("%s (%d niveaux) : %s" % (r["jeu"], r["niveaux_total"], " | ".join(
            "n%d %s" % (n["niveau"], ("%d act. (humain %d), %d etats, %.0f s" % (n["actions"], n["humain"], n["etats"],
                                                                                   n["secondes"]))
                         if n["resolu"] else "NON (%s, %d etats, %.0f s)" % (n["raison"], n["etats"], n["secondes"]))
            for n in r["niveaux"])))
    if a.sortie:
        json.dump(res, open(a.sortie, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
