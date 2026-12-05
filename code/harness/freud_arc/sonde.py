# -*- coding: utf-8 -*-
"""
LA SONDE — LA TAXONOMIE DES 25 JEUX PAR LE CALCUL, PAS PAR DES AGENTS

POURQUOI : faire analyser les 25 jeux par des agents IA consomme le quota de
session (11/10 : analyse arretee sur l'avertissement de l'utilisateur). Un
script qui JOUE chaque jeu et mesure ce qui se passe ne coute que du processeur,
et rend un tableau compact qu'on lit en quelques lignes.

CE QU'ELLE MESURE, PAR JEU (hors mode competition : c'est de l'ANALYSE, on a le
droit de remettre la partie a zero autant qu'on veut)
  - actions disponibles, couleur de fond, nombre d'objets ;
  - pour chaque action simple, jouee 3 fois depuis le debut : cases changees,
    et si UN objet se deplace -> l'AVATAR et son deplacement (dl, dc) ;
  - pour le clic : chaque objet (au plus 40) clique une fois depuis le debut :
    combien changent quelque chose, combien franchissent le niveau ;
  - l'INTERFACE : cases qui changent a plus de 70 % des pas d'une marche au
    hasard (compteurs, jauges) ;
  - la fin de partie : pas avant GAME_OVER en marche au hasard (si < 400).

    python -m freud_arc.sonde            (-> resultats/sonde.json + tableau)
"""

import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

from . import perception as P
from .banc import DOSSIER_JEUX


def _arcade():
    import logging
    logging.disable(logging.INFO)
    from arc_agi import Arcade, OperationMode
    return Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)


def _pas(env, a, data=None):
    from arcengine.enums import GameAction
    return env.step(a, data=data) if a is GameAction.ACTION6 else env.step(a)


def sonde_jeu(game_id):
    from arcengine.enums import GameAction, GameState
    arc = _arcade()
    info = next(e for e in arc.get_environments() if e.game_id == game_id)
    nom = game_id.split("-")[0]
    env = arc.make(nom)
    f0 = env.reset()
    g0 = P.grille(f0)
    fond = P.couleur_de_fond(g0)
    obs0 = P.objets(g0, fond)
    acts = [GameAction.from_id(int(a)) for a in (f0.available_actions or [])]
    out = dict(jeu=game_id, actions=[a.name for a in acts], fond=fond, objets=len(obs0),
               couleurs=sorted({o["couleur"] for o in obs0}), baseline=list(info.baseline_actions or []))

    # 1. actions simples : effet et avatar
    effets = {}
    for a in acts:
        if a is GameAction.ACTION6:
            continue
        f = env.reset()
        g = P.grille(f)
        chg, depl, niveau = [], [], 0
        for _ in range(3):
            f2 = _pas(env, a)
            g2 = P.grille(f2)
            m, n = P.difference(g, g2)
            chg.append(n)
            # un objet qui se deplace : les cases quittees et atteintes ont la meme couleur
            if 0 < n < 400:
                cols = set(np.unique(g2[m]).tolist()) | set(np.unique(g[m]).tolist())
                cols.discard(fond)
                for c in cols:
                    avant = np.argwhere(g == c)
                    apres = np.argwhere(g2 == c)
                    if len(avant) and len(avant) == len(apres) and len(avant) < 200:
                        d = apres.mean(axis=0) - avant.mean(axis=0)
                        if np.abs(d).max() >= 0.5:
                            depl.append((int(c), round(float(d[0]), 1), round(float(d[1]), 1)))
            niveau = max(niveau, f2.levels_completed or 0)
            g = g2
            if f2.state is GameState.GAME_OVER:
                break
        effets[a.name] = dict(cases_changees=chg, deplacements=depl[:4], niveau=niveau)
    out["effets"] = effets

    # 2. le clic : chaque objet une fois, depuis le debut
    if GameAction.ACTION6 in acts:
        cibles = sorted(obs0, key=lambda o: o["taille"])[:40]
        reagit, franchit = 0, 0
        for o in cibles:
            f = env.reset()
            g = P.grille(f)
            l, c = o["centre"]
            f2 = _pas(env, GameAction.ACTION6, {"x": int(c), "y": int(l)})
            _, n = P.difference(g, P.grille(f2))
            reagit += int(n > 0)
            franchit += int((f2.levels_completed or 0) > 0)
        out["clic"] = dict(objets_essayes=len(cibles), reagissent=reagit, franchissent=franchit)

    # 3. interface et fin de partie : marche au hasard
    rng = random.Random(7)
    f = env.reset()
    g = P.grille(f)
    freq = np.zeros(g.shape, dtype=float)
    n_pas, fin = 0, None
    for i in range(400):
        a = rng.choice(acts)
        data = None
        if a is GameAction.ACTION6:
            obs = P.objets(g, fond, taille_max=400) or [dict(centre=(32, 32))]
            l, c = rng.choice(obs)["centre"]
            data = {"x": int(c), "y": int(l)}
        f2 = _pas(env, a, data)
        g2 = P.grille(f2)
        if g2.shape == freq.shape:
            freq += (g2 != g)
        n_pas += 1
        g = g2
        if f2.state is GameState.GAME_OVER:
            fin = i + 1
            break
    freq /= max(n_pas, 1)
    hud = np.argwhere(freq > 0.7)
    out["interface"] = dict(cases=int(len(hud)),
                            lignes=sorted(set(hud[:, 0].tolist()))[:8] if len(hud) else [],
                            colonnes=sorted(set(hud[:, 1].tolist()))[:8] if len(hud) else [])
    out["game_over_au_hasard"] = fin
    return out


def main():
    arc = _arcade()
    ids = sorted(e.game_id for e in arc.get_environments())
    with mp.Pool(2) as pool:
        res = pool.map(sonde_jeu, ids)
    os.makedirs("resultats", exist_ok=True)
    with open(os.path.join("resultats", "sonde.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for r in res:
        av = {k: v["deplacements"][:1] for k, v in r["effets"].items() if v["deplacements"]}
        nul = [k for k, v in r["effets"].items() if sum(v["cases_changees"]) == 0]
        print("%s | %-55s | obj %3d | avatar %s | sans effet %s | clic %s | interface %d cases | GO %s | base N1 %s"
              % (r["jeu"][:4], ",".join(a.replace("ACTION", "A") for a in r["actions"]), r["objets"],
                 av if av else "-", nul or "-",
                 ("%d/%d reagissent, %d franchissent" % (r["clic"]["reagissent"], r["clic"]["objets_essayes"],
                                                          r["clic"]["franchissent"])) if "clic" in r else "-",
                 r["interface"]["cases"], r["game_over_au_hasard"], r["baseline"][:1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
