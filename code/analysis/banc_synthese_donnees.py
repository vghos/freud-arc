# -*- coding: utf-8 -*-
"""DONNEES DU BANC DE SYNTHESE DE REGLES (levier 4 de la relecture « Intelligence fluide », 14/10/2026)

Question du banc (sur GPU, a partir du 17/10) : donne l'historique d'un niveau (transitions plateau -> action ->
plateau), notre modele ecrit-il un predicteur predict(grille, action, ligne, colonne) qui REJOUE EXACTEMENT des
transitions qu'il n'a pas vues ? C'est la piece manquante de la boucle « le modele propose, le CPU verifie » : AWS
mesure 6,8-8,4 % pour un modele ouvert en agent de code, et un modele du monde en texte a nui chez Franzen. On decide
sur ce banc, hors partie, avant de construire la boucle.

Ici, sans GPU : les transitions, produites par le VRAI moteur (actions valides tirees au hasard, graine fixe, remise a
zero du niveau a chaque GAME OVER), niveau 1 des 25 jeux publics. Par jeu : HISTORIQUE (ce que le modele verra) et
RETENUES (le juge), separees par un tirage fixe AVANT tout essai. Les grilles sont stockees en entiers 8 bits.

    python analyse/banc_synthese_donnees.py [--transitions 60] [--retenues 0.33] [--sortie resultats/banc_synthese]
"""
import argparse
import json
import logging
import os
import random

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JEUX = os.path.join(RACINE, "data", "competition", "environment_files")


def transitions_jeu(arc, info, n, graine):
    from arcengine import ActionInput
    env = arc.make(info.game_id)
    fr = env.reset()
    game = env._game
    rnd = random.Random(graine)
    g = np.asarray(fr.frame[-1], dtype=np.uint8)
    out = []
    morts = 0
    essais = 0
    while len(out) < n and essais < 20 * n:
        essais += 1
        va = game._get_valid_actions()
        if not va:
            break
        a = rnd.choice(va)
        data = dict(a.data or {})
        fr = game.perform_action(ActionInput(id=a.id, data=data), raw=True)
        if game._current_level_index > 0 or game._state.name == "WIN":
            # niveau franchi par hasard : on garde la transition (le plateau d'arrivee est celui du niveau suivant)
            # puis on revient au depart du niveau 1 pour rester sur la meme mecanique
            out.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1),
                        np.asarray(fr.frame[-1], dtype=np.uint8), "niveau_franchi"))
            env = arc.make(info.game_id)
            fr = env.reset()
            game = env._game
            g = np.asarray(fr.frame[-1], dtype=np.uint8)
            continue
        g1 = np.asarray(fr.frame[-1], dtype=np.uint8) if fr.frame else g
        out.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1), g1,
                    "game_over" if game._state.name == "GAME_OVER" else ""))
        if game._state.name == "GAME_OVER":
            morts += 1
            game.level_reset()
            fr = game.perform_action(ActionInput(id=0, data={}), raw=True) if game._state.name == "GAME_OVER" else fr
            g = np.asarray(fr.frame[-1], dtype=np.uint8) if fr is not None and fr.frame else g1
        else:
            g = g1
    return out, morts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", type=int, default=60)
    ap.add_argument("--retenues", type=float, default=0.33, help="part des transitions gardees pour le juge")
    ap.add_argument("--sortie", default=os.path.join(RACINE, "resultats", "banc_synthese"))
    a = ap.parse_args()
    logging.disable(logging.WARNING)
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=JEUX)
    os.makedirs(a.sortie, exist_ok=True)
    index = []
    for k, info in enumerate(sorted(arc.available_environments, key=lambda e: e.game_id)):
        trans, morts = transitions_jeu(arc, info, a.transitions, graine=20261014 + k)
        if not trans:
            continue
        rnd = random.Random(1000 + k)
        juge = set(rnd.sample(range(len(trans)), max(1, int(round(a.retenues * len(trans))))))
        g0 = np.stack([t[0] for t in trans])
        g1 = np.stack([t[4] if t[4].shape == t[0].shape else np.zeros_like(t[0]) for t in trans])
        act = np.array([[t[1], t[2], t[3]] for t in trans], dtype=np.int16)
        statut = np.array([t[5] for t in trans])
        retenue = np.array([i in juge for i in range(len(trans))])
        nom = info.game_id.split("-")[0]
        np.savez_compressed(os.path.join(a.sortie, nom + "_n1.npz"), g0=g0, action=act, g1=g1, statut=statut,
                            retenue=retenue)
        changees = int(sum(1 for t in trans if t[4].shape == t[0].shape and (t[4] != t[0]).any()))
        index.append(dict(jeu=nom, game_id=info.game_id, niveau=1, transitions=len(trans), retenues=int(retenue.sum()),
                          avec_effet=changees, game_over=morts,
                          actions=sorted(set(int(x) for x in act[:, 0]))))
        print("%s : %d transitions (%d retenues), %d avec effet visible, %d GAME OVER, actions %s" % (
            nom, len(trans), int(retenue.sum()), changees, morts, index[-1]["actions"]))
    json.dump(index, open(os.path.join(a.sortie, "index.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
