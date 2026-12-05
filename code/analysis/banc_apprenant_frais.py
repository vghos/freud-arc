# -*- coding: utf-8 -*-
"""JEU DE VALIDATION FRAIS POUR L'APPRENANT (17/10) : les gabarits de freud_arc/apprenant.py ont ete regles en lisant
les erreurs du banc de synthese ; leur mesure honnete se fait sur des parties JAMAIS regardees. Meme protocole que
freud_arc/banc_synthese.genere_donnees (vrai moteur, niveau 1, actions valides au hasard, remise a zero a chaque GAME
OVER, 60 transitions dont 20 retenues), autres graines ; le statut de chaque transition est garde (le compteur
d'actions de la jauge repart de zero apres un GAME OVER).

    python analyse/banc_apprenant_frais.py [graine, defaut 20261017]   -> resultats/banc_apprenant_frais/<jeu>_n1.npz
"""
import logging
import os
import random
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    graine = int(sys.argv[1]) if len(sys.argv) > 1 else 20261017
    logging.disable(logging.WARNING)
    from arc_agi import Arcade, OperationMode
    from arcengine import ActionInput
    arc = Arcade(operation_mode=OperationMode.OFFLINE,
                 environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
    sortie = os.path.join(RACINE, "resultats", "banc_apprenant_frais")
    os.makedirs(sortie, exist_ok=True)
    for k, info in enumerate(sorted(arc.available_environments, key=lambda e: e.game_id)):
        env = arc.make(info.game_id)
        fr = env.reset()
        game = env._game
        rnd = random.Random(graine + k)
        g = np.asarray(fr.frame[-1], dtype=np.uint8)
        trans = []
        essais = 0
        while len(trans) < 60 and essais < 1200:
            essais += 1
            va = game._get_valid_actions()
            if not va:
                break
            a = rnd.choice(va)
            data = dict(a.data or {})
            fr = game.perform_action(ActionInput(id=a.id, data=data), raw=True)
            if game._current_level_index > 0 or game._state.name == "WIN":
                trans.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1),
                              np.asarray(fr.frame[-1], dtype=np.uint8), "niveau_franchi"))
                env = arc.make(info.game_id)
                fr = env.reset()
                game = env._game
                g = np.asarray(fr.frame[-1], dtype=np.uint8)
                continue
            g1 = np.asarray(fr.frame[-1], dtype=np.uint8) if fr.frame else g
            fin = game._state.name == "GAME_OVER"
            trans.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1), g1, "game_over" if fin else ""))
            if fin:
                game.level_reset()
                fr = game.perform_action(ActionInput(id=0, data={}), raw=True) \
                    if game._state.name == "GAME_OVER" else fr
                g = np.asarray(fr.frame[-1], dtype=np.uint8) if fr is not None and fr.frame else g1
            else:
                g = g1
        if not trans:
            continue
        juge = set(random.Random(graine + 1000 + k).sample(range(len(trans)), 20))
        nom = info.game_id.split("-")[0]
        np.savez_compressed(os.path.join(sortie, nom + "_n1.npz"),
                            g0=np.stack([t[0] for t in trans]),
                            g1=np.stack([t[4] if t[4].shape == t[0].shape else np.zeros_like(t[0]) for t in trans]),
                            action=np.array([[t[1], t[2], t[3]] for t in trans], dtype=np.int16),
                            statut=np.array([t[5] for t in trans]),
                            retenue=np.array([i in juge for i in range(len(trans))]))
        print(nom, len(trans), "transitions,", sum(t[5] == "game_over" for t in trans), "game over")


if __name__ == "__main__":
    main()
