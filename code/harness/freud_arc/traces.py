# -*- coding: utf-8 -*-
"""
TRACES — DES TRANSITIONS REELLES, POUR MESURER UN MODELE AVANT DE LUI CONFIER UN AGENT

POURQUOI (relectures externes du 12/10/2026, Kimi et GPT) : « ne choisissez pas le
modele, mesurez-le ». La competence dont depend l'agent v3 est precise : a partir de
transitions observees, ECRIRE une fonction Python qui predit l'image suivante, puis la
REPARER quand on lui montre ses erreurs. On fige donc des traces reelles des jeux de
DEVELOPPEMENT (jamais ceux de controle), jouees par notre explorateur, et chaque
modele candidat est juge sur les memes.

FORMAT (un fichier JSON par jeu)
  images : liste de grilles, chacune une liste de lignes en hexadecimal (« 0a3f... ») ;
  pas    : [{"i0", "action", "x", "y", "i1", "niveau0", "niveau1", "etat1"}] ;
           i0 / i1 sont des indices dans `images` (l'image d'apres est l'image d'avant
           du pas suivant, on ne la stocke qu'une fois).

    python -m freud_arc.traces --actions 120 --sortie kaggle/traces
"""

import argparse
import json
import logging
import os
import sys

from .agents.explorateur import AgentExplorateur
from .banc import DOSSIER_JEUX
from . import perception as P

HEX = "0123456789abcdef"


def en_texte(g):
    return ["".join(HEX[int(v) % 16] for v in ligne) for ligne in g]


def trace_un_jeu(arc, game_id, actions, graine=1):
    from arcengine.enums import GameAction
    info = next(e for e in arc.get_environments() if e.game_id == game_id)
    env = arc.make(game_id.split("-")[0])
    frame = env.reset()
    agent = AgentExplorateur(graine)
    agent.debut_jeu(info, frame)
    images, pas = [en_texte(P.grille(frame))], []
    for _ in range(actions):
        action, data = agent.choisit(frame)
        apres = env.step(action, data=data) if data else env.step(action)
        if apres is None:
            break
        agent.observe(frame, action, data, apres)
        images.append(en_texte(P.grille(apres)))
        if action is not GameAction.RESET:
            pas.append(dict(i0=len(images) - 2, action=action.name,
                            x=(data or {}).get("x"), y=(data or {}).get("y"), i1=len(images) - 1,
                            niveau0=frame.levels_completed or 0, niveau1=apres.levels_completed or 0,
                            etat1=apres.state.name))
        frame = apres
    return dict(jeu=game_id, actions_disponibles=[GameAction.from_id(int(a)).name for a in (frame.available_actions or [])],
                images=images, pas=pas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", type=int, default=120)
    ap.add_argument("--sortie", default=os.path.join("kaggle", "traces"))
    a = ap.parse_args()
    logging.disable(logging.INFO)
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)
    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dev = json.load(open(os.path.join(racine, "jeux_partage.json"), encoding="utf-8"))["developpement"]
    ids = sorted(e.game_id for e in arc.get_environments() if e.game_id.split("-")[0] in dev)
    os.makedirs(a.sortie, exist_ok=True)
    for gid in ids:
        t = trace_un_jeu(arc, gid, a.actions)
        json.dump(t, open(os.path.join(a.sortie, gid + ".json"), "w", encoding="utf-8"))
        changes = sum(1 for p in t["pas"] if t["images"][p["i0"]] != t["images"][p["i1"]])
        print("%-14s %3d pas, %3d qui changent l'image, niveaux %d" % (gid, len(t["pas"]), changes,
                                                                     max([p["niveau1"] for p in t["pas"]] or [0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
