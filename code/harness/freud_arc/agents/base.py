# -*- coding: utf-8 -*-
"""
L'INTERFACE D'UN AGENT — LA MEME POUR TOUS, POUR QUE LE BANC LES COMPARE

Le banc appelle, dans l'ordre :
    debut_jeu(info, frame)            une fois, apres le RESET initial
    choisit(frame) -> (action, data)  a chaque pas ; data = {'x','y'} pour ACTION6
    observe(avant, action, data, apres)  apres chaque pas : c'est la qu'un agent
                                         APPREND (modele du monde, graphe d'etats)

Convention des actions : `GameAction` du moteur (RESET, ACTION1..ACTION7).
Un agent ne fait JAMAIS de reset de partie : seulement des RESET de niveau
apres GAME_OVER — c'est la regle du mode competition (un seul `make` par jeu,
« only Level Resets are permitted »). Le banc local la respecte pour que les
scores locaux se lisent comme ceux de Kaggle.
"""

from arcengine.enums import GameAction, GameState


class Agent:
    nom = "base"

    def __init__(self, graine=0):
        self.graine = graine

    def debut_jeu(self, info, frame):
        self.info = info

    def choisit(self, frame):
        raise NotImplementedError

    def observe(self, avant, action, data, apres):
        pass


def actions_disponibles(frame):
    """Les actions que CE jeu accepte (le moteur les annonce), hors RESET."""
    # `GameAction(1)` LEVE une erreur : les valeurs de l'enum ne sont pas les
    # entiers affiches. La conversion officielle est `from_id`. (Premier banc du
    # 11/10 : l'erreur etait avalee, les agents ne jouaient QU'ACTION1 — leur
    # 0 % ne prouvait rien.) Une action inconnue leve desormais : pas de repli muet.
    out = []
    for v in (getattr(frame, "available_actions", None) or []):
        a = GameAction.from_id(int(v))
        if a is not GameAction.RESET:
            out.append(a)
    return out


def doit_reset(frame):
    """GAME_OVER (ou partie pas commencee) : la seule issue est un RESET de niveau."""
    return frame is None or frame.state in (GameState.GAME_OVER, GameState.NOT_PLAYED)
