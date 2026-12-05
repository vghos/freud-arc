# -*- coding: utf-8 -*-
"""
AGENT AU HASARD — LE TEMOIN NUL

Il ne sert qu'a une chose : dire ce que vaut ZERO intelligence sur ce banc. Tout
agent qui ne le bat pas nettement n'a rien appris. (Meme role que le temoin
permute des bancs de trading : un resultat ne se lit que contre son temoin.)
"""

import random

from arcengine.enums import GameAction

from .base import Agent, actions_disponibles, doit_reset


class AgentHasard(Agent):
    nom = "hasard"

    def debut_jeu(self, info, frame):
        super().debut_jeu(info, frame)
        self.rng = random.Random(self.graine)

    def choisit(self, frame):
        if doit_reset(frame):
            return GameAction.RESET, None
        actions = actions_disponibles(frame) or [GameAction.ACTION1]
        a = self.rng.choice(actions)
        if a is GameAction.ACTION6:
            return a, {"x": self.rng.randint(0, 63), "y": self.rng.randint(0, 63)}
        return a, None
