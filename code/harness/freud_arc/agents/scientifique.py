# -*- coding: utf-8 -*-
"""
AGENT « SCIENTIFIQUE » — LE RAISONNEUR PROPOSE, LE CODE EXECUTE, LA MESURE TRANCHE

LA BOUCLE (une par jeu)
  1. le code DECRIT l'etat (raisonneur/description.py) : mini-carte, objets
     numerotes, et ce que la derniere action a change ;
  2. le RAISONNEUR (LLM) repond en JSON : regles qu'il croit vraies, but,
     PREDICTION de l'effet de son plan, et un plan court (gestes ou macros) ;
  3. le code EXECUTE le plan geste par geste ; les macros (aller vers un objet,
     cliquer un objet, explorer, repeter) epargnent des appels au raisonneur ;
  4. la MESURE : au tour suivant, le raisonneur relit sa prediction a cote de ce
     qui s'est vraiment passe. Une hypothese que l'effet dement doit tomber —
     c'est la discipline de nos protocoles : on ecrit avant de mesurer.

LE BUDGET, COMME DES FRAIS
  Le score d'un niveau vaut (actions humaines / actions de l'agent)^2 : chaque
  geste perdu coute. Le raisonneur a donc deux budgets par jeu : des APPELS (le
  temps du GPU, partage entre ~110 jeux) et des ACTIONS. Budget epuise, ou
  raisonneur muet : l'explorateur systematique reprend la main — il ne gagne pas
  grand-chose, mais il ne coute rien en temps de GPU.

    FREUD_LLM_URL      (defaut http://127.0.0.1:8000/v1)
    FREUD_LLM_APPELS   appels au raisonneur par jeu (defaut 60)
    FREUD_LLM_JETONS   jetons de sortie par appel (defaut 4096)
"""

import os
import random

import numpy as np
from arcengine.enums import GameAction

from .base import Agent, actions_disponibles, doit_reset
from .explorateur import AgentExplorateur
from .. import perception as P
from ..raisonneur.client import Raisonneur, extrait_json
from ..raisonneur.description import decrit_etat, decrit_transition

DIRECTIONNELLES = (GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3, GameAction.ACTION4)
HISTORIQUE = 8          # transitions recentes montrees au raisonneur
PAS_MACRO_MAX = 40      # un « aller vers » ne depense pas plus que ca

CONSIGNE = """You are playing an unknown turn-based puzzle game on a grid (up to 64x64, colors 0-f).
Each level is won by reaching a goal you must DISCOVER. Your score on a level is (human actions / your actions)^2:
every wasted action costs, like a trading fee. So think before acting, and act like a scientist:
state the rules you believe, PREDICT what your next actions will do, act, then compare with what really happened.
Drop any rule the observations contradict.

Simple actions: ACTION1..ACTION5, ACTION7 (often ACTION1-4 = up, down, left, right; check it).
ACTION6 = click at a cell: give "x" (column) and "y" (row). RESET restarts the current level (it also costs).
Cheap macros run by the harness:
  {"macro": "go_to", "object": "O5"}     move the avatar next to object O5 (the avatar must be known)
  {"macro": "click", "object": "O5"}     click the center of O5
  {"macro": "explore", "steps": 10}       try untried actions systematically
  {"macro": "repeat", "action": "ACTION1", "times": 3}

Answer with ONE JSON object and nothing after it:
{"rules": ["..."], "avatar": "which object you control, or null", "goal": "...",
 "prediction": "what you expect to observe after this plan",
 "plan": [{"action": "ACTION3"}, {"action": "ACTION6", "x": 12, "y": 40}, {"macro": "go_to", "object": "O5"}]}
Keep the plan short (1 to 5 steps) while the rules are uncertain."""


class AgentScientifique(Agent):
    nom = "scientifique"

    def debut_jeu(self, info, frame):
        super().debut_jeu(info, frame)
        self.rng = random.Random(self.graine)
        self.raisonneur = Raisonneur(url=os.environ.get("FREUD_LLM_URL", "http://127.0.0.1:8000/v1"),
                                     max_jetons=int(os.environ.get("FREUD_LLM_JETONS", "4096")))
        self.appels_max = int(os.environ.get("FREUD_LLM_APPELS", "60"))
        self.repli = AgentExplorateur(self.graine)
        self.repli.debut_jeu(info, frame)
        self.jeu = getattr(info, "game_id", "?")
        self.memoire = []              # ce qui a franchi les niveaux precedents
        self.regles = []               # les dernieres regles annoncees
        self.historique = []           # transitions recentes, en texte
        self.prediction = None         # la derniere prediction, a confronter
        self.plan = []
        self.macro = None              # macro en cours : dict
        self.deplacements = {}         # action -> (dl, dc) observe pour l'avatar
        self.couleurs_avatar = set()
        self.murs = set()              # (position de l'avatar, action) sans effet
        self.niveau = getattr(frame, "levels_completed", 0) or 0
        self.actions_niveau = 0
        self.objets = []
        self._dernier = None

    # ------------------------------------------------------------- l'avatar
    def _boite_avatar(self, g):
        if not self.couleurs_avatar:
            return None
        m = np.isin(g, list(self.couleurs_avatar))
        if not m.any() or m.sum() > 600:
            return None
        l, c = np.nonzero(m)
        return int(l.min()), int(c.min()), int(l.max()), int(c.max())

    def _apprend_deplacement(self, g0, g1, action):
        """L'avatar = les couleurs dont les cases se translatent ensemble apres une directionnelle."""
        fond = P.couleur_de_fond(g1)
        m, n = P.difference(g0, g1)
        if n == 0 or n > 600:
            return
        bouge = {}
        for col in set(np.unique(g0[m]).tolist()) | set(np.unique(g1[m]).tolist()):
            if col == fond:
                continue
            a0, a1 = np.argwhere(g0 == col), np.argwhere(g1 == col)
            if 0 < len(a0) == len(a1) <= 400:
                d = a1.mean(axis=0) - a0.mean(axis=0)
                if np.abs(d).max() >= 0.5:
                    bouge[col] = (int(round(d[0])), int(round(d[1])))
        if bouge:
            dl, dc = max(set(bouge.values()), key=list(bouge.values()).count)
            self.couleurs_avatar = {c for c, d in bouge.items() if d == (dl, dc)}
            self.deplacements[action] = (dl, dc)

    # ------------------------------------------------------------- l'invite
    def _invite(self, frame, g):
        acts = [a.name for a in actions_disponibles(frame)]
        etat_txt, self.objets = decrit_etat(g, self.niveau, acts, self.actions_niveau, frame.state.name)
        morceaux = [CONSIGNE, ""]
        if self.memoire:
            morceaux += ["WHAT SOLVED PREVIOUS LEVELS:"] + self.memoire[-4:] + [""]
        if self.regles:
            morceaux += ["YOUR CURRENT RULES: " + " | ".join(self.regles[:8]), ""]
        if self.deplacements:
            morceaux += ["MEASURED AVATAR MOVES: " + ", ".join("%s -> (dr=%+d, dc=%+d)" % (a.name, d[0], d[1])
                                                             for a, d in self.deplacements.items()), ""]
        if self.historique:
            morceaux += ["RECENT HISTORY (oldest first):"] + self.historique[-HISTORIQUE:] + [""]
        if self.prediction:
            morceaux += ["YOUR LAST PREDICTION WAS: " + self.prediction,
                         "Compare it with the history above before planning.", ""]
        morceaux += ["CURRENT STATE:", etat_txt]
        return [{"role": "user", "content": chr(10).join(morceaux)}]

    def _journal(self, invite, texte, rep):
        """Un appel par ligne (JSONL) si FREUD_JOURNAL designe un dossier : sans relire ce
        que le raisonneur a vu et repondu, on ne peut pas diagnostiquer ses erreurs."""
        dossier = os.environ.get("FREUD_JOURNAL")
        if not dossier:
            return
        import json
        os.makedirs(dossier, exist_ok=True)
        ligne = dict(jeu=self.jeu, niveau=self.niveau, actions_niveau=self.actions_niveau,
                     appel=self.raisonneur.appels, invite=invite[0]["content"], reponse=texte,
                     lu=rep if isinstance(rep, dict) else None)
        with open(os.path.join(dossier, "%s.jsonl" % self.jeu), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ligne, ensure_ascii=False) + chr(10))

    def _demande_plan(self, frame, g):
        if self.raisonneur.appels >= self.appels_max:
            return False
        invite = self._invite(frame, g)
        texte = self.raisonneur.demande(invite)
        rep = extrait_json(texte)
        self._journal(invite, texte, rep)
        if not isinstance(rep, dict) or not isinstance(rep.get("plan"), list) or not rep["plan"]:
            return False
        self.regles = [str(r) for r in rep.get("rules", [])][:10] if isinstance(rep.get("rules"), list) else self.regles
        self.prediction = str(rep.get("prediction", ""))[:400] or None
        self.plan = [p for p in rep["plan"][:8] if isinstance(p, dict)]
        return bool(self.plan)

    # ------------------------------------------------------------- l'execution
    def _objet(self, ref):
        try:
            i = int(str(ref).strip().upper().lstrip("O")) - 1
            return self.objets[i] if 0 <= i < len(self.objets) else None
        except ValueError:
            return None

    def _geste(self, pas, frame, g):
        """Un pas du plan -> (action, data), ou None s'il ne se traduit pas ici."""
        acts = actions_disponibles(frame)
        if "action" in pas:
            try:
                a = GameAction[str(pas["action"]).upper()]
            except KeyError:
                return None
            if a not in acts:
                return None
            if a is GameAction.ACTION6:
                x, y = int(pas.get("x", 32)), int(pas.get("y", 32))
                return a, {"x": max(0, min(63, x)), "y": max(0, min(63, y))}
            return a, None
        macro = str(pas.get("macro", "")).lower()
        if macro == "click" and GameAction.ACTION6 in acts:
            o = self._objet(pas.get("object"))
            return (GameAction.ACTION6, {"x": o["centre"][1], "y": o["centre"][0]}) if o else None
        if macro in ("go_to", "explore", "repeat"):
            m = dict(pas)
            if macro == "go_to":
                o = self._objet(pas.get("object"))
                if o is None:
                    return None
                m.update(cible=o["centre"], reste=PAS_MACRO_MAX)
            elif macro == "explore":
                m.update(reste=max(1, min(30, int(pas.get("steps", 10)))))
            else:
                try:
                    m.update(geste=GameAction[str(pas.get("action")).upper()],
                             reste=max(1, min(20, int(pas.get("times", 1)))))
                except (KeyError, ValueError):
                    return None
            self.macro = m
            return self._pas_macro(frame, g)
        return None

    def _pas_macro(self, frame, g):
        m = self.macro
        if m is None or m["reste"] <= 0:
            self.macro = None
            return None
        m["reste"] -= 1
        if m["macro"] == "explore":
            return self.repli.choisit(frame)
        if m["macro"] == "repeat":
            return (m["geste"], None) if m["geste"] in actions_disponibles(frame) else None
        # go_to : un pas glouton vers la cible, en evitant les murs appris
        b = self._boite_avatar(g)
        if b is None or not self.deplacements:
            self.macro = None
            return None
        cl, cc = m["cible"]
        if b[0] - 1 <= cl <= b[2] + 1 and b[1] - 1 <= cc <= b[3] + 1:
            self.macro = None                                   # arrive
            return None
        centre = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        meilleur = None
        for a, (dl, dc) in self.deplacements.items():
            if (b[:2], a) in self.murs or a not in actions_disponibles(frame):
                continue
            d = abs(centre[0] + dl - cl) + abs(centre[1] + dc - cc)
            if meilleur is None or d < meilleur[0]:
                meilleur = (d, a)
        if meilleur is None:
            self.macro = None
            return None
        return meilleur[1], None

    # ------------------------------------------------------------- l'agent
    def choisit(self, frame):
        if doit_reset(frame):
            self.plan, self.macro = [], None
            self._dernier = ("reset",)
            return GameAction.RESET, None
        g = P.grille(frame)
        for _ in range(12):                      # quelques pas intraduisibles sont sautes
            if self.macro is not None:
                r = self._pas_macro(frame, g)
                if r is not None:
                    self._dernier = ("macro", self.macro["macro"] if self.macro else "fin")
                    return r
                continue
            if not self.plan and not self._demande_plan(frame, g):
                break
            if not self.plan:
                break
            r = self._geste(self.plan.pop(0), frame, g)
            if r is not None:
                self._dernier = ("plan",)
                return r
        self._dernier = ("repli",)
        return self.repli.choisit(frame)

    def observe(self, avant, action, data, apres):
        if apres is None:
            return
        self.repli.observe(avant, action, data, apres)
        if action is GameAction.RESET:
            self.actions_niveau = 0
            return
        self.actions_niveau += 1
        g0, g1 = P.grille(avant), P.grille(apres)
        n1 = getattr(apres, "levels_completed", 0) or 0
        act_txt = action.name + ("(x=%d,y=%d)" % (data["x"], data["y"]) if data else "")
        texte, n = decrit_transition(g0, g1, act_txt, self.niveau, n1, apres.state.name)
        self.historique.append(texte)
        if n1 > self.niveau:
            self.memoire.append("Level %d solved in %d actions. Rules you held then: %s"
                                % (self.niveau + 1, self.actions_niveau, " | ".join(self.regles[:6]) or "none"))
            self.niveau, self.actions_niveau = n1, 0
            self.plan, self.macro, self.historique, self.murs = [], None, [], set()
            return
        if action in DIRECTIONNELLES:
            b0 = self._boite_avatar(g0)
            self._apprend_deplacement(g0, g1, action)
            if n == 0 and b0 is not None:
                self.murs.add((b0[:2], action))
                if self.macro and self.macro["macro"] == "go_to":
                    self.macro = None             # bloque : on rend la main au raisonneur

    def bilan(self):
        return dict(raisonneur=self.raisonneur.bilan(), niveau=self.niveau)
