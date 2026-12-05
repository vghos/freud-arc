# -*- coding: utf-8 -*-
"""
AGENT « ENQUETEUR » (v2 du scientifique) — LE CODE ENQUETE, LE RAISONNEUR CONCLUT

LECONS DU PREMIER ESSAI SUR KAGGLE (12/10/2026, v1 : 0,07 % sur les 25 jeux publics)
  1. Le modele « thinking » reflechissait plus de 8 192 jetons dans 55 % des
     appels : coupe avant sa reponse, et notre lecteur prenait parfois un
     BROUILLON de JSON au milieu de sa reflexion. -> modele « instruct »
     (Qwen3-30B-A3B-Instruct-2507), reponse directe, raisonnement court DANS le
     JSON (champ « reasoning »).
  2. Un geste par appel : 30 appels ont joue ~30 actions sur 400. -> plans
     longs (jusqu'a 20 pas) et appels declenches par des EVENEMENTS (debut de
     niveau apres l'enquete, plan fini, prediction dementie), pas a chaque pas.
  3. Des regles creuses, faute de matiere. -> l'explorateur enquete d'abord
     (les premiers gestes de chaque niveau), et le REGISTRE (raisonneur/
     registre.py) resume tout ce qui a ete mesure : effets par action et par
     categorie d'objet clique, avatar et son pas, interface, gestes qui ont
     precede chaque victoire et chaque GAME_OVER.
  4. Le modele croyait qu'une macro ne coute qu'une action. -> la consigne dit
     que chaque pas d'une macro est une action comptee.

LA BOUCLE
  - l'explorateur joue tant que le raisonneur n'a rien de mieux a proposer ;
  - le raisonneur est appele : apres ENQUETE pas du niveau (premiere fois), puis
    a la fin de chaque plan, apres une victoire de niveau, et au plus tard tous
    les RELANCE pas d'explorateur ;
  - chaque geste execute, qu'il vienne du plan ou de l'explorateur, est note
    dans le registre ET dans le graphe de l'explorateur (qui reste juste).

    FREUD_LLM_URL, FREUD_LLM_APPELS (defaut 80), FREUD_LLM_JETONS (defaut 2048),
    FREUD_JOURNAL (dossier du journal JSONL, facultatif)
"""

import json
import os
import random
import time

from arcengine.enums import GameAction

from .base import Agent, actions_disponibles, doit_reset
from .explorateur import AgentExplorateur
from .. import perception as P
from ..raisonneur.client import Raisonneur, extrait_json
from ..raisonneur.description import decrit_etat
from ..raisonneur.registre import Registre

ENQUETE = 20            # gestes d'explorateur au debut de chaque niveau, avant le premier appel
RELANCE = 25            # au plus tard, un appel tous les RELANCE gestes d'explorateur
PLAN_MAX = 20
PAS_MACRO_MAX = 40

CONSIGNE = """You are the strategist of a team playing an unknown turn-based puzzle game on a grid (up to 64x64, 16 colors 0-f).
A code assistant plays exploratory actions and MEASURES their effects; its notes are below. Your job: infer the
rules and the goal of the current level from the evidence, then give a plan that reaches the goal.

Scoring: per level, (human actions / your actions)^2. EVERY action counts, including every step of a macro.
An unsolved level scores 0, so solving comes first, then efficiency. Levels of a game share mechanics.

Plan steps you can use:
  {"action": "ACTION1"} ... {"action": "ACTION5"}, {"action": "ACTION7"}   (often ACTION1-4 = up, down, left, right)
  {"action": "ACTION6", "x": col, "y": row}       click one cell (1 action)
  {"macro": "click", "object": "O5"}              click the center of O5 (1 action)
  {"macro": "go_to", "object": "O5"}              walk the avatar next to O5 (1 action per step walked)
  {"macro": "repeat", "action": "ACTION1", "times": 4}
  {"macro": "explore", "steps": 10}               let the assistant explore (10 actions) to gather evidence

Answer with ONE JSON object and nothing else:
{"reasoning": "at most 6 short sentences citing the evidence",
 "rules": ["each rule you believe, short"],
 "goal": "what wins the level, or your best hypothesis",
 "plan": [up to 20 steps],
 "prediction": "what should happen if your hypothesis is right"}"""


class AgentEnqueteur(Agent):
    nom = "enqueteur"

    def debut_jeu(self, info, frame):
        super().debut_jeu(info, frame)
        self.rng = random.Random(self.graine)
        self.raisonneur = Raisonneur(url=os.environ.get("FREUD_LLM_URL", "http://127.0.0.1:8000/v1"),
                                    max_jetons=int(os.environ.get("FREUD_LLM_JETONS", "2048")),
                                    echeance_s=float(os.environ.get("FREUD_LLM_ECHEANCE_S", "300")))
        self.appels_max = int(os.environ.get("FREUD_LLM_APPELS", "80"))
        # en soumission : plus d'appel dans les 10 dernieres minutes avant l'echeance commune,
        # pour qu'aucun fil ne soit bloque dans un appel quand la feuille de score doit se fermer
        self.echeance = float(os.environ.get("FREUD_ECHEANCE", "0") or 0)
        self.repli = AgentExplorateur(self.graine)
        self.repli.debut_jeu(info, frame)
        self.registre = Registre()
        self.jeu = getattr(info, "game_id", "?")
        self.lecons = []               # ce qui a gagne les niveaux precedents
        self.regles, self.but, self.prediction = [], None, None
        self.plan, self.macro, self.objets = [], None, []
        self.niveau = getattr(frame, "levels_completed", 0) or 0
        self.actions_niveau = 0
        self.depuis_appel = 0          # gestes d'explorateur depuis le dernier appel
        self.appele_ce_niveau = False
        self.plan_fini = False
        self.source = None             # qui a choisi le dernier geste : plan, macro, explorateur

    # ------------------------------------------------------------- l'avatar
    def _boite_avatar(self, g):
        """La derniere boite connue de l'avatar, suivie par le registre (objets apparies)."""
        return self.registre.avatar_boite

    # ------------------------------------------------------------- le raisonneur
    def _faut_il_appeler(self):
        if self.raisonneur.appels >= self.appels_max or self.plan or self.macro:
            return False
        if self.echeance and time.time() > self.echeance - 600:
            return False
        if not self.appele_ce_niveau:
            return self.actions_niveau >= ENQUETE
        return self.plan_fini or self.depuis_appel >= RELANCE

    def _invite(self, frame, g):
        acts = [a.name for a in actions_disponibles(frame)]
        etat_txt, self.objets = decrit_etat(g, self.niveau, acts, self.actions_niveau, frame.state.name)
        morceaux = [CONSIGNE, ""]
        if self.lecons:
            morceaux += ["LESSONS FROM PREVIOUS LEVELS OF THIS GAME:"] + self.lecons[-4:] + [""]
        if self.regles or self.but:
            morceaux += ["YOUR PREVIOUS HYPOTHESES: rules = " + " | ".join(self.regles[:8]) + " ; goal = " + str(self.but), ""]
        if self.prediction:
            morceaux += ["YOUR LAST PREDICTION: " + self.prediction + " (check it against the evidence)", ""]
        morceaux += [self.registre.resume(), "", "CURRENT STATE:", etat_txt]
        return [{"role": "user", "content": chr(10).join(morceaux)}]

    def _appelle(self, frame, g):
        invite = self._invite(frame, g)
        texte = self.raisonneur.demande(invite)
        rep = extrait_json(texte)
        self._journal(invite, texte, rep)
        self.appele_ce_niveau, self.plan_fini, self.depuis_appel = True, False, 0
        if not isinstance(rep, dict):
            return False
        if isinstance(rep.get("rules"), list):
            self.regles = [str(r)[:200] for r in rep["rules"]][:10]
        self.but = str(rep.get("goal", ""))[:200] or self.but
        self.prediction = str(rep.get("prediction", ""))[:300] or None
        plan = rep.get("plan")
        self.plan = [p for p in plan[:PLAN_MAX] if isinstance(p, dict)] if isinstance(plan, list) else []
        return bool(self.plan)

    def _journal(self, invite, texte, rep):
        dossier = os.environ.get("FREUD_JOURNAL")
        if not dossier:
            return
        os.makedirs(dossier, exist_ok=True)
        ligne = dict(jeu=self.jeu, niveau=self.niveau, actions_niveau=self.actions_niveau,
                     appel=self.raisonneur.appels, invite=invite[0]["content"], reponse=texte,
                     lu=rep if isinstance(rep, dict) else None)
        with open(os.path.join(dossier, "%s.jsonl" % self.jeu), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ligne, ensure_ascii=False) + chr(10))

    # ------------------------------------------------------------- les gestes du plan
    def _objet(self, ref):
        try:
            i = int(str(ref).strip().upper().lstrip("O")) - 1
            return self.objets[i] if 0 <= i < len(self.objets) else None
        except ValueError:
            return None

    def _geste(self, pas, frame, g):
        acts = actions_disponibles(frame)
        if "action" in pas:
            try:
                a = GameAction[str(pas["action"]).upper()]
            except KeyError:
                return None
            if a not in acts:
                return None
            if a is GameAction.ACTION6:
                try:
                    x, y = int(pas.get("x", 32)), int(pas.get("y", 32))
                except (TypeError, ValueError):
                    return None
                return a, {"x": max(0, min(63, x)), "y": max(0, min(63, y))}
            return a, None
        macro = str(pas.get("macro", "")).lower()
        if macro == "click" and GameAction.ACTION6 in acts:
            o = self._objet(pas.get("object"))
            return (GameAction.ACTION6, {"x": o["centre"][1], "y": o["centre"][0]}) if o else None
        if macro in ("go_to", "explore", "repeat"):
            m = dict(pas)
            try:
                if macro == "go_to":
                    o = self._objet(pas.get("object"))
                    if o is None:
                        return None
                    m.update(cible=o["centre"], reste=PAS_MACRO_MAX)
                elif macro == "explore":
                    m.update(reste=max(1, min(30, int(pas.get("steps", 10)))))
                else:
                    m.update(geste=GameAction[str(pas.get("action")).upper()],
                             reste=max(1, min(20, int(pas.get("times", 1)))))
            except (KeyError, ValueError, TypeError):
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
            self.source = "explorateur"              # l'explorateur tient lui-meme son graphe
            return self.repli.choisit(frame)
        self.source = "macro"
        if m["macro"] == "repeat":
            return (m["geste"], None) if m["geste"] in actions_disponibles(frame) else None
        b = self._boite_avatar(g)
        pas_av = self.registre.pas_avatar
        if b is None or not pas_av:
            self.macro = None
            return None
        cl, cc = m["cible"]
        if b[0] - 1 <= cl <= b[2] + 1 and b[1] - 1 <= cc <= b[3] + 1:
            self.macro = None
            return None
        centre = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        meilleur = None
        for nom, (dl, dc) in pas_av.items():
            a = GameAction[nom]
            if a not in actions_disponibles(frame) or (b[:2], nom) in m.setdefault("bloques", set()):
                continue
            d = abs(centre[0] + dl - cl) + abs(centre[1] + dc - cc)
            if meilleur is None or d < meilleur[0]:
                meilleur = (d, a)
        if meilleur is None:
            self.macro = None
            return None
        m["dernier"] = (b[:2], meilleur[1].name)
        return meilleur[1], None

    # ------------------------------------------------------------- l'agent
    def choisit(self, frame):
        if doit_reset(frame):
            self.plan, self.macro = [], None
            self.source = "reset"
            self.repli._derniere = None          # le graphe n'enregistre pas le RESET comme une transition
            return GameAction.RESET, None
        g = P.grille(frame)
        for _ in range(12):                      # quelques pas intraduisibles sont sautes
            if self.macro is not None:
                r = self._pas_macro(frame, g)    # fixe self.source (macro ou explorateur)
                if r is not None:
                    return r
                if self.macro is None and not self.plan:
                    self.plan_fini = True
                continue
            if self.plan:
                r = self._geste(self.plan.pop(0), frame, g)
                if not self.plan and self.macro is None:
                    self.plan_fini = True
                if r is not None:
                    if self.macro is None:       # geste direct (une macro a fixe sa source elle-meme)
                        self.source = "plan"
                    return r
                continue
            if self._faut_il_appeler():
                if self._appelle(frame, g):
                    continue
            break
        self.source = "explorateur"
        self.depuis_appel += 1
        return self.repli.choisit(frame)

    def observe(self, avant, action, data, apres):
        if apres is None:
            return
        # le graphe de l'explorateur doit connaitre le geste REELLEMENT joue
        if self.source != "explorateur" and action is not GameAction.RESET:
            s = self.repli._cle_etat(avant)
            cle = ("ACTION6", int(data["x"]), int(data["y"])) if (action is GameAction.ACTION6 and data) else (action.name,)
            if cle[0] == "ACTION6":                  # v3 : la cle de clic de l'explorateur porte la categorie
                for k in self.repli.restantes.get(s, []):
                    if k[0] == "ACTION6" and k[1] == cle[1] and k[2] == cle[2]:
                        cle = k
                        break
            self.repli._derniere = (s, cle)
            if cle in self.repli.restantes.get(s, []):
                self.repli.restantes[s].remove(cle)
        self.repli.observe(avant, action, data, apres)
        if action is GameAction.RESET:
            self.actions_niveau = 0
            return
        self.actions_niveau += 1
        g0, g1 = P.grille(avant), P.grille(apres)
        n1 = getattr(apres, "levels_completed", 0) or 0
        self.registre.note(g0, g1, action.name, data, self.niveau, n1, apres.state.name)
        if self.macro is not None and self.macro.get("macro") == "go_to" and "dernier" in self.macro:
            # un mur : l'avatar n'a pas bouge (l'image, elle, change toujours a cause de la jauge)
            b = self.registre.avatar_boite
            if b is None or b[:2] == self.macro["dernier"][0]:
                self.macro.setdefault("bloques", set()).add(self.macro["dernier"])
            self.macro.pop("dernier", None)
        if n1 > self.niveau:
            self.lecons.append("Level %d was won after %d actions. Rules you held: %s ; goal you held: %s. %s"
                               % (self.niveau + 1, self.actions_niveau, " | ".join(self.regles[:6]) or "none",
                                  self.but, self.registre.evenements[-1] if self.registre.evenements else ""))
            self.niveau, self.actions_niveau = n1, 0
            self.plan, self.macro = [], None
            self.appele_ce_niveau, self.plan_fini, self.depuis_appel = False, False, 0

    def bilan(self):
        return dict(raisonneur=self.raisonneur.bilan(), niveau=self.niveau)
