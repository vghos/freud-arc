# -*- coding: utf-8 -*-
"""
AGENT « MONDE » v1 — COMPRENDRE AVANT D'AGIR, AVEC LES PRIORS DE LA SONDE

Ce que la sonde a mesure sur les 25 jeux publics (freud_arc/sonde.py, 11/10) :
  - une CONVENTION : ACTION1-4 = haut / bas / gauche / droite, et le pas vaut la
    taille de l'avatar (1,5 a 5 cases) -> inutile de tatonner les commandes ;
  - GAME_OVER arrive vite (souvent 50 a 130 actions au hasard) : il y a un budget
    d'energie, errer coute la partie ;
  - au clic, selon le jeu, 0 a 100 % des objets reagissent : tester chaque
    CATEGORIE d'objet une fois evite de payer des dizaines de clics inutiles.

Le score par niveau etant (actions humaines / actions de l'agent)^2, chaque
action perdue coute comme un frais de trading. D'ou trois idees :

1. MODE AVATAR (actions 1-4 disponibles) : un premier pas revele l'avatar (la
   couleur dont les cases se TRANSLATENT) et le pas. Ensuite on ne tatonne plus :
   on va par le plus court chemin (BFS sur le reseau des positions de l'avatar)
   vers l'objet le plus prometteur — la couleur qui a fait gagner un niveau
   precedent d'abord, puis les couleurs RARES (un objet unique est souvent la
   cible), puis les plus proches. Un pas qui ne deplace pas l'avatar apprend un
   MUR (position, direction) ; on replanifie.
2. MODE CLIC (pas d'avatar) : chaque categorie d'objet (couleur, taille) est
   cliquee une fois ; seules les categories qui REAGISSENT sont reprises, objet
   par objet, en evitant de rejouer un (etat, clic) deja joue.
3. MEMOIRE D'UN NIVEAU A L'AUTRE : la couleur de la derniere cible atteinte avant
   la victoire, l'avatar et son pas, les categories reactives.
Repli : si rien de tout cela ne s'applique, l'explorateur systematique.
"""

import random
from collections import deque, defaultdict

import numpy as np
from arcengine.enums import GameAction

from .base import Agent, actions_disponibles, doit_reset
from .explorateur import AgentExplorateur
from .. import perception as P

DIRECTIONS = {GameAction.ACTION1: (-1, 0), GameAction.ACTION2: (1, 0),
              GameAction.ACTION3: (0, -1), GameAction.ACTION4: (0, 1)}
TAILLE_MAX_CIBLE = 400


class AgentMonde(Agent):
    nom = "monde"

    def debut_jeu(self, info, frame):
        super().debut_jeu(info, frame)
        self.rng = random.Random(self.graine)
        self.repli = AgentExplorateur(self.graine)
        self.repli.debut_jeu(info, frame)
        acts = actions_disponibles(frame)
        self.mode = "avatar" if all(a in acts for a in DIRECTIONS) else (
            "clic" if GameAction.ACTION6 in acts else "repli")
        # memoire d'un niveau a l'autre
        self.couleur_but = None          # couleur de la cible atteinte avant une victoire
        self.avatar = None               # (couleur, taille)
        self.pas = None                  # (pas en lignes, pas en colonnes)
        self.cat_reactives = set()       # categories (couleur, taille) qui reagissent au clic
        self.cat_inertes = set()
        self._nouveau_niveau(frame)

    def _nouveau_niveau(self, frame):
        self.niveau = getattr(frame, "levels_completed", 0) or 0
        self.murs = set()                # (position, direction) bloquees
        self.atteintes = set()           # couleurs/objets deja atteints dans ce niveau
        self.cible = None
        self.plan = []
        self.joues = set()               # (etat, cle de clic) deja joues
        self.derniere_cible_couleur = None
        self.essais_sans_avatar = 0

    # ------------------------------------------------------------ perception
    def _pos_avatar(self, g):
        """Coin haut-gauche de l'objet avatar (couleur et taille memorisees)."""
        if self.avatar is None:
            return None
        coul, taille = self.avatar
        cand = [o for o in P.objets(g, taille_max=TAILLE_MAX_CIBLE) if o["couleur"] == coul]
        if not cand:
            return None
        o = min(cand, key=lambda o: abs(o["taille"] - taille))
        return o["boite"][0], o["boite"][1], o

    def _detecte_avatar(self, g0, g1):
        """La couleur dont les cases se translatent entre deux images."""
        m, n = P.difference(g0, g1)
        if n == 0 or n > 600:
            return None
        cols = (set(np.unique(g0[m]).tolist()) | set(np.unique(g1[m]).tolist())) - {P.couleur_de_fond(g1)}
        meilleur = None
        for c in cols:
            a0, a1 = np.argwhere(g0 == c), np.argwhere(g1 == c)
            if len(a0) and len(a0) == len(a1) and len(a0) <= TAILLE_MAX_CIBLE:
                d = a1.mean(axis=0) - a0.mean(axis=0)
                if np.abs(d).max() >= 0.5 and (meilleur is None or len(a0) < meilleur[1]):
                    meilleur = (int(c), len(a0), d)
        return meilleur

    # ------------------------------------------------------------- decision
    def choisit(self, frame):
        if doit_reset(frame):
            self.plan = []
            self._dernier = None
            return GameAction.RESET, None
        g = P.grille(frame)
        self._g_avant = g
        if self.mode == "avatar":
            return self._choisit_avatar(frame, g)
        if self.mode == "clic":
            return self._choisit_clic(frame, g)
        self._dernier = ("repli", None)
        return self.repli.choisit(frame)

    def _choisit_avatar(self, frame, g):
        pos = self._pos_avatar(g)
        if pos is None:                                   # avatar inconnu : un pas pour le reveler
            self.essais_sans_avatar += 1
            if self.essais_sans_avatar > 8:               # jamais trouve : on laisse la main
                self.mode = "clic" if GameAction.ACTION6 in actions_disponibles(frame) else "repli"
                return self.choisit(frame)
            a = list(DIRECTIONS)[(self.essais_sans_avatar - 1) % 4]
            self._dernier = ("sonde", a, None)
            return a, None
        l, c, obj = pos
        if not self.plan:
            self.plan = self._planifie(g, (l, c), obj)
        if self.plan:
            a = self.plan.pop(0)
        else:   # aucune cible atteignable : un pas vers une position jamais visitee
            a = self.rng.choice(list(DIRECTIONS))
        self._dernier = ("avatar", a, (l, c))
        return a, None

    def _cibles(self, g, obj_av):
        fond = P.couleur_de_fond(g)
        obs = [o for o in P.objets(g, fond, taille_max=TAILLE_MAX_CIBLE)
               if not (o["couleur"] == obj_av["couleur"] and o["boite"] == obj_av["boite"])]
        freq = defaultdict(int)
        for o in obs:
            freq[o["couleur"]] += 1

        def priorite(o):
            but = 0 if (self.couleur_but is not None and o["couleur"] == self.couleur_but) else 1
            deja = 1 if (o["couleur"], o["centre"]) in self.atteintes else 0
            return (deja, but, freq[o["couleur"]])
        return sorted(obs, key=priorite)

    def _planifie(self, g, depart, obj_av):
        """BFS sur les positions de l'avatar vers la cible la plus prioritaire atteignable."""
        sl, sc = self.pas or (1, 1)
        h, w = g.shape
        hl = obj_av["boite"][2] - obj_av["boite"][0]
        wc = obj_av["boite"][3] - obj_av["boite"][1]
        for cible in self._cibles(g, obj_av)[:12]:
            l0, c0, l1, c1 = cible["boite"]
            prev = {depart: None}
            file = deque([depart])
            but = None
            while file:
                p = file.popleft()
                pl, pc = p
                # atteinte : la boite de l'avatar touche (ou chevauche) celle de la cible
                if pl <= l1 + 1 and pl + hl >= l0 - 1 and pc <= c1 + 1 and pc + wc >= c0 - 1:
                    but = p
                    break
                for a, (dl, dc) in DIRECTIONS.items():
                    q = (pl + dl * sl, pc + dc * sc)
                    if (p, a) in self.murs or q in prev:
                        continue
                    if not (0 <= q[0] < h and 0 <= q[1] < w):
                        continue
                    prev[q] = (p, a)
                    file.append(q)
            if but is not None and but != depart:
                chemin = []
                p = but
                while prev[p] is not None:
                    p, a = prev[p]
                    chemin.append(a)
                self.cible = cible
                return chemin[::-1][:40]
            if but == depart:
                self.atteintes.add((cible["couleur"], cible["centre"]))
                self.derniere_cible_couleur = cible["couleur"]
                if GameAction.ACTION5 in actions_disponibles_cache(self):
                    return [GameAction.ACTION5]
        return []

    def _choisit_clic(self, frame, g):
        s = P.empreinte(g, getattr(frame, "levels_completed", 0) or 0)
        obs = P.objets(g, taille_max=TAILLE_MAX_CIBLE)
        cats = defaultdict(list)
        for o in obs:
            cats[(o["couleur"], o["taille"])].append(o)
        # 1. une categorie jamais testee : on la teste une fois (les plus rares d'abord)
        for cat in sorted(cats, key=lambda k: len(cats[k])):
            if cat not in self.cat_reactives and cat not in self.cat_inertes:
                o = cats[cat][0]
                return self._clic(s, o, cat)
        # 2. un objet d'une categorie reactive, jamais clique dans cet etat
        reactifs = [o for cat in cats if cat in self.cat_reactives for o in cats[cat]]
        self.rng.shuffle(reactifs)
        for o in reactifs:
            cle = (s, o["centre"])
            if cle not in self.joues:
                return self._clic(s, o, (o["couleur"], o["taille"]))
        # 3. tout est joue dans cet etat : l'explorateur reprend la main
        self._dernier = ("repli", None)
        return self.repli.choisit(frame)

    def _clic(self, s, o, cat):
        l, c = o["centre"]
        self.joues.add((s, o["centre"]))
        self._dernier = ("clic", cat, o)
        return GameAction.ACTION6, {"x": int(c), "y": int(l)}

    # ---------------------------------------------------------- apprentissage
    def observe(self, avant, action, data, apres):
        self._acts = actions_disponibles(apres) if apres is not None else []
        if apres is None:
            return
        d = getattr(self, "_dernier", None)
        if d and d[0] == "repli":
            self.repli.observe(avant, action, data, apres)
        if (getattr(apres, "levels_completed", 0) or 0) > self.niveau:
            # VICTOIRE DE NIVEAU : on retient ce qui l'a precedee
            if self.cible is not None:
                self.couleur_but = self.cible["couleur"]
            elif self.derniere_cible_couleur is not None:
                self.couleur_but = self.derniere_cible_couleur
            self._nouveau_niveau(apres)
            self.repli._nouveau_niveau(apres)
            return
        if d is None:
            return
        g0, g1 = P.grille(avant), P.grille(apres)
        if d[0] in ("sonde", "avatar") and action in DIRECTIONS:
            if self.avatar is None:
                det = self._detecte_avatar(g0, g1)
                if det is not None:
                    coul, taille, delta = det
                    self.avatar = (coul, taille)
                    self.pas = (max(1, int(round(abs(delta[0])))) if abs(delta[0]) >= 0.5 else
                                max(1, int(round(abs(delta[1])))),
                                max(1, int(round(abs(delta[1])))) if abs(delta[1]) >= 0.5 else
                                max(1, int(round(abs(delta[0])))))
                    self.plan = []
                return
            if d[0] == "avatar":
                p_apres = self._pos_avatar(g1)
                if p_apres is not None and (p_apres[0], p_apres[1]) == d[2]:
                    self.murs.add((d[2], action))       # bloque : un mur appris
                    self.plan = []
                if self.cible is not None and not self.plan:
                    self.atteintes.add((self.cible["couleur"], self.cible["centre"]))
                    self.derniere_cible_couleur = self.cible["couleur"]
        elif d[0] == "clic":
            _, n = P.difference(g0, g1)
            (self.cat_reactives if n > 0 else self.cat_inertes).add(d[1])


def actions_disponibles_cache(agent):
    return getattr(agent, "_acts", []) or []
