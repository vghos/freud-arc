# -*- coding: utf-8 -*-
"""
EXPLORATEUR SYSTEMATIQUE — LE GRAPHE D'ETATS (facon Go-Explore)

L'agent ne comprend rien au jeu : il construit, au fil des actions REELLES, le
graphe « etat --action--> etat suivant » et cherche a l'etendre. C'est notre
reference « sans comprehension » : il mesure ce qu'on obtient en explorant
proprement, sans modele du monde. Tout notre apport devra le battre.

REGLES, ET POURQUOI
  1. Un etat = l'empreinte de la grille + le niveau (perception.empreinte).
  2. Dans un etat, on essaie d'abord les actions JAMAIS essayees. L'ordre :
     les actions qui ont deja change l'image ailleurs passent devant
     (statistique globale d'utilite : une action qui ne fait jamais rien dans ce
     jeu, on la paie une fois, pas a chaque etat).
  3. Le clic (ACTION6) n'est essaye que sur le CENTRE de chaque objet (au plus
     MAX_CIBLES par etat) : 4 096 cases contre quelques dizaines d'objets.
  4. Quand un etat est epuise, on rejoint par le plus court chemin CONNU (BFS
     sur le graphe) l'etat le plus proche qui a encore des actions a essayer.
     Hypothese : jeu deterministe ; si une transition dement le graphe, on
     corrige et on replanifie.
  5. GAME_OVER -> RESET de niveau (seul reset permis en competition).
  6. Niveau franchi -> graphe neuf (les etats du niveau precedent ne servent
     plus), mais la statistique d'utilite des actions est GARDEE : c'est la
     premiere forme de memoire d'un niveau a l'autre.
  7. (12/10/2026) L'INTERFACE est retiree de l'empreinte : les lignes (ou
     colonnes) qui changent a plus de 70 % des actions — une jauge d'energie,
     un compteur. Sans cela, sur ls20, la jauge qui raccourcit a chaque geste
     rendait chaque etat « neuf » : l'explorateur ne reconnaissait jamais une
     position deja visitee, et son graphe ne servait a rien.
"""

import random
from collections import deque, defaultdict

import numpy as np
from arcengine.enums import GameAction

from .base import Agent, actions_disponibles, doit_reset
from .. import perception as P

MAX_CIBLES = 24          # objets cliquables essayes par etat
TAILLE_MAX_OBJET = 400   # au-dela, c'est un fond ou un mur : on ne le clique pas
# v3 (12/10/2026), mesuree en A/B par cet interrupteur :
#  - le clic porte la CATEGORIE de l'objet (couleur, taille) ; l'utilite se compte par
#    categorie, un representant de chaque categorie passe avant ses semblables, et une
#    categorie qui n'a JAMAIS rien change en 2 essais n'est plus cliquee (dans aucun etat) ;
#  - apres une victoire de niveau, les categories (ou actions) des 5 derniers gestes passent
#    devant au niveau suivant : les niveaux d'un jeu partagent leur mecanique.
CATEGORIES = __import__("os").environ.get("FREUD_EXPLO_CATEGORIES", "1") == "1"
# v4 (12/10/2026), mesuree en A/B : la RECETTE. A la victoire d'un niveau, le graphe connait le
# plus court chemin du debut du niveau au geste gagnant ; au niveau suivant, on le REJOUE
# d'abord (un clic retrouve l'objet de meme categorie le plus proche), et on l'abandonne au
# premier geste sans effet ou au premier GAME_OVER. Sur tu93, le niveau 2 coutait deja 22 a 32
# actions contre 243 a 297 pour le niveau 1 : la mecanique se transfere.
RECETTE = __import__("os").environ.get("FREUD_EXPLO_RECETTE", "0") == "1"
# v5 (12/10/2026), mesuree en A/B : un representant de chaque categorie d'objet entre dans les
# cibles de clic, meme s'il n'est pas parmi les 24 plus petits objets.
REPRESENTANTS = __import__("os").environ.get("FREUD_EXPLO_REPRESENTANTS", "1") == "1"
# v6 (12/10/2026), mesuree en A/B : ACTION7 est une ANNULATION (docs.arcprize.org/actions :
# « simple undo action »). Essayee comme geste d'exploration dans chaque etat neuf, elle coute
# une action et ne revele rien : elle ramene a l'etat precedent.
SANS_UNDO = __import__("os").environ.get("FREUD_EXPLO_SANS_UNDO", "1") == "1"


class AgentExplorateur(Agent):
    nom = "explorateur"

    def debut_jeu(self, info, frame):
        super().debut_jeu(info, frame)
        self.rng = random.Random(self.graine)
        self.utilite = defaultdict(lambda: [0, 0])   # cle d'action -> [essais, changements]
        self.freq_lignes = self.freq_cols = None     # interface : lignes/colonnes changees a chaque geste
        self.n_trans = 0
        self.gagnantes = set()                       # v3 : cles d'utilite des gestes qui ont precede une victoire
        self.derniers = deque(maxlen=5)              # les 5 derniers gestes joues (cles)
        self.rejeu = []                              # v4 : la recette du niveau precedent, a rejouer
        self._en_rejeu = False
        self._nouveau_niveau(frame)

    def _masque_interface(self, forme):
        """Lignes (ou colonnes) changees a plus de 70 % des transitions (apres 8) ;
        plafond : plus d'un quart des lignes = c'est le jeu qui bouge, pas l'interface."""
        if self.freq_lignes is None or self.n_trans < 8 or (len(self.freq_lignes), len(self.freq_cols)) != forme:
            return None
        lig = (self.freq_lignes / self.n_trans) > 0.7
        col = (self.freq_cols / self.n_trans) > 0.7
        if lig.sum() > forme[0] / 4:
            lig[:] = False
        if col.sum() > forme[1] / 4:
            col[:] = False
        if not lig.any() and not col.any():
            return None
        return lig[:, None] | col[None, :]

    def _note_interface(self, g0, g1):
        if g0.shape != g1.shape:
            return
        m = g0 != g1
        if self.freq_lignes is None or (len(self.freq_lignes), len(self.freq_cols)) != m.shape:
            self.freq_lignes, self.freq_cols, self.n_trans = np.zeros(m.shape[0]), np.zeros(m.shape[1]), 0
        self.freq_lignes += m.any(axis=1)
        self.freq_cols += m.any(axis=0)
        self.n_trans += 1

    # ------------------------------------------------------------------ etat
    def _nouveau_niveau(self, frame):
        self.niveau = getattr(frame, "levels_completed", 0) or 0
        self.trans = {}            # (etat, cle) -> etat suivant
        self.restantes = {}        # etat -> liste des cles d'action encore a essayer
        self.chemin = []           # plan en cours : liste de cles d'action
        self.etat = None
        self.depart = None         # v4 : l'etat de debut du niveau (pour extraire la recette)

    # ------------------------------------------------------------------ recette (v4)
    def _recette(self, fin, cle_gagnante):
        """Plus court chemin connu de l'etat de depart du niveau a `fin`, plus le geste gagnant."""
        if self.depart is None:
            return [cle_gagnante]
        voisins = defaultdict(list)
        for (s, cle), s2 in self.trans.items():
            voisins[s].append((cle, s2))
        vu, file = {self.depart}, deque([(self.depart, [])])
        while file:
            s, chemin = file.popleft()
            if s == fin:
                return chemin + [cle_gagnante]
            for cle, s2 in voisins[s]:
                if s2 not in vu:
                    vu.add(s2)
                    file.append((s2, chemin + [cle]))
        return [cle_gagnante]

    def _traduit(self, cle, frame):
        """Un geste de la recette, traduit dans l'image courante ; None s'il ne se traduit pas."""
        acts = actions_disponibles(frame)
        a = GameAction[cle[0]]
        if a not in acts:
            return None
        if a is not GameAction.ACTION6:
            return (cle[0],)
        if len(cle) < 5:
            return cle
        x, y, coul, taille = cle[1], cle[2], cle[3], cle[4]
        obs = P.objets(P.grille(frame), taille_max=TAILLE_MAX_OBJET)
        memes = [o for o in obs if o["couleur"] == coul and o["taille"] == taille] or \
                [o for o in obs if o["couleur"] == coul]
        if not memes:
            return None
        o = min(memes, key=lambda o: abs(o["centre"][1] - x) + abs(o["centre"][0] - y))
        return ("ACTION6", o["centre"][1], o["centre"][0], o["couleur"], o["taille"])

    def _cle_etat(self, frame):
        g = P.grille(frame)
        m = self._masque_interface(g.shape)
        if m is not None:
            g = np.where(m, -1, g).astype(np.int8)       # l'interface ne distingue pas deux etats
        return P.empreinte(g, getattr(frame, "levels_completed", 0) or 0)

    def _candidates(self, frame):
        """Les actions a essayer dans cet etat, en cles hachables."""
        cles = []
        for a in actions_disponibles(frame):
            if SANS_UNDO and a is GameAction.ACTION7:
                continue                                     # v6 : l'annulation n'explore rien
            if a is GameAction.ACTION6:
                g = P.grille(frame)
                obs = P.objets(g, taille_max=TAILLE_MAX_OBJET)
                obs.sort(key=lambda o: o["taille"])          # petits objets d'abord (boutons, pions)
                if CATEGORIES and REPRESENTANTS:
                    # v5c : les 24 plus petits d'abord (l'ordre du v3, efficace sur r11l et vc33),
                    # PUIS un representant de chaque categorie absente (16 au plus). Sur ft09, les
                    # seules cases qui reagissent sont des tuiles de 36 cases : la coupure
                    # « 24 plus petits » les excluait de tous les etats. (v5, representants en
                    # tete : 0,51 % contre 0,56 % — plus de jeux touches, moins d'efficacite.)
                    petits = obs[:MAX_CIBLES]
                    vus = {(o["couleur"], o["taille"]) for o in petits}
                    extra = []
                    for o in obs[MAX_CIBLES:]:
                        if (o["couleur"], o["taille"]) not in vus:
                            extra.append(o)
                            vus.add((o["couleur"], o["taille"]))
                    obs = petits + extra[:16]
                else:
                    obs = obs[:MAX_CIBLES]
                for o in obs:
                    l, c = o["centre"]
                    if CATEGORIES:                           # x = colonne, y = ligne, puis la categorie
                        cles.append(("ACTION6", c, l, o["couleur"], o["taille"]))
                    else:
                        cles.append(("ACTION6", c, l))
            else:
                cles.append((a.name,))
        if CATEGORIES:
            cles = [k for k in cles if not self._inerte(k)]
        # ordre : utilite decroissante ; a utilite egale, le PREMIER representant d'une categorie
        # passe avant ses semblables ; puis hasard (graine) pour departager
        self.rng.shuffle(cles)
        vus, rang = set(), {}
        for k in cles:
            u = self._cle_util(k)
            rang[k] = 0 if u not in vus else 1
            vus.add(u)
        cles.sort(key=lambda k: (-self._taux_utile(k), rang[k] if CATEGORIES else 0))
        return cles

    def _cle_util(self, cle):
        """La cle de la statistique d'utilite : l'action, ou (clic, couleur, taille) en v3."""
        if CATEGORIES and cle[0] == "ACTION6" and len(cle) == 5:
            return ("ACTION6", cle[3], cle[4])
        return cle[0]

    def _inerte(self, cle):
        if not (CATEGORIES and cle[0] == "ACTION6" and len(cle) == 5):
            return False
        e, ch = self.utilite[self._cle_util(cle)]
        return e >= 2 and ch == 0

    def _taux_utile(self, cle):
        e, ch = self.utilite[self._cle_util(cle)]
        bonus = 1.0 if (CATEGORIES and self._cle_util(cle) in self.gagnantes) else 0.0
        return (ch + 1) / (e + 2) + bonus                    # a priori neutre (Laplace)

    @staticmethod
    def _vers_action(cle):
        a = GameAction[cle[0]]
        if a is GameAction.ACTION6:
            return a, {"x": int(cle[1]), "y": int(cle[2])}
        return a, None

    # ---------------------------------------------------------------- decision
    def choisit(self, frame):
        if doit_reset(frame):
            self.chemin = []
            self._derniere = None
            return GameAction.RESET, None
        s = self._cle_etat(frame)
        self.etat = s
        if self.depart is None:
            self.depart = s
        if s not in self.restantes:
            self.restantes[s] = self._candidates(frame)
        # 0. v4 : la recette du niveau precedent, tant qu'elle se traduit et qu'elle agit
        self._en_rejeu = False
        while RECETTE and self.rejeu:
            k = self._traduit(self.rejeu.pop(0), frame)
            if k is not None:
                if k in self.restantes[s]:
                    self.restantes[s].remove(k)
                self._en_rejeu = True
                self._derniere = (s, k)
                return self._vers_action(k)
        # 1. un plan en cours (rejoindre la frontiere) : on le suit
        if self.chemin:
            cle = self.chemin.pop(0)
        # 2. sinon, une action jamais essayee ici
        elif self.restantes[s] and not (CATEGORIES and self._saute_inertes(s)):
            cle = self.restantes[s].pop(0)
        # 3. sinon, le plus court chemin connu vers un etat qui a encore a essayer
        else:
            self.chemin = self._chemin_vers_frontiere(s)
            if self.chemin:
                cle = self.chemin.pop(0)
            else:   # graphe epuise (ou deconnecte) : un coup au hasard pour en sortir
                cles = self._candidates(frame)
                cle = self.rng.choice(cles) if cles else ("ACTION1",)
        self._derniere = (s, cle)
        return self._vers_action(cle)

    def _saute_inertes(self, s):
        """Retire de la tete de liste les clics devenus inertes ; vrai si la liste est vide."""
        while self.restantes[s] and self._inerte(self.restantes[s][0]):
            self.restantes[s].pop(0)
        return not self.restantes[s]

    def _chemin_vers_frontiere(self, depart):
        voisins = defaultdict(list)
        for (s, cle), s2 in self.trans.items():
            voisins[s].append((cle, s2))
        vu = {depart}
        file = deque([(depart, [])])
        while file:
            s, chemin = file.popleft()
            if s != depart and any(not self._inerte(k) for k in self.restantes.get(s, ())):
                return chemin
            for cle, s2 in voisins[s]:
                if s2 not in vu:
                    vu.add(s2)
                    file.append((s2, chemin + [cle]))
        return []

    # ------------------------------------------------------------ apprentissage
    def observe(self, avant, action, data, apres):
        if apres is None:
            return
        if avant is not None and action is not GameAction.RESET \
                and (getattr(apres, "levels_completed", 0) or 0) == (getattr(avant, "levels_completed", 0) or 0):
            self._note_interface(P.grille(avant), P.grille(apres))
        if getattr(self, "_derniere", None) is None:
            return
        s, cle = self._derniere
        self.derniers.append(cle)
        u = self._cle_util(cle)
        if (getattr(apres, "levels_completed", 0) or 0) > self.niveau:
            recette = self._recette(s, cle) if RECETTE else []
            self._nouveau_niveau(apres)               # niveau franchi : graphe neuf
            self.rejeu = recette                      # v4 : rejouee au debut du niveau suivant
            self.utilite[u][0] += 1
            self.utilite[u][1] += 1
            if CATEGORIES:                            # ce qui a precede la victoire passe devant
                self.gagnantes = {self._cle_util(k) for k in self.derniers}
            return
        if getattr(apres, "state", None) is not None and apres.state.name == "GAME_OVER":
            self.rejeu = []                           # v4 : la recette ne mene pas ici, on l'abandonne
        s2 = self._cle_etat(apres)
        change = s2 != s
        if self._en_rejeu and not change:
            self.rejeu = []                           # v4 : un geste de recette sans effet, on l'abandonne
        self.utilite[u][0] += 1
        self.utilite[u][1] += int(change)
        prevu = self.trans.get((s, cle))
        self.trans[(s, cle)] = s2
        if prevu is not None and prevu != s2:
            self.chemin = []                           # le monde a dementi le graphe : replanifier
