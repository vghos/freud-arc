# -*- coding: utf-8 -*-
"""
L'ORDONNANCEUR — PARTAGER QUELQUES PLACES DE CALCUL ENTRE ~110 JEUX (v4.8)

LE PROBLEME
  En soumission, le cadre officiel lance les ~110 jeux d'un coup, un fil par jeu, et un
  seul GPU les sert. Si tous demandent le modele en meme temps, chaque reponse se fait
  attendre, et le cache du serveur (les prefixes deja calcules) est sans cesse evince :
  le serveur recalcule au lieu de reflechir. Et un jeu qui pietine depuis deux heures
  consomme autant qu'un jeu qui vient de franchir un niveau.

NOTRE REPONSE (inspiree de ce qui marche en public, concue ici)
  - un nombre fixe de PLACES (requetes de front) ; au-dela, un jeu attend ;
  - un jeu garde sa place le temps d'une ETAPE entiere (jusqu'a 14 appels) : son
    contexte reste chaud dans le cache du serveur pendant qu'il travaille — c'est la
    meme idee que nos epoques (v4.7), a l'echelle de la machine ;
  - les places vont d'abord aux jeux dont la PRIORITE est la meilleure (plus petite) :
    0 = a deja franchi un niveau (il a compris des mecaniques ; les niveaux suivants
    pesent plus), 1 = jeu jeune, 2 = jeu qui pietine ; a priorite egale, au jeu servi
    depuis le plus longtemps (tourniquet : personne n'est oublie).
  Comme un gerant de portefeuille qui donne son capital aux lignes qui rapportent, sans
  jamais couper tout a fait les autres.

FREUD_PLACES=0 (defaut) : sans ordonnanceur (chaque jeu appelle quand il veut).

v4.13 — LA PLACE DANS LE CACHE (mesure du 13/10) : quand les contextes tenus ensemble depassent le cache KV du
serveur, il evince puis recalcule des contextes entiers (88 a 93 % de tout le pre-remplissage). Chaque place
porte donc un POIDS (la taille reelle du contexte du jeu, plus la croissance d'une etape) ; un jeu n'entre que si
la somme des poids tenus reste sous le BUDGET (FREUD_KV_BUDGET : un nombre de jetons, ou « auto » = 85 % du cache
annonce par le serveur dans son journal). Un jeu seul entre toujours (pas d'interblocage).
"""

import heapq
import itertools
import os
import re
import threading
import time
from contextlib import contextmanager


class Ordonnanceur(object):
    def __init__(self, places, budget=0):
        self.places = int(places)
        self.libres = self.places
        self.budget = budget                 # jetons de cache KV pour les places tenues ensemble ; 0 = sans limite
        self.charge = 0                      # somme des poids des places tenues
        self.retenues = 0                    # fois ou le jeu en tete a attendu faute de place dans le cache
        self.cond = threading.Condition()
        self.file = []                       # tas de (priorite, dernier service, numero, jeton)
        self.numero = itertools.count()
        self.servis = 0
        self.attente_totale = 0.0

    def _budget(self):
        """Le budget en jetons, lu une fois que le serveur a demarre (« auto » : son journal)."""
        if isinstance(self.budget, (int, float)):
            return int(self.budget)
        if time.time() - getattr(self, "_dernier_essai", 0.0) < 60.0:
            return 0                         # journal pas encore lisible : on ne le relit qu'une fois par minute
        self._dernier_essai = time.time()
        b = 0
        try:
            chemin = os.environ.get("FREUD_JOURNAL_SERVEUR", "/kaggle/working/serveur.log")
            m = re.findall(r"max_total_num_tokens=(\d+)", open(chemin, encoding="utf-8", errors="replace").read())
            if m:
                b = int(int(m[-1]) * float(os.environ.get("FREUD_KV_FRACTION", "0.85")))
        except Exception:
            b = 0
        if b > 0:
            self.budget = b                  # lu : on n'y revient plus
        return b

    @contextmanager
    def place(self, priorite, dernier_service=0.0, poids=0):
        """Bloque jusqu'a obtenir une place (et, avec un budget, la place dans le cache) ; la rend a la sortie."""
        jeton = object()
        t0 = time.time()
        with self.cond:
            heapq.heappush(self.file, (priorite, dernier_service, next(self.numero), jeton))
            while True:
                if self.libres > 0 and self.file and self.file[0][3] is jeton:
                    b = self._budget()
                    if not b or self.libres == self.places or self.charge + poids <= b:
                        break
                    self.retenues += 1
                self.cond.wait(timeout=5.0)
            heapq.heappop(self.file)
            self.libres -= 1
            poids = poids if self._budget() else 0
            self.charge += poids
            self.servis += 1
            self.attente_totale += time.time() - t0
            self.cond.notify_all()
        try:
            yield
        finally:
            with self.cond:
                self.libres += 1
                self.charge -= poids
                self.cond.notify_all()

    def bilan(self):
        with self.cond:
            return dict(places=self.places, servis=self.servis, en_attente=len(self.file),
                        attente_moyenne_s=round(self.attente_totale / max(self.servis, 1), 1),
                        budget_kv=self.budget, retenues_faute_de_cache=self.retenues)


_UNIQUE = {"o": None}
_VERROU = threading.Lock()


def ordonnanceur():
    """L'ordonnanceur du processus (un seul pour tous les jeux), ou None si FREUD_PLACES vaut 0."""
    places = int(os.environ.get("FREUD_PLACES", "0") or 0)
    if places <= 0:
        return None
    with _VERROU:
        if _UNIQUE["o"] is None:
            kv = (os.environ.get("FREUD_KV_BUDGET", "0") or "0").strip()
            _UNIQUE["o"] = Ordonnanceur(places, budget=("auto" if kv == "auto" else int(float(kv))))
        return _UNIQUE["o"]
