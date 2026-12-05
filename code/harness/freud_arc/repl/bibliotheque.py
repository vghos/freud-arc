# -*- coding: utf-8 -*-
"""
LA BIBLIOTHEQUE — CE QU'UN JEU A APPRIS, PROPOSE AUX AUTRES (v4.14)

L'IDEE (de l'utilisateur, 13/10 : « une sorte d'apprentissage en ligne ») : pendant une
soumission, ~110 jeux tournent dans le MEME processus, un fil par jeu. Quand un jeu franchit
un niveau, le modele vient de comprendre quelque chose (« cliquer une tuile change ses
voisines », « la cle doit avoir la forme de la serrure »). Cette lecon, ecrite par le modele
en termes generaux, est deposee ici ; les autres jeux la recoivent comme HYPOTHESE a verifier,
au debut d'un jeu, d'un niveau ou d'une epoque. Aucun poids n'est modifie : c'est
l'apprentissage en ligne a l'echelle du harnais, pour un cout quasi nul.

LES PRECAUTIONS
  - jamais les lecons du meme jeu (en banc, deux passages d'un meme jeu tournent ensemble :
    ce serait une fuite de solution, pas un transfert) ;
  - une lecon par jeu et par niveau (la plus recente), courte, sans coordonnees ;
  - au plus quelques lecons a la fois, jamais deux fois la meme a un jeu ;
  - presentees comme des hypotheses qui ont marche ailleurs, a verifier avant de s'y fier.
"""

import threading
import time

TAILLE_MAX = 240
_LECONS = []
_VERROU = threading.Lock()


def _base(jeu):
    return str(jeu).split("-")[0]


def depose(jeu, niveau, lecon):
    """Range la lecon du jeu pour ce niveau (remplace la precedente du meme niveau). Rend True si elle est neuve."""
    lecon = " ".join(str(lecon or "").split())[:TAILLE_MAX]
    if len(lecon) < 20:
        return False
    with _VERROU:
        for l in _LECONS:
            if l["jeu"] == jeu and l["niveau"] == niveau:
                if l["lecon"] == lecon:
                    return False
                l["lecon"], l["t"] = lecon, time.time()
                return True
        _LECONS.append(dict(jeu=jeu, niveau=niveau, lecon=lecon, t=time.time()))
        return True


def extrait(jeu, deja_vues=(), k=4):
    """Au plus k lecons d'AUTRES jeux, pas encore montrees a ce jeu : la plus profonde de chaque jeu, les plus recentes
    d'abord."""
    with _VERROU:
        autres = [dict(l) for l in _LECONS if _base(l["jeu"]) != _base(jeu) and l["lecon"] not in deja_vues]
    par_jeu = {}
    for l in autres:
        b = _base(l["jeu"])
        if b not in par_jeu or l["niveau"] > par_jeu[b]["niveau"]:
            par_jeu[b] = l
    return [l["lecon"] for l in sorted(par_jeu.values(), key=lambda l: -l["t"])[:k]]


def bilan():
    with _VERROU:
        return dict(lecons=len(_LECONS), jeux=len({_base(l["jeu"]) for l in _LECONS}))
