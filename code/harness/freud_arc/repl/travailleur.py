# -*- coding: utf-8 -*-
"""
LE TRAVAILLEUR — UN REPL PYTHON PERSISTANT, UN PAR JEU (agent v3)

POURQUOI UN PROCESSUS A PART : le raisonneur ecrit du code, et ce code peut boucler,
planter ou consommer la memoire. Execute dans le fil du jeu, il bloquerait tout. Ici,
il tourne dans un processus enfant : le harnais peut le couper (echeance) et le relancer
sans perdre l'essentiel (l'historique vit dans le harnais et est re-injecte).

CE QUE LE RAISONNEUR TROUVE DANS SON ESPACE (voir AIDE plus bas)
  G()            l'image courante (numpy, entiers 0-15)
  H              les transitions du niveau en cours : dicts g0, action, x, y, g1, changed
  show(g, r0, r1, c0, c1)   l'image en hexadecimal (ou un morceau)
  diff(a, b)     les cases changees : (ligne, colonne, avant, apres)
  objects(g)     composantes connexes : couleur, taille, boite, centre (notre perception)
  act(a, x, y)   UNE VRAIE ACTION — la seule chose qui compte au score
  undo()         ACTION7 (annulation) si elle existe
  check(predict) rejoue H avec predict(grid, action, x, y) et dit ou il se trompe
  plan(predict, goal, actions, max_depth)   plus court chemin DANS LE MODELE vers goal(grid)
  notes          un dict qui survit d'un niveau a l'autre
Le principe JEPA, sous la forme qui marche ici : predire les consequences d'une action
dans une representation abstraite (le code du raisonneur), verifier, planifier dedans.

PROTOCOLE (stdin/stdout du processus, une ligne JSON par message ; les print du code
du raisonneur sont captures a part et ne polluent jamais le canal)
  harnais -> travailleur : {"type": "code", "code": ...}
                           {"type": "etat", "grille": [[...]], "H": [...], "niveau": n}   (re-injection)
                           {"type": "resultat_action", ...}                              (reponse a act)
  travailleur -> harnais : {"type": "action", "action": "ACTION3", "x": null, "y": null}
                           {"type": "fin", "sortie": "...", "erreur": "..."}
"""

import ast
import contextlib
import inspect
import io
import json
import os
import re
import signal
import sys
import time
import traceback
from collections import deque

import numpy as np

from .monde import ModeleAvatar
from .theorie import Carnet

CANAL_OUT = sys.stdout
CANAL_IN = sys.stdin
# Une execution ne joue pas plus que ca : la boucle reste fermee. v3.1 : 12 -> 6 (le modele sans reflexion
# enchainait des rafales de 12 clics sur une fausse piste). v4.1 : le harnais le releve (FREUD_QUOTA_EXEC), car un
# modele qui reflechit et qui a TROUVE un chemin doit pouvoir l'executer d'un coup (act([...])) ; la sequence
# s'arrete d'elle-meme au premier niveau franchi ou GAME OVER.
ACTIONS_PAR_EXECUTION = int(os.environ.get("FREUD_QUOTA_EXEC", "6"))
# v4.4 : chaque ajout de la v4.3 a son interrupteur, pour les mesurer UN A UN (relectures n° 2)
GARDES = os.environ.get("FREUD_GARDES", "1") == "1"      # geste inutile refuse + sequence arretee sans effet
# v4.9 : une SORTE d'objet (couleur + taille) cliquee INERTES fois sans jamais d'effet sur ce niveau est tenue pour
# inerte : les clics suivants sur elle sont refuses sans cout. v4.6b : sur ft09, 130 clics sur 136 n'ont rien fait.
INERTES = int(os.environ.get("FREUD_INERTES", "3"))
MONDE_ACTIF = os.environ.get("FREUD_MONDE", "1") == "1"  # v4.5 : modele de l'avatar tenu par le code
# v4.10 : quand l'avatar est connu, le CODE calcule les chemins vers les objets saillants et les PROPOSE a chaque
# etape (relectures n° 3, unanimes : « le harnais doit proposer le plan, pas attendre que le modele y pense »)
PROPOSITIONS = os.environ.get("FREUD_PROPOSITIONS", "0") == "1"
# v4.19 : carnet de theorie + detecteur de stagnation (revision forcee apres SEUIL_STAGNATION actions sans effet
# nouveau ET sans mise a jour du carnet) ; la revision forcee se leve avec act(..., force=True).
THEORIE = os.environ.get("FREUD_THEORIE", "0") == "1"
# v4.21 : les fonctions que le modele definit sont gardees (source), annoncees a chaque etape, rejouees apres un
# redemarrage du REPL. Voir patch_v421 : c'est le mecanisme de transfert entre niveaux de la solution publique.
FONCTIONS = os.environ.get("FREUD_FONCTIONS", "0") == "1"
FONCTIONS_MAX = 14                 # fonctions gardees (les plus recentes)
FONCTION_SRC_MAX = 3500            # caracteres de source gardes par fonction
SEUIL_STAGNATION = int(os.environ.get("FREUD_STAGNATION", "12"))
# v4.29 (15/10) — « The real test of intelligence begins when the problem changes » (enonce du concours). Un humain
# remarque ce qui est NOUVEAU au niveau suivant et le teste d'abord ; et il sait qu'il se trompe quand une prediction
# echoue. Nos mesures : nos niveaux suivants ne coutent pas moins cher (26, 17, 28, 53 appels) et check(predict) n'est
# presque jamais appele (1 a 2 fois sur ~4 000 appels).
#   H3 (FREUD_NOUVEAU) : au premier appel d'un nouveau niveau, le CODE dit ce qui est nouveau sur le plateau (couleurs
#      et formes jamais vues aux niveaux precedents, hors jauge) ;
#   H4 (FREUD_SURPRISE) : si le modele tient une fonction predict(grid, action, row, col), le CODE la verifie
#      gratuitement sur ses dernieres actions du niveau et lui montre les ecarts (la surprise, signal d'apprentissage).
# v4.31 (16/10) — H7, LA METHODE DES RAISONNEURS DE POINTE, CALCULEE PAR LE CODE. Etude du 15-16/10 : Sonnet (79/80)
# et Gemini Argon (78/80, sans executer de code) retrouvent la regle exacte des 4 jeux du banc, dont deux ou Qwen fait
# 0, en commencant tous deux par la meme comptabilite : quelles cases changent (le reste est statique : panneaux de
# reference), la taille des changements par sorte d'action, le cout de chaque action sur la jauge (les actions
# GRATUITES sont des sondes), l'inventaire des formes repetees. Une consigne ne fait pas faire cela a Qwen (v57b, H4) ;
# le code le fait et le lui donne.
#   H7a (FREUD_JAUGE_MINCE) : une jauge est une BARRE MINCE (1 a 2 lignes ou colonnes). interface() retenait des bandes
#       de 6 a 8 lignes proches d'un bord (vc33 : lignes 0-7 et 56-63 ; sb26 en partie : l'etagere, lignes 56-61) et
#       le rapport disait « only the INTERFACE changed » quand un anneau de selection apparaissait.
#   H7b (FREUD_ANALYSE) : le bloc « ANALYSIS BY THE CODE » a chaque etape.
JAUGE_MINCE = os.environ.get("FREUD_JAUGE_MINCE", "0") == "1"
ANALYSE = os.environ.get("FREUD_ANALYSE", "0") == "1"
ROTATIONS = os.environ.get("FREUD_ROTATIONS", "0") == "1"      # v4.34 : rotations des objets composites dites
VUE_LETTRES = os.environ.get("FREUD_VUE_LETTRES", "0") == "1"  # v4.34 : show() en lettres, avec des reperes
# v4.34c — LES IMAGES DE L'ANIMATION (FREUD_TIMELINE). Autopsie de sp80 n2 (18/10) : l'agent public a trouve la regle
# en lisant la chronologie de l'animation, image par image (« s2: rows 52-55 ... s5: rows 40-43 » : le liquide monte) ;
# le notre ne recevait que deux moments choisis par le code et jouait a l'aveugle (240 actions contre 28).
TIMELINE = os.environ.get("FREUD_TIMELINE", "0") == "1"
SEG2 = os.environ.get("FREUD_SEG2", "0") == "1"        # v4.35 : segmentation avec le fond, les enfants, shape_rot
# v4.36 (relecture n° 8) : ce que fait le coup gagnant, la mort dans H, les animations longues, les clignotements
COUP_GAGNANT = os.environ.get("FREUD_COUP_GAGNANT", "0") == "1"
H_MORT = os.environ.get("FREUD_H_MORT", "0") == "1"
ANIM_LONGUE = os.environ.get("FREUD_ANIM_LONGUE", "0") == "1"
CLIGNOTE = os.environ.get("FREUD_CLIGNOTE", "0") == "1"
# v4.42 — LE DEBRIEF ET LE PORTAGE (relecture n° 11 : Sonnet A6, Argon L3, GPT L5). T0 (analyse/t0_portage_rejeu.py,
# l74) : le programme qui a gagne un niveau, rejoue a blanc sur le niveau suivant, n'en franchit AUCUN sur 50 (40 plans
# sur 45 sont la liste litterale du niveau d'avant) ; l'agent public reprend ses fonctions dans 87 % de ses niveaux et
# franchit les suivants en 2 a 9 appels. FREUD_DEBRIEF : au niveau franchi, le code demande `solve_level()`, une
# fonction qui LIT le plateau et CALCULE le plan. FREUD_PORTAGE : au debut du niveau suivant (ou quand solve_level
# change), le REPL l'execute A BLANC sur le plateau courant (rien n'est joue) et montre son plan ; il previent si le plan
# ne depend pas du plateau ; rerun() le joue pour de vrai.
DEBRIEF = os.environ.get("FREUD_DEBRIEF", "0") == "1"
PORTAGE = os.environ.get("FREUD_PORTAGE", "0") == "1"
PORTAGE_S = float(os.environ.get("FREUD_PORTAGE_S", "4") or 4)    # secondes au plus pour un essai a blanc
PORTAGE_MAX = 200                                                 # actions au plus dans un plan
# initiales des noms de COULEURS (dans le meme ordre), toutes distinctes : W blanc, l gris clair, g gris, d gris fonce,
# c anthracite, k noir, M magenta, P rose, R rouge, B bleu, L bleu clair, Y jaune, O orange, m bordeaux, G vert, U violet
LETTRES = "WlgdckMPRBLYOmGU"
# v4.34 — LE VRAI BUDGET DU JEU (FREUD_BUDGET_JEU). Autopsie de cn04 (18/10) : notre ligne de statut disait « budget
# 3000 » (notre plafond technique) et le modele en concluait « Budget is 3000 total across 6 levels; plenty », alors
# que la barre du jeu n'en permettait que 32 avant le GAME OVER ; l'agent public, lui, avait compte la barre au 4e tour
# (« real constraint, be efficient »). Le code apprend la barre (freud_arc/apprenant.py : floor(q t + phi), remise a
# zero au GAME OVER) et dit combien d'actions il reste.
BUDGET_JEU = os.environ.get("FREUD_BUDGET_JEU", "0") == "1"
_BUDGET = {"n": -1, "niveau": None, "texte": "", "app": None}
NOUVEAU = os.environ.get("FREUD_NOUVEAU", "0") == "1"
SURPRISE = os.environ.get("FREUD_SURPRISE", "0") == "1"
SURPRISE_K = 6                     # transitions recentes verifiees
SURPRISE_S = 3                     # secondes au plus pour verifier le predict du modele


def _tolerant():
    """v4.24 — INTERFACE TOLERANTE (FREUD_TOLERANT, lue a chaque appel). Mesure du 14/10 sur v55 + v56 (4 116
    appels, analyse/appels_sans_action.py) : 6 % des appels levent une exception, et pres de la moitie viennent de
    NOTRE interface, pas du raisonnement : o.color sur un objet de segmentation (45), act("CLICK:33,21") (36),
    seg[0] ou seg[14:36] (30), inspect.getsource sur une fonction tapee dans le REPL (10). Chaque erreur coute un
    aller-retour (29 s en moyenne). On accepte ces formes ; le code qui marchait deja garde exactement son sens."""
    return os.environ.get("FREUD_TOLERANT", "0") == "1"


# v4.20 (relecture n° 5, point 8.5, verifie par analyse/non_regression_mains.py) : nos garde-fous refusaient 11
# actions de la partie GAGNANTE de g50t. Leur premisse — « meme plateau visible, meme action, donc meme resultat »
# — est FAUSSE des qu'un jeu a un etat cache : g50t est une boucle temporelle, et appuyer contre un mur n'a aucun
# effet visible mais ENREGISTRE la trajectoire du fantome. Un garde-fou faux coute des decouvertes sur 110 jeux
# inconnus. Desormais : il refuse une fois, puis laisse passer ; et au-dela de REFUS_MAX refus sur un niveau, il
# s'eteint pour ce niveau (c'est un jeu ou l'invisible compte).
REFUS_MAX = int(os.environ.get("FREUD_REFUS_MAX", "8"))
# v4.15 : segmentation() signale les objets de MEME FORME a une rotation, un miroir ou une echelle pres. Lecon d'une
# partie jouee a la main (ls20, 13/10) : la cle portee (en bas, agrandie 2 fois) est la serrure (en haut) tournee
# d'un quart de tour ; le modele voyait les deux formes, les croyait decoratives, et ne les comparait jamais.
RELATIONS = os.environ.get("FREUD_RELATIONS", "0") == "1"
SORTIE_MAX = 6000              # caracteres de sortie rendus au raisonneur par execution

HEX = "0123456789abcdef"


def envoie(msg):
    CANAL_OUT.write(json.dumps(msg) + "\n")
    CANAL_OUT.flush()


def recoit():
    ligne = CANAL_IN.readline()
    if not ligne:
        sys.exit(0)
    return json.loads(ligne)


class Monde(object):
    """L'etat que le harnais tient a jour et que les aides lisent."""
    def __init__(self):
        self.grille = np.zeros((64, 64), dtype=np.int16)
        self.H = []
        self.niveau = 0
        self.actions_execution = 0
        self.disponibles = []
        self.bloque = None             # v4.1 : niveau franchi ou GAME OVER pendant l'execution -> plus d'action
        self.rapports = []             # v4.1 : rapports des vraies actions de l'execution (rendus meme sans print)
        self.inutiles = {}             # v4.3 : {(etat sans interface, action, x, y): nombre de refus} (v4.20)
        self.refus = 0                 # v4.20 : refus sur ce niveau ; au-dela de REFUS_MAX, les gardes s'eteignent
        self.revisions = 0             # v4.20b : revisions forcees sur ce niveau (2 au plus)
        self.stagnation_off = False    # v4.20b : le modele a passe outre -> l'invisible compte ici, on se tait
        self.registre = {}             # v4.3 : effets observes sur ce niveau, par sorte d'action
        self.registre_prec = ""        # v4.3 : le registre du niveau precedent (transfert)
        self.dernier_effet = 0         # v4.19 : index d'action du dernier geste a effet visible (stagnation)
        self.transfert = None          # v4.19 : regles confirmees du niveau precedent, a re-verifier
        self.carnet = Carnet()         # v4.19 : hypotheses/regles/inconnues, tenues par le code
        self.compteur = 0
        # v4.4 : compteurs de la partie, pour des mesures plus fines que le score
        self.stats = dict(actions=0, sans_effet=0, sautes=0, coupees=0)
        self.debut_prec = None         # v4.42 : le plateau de depart du niveau precedent (essai a blanc compare)
        self.liste_prec = []           # v4.42 : les actions jouees au niveau precedent (code, x, y)
        self.portage_vu = None         # v4.42 : (niveau, solve_level) deja essayes a blanc
        self.etat = "NOT_FINISHED"     # v4.42 : l'etat du jeu apres la derniere action (WIN : plus de debrief)


M = Monde()


# ---------------------------------------------------------------- aides
def G():
    return M.grille.copy()


def _grille(g):
    """Tolerant : accepte G (la fonction) comme G() (l'image) — erreur frequente du modele (v3.1)."""
    if g is None:
        return M.grille
    if callable(g):
        g = g()
    return np.asarray(g)


BANDE_INTERFACE = 8             # une jauge ou un compteur est colle a un bord (v4.1)


def interface():
    """Lignes et colonnes qui changent a presque chaque action de ce niveau (compteur, jauge d'energie).
    v4.1, deux gardes : (1) la ligne doit changer sous AU MOINS DEUX actions differentes (un clic ailleurs compte
    pour une autre action : les jeux a clic seul n'ont que ACTION6) — sinon un joueur qui
    avance quatre fois a gauche sur la meme ligne faisait passer cette ligne pour une jauge, et ses vrais
    deplacements etaient rapportes comme « interface seule » ; (2) elle doit etre pres d'un bord (bande de 8),
    la ou les jeux mettent leurs jauges. En echange, on detecte des 2 transitions (toutes concordantes) au lieu de 4."""
    n, h, w = 0, M.grille.shape[0], M.grille.shape[1]
    lig = np.zeros(h); col = np.zeros(w)
    act_l = [set() for _ in range(h)]; act_c = [set() for _ in range(w)]
    for t in M.H:
        if t['g0'].shape != t['g1'].shape or t['g0'].shape != M.grille.shape:
            continue
        m = t['g0'] != t['g1']
        ml, mc = m.any(axis=1), m.any(axis=0)
        lig += ml; col += mc; n += 1
        k = (t.get('code', t['action']), t.get('x'), t.get('y'))   # deux clics a des places differentes : deux actions
        for r in np.nonzero(ml)[0]:
            act_l[r].add(k)
        for c in np.nonzero(mc)[0]:
            act_c[c].add(k)
    if n < 2:
        return dict(rows=[], cols=[])
    seuil = 0.7 if n >= 4 else 0.999
    rows = [int(r) for r in np.nonzero(lig / n > seuil)[0]
            if len(act_l[r]) >= 2 and (r < BANDE_INTERFACE or r >= h - BANDE_INTERFACE)]
    cols = [int(c) for c in np.nonzero(col / n > seuil)[0]
            if len(act_c[c]) >= 2 and (c < BANDE_INTERFACE or c >= w - BANDE_INTERFACE)]
    if len(rows) > h // 4:
        rows = []
    if len(cols) > w // 4:
        cols = []
    if JAUGE_MINCE:
        rows, cols = _minces(rows), _minces(cols)
    return dict(rows=rows, cols=cols)


def _minces(idx, epaisseur=2):
    """H7a : ne garde que les bandes contigues d'au plus `epaisseur` lignes (ou colonnes) : une jauge est une barre
    mince ; une bande plus epaisse est une zone de jeu."""
    garde, bande = [], []
    for i in sorted(idx) + [None]:
        if bande and (i is None or i != bande[-1] + 1):
            if len(bande) <= epaisseur:
                garde += bande
            bande = []
        if i is not None:
            bande.append(i)
    return garde


def show(g=None, r0=0, r1=None, c0=0, c1=None):
    g = _grille(g)
    r1 = g.shape[0] if r1 is None else r1
    c1 = g.shape[1] if c1 is None else c1
    # v4.2 : un en-tete en clair. En v4.1, le modele lisait les deux lignes de chiffres des colonnes comme un
    # morceau du plateau et prenait le coin bas-gauche pour le coin haut-droit (ls20, 6 appels perdus).
    if VUE_LETTRES:
        # v4.34 : une LETTRE par case (initiale du nom de la couleur) et des reperes de colonnes tous les 5 et 10.
        # Autopsie du 18/10 : sur cn04 (appel 68) et ls20 (appel 70), notre modele s'est trompe de colonnes en lisant
        # les deux lignes de chiffres de l'en-tete et les cases en hexadecimal ; une lettre se nomme sans table
        # (R = red), une colonne se retrouve au repere le plus proche.
        presentes = sorted(set(int(v) % 16 for v in np.asarray(g[r0:r1, c0:c1]).ravel()))
        print("rows %d-%d, cols %d-%d; one letter per cell: %s" % (
            r0, r1 - 1, c0, c1 - 1, ", ".join("%s=%s(%d)" % (LETTRES[k], COULEURS[k], k) for k in presentes)))
        nums, marques = [" "] * (c1 - c0), [" "] * (c1 - c0)
        for c in range(c0, c1):
            if c % 5 == 0:
                marques[c - c0] = "|" if c % 10 == 0 else "."
            if c % 10 == 0:
                for j, ch in enumerate(str(c)):
                    if c - c0 + j < len(nums):
                        nums[c - c0 + j] = ch
        print("col    " + "".join(nums))
        print("       " + "".join(marques))
        for r in range(r0, r1):
            print("r%-3d   %s" % (r, "".join(LETTRES[int(v) % 16] for v in g[r, c0:c1])))
        return
    print("rows %d-%d (top to bottom), cols %d-%d (left to right); one hex digit per cell = color id"
          % (r0, r1 - 1, c0, c1 - 1))
    print("    " + "".join(str((c // 10) % 10) for c in range(c0, c1)))
    print("    " + "".join(str(c % 10) for c in range(c0, c1)))
    for r in range(r0, r1):
        print("%3d " % r + "".join(HEX[int(v) % 16] for v in g[r, c0:c1]))


def letters(g=None, r0=0, r1=None, c0=0, c1=None):
    """v4.40 (FREUD_ASCII) : le plateau en texte, UNE lettre par case (les lettres de show()) : une liste de chaines,
    letters()[r][c]. 61 appels de S4d (17 jeux) imprimaient G() par ''.join(str(v)) : les couleurs 10 a 15 prennent deux
    caracteres et decalent les colonnes (bp35 : 42 caracteres pour 28 colonnes) ; % 10 confond 4 et 14 (sk48)."""
    g = _grille(g)
    r1 = g.shape[0] if r1 is None else r1
    c1 = g.shape[1] if c1 is None else c1
    return ["".join(LETTRES[int(v) % 16] for v in g[r, c0:c1]) for r in range(r0, r1)]


ASCII = os.environ.get("FREUD_ASCII", "0") == "1"
_CHIFFRES_COLLES = re.compile(r"join\([^\n]*str\(\s*(int\(\s*)?\w+\s*\[|%\s*10\b")


def frames():
    """v4.34c : les images de la derniere action ANIMEE (la premiere est le plateau d'avant), en grilles numpy."""
    suite = getattr(M, "anim_suite", None) or []
    if ANIM_LONGUE and suite:
        idx = getattr(M, "anim_indices", None)
        print("(frames(): %d frames of %s, the last ANIMATED action%s)" % (
            len(suite), getattr(M, "anim_geste", "?"),
            "; repeated frames merged, original numbers %d..%d" % (idx[0], idx[-1]) if idx else ""))
    return [np.asarray(f, dtype=np.int16) for f in suite]


def timeline(limit=24):
    """v4.34c : l'animation de la derniere action animee, pas a pas : ce qui change d'une image a la suivante
    (nombre de cases, zone, transitions de couleurs). Pour voir ce que la derniere image ne montre plus."""
    fs = [np.asarray(f, dtype=np.int16) for f in (getattr(M, "anim_suite", None) or [])]
    idx = getattr(M, "anim_indices", None) if ANIM_LONGUE else None
    if len(fs) < 2:
        print("no animation recorded yet (the last animated action is kept)")
        return
    print("animation of %s: %d frames (frame 0 = board before the action)" % (getattr(M, "anim_geste", "?"), len(fs)))
    lignes = 0
    for k in range(1, len(fs)):
        a, b = fs[k - 1], fs[k]
        if a.shape != b.shape:
            print("step %d: the board changed size" % k)
            continue
        m = a != b
        n = int(m.sum())
        if not n:
            continue
        rs, cs = np.nonzero(m)
        trans = {}
        for r, c in zip(rs.tolist(), cs.tolist()):
            cle = (int(a[r, c]) % 16, int(b[r, c]) % 16)
            trans[cle] = trans.get(cle, 0) + 1
        top = sorted(trans.items(), key=lambda kv: -kv[1])[:3]
        print("step %s: %d cells, rows %d-%d cols %d-%d; %s" % (
            ("%d (frames %d->%d)" % (k, idx[k - 1], idx[k])) if idx and len(idx) == len(fs) else k,
            n, rs.min(), rs.max(), cs.min(), cs.max(),
            ", ".join("%s>%s x%d" % (COULEURS[x], COULEURS[y], v) for (x, y), v in top)))
        lignes += 1
        if lignes >= limit:
            print("... (limit %d steps; timeline(limit=N) for more)" % limit)
            break


def diff(a, b):
    a, b = _grille(a), _grille(b)
    if a.shape != b.shape:
        return [("shape", a.shape, b.shape)]
    rr, cc = np.nonzero(a != b)
    return [(int(r), int(c), int(a[r, c]), int(b[r, c])) for r, c in zip(rr, cc)]


def objects(g=None, background=None, max_size=None):
    """Composantes 4-connexes par couleur (hors fond) : color, size, bbox (r0,c0,r1,c1), center (r,c)."""
    g = _grille(g)
    if background is None:
        v, n = np.unique(g, return_counts=True)
        background = int(v[np.argmax(n)])
    vu = np.zeros(g.shape, dtype=bool)
    out = []
    h, w = g.shape
    for r in range(h):
        for c in range(w):
            if vu[r, c] or g[r, c] == background:
                continue
            col = g[r, c]
            pile, cases = [(r, c)], []
            vu[r, c] = True
            while pile:
                a, b = pile.pop()
                cases.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and not vu[x, y] and g[x, y] == col:
                        vu[x, y] = True
                        pile.append((x, y))
            if max_size is not None and len(cases) > max_size:
                continue
            cs = np.asarray(cases)
            bary = cs.mean(axis=0)
            centre = cs[np.argmin(((cs - bary) ** 2).sum(axis=1))]
            out.append(dict(color=int(col), size=len(cases), bbox=tuple(int(v) for v in (*cs.min(0), *cs.max(0))),
                            center=(int(centre[0]), int(centre[1]))))
    return out


COULEURS = ["white", "lightgray", "gray", "darkgray", "charcoal", "black", "magenta", "pink", "red", "blue",
            "lightblue", "yellow", "orange", "maroon", "green", "purple"]


def _fond(g):
    v, n = np.unique(g, return_counts=True)
    return int(v[np.argmax(n)])


def _composantes(g, fond):
    """Composantes 4-connexes par couleur, hors fond : [(couleur, cases)], et la grille des etiquettes.
    En listes Python : ~10 fois plus rapide que l'indexation numpy case par case — la vue par objets sert
    maintenant a CHAQUE action (rapport de changements, v4.1), elle doit couter quelques millisecondes."""
    L = np.asarray(g).tolist()
    h = len(L)
    w = len(L[0]) if h else 0
    etiq = [[-1] * w for _ in range(h)]
    comps = []
    for r in range(h):
        for c in range(w):
            if etiq[r][c] >= 0 or L[r][c] == fond:
                continue
            col, k = L[r][c], len(comps)
            pile, cases = [(r, c)], []
            etiq[r][c] = k
            while pile:
                a, b = pile.pop()
                cases.append((a, b))
                for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= x < h and 0 <= y < w and etiq[x][y] < 0 and L[x][y] == col:
                        etiq[x][y] = k
                        pile.append((x, y))
            comps.append((col, cases))
    return comps, etiq


def _noeud(k, col, cases):
    """Un objet : boite, centre (la case la plus proche du barycentre : toujours SUR l'objet), signature de forme."""
    r0, r1 = min(a for a, _ in cases), max(a for a, _ in cases)
    c0, c1 = min(b for _, b in cases), max(b for _, b in cases)
    forme = tuple(sorted((a - r0, b - c0) for a, b in cases))
    br = sum(a for a, _ in cases) / float(len(cases))
    bc = sum(b for _, b in cases) / float(len(cases))
    centre = min(cases, key=lambda p: (p[0] - br) ** 2 + (p[1] - bc) ** 2)
    return (Objet if _tolerant() else dict)(
        id=k, color=COULEURS[int(col) % 16], color_id=int(col), size=len(cases), bbox=(r0, c0, r1, c1),
        center=(int(centre[0]), int(centre[1])), shape="%x" % (hash(forme) & 0xFFFFFFFF))


class Objet(dict):
    """Un objet de segmentation() avec l'interface tolerante (v4.24) : un dict, qui se lit aussi par attribut
    (o.color comme o["color"]) — 45 erreurs « 'dict' object has no attribute 'color' » en v55 + v56."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def _forme_rot(cases):
    """v4.35 : signature de forme invariante par rotation d'un quart de tour (la plus petite des quatre formes
    normalisees), et l'angle (0, 90, 180, 270) qui ramene l'objet a cette forme canonique : deux objets de meme
    shape_rot et d'angles differents sont la meme forme, tournee."""
    pts = list(cases)
    meilleur = None
    for k in range(4):
        r0 = min(a for a, _ in pts)
        c0 = min(b for _, b in pts)
        norme = tuple(sorted((a - r0, b - c0) for a, b in pts))
        if meilleur is None or norme < meilleur[0]:
            meilleur = (norme, k)
        pts = [(b, -a) for a, b in pts]
    return "%x" % (hash(meilleur[0]) & 0xFFFFFFFF), 90 * meilleur[1]


def segmentation(g=None, background=None):
    """La vue PAR OBJETS (v4) : c'est elle, et non la grille brute, que le raisonneur doit lire d'abord.
    Chaque objet (4-connexe, une couleur) : id, color (nom), size, bbox (r0, c0, r1, c1), center, shape (signature
    de la forme qui ignore la position : deux objets de meme shape sont identiques, ou le meme qui a bouge),
    inside (id de l'objet qui l'entoure, si sa boite est strictement contenue). adjacency : paires d'ids qui se
    touchent par un cote. Lecon des meilleurs harnais : un modele lit mieux des objets que 4 096 cases."""
    g = _grille(g)
    if background is None:
        background = _fond(g)
    # v4.35 (FREUD_SEG2, relecture n° 7, Argon) : le FOND aussi est decoupe en objets (les murs de ls20 etaient de la
    # couleur dominante, donc invisibles ; le trou de la prise de cn04 aussi), marques background ; chaque objet recoit
    # ses enfants et une signature de forme INVARIANTE PAR ROTATION (shape_rot, et l'angle qui l'y ramene)
    comps, etiq = _composantes(g, -1 if SEG2 else background)
    noeuds = [_noeud(k, col, cases) for k, (col, cases) in enumerate(comps)]
    if SEG2:
        for nd, (col, cases) in zip(noeuds, comps):
            nd["background"] = int(col) == int(background)
            nd["shape_rot"], nd["angle"] = _forme_rot(cases)
    h = len(etiq)
    w = len(etiq[0]) if h else 0
    adj = set()
    for r in range(h):
        er = etiq[r]
        for c in range(w):
            a = er[c]
            if a < 0:
                continue
            if r + 1 < h:
                b = etiq[r + 1][c]
                if b >= 0 and b != a:
                    adj.add((min(a, b), max(a, b)))
            if c + 1 < w:
                b = er[c + 1]
                if b >= 0 and b != a:
                    adj.add((min(a, b), max(a, b)))
    grand = len(noeuds) > 600                 # contenance en O(n^2) : sautee sur les plateaux tres bruites
    for nd in noeuds:
        if grand:
            nd["inside"] = None
            continue
        r0, c0, r1, c1 = nd["bbox"]
        meilleurs = [o for o in noeuds if o["id"] != nd["id"] and o["bbox"][0] < r0 and o["bbox"][1] < c0
                     and o["bbox"][2] > r1 and o["bbox"][3] > c1]
        nd["inside"] = min(meilleurs, key=lambda o: o["size"])["id"] if meilleurs else None
    if SEG2:
        enfants = {}
        for nd in noeuds:
            if nd.get("inside") is not None:
                enfants.setdefault(nd["inside"], []).append(nd["id"])
        for nd in noeuds:
            nd["children"] = enfants.get(nd["id"], [])
    v = Vue(background=COULEURS[background % 16], nodes=noeuds, adjacency=sorted(adj))
    if RELATIONS:
        v["_g"] = g                                  # pour les relations de forme, calculees a l'affichage
    return v


class Vue(dict):
    """Le resultat de segmentation() (v4.2). C'est un dict (seg["nodes"] marche), mais :
    - print(seg) rend un TABLEAU compact (un objet par ligne), pas 4 000 caracteres de dict ;
    - `for o in seg` parcourt les OBJETS (v4.1 : le modele ecrivait `for obj in seg: print(obj)` et ne
      recevait que les trois cles, puis recommencait)."""
    def __iter__(self):
        return iter(self["nodes"])

    def __len__(self):
        return len(self["nodes"])

    def __getitem__(self, k):
        # v4.24 : seg[0] et seg[14:36] indexent les OBJETS, comme `for o in seg` (30 KeyError en v55 + v56) ; une cle
        # texte (seg["nodes"]) garde son sens de dict
        if _tolerant() and isinstance(k, (int, slice)) and not isinstance(k, bool):
            return dict.__getitem__(self, "nodes")[k]
        return dict.__getitem__(self, k)

    def __repr__(self):
        L = ["background %s ; %d objects ; %d touching pairs" % (self["background"], len(self["nodes"]),
                                                                 len(self["adjacency"])),
             ("id  color         size  bbox(r0,c0,r1,c1)   center    shape_rot angle inside children" if SEG2 else
              "id  color      size  bbox(r0,c0,r1,c1)   center    shape     inside")]
        for o in self["nodes"][:80]:
            if SEG2:
                # v4.35 : le fond decoupe (marque *bg) ; shape_rot egal + angle different = la meme forme tournee
                L.append("%-3d %-13s %5d  %-18s  %-8s  %-8s  %-5s %-6s %s" % (
                    o["id"], o["color"] + ("*bg" if o.get("background") else ""), o["size"],
                    "%d,%d,%d,%d" % o["bbox"], "%d,%d" % o["center"], o.get("shape_rot"), o.get("angle"),
                    o["inside"], o.get("children") or ""))
                continue
            L.append("%-3d %-10s %5d  %-18s  %-8s  %-8s  %s" % (o["id"], o["color"], o["size"], "%d,%d,%d,%d" % o["bbox"],
                                                              "%d,%d" % o["center"], o["shape"], o["inside"]))
        if len(self["nodes"]) > 80:
            L.append("... %d more objects (use seg['nodes'])" % (len(self["nodes"]) - 80))
        if RELATIONS and self.get("_g") is not None:
            try:
                rel = relations(self, self["_g"])
            except Exception:
                rel = []
            if rel:
                L.append("SHAPE RELATIONS (same shape up to rotation / mirror / scale; a shape you carry and a shape "
                         "shown elsewhere often have to be made to match):")
                L += ["  " + p for p in rel]
        return chr(10).join(L)

    __str__ = __repr__


_D4 = (
    ("same orientation", lambda r, c: (r, c)),
    ("rotated 90 deg clockwise", lambda r, c: (c, -r)),
    ("rotated 180 deg", lambda r, c: (-r, -c)),
    ("rotated 90 deg counterclockwise", lambda r, c: (-c, r)),
    ("mirrored left-right", lambda r, c: (r, -c)),
    ("mirrored top-bottom", lambda r, c: (-r, c)),
    ("mirrored on the diagonal", lambda r, c: (c, r)),
    ("mirrored on the anti-diagonal", lambda r, c: (-c, -r)),
)


def _petite_forme(o, g):
    """La forme de l'objet ramenee a sa plus grande echelle entiere (un dessin en blocs de s x s cases) : (s, cases)."""
    r0, c0, r1, c1 = o["bbox"]
    sous = np.asarray(g)[r0:r1 + 1, c0:c1 + 1] == o["color_id"]
    h, w = sous.shape
    for s in (5, 4, 3, 2):
        if h % s or w % s or h < s or w < s:
            continue
        blocs = sous.reshape(h // s, s, w // s, s)
        pleins, vides = blocs.all(axis=(1, 3)), (~blocs).all(axis=(1, 3))
        if (pleins | vides).all():
            return s, frozenset(zip(*np.nonzero(pleins)))
    return 1, frozenset(zip(*np.nonzero(sous)))


def _norme(cases):
    r0 = min(r for r, _ in cases)
    c0 = min(c for _, c in cases)
    return frozenset((int(r - r0), int(c - c0)) for r, c in cases)


def relations(seg=None, g=None, k=8):
    """Les paires d'objets de MEME FORME a une rotation, un miroir ou une echelle pres (pas les copies identiques,
    deja visibles par `shape` ; pas les rectangles pleins, trop communs). Rend des phrases."""
    g = _grille(g)
    seg = seg if seg is not None else segmentation(g)
    formes = []
    for o in seg["nodes"]:
        if o["size"] < 3 or len(formes) > 300:
            continue
        s, cases = _petite_forme(o, g)
        r0, c0, r1, c1 = o["bbox"]
        if len(cases) < 3 or len(cases) == ((r1 - r0 + 1) // s) * ((c1 - c0 + 1) // s):
            continue                                   # trop petit, ou rectangle plein
        formes.append((o, s, _norme(cases)))
    phrases, relies = [], set()
    for i, (a, sa, fa) in enumerate(formes):
        if a["id"] in relies:
            continue                                   # chaque groupe est rapporte a son premier objet
        for b, sb, fb in formes[i + 1:]:
            if b["id"] in relies or len(fa) != len(fb) or (fa == fb and sa == sb):
                continue
            for nom, t in _D4:
                if _norme([t(r, c) for r, c in fa]) == fb:
                    ech = ("" if sa == sb else (", scaled x%g" % (sb / float(sa))))
                    coul = "" if a["color_id"] == b["color_id"] else ", other color"
                    if nom == "same orientation" and not ech:
                        break
                    relies.add(b["id"])
                    phrases.append("#%d (%s at %d,%d) has the shape of #%d (%s at %d,%d) %s%s%s" % (
                        b["id"], b["color"], b["center"][0], b["center"][1], a["id"], a["color"],
                        a["center"][0], a["center"][1], nom, ech, coul))
                    break
            if len(phrases) >= k:
                return phrases
    return phrases


# ---------------------------------------------------------------- ce qui a change, par objets (v4.1)
def _decrit(o):
    r0, c0, r1, c1 = o["bbox"]
    h, w = r1 - r0 + 1, c1 - c0 + 1
    forme = "%dx%d" % (h, w) + ("" if o["size"] == h * w else " (%d cells)" % o["size"])
    ou = ("at (%d,%d)" % (r0, c0)) if h == w == 1 else ("at rows %d-%d cols %d-%d" % (r0, r1, c0, c1))
    return "%s %s %s" % (o["color"], forme, ou)


def _recouvre(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _uniformes(g, k, dr, dc):
    """Part des tuiles k x k (decalees de dr, dc) d'une seule couleur, et la grille reduite."""
    h, w = g.shape
    nr, nc = (h - dr) // k, (w - dc) // k
    if nr < 2 or nc < 2:
        return 0.0, None
    t = g[dr:dr + nr * k, dc:dc + nc * k].reshape(nr, k, nc, k).transpose(0, 2, 1, 3).reshape(nr, nc, k * k)
    uni = (t == t[:, :, :1]).all(axis=2)
    return float(uni.mean()), t[:, :, 0]


def coarse(g=None, k=None):
    """Le plateau REDUIT, une case par tuile (v4.3). Beaucoup de jeux dessinent leurs pieces en tuiles de 2x2 a
    8x8 cases : on cherche la plus grande taille k (et son decalage) pour laquelle >= 90 % des tuiles sont d'une
    seule couleur, puis on imprime une lettre par tuile ('?' = tuile mixte). En v4.2, sur ft09, le modele a passe
    une demi-douzaine d'appels a se construire cette vue lui-meme. Rend (k, dr, dc) : la tuile (i, j) couvre les
    lignes dr+k*i .. dr+k*i+k-1 et les colonnes dc+k*j .. ; son centre est (dr + k*i + k//2, dc + k*j + k//2)."""
    g = _grille(g)
    meilleur = None
    for kk in ([int(k)] if k else [8, 6, 5, 4, 3, 2]):           # la plus grande taille qui tient d'abord
        essais = [(_uniformes(g, kk, dr, dc), dr, dc) for dr in range(kk) for dc in range(kk)]
        (p, red), dr, dc = max(essais, key=lambda e: e[0][0])
        if red is not None and (k or p >= 0.9):
            meilleur = (kk, dr, dc, p, red)
            break
    if meilleur is None:
        print("no tile size found (the board is drawn cell by cell): use segmentation() and show()")
        return None
    kk, dr, dc, p, red = meilleur
    _, mix = _uniformes(g, kk, dr, dc)
    h, w = g.shape
    nr, nc = (h - dr) // kk, (w - dc) // kk
    t = g[dr:dr + nr * kk, dc:dc + nc * kk].reshape(nr, kk, nc, kk).transpose(0, 2, 1, 3).reshape(nr, nc, kk * kk)
    uni = (t == t[:, :, :1]).all(axis=2)
    print("tiles of %dx%d cells (offset row %d, col %d; %.0f%% uniform); tile (i, j) has center cell (row %d+%d*i, "
          "col %d+%d*j); one hex digit per tile = color id, '?' = mixed tile" % (kk, kk, dr, dc, 100 * p,
                                                                                 dr + kk // 2, kk, dc + kk // 2, kk))
    print("     " + "".join(str((j // 10) % 10) for j in range(nc)))
    print("     " + "".join(str(j % 10) for j in range(nc)))
    for i in range(nr):
        print("%3d  " % i + "".join(HEX[int(red[i, j]) % 16] if uni[i, j] else "?" for j in range(nc)))
    return kk, dr, dc


def _composites(g, fond, vl, lig, col):
    """Objets COMPOSITES : regions 4-connexes de cases hors fond, toutes couleurs confondues (une piece blanche et
    ses pieces rouges collees), qui touchent le changement et ne sont pas l'interface. Rend [[(r, c, couleur)]]."""
    L = np.asarray(g).tolist()
    h, w = len(L), len(L[0])
    vu = [[False] * w for _ in range(h)]
    out = []
    for r in range(h):
        for c in range(w):
            if vu[r][c] or L[r][c] == fond:
                continue
            pile, cases = [(r, c)], []
            vu[r][c] = True
            while pile:
                x, y = pile.pop()
                cases.append((x, y, L[x][y]))
                for p, q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= p < h and 0 <= q < w and not vu[p][q] and L[p][q] != fond:
                        vu[p][q] = True
                        pile.append((p, q))
            if len(cases) < 4 or len(cases) > 1500 or not any(vl[x][y] for x, y, _ in cases):
                continue
            rs, cs = [x for x, _, _ in cases], [y for _, y, _ in cases]
            if set(range(min(rs), max(rs) + 1)) <= lig or set(range(min(cs), max(cs) + 1)) <= col:
                continue
            out.append(cases)
    return out


def _norme_coul(cases):
    r0, c0 = min(x for x, _, _ in cases), min(y for _, y, _ in cases)
    return frozenset((x - r0, y - c0, k) for x, y, k in cases)


def _tourne_cw(s):
    """Un quart de tour dans le sens des aiguilles d'une montre, puis normalise."""
    hmax = max(x for x, _, _ in s)
    return _norme_coul([(y, hmax - x, k) for x, y, k in s])


def _rotations(a, b, fond, vl, lig, col):
    """v4.34 (FREUD_ROTATIONS) : les composites de a retrouves dans b TOURNES d'un, deux ou trois quarts de tour."""
    ca, cb = _composites(a, fond, vl, lig, col), _composites(b, fond, vl, lig, col)
    res, pris = [], set()
    for A in ca:
        na = _norme_coul(A)
        tours = [na]
        for _ in range(3):
            tours.append(_tourne_cw(tours[-1]))
        for j, B in enumerate(cb):
            if j in pris or len(B) != len(A):
                continue
            nb = _norme_coul(B)
            if nb == na:
                break                                 # simple translation : les deplacements par piece la disent
            k = next((k for k in (1, 2, 3) if tours[k] == nb), None)
            if k is None:
                continue
            pris.add(j)
            couleurs = sorted(set(COULEURS[int(x) % 16] for _, _, x in A))
            ra = [x for x, _, _ in A]; cA = [y for _, y, _ in A]
            rb = [x for x, _, _ in B]; cB = [y for _, y, _ in B]
            sens = {1: "90 degrees CLOCKWISE", 2: "180 degrees", 3: "90 degrees COUNTERCLOCKWISE"}[k]
            res.append(dict(phrase="ROTATED %s: object of colors %s (%d cells) at rows %d-%d cols %d-%d -> rows %d-%d "
                                   "cols %d-%d (same shape, turned)" % (sens, "+".join(couleurs), len(A), min(ra),
                                                                         max(ra), min(cA), max(cA), min(rb), max(rb),
                                                                         min(cB), max(cB)),
                            cases_a=set((x, y) for x, y, _ in A), cases_b=set((x, y) for x, y, _ in B)))
            break
    return res


def changes(a=None, b=None, limit=6, itf=None):
    """Ce qui a change entre deux images, PAR OBJETS : deplace (de combien), recolore, deforme, apparu, disparu ;
    hors interface (compteur, jauge). Sans argument : la derniere transition de H. Rend une liste de phrases.
    POURQUOI : « 14 cases changees ; premieres : (12, 30, 0, 8)... » oblige le modele a reconstruire lui-meme
    qu'un objet rouge 2x2 a glisse d'une case vers le haut. On lui donne directement la phrase."""
    if a is None and b is None:
        if not M.H:
            return []
        a, b = M.H[-1]["g0"], M.H[-1]["g1"]
    if RAPPORT2:
        return _changes2(a, b, limit=limit, itf=itf)
    a, b = _grille(a), _grille(b)
    if a.shape != b.shape:
        return ["the board changed size: %s -> %s" % (tuple(a.shape), tuple(b.shape))]
    m = a != b
    if not m.any():
        return []
    if itf is None:
        itf = interface()
    lig, col = set(itf["rows"]), set(itf["cols"])
    # cases changees ET leurs voisines : un objet qui grandit d'une case n'a lui-meme aucune case changee
    v = m.copy()
    v[1:] |= m[:-1]; v[:-1] |= m[1:]; v[:, 1:] |= m[:, :-1]; v[:, :-1] |= m[:, 1:]
    vl = v.tolist()
    fond = _fond(a)

    def touches(g):
        comps, _ = _composantes(g, fond)
        out = []
        for k, (c, cases) in enumerate(comps):
            if any(vl[r][q] for r, q in cases):
                o = _noeud(k, c, cases)
                r0, c0, r1, c1 = o["bbox"]
                if not (set(range(r0, r1 + 1)) <= lig or set(range(c0, c1 + 1)) <= col):
                    o["_cases"] = cases
                    out.append(o)
        return out

    va, vb = touches(a), touches(b)
    phrases = []
    if ROTATIONS:
        # v4.34 : un objet COMPOSITE (plusieurs couleurs collees) qui a tourne d'un quart de tour. Autopsie de cn04
        # (18/10) : SPACE fait tourner la piece blanche et ses deux pieces rouges ; nos rapports disaient « reshaped »
        # et des deplacements incoherents (-6,-3) et (-12,-9) pour les rouges ; l'agent public lisait « rotated_by 90 »
        # et passait directement au plan. On le dit en une phrase, et ses pieces ne sont plus decrites une a une.
        for tourne in _rotations(a, b, fond, vl, lig, col):
            phrases.append(tourne["phrase"])
            dedans_a, dedans_b = tourne["cases_a"], tourne["cases_b"]
            va = [o for o in va if not set(o["_cases"]) <= dedans_a]
            vb = [n for n in vb if not set(n["_cases"]) <= dedans_b]
    cle = lambda o: (o["color_id"], o["shape"], o["bbox"])
    ka, kb = set(cle(o) for o in va), set(cle(o) for o in vb)
    va = [o for o in va if cle(o) not in kb]      # inchanges (voisins d'un changement) : rien a dire
    vb = [o for o in vb if cle(o) not in ka]
    for o in list(va):                            # 1. deplace : meme couleur, meme forme
        if o not in va:
            continue                              # deja traite avec son groupe d'objets identiques
        cands = [n for n in vb if n["color_id"] == o["color_id"] and n["shape"] == o["shape"]]
        if cands:
            n = min(cands, key=lambda n: abs(n["bbox"][0] - o["bbox"][0]) + abs(n["bbox"][1] - o["bbox"][1]))
            groupe = [x for x in va if x["color_id"] == o["color_id"] and x["shape"] == o["shape"]]
            avant_id = len(groupe)
            uniforme = False
            if avant_id == len(cands):
                # plusieurs objets identiques qui glissent tous du MEME vecteur : rien d'ambigu
                ga = sorted(groupe, key=lambda x: x["bbox"][:2])
                gb = sorted(cands, key=lambda x: x["bbox"][:2])
                uniforme = len(set((y["bbox"][0] - x["bbox"][0], y["bbox"][1] - x["bbox"][1])
                                   for x, y in zip(ga, gb))) == 1
            if ROTATIONS and not uniforme and (avant_id > 1 or len(cands) > 1 or avant_id != len(cands)):
                # v4.35 (relecture n° 7) : plusieurs objets identiques, ou un qui a disparu sous un autre : l'appariement
                # est INCERTAIN ; on le dit au lieu d'inventer un saut (cn04, appel 15 : « moved by (+6,-15) »)
                phrases.append("%d identical %s changed place (before: %s ; after: %s) - which went where is "
                               "ambiguous" % (avant_id, _decrit(o).split(" at ")[0],
                                              ", ".join("rows %d-%d cols %d-%d" % (x["bbox"][0], x["bbox"][2],
                                                                                   x["bbox"][1], x["bbox"][3])
                                                        for x in va if x["color_id"] == o["color_id"]
                                                        and x["shape"] == o["shape"]),
                                              ", ".join("rows %d-%d cols %d-%d" % (x["bbox"][0], x["bbox"][2],
                                                                                   x["bbox"][1], x["bbox"][3])
                                                        for x in cands)))
                for x in [x for x in va if x["color_id"] == o["color_id"] and x["shape"] == o["shape"]]:
                    va.remove(x)
                for x in cands:
                    vb.remove(x)
                continue
            phrases.append("moved by (%+d,%+d) [rows, cols]: %s -> rows %d-%d cols %d-%d"
                           % (n["bbox"][0] - o["bbox"][0], n["bbox"][1] - o["bbox"][1], _decrit(o),
                              n["bbox"][0], n["bbox"][2], n["bbox"][1], n["bbox"][3]))
            va.remove(o)
            vb.remove(n)
    for o in list(va):                            # 2. recolore : meme forme, meme place
        cands = [n for n in vb if n["shape"] == o["shape"] and n["bbox"] == o["bbox"]]
        if cands:
            phrases.append("recolored %s -> %s" % (_decrit(o), cands[0]["color"]))
            va.remove(o)
            vb.remove(cands[0])
    for o in list(va):                            # 3. deforme : meme couleur, boites qui se recouvrent
        cands = [n for n in vb if n["color_id"] == o["color_id"] and _recouvre(n["bbox"], o["bbox"])]
        if cands:
            n = max(cands, key=lambda n: n["size"])
            if _decrit(o) != _decrit(n):      # meme boite, meme taille : une zone dont un objet a traverse les trous
                phrases.append("%s %s -> %s" % ("grew" if n["size"] > o["size"] else "shrank" if n["size"] < o["size"]
                                                else "reshaped", _decrit(o), _decrit(n)))
            va.remove(o)
            vb.remove(n)
    phrases += ["disappeared: %s" % _decrit(o) for o in va]
    phrases += ["appeared: %s" % _decrit(n) for n in vb]
    if len(phrases) > limit:
        phrases = phrases[:limit] + ["... and %d more object changes" % (len(phrases) - limit)]
    return phrases


# ---------------------------------------------------------------- v4.40 : les rapports d'action refaits
# Relecture n° 10 (19/10 ; Argon et Sonnet, autopsie differentielle de bp35, dc22, sk48, tu93 et wa30). Defauts
# mesures sur les 2 346 appels de S4d (analyse/frequences_n10.py) :
#   - la barre du jeu (minuteur, compteur de coups) decrite comme un objet (« shrank white 1x64 ») : 15,5 % des appels,
#     25 jeux ; interface() ne la reconnait qu'apres deux actions DIFFERENTES, donc jamais aux premieres actions ;
#   - les lignes des sequences coupees a 170 caracteres : 12,2 %, 21 jeux ; le mouvement de l'avatar tombait dans la
#     coupe (wa30, appel 5 : sept actions contre un mur, et rien ne le disait) ;
#   - « N identical ... which went where is ambiguous » : 8,6 %, 18 jeux ; sk48 : la tete qui monte COUVRE un tiret
#     du rail et en DECOUVRE un autre, et le rapport inventait un tiret qui descend de 6 ;
#   - l'animation comparee a l'image FINALE : 7,2 %, 17 jeux ; le mouvement y est dit a rebours (bp35 : un LEFT
#     rapporte « moved by (+0,+3) »).
# FREUD_RAPPORT2=1 : barres reconnues des la premiere action et resumees en fin de ligne ; objets couverts ou
# decouverts dits tels ; ordre fixe des phrases (deplacements d'abord, grandes regions a la fin) ; transitions de
# couleurs case par case quand un grand objet change de taille ; animation comparee au plateau d'AVANT l'action ;
# lignes de sequence coupees entre deux phrases, jamais au milieu d'un deplacement ; cible du clic nommee ; ce que le
# coup fatal a fait, dans le rapport d'un GAME OVER.
RAPPORT2 = os.environ.get("FREUD_RAPPORT2", "0") == "1"


def _course(ligne, c0, c1, couleur):
    """La plus longue suite de cases de `couleur` sur `ligne` qui contient les cases c0..c1 : (debut, fin)."""
    s, e = c0, c1
    while s - 1 >= 0 and ligne[s - 1] == couleur:
        s -= 1
    while e + 1 < len(ligne) and ligne[e + 1] == couleur:
        e += 1
    return s, e


def _barres(a, b, m, fond):
    """v4.40 : les cases changees qui appartiennent a une BARRE : une suite d'une couleur (hors fond), epaisse de 1 ou 2,
    qui raccourcit ou s'allonge de 1 a 3 cases par UN bout ; longue d'au moins 8 cases pres d'un bord (bande de
    BANDE_INTERFACE), d'au moins 32 ailleurs (sb26 : la barre de la rangee 53), ou accrochee au bord du plateau sur les
    deux rangees exterieures (m0r0 : des barres qui naissent dans les coins). Une seule action suffit (interface() en
    demande deux, differentes). Une suite qui glisse (meme couleur, autant de cases gagnees que perdues sur la ligne)
    n'est pas une barre. Rend (masque des cases, phrases)."""
    pris = np.zeros(m.shape, dtype=bool)
    fusion = {}
    for sens in (0, 1):                          # 0 : barres horizontales, lues par ligne ; 1 : verticales, ensuite
        cands = []                               # (sens, ligne, couleur, avant, apres, cases)
        A, B, Mk = (a, b, m) if sens == 0 else (a.T, b.T, m.T)
        n = A.shape[0]
        for r in np.nonzero(Mk.any(axis=1))[0]:
            r = int(r)
            bande = not (BANDE_INTERFACE <= r < n - BANDE_INTERFACE)
            la, lb = A[r].tolist(), B[r].tolist()
            cs = [int(c) for c in np.nonzero(Mk[r])[0]]
            runs, deb = [], cs[0]
            for i in range(1, len(cs) + 1):
                if i == len(cs) or cs[i] != cs[i - 1] + 1:
                    runs.append((deb, cs[i - 1]))
                    if i < len(cs):
                        deb = cs[i]
            for c0, c1 in runs:
                k = c1 - c0 + 1
                co, cn = set(la[c0:c1 + 1]), set(lb[c0:c1 + 1])
                if k > 3 or len(co) != 1 or len(cn) != 1:
                    continue
                co, cn = co.pop(), cn.pop()
                for coul, ligne, G_, signe in ((co, la, A, -1), (cn, lb, B, +1)):
                    if coul == fond:
                        continue
                    s, e = _course(ligne, c0, c1, coul)
                    accrochee = (r <= 1 or r >= n - 2) and (s == 0 or e == len(ligne) - 1)
                    if (e - s + 1 < 8 and not accrochee) or (s != c0 and e != c1):
                        continue                 # trop courte, ou les cases changees ne sont pas a un bout
                    if not bande and e - s + 1 < 32:
                        continue                 # loin des bords, seule une tres longue ligne est une barre (sb26 : 53)
                    epais = [q for q in (r - 1, r + 1) if 0 <= q < n
                             and sum(1 for c in range(s, e + 1) if G_[q][c] == coul) > 0.5 * (e - s + 1)]
                    if len(epais) == 2 or (e - s + 1 < 8 and epais) or ((r == 0 or r == n - 1) and epais):
                        continue                 # une region epaisse, un petit bloc dans un coin, ou le bord d'un
                        #                          panneau (dc22 : la colonne 0 du panneau gris), pas une barre
                    longueur = e - s + 1
                    avant, apres = (longueur, longueur - k) if signe < 0 else (longueur - k, longueur)
                    cases = [(r, c) if sens == 0 else (c, r) for c in range(c0, c1 + 1)]
                    if all(pris[p] for p in cases):
                        continue                 # deja dans une barre horizontale (bp35 : le pixel violet du coin)
                    cands.append((sens, r, int(coul), avant, apres, cases))
        net = {}
        for _, r, coul, avant, apres, _ in cands:
            net[(r, coul)] = net.get((r, coul), 0) + (apres - avant)
        for _, r, coul, avant, apres, cases in cands:
            if net[(r, coul)] == 0:
                continue                         # autant de gagne que de perdu : un objet qui glisse
            for p in cases:
                pris[p] = True
            fusion.setdefault((sens, coul, avant, apres), []).append(r)
    par_lieu = {}
    for (sens, coul, avant, apres), rs in fusion.items():
        rs = sorted(set(rs))
        blocs = [[rs[0]]]
        for r in rs[1:]:
            if r == blocs[-1][-1] + 1:
                blocs[-1].append(r)
            else:
                blocs.append([r])
        for bloc in blocs:
            par_lieu.setdefault((sens, tuple(bloc)), []).append((coul, avant, apres))
    phrases = []
    for (sens, rs), couleurs in sorted(par_lieu.items(), key=lambda kv: (kv[0][0], kv[0][1][0])):
        ou = ("%s %d" % ("row" if sens == 0 else "col", rs[0])) if len(rs) == 1 else (
            "%s %d-%d" % ("rows" if sens == 0 else "cols", rs[0], rs[-1]))
        couleurs.sort(key=lambda x: -max(x[1], x[2]))
        if len(couleurs) == 1:
            coul, avant, apres = couleurs[0]
            phrases.append("bar at %s (%s): %d -> %d cells" % (ou, COULEURS[coul % 16], avant, apres))
        else:
            phrases.append("bar at %s: %s" % (ou, ", ".join("%s %d -> %d cells" % (COULEURS[c % 16], x, y)
                                                            for c, x, y in couleurs)))
    return pris, phrases


def _transitions(a, b, m, k=4, entete="cells: "):
    """v4.40 : les changements CASE PAR CASE, groupes par couleur d'avant et d'apres : « 5 black->lightblue at rows
    35-39 cols 26-26 ». bp35 : la poche noire que le plongeur emporte ne se voyait que la (le rapport par objets disait
    « grew lightblue 1529 -> 1533 cells ») ; l'agent public la lit dans ses transitions de couleurs."""
    rr, cc = np.nonzero(m)
    groupes = {}
    for r, c in zip(rr.tolist(), cc.tolist()):
        groupes.setdefault((int(a[r, c]), int(b[r, c])), []).append((r, c))
    out = []
    for (x, y), cases in sorted(groupes.items(), key=lambda kv: -len(kv[1]))[:k]:
        rs, cs = [r for r, _ in cases], [c for _, c in cases]
        out.append("%d %s->%s at rows %d-%d cols %d-%d" % (len(cases), COULEURS[x % 16], COULEURS[y % 16], min(rs),
                                                           max(rs), min(cs), max(cs)))
    if len(groupes) > k:
        out.append("+%d other color changes" % (len(groupes) - k))
    return entete + ", ".join(out)


def _sous(g, cases, couleur, fond):
    """Les couleurs qui recouvrent TOUTES ces cases (aucune n'est du fond ni de `couleur`) : « magenta », « gray+red » ;
    None sinon."""
    vals = set(int(g[r][c]) for r, c in cases)
    if not vals or fond in vals or couleur in vals:
        return None
    return "+".join(COULEURS[v % 16] for v in sorted(vals))


def _amas(objets):
    """v4.40 : les objets dont les cases se touchent (8-voisinage), reunis. Le bras de sk48 fait de sept pieces de deux
    couleurs est UN objet qui s'allonge, pas sept apparitions ; la tete et son bras, un seul corps qui monte."""
    ou = {}
    for i, o in enumerate(objets):
        for p in o["_cases"]:
            ou[p] = i
    pere = list(range(len(objets)))

    def racine(i):
        while pere[i] != i:
            pere[i] = pere[pere[i]]
            i = pere[i]
        return i
    for i, o in enumerate(objets):
        for r, c in o["_cases"]:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    j = ou.get((r + dr, c + dc))
                    if j is not None and j != i:
                        x, y = racine(i), racine(j)
                        if x != y:
                            pere[x] = y
    groupes = {}
    for i in range(len(objets)):
        groupes.setdefault(racine(i), []).append(objets[i])
    return list(groupes.values())


def _decrit_amas(objs):
    """Un objet seul : _decrit() ; deux ou trois pieces collees : « red 2x2 + yellow 2x2 (together) at rows 20-21 cols
    10-13 » (un joueur et la caisse qu'il pousse restent nommes) ; davantage : « gray+lightgray object (12 cells, 7
    pieces) at rows 38-39 cols 23-28 » (les couleurs de la plus etendue a la moins etendue)."""
    if len(objs) == 1:
        return _decrit(objs[0])
    if len(objs) <= 3:
        return "%s (together) at %s" % (" + ".join(_decrit(o).split(" at ")[0] for o in
                                                   sorted(objs, key=lambda o: -o["size"])), _boite_amas(objs))
    tailles = {}
    for o in objs:
        tailles[o["color"]] = tailles.get(o["color"], 0) + o["size"]
    rs = [o["bbox"][0] for o in objs] + [o["bbox"][2] for o in objs]
    cs = [o["bbox"][1] for o in objs] + [o["bbox"][3] for o in objs]
    return "%s object (%d cells, %d pieces) at rows %d-%d cols %d-%d" % (
        "+".join(sorted(tailles, key=lambda k: -tailles[k])), sum(tailles.values()), len(objs), min(rs), max(rs),
        min(cs), max(cs))


def _boite_amas(objs):
    rs = [o["bbox"][0] for o in objs] + [o["bbox"][2] for o in objs]
    cs = [o["bbox"][1] for o in objs] + [o["bbox"][3] for o in objs]
    return "rows %d-%d cols %d-%d" % (min(rs), max(rs), min(cs), max(cs))


def _changes2(a, b, limit=6, itf=None):
    """v4.40 (FREUD_RAPPORT2) : changes() refait, meme vocabulaire (« moved by (dr,dc) [rows, cols]: ... »).
    (1) Les barres pres d'un bord sont resumees a la fin (« bar at row 63 (white): 64 -> 63 cells »).
    (2) Un objet qui passe sous un corps en mouvement, et son jumeau qui reapparait la ou ce corps etait, sont dits
        « covered » et « uncovered », pas « moved » (le rail de sk48).
    (3) Les pieces collees qui bougent du meme vecteur forment UN corps, et une seule phrase ; de meme pour les pieces
        collees qui apparaissent ou disparaissent ensemble.
    (4) Des objets identiques sans appariement sur : appariement au plus proche, DIT suppose, seulement si un vecteur
        domine ; sinon, leur nombre avant et apres.
    (5) Deux regions qui se rejoignent : « merged » ; une region coupee : « split ».
    (6) Les phrases sont rangees : deplacements, couverts et decouverts, recolores, apparitions et disparitions,
        changements de taille ; dans chaque rang, du plus grand au plus petit. Puis les cases qu'aucune phrase
        n'explique (80 au plus), par couleurs d'avant et d'apres, et les barres."""
    a, b = _grille(a), _grille(b)
    if a.shape != b.shape:
        return ["the board changed size: %s -> %s" % (tuple(a.shape), tuple(b.shape))]
    m = a != b
    if not m.any():
        return []
    if itf is None:
        itf = interface()
    lig, col = set(itf["rows"]), set(itf["cols"])
    fond = _fond(a)
    pris, barres = _barres(a, b, m, fond)
    m = m & ~pris
    if not m.any():
        return barres
    v = m.copy()
    v[1:] |= m[:-1]; v[:-1] |= m[1:]; v[:, 1:] |= m[:, :-1]; v[:, :-1] |= m[:, 1:]
    vl = v.tolist()
    L_a, L_b = a.tolist(), b.tolist()

    def touches(g):
        comps, _ = _composantes(g, fond)
        out = []
        for k, (c, cases) in enumerate(comps):
            if any(vl[r][q] for r, q in cases):
                o = _noeud(k, c, cases)
                r0, c0, r1, c1 = o["bbox"]
                if not (set(range(r0, r1 + 1)) <= lig or set(range(c0, c1 + 1)) <= col):
                    o["_cases"] = cases
                    out.append(o)
        return out

    va, vb = touches(a), touches(b)
    ph = []                                       # (rang, -taille, phrase)
    expl = set()                                  # les cases changees qu'une phrase explique
    if ROTATIONS:
        for tourne in _rotations(a, b, fond, vl, lig, col):
            ph.append((0, -len(tourne["cases_a"]), tourne["phrase"]))
            dedans_a, dedans_b = tourne["cases_a"], tourne["cases_b"]
            expl |= dedans_a | dedans_b
            va = [o for o in va if not set(o["_cases"]) <= dedans_a]
            vb = [n for n in vb if not set(n["_cases"]) <= dedans_b]
    cle = lambda o: (o["color_id"], o["shape"], o["bbox"])
    ka, kb = set(cle(o) for o in va), set(cle(o) for o in vb)
    va = [o for o in va if cle(o) not in kb]
    vb = [o for o in vb if cle(o) not in ka]
    vec = lambda x, y: (y["bbox"][0] - x["bbox"][0], y["bbox"][1] - x["bbox"][1])
    proche = lambda x, y: abs(y["bbox"][0] - x["bbox"][0]) + abs(y["bbox"][1] - x["bbox"][1])
    # deplacements candidats : un objet sans jumeau de chaque cote, ou des jumeaux qui glissent tous d'un seul vecteur
    cand, vus = [], set()
    for o in va:
        k = (o["color_id"], o["shape"])
        if k in vus:
            continue
        vus.add(k)
        ga = sorted([x for x in va if (x["color_id"], x["shape"]) == k], key=lambda x: x["bbox"][:2])
        gb = sorted([y for y in vb if (y["color_id"], y["shape"]) == k], key=lambda y: y["bbox"][:2])
        if gb and len(ga) == len(gb) and len(set(vec(x, y) for x, y in zip(ga, gb))) == 1:
            cand += list(zip(ga, gb))

    def corps_de(paires):
        """Les corps qui bougent : par vecteur, (cases d'avant, cases d'apres, taille)."""
        out = {}
        for x, y in paires:
            c = out.setdefault(vec(x, y), [set(), set(), 0])
            c[0].update(x["_cases"])
            c[1].update(y["_cases"])
            c[2] += x["size"]
        return out

    def sous_corps(corps, cases, cote, exclu, taille):
        """Un corps PLUS GRAND qui a bouge et recouvre toutes ces cases (cote 1 : a sa nouvelle place, il les couvre ;
        cote 0 : a l'ancienne, il les cachait). Un grand objet immobile ne couvre rien : un bras dessine sur la salle de
        sk48 y apparait, il n'en sort pas de dessous."""
        for d, c in corps.items():
            if d != exclu and c[2] > taille and set(cases) <= c[cote]:
                return True
        return False
    nom_dessus = lambda L, o: _sous(L, o["_cases"], o["color_id"], fond) or "a moving object"
    # 1. un jumeau qui passe sous un corps en mouvement, et celui qui reapparait la ou ce corps etait : teste AVANT les
    #    deplacements (le rail de sk48 : un tiret « descendu de 6 » quand la tete montait de 6)
    corps = corps_de(cand)
    for x, y in list(cand):
        d = vec(x, y)
        if sous_corps(corps, x["_cases"], 1, d, x["size"]) and sous_corps(corps, y["_cases"], 0, d, y["size"]):
            ph.append((1, -x["size"], "covered by %s: %s" % (nom_dessus(L_b, x), _decrit(x))))
            ph.append((1, -y["size"], "uncovered (was under %s): %s" % (nom_dessus(L_a, y), _decrit(y))))
            expl.update(x["_cases"], y["_cases"])
            cand.remove((x, y))
            va.remove(x)
            vb.remove(y)
    corps = corps_de(cand)
    # 2. les deplacements : un corps (pieces collees, meme vecteur) = une phrase
    par_vec = {}
    for x, y in cand:
        par_vec.setdefault(vec(x, y), []).append((x, y))
    for d, paires in par_vec.items():
        cible = dict((id(x), y) for x, y in paires)
        for xs in _amas([x for x, _ in paires]):
            ys = [cible[id(x)] for x in xs]
            ph.append((0, -sum(x["size"] for x in xs), "moved by (%+d,%+d) [rows, cols]: %s -> %s"
                       % (d[0], d[1], _decrit_amas(xs), _boite_amas(ys))))
            for x, y in zip(xs, ys):
                expl.update(x["_cases"], y["_cases"])
                va.remove(x)
                vb.remove(y)
    # 3. ce qu'un corps en mouvement couvre ou decouvre, sans jumeau
    for o in list(va):
        if sous_corps(corps, o["_cases"], 1, None, o["size"]):
            ph.append((1, -o["size"], "covered or removed (now under %s): %s" % (nom_dessus(L_b, o), _decrit(o))))
            expl.update(o["_cases"])
            va.remove(o)
    for n in list(vb):
        if sous_corps(corps, n["_cases"], 0, None, n["size"]):
            ph.append((1, -n["size"], "uncovered or new (was under %s): %s" % (nom_dessus(L_a, n), _decrit(n))))
            expl.update(n["_cases"])
            vb.remove(n)
    # 4. recolores : meme forme, meme place
    for o in list(va):
        cands = [n for n in vb if n["shape"] == o["shape"] and n["bbox"] == o["bbox"]]
        if cands:
            ph.append((2, -o["size"], "recolored %s -> %s" % (_decrit(o), cands[0]["color"])))
            expl.update(o["_cases"])
            va.remove(o)
            vb.remove(cands[0])
    # 5. objets identiques sans appariement sur
    for o in list(va):
        if o not in va:
            continue
        k = (o["color_id"], o["shape"])
        groupe = [x for x in va if (x["color_id"], x["shape"]) == k]
        cands = [y for y in vb if (y["color_id"], y["shape"]) == k]
        if not cands:
            continue
        nom = _decrit(o).split(" at ")[0]
        vecteurs, restants = {}, list(cands)
        if len(groupe) == len(cands):
            for x in sorted(groupe, key=lambda x: x["bbox"][:2]):
                y = min(restants, key=lambda y: proche(x, y))
                restants.remove(y)
                vecteurs[vec(x, y)] = vecteurs.get(vec(x, y), 0) + 1
        if vecteurs and max(vecteurs.values()) * 2 >= len(groupe):
            texte = "%d identical %s moved (nearest pairing, assumed): %s" % (
                len(groupe), nom, ", ".join("(%+d,%+d) x%d" % (d[0], d[1], n) for d, n in
                                            sorted(vecteurs.items(), key=lambda kv: -kv[1])[:3]))
        else:
            avant = (", ".join(_boite_amas([x]) for x in groupe) if len(groupe) <= 3 else _boite_amas(groupe))
            apres = (", ".join(_boite_amas([y]) for y in cands) if len(cands) <= 3 else _boite_amas(cands))
            texte = "identical %s: %d before (%s), %d after (%s)" % (nom, len(groupe), avant, len(cands), apres)
        ph.append((3, -o["size"] * len(groupe), texte))
        for x in groupe:
            expl.update(x["_cases"])
            va.remove(x)
        for y in cands:
            expl.update(y["_cases"])
            vb.remove(y)
    # 6. fusions, scissions, changements de taille : meme couleur, cases communes (ou boites qui se recouvrent). Une
    #    region qui ne perd que ce qu'un corps en mouvement vient couvrir, et ne regagne que ce qu'il a decouvert, est le
    #    sol sous ce corps : rien a en dire (ka59 : « split: lightgray 21x18 -> ... » a chaque pas de l'avatar)
    anciens = set().union(*[c[0] for c in corps.values()]) if corps else set()
    nouveaux = set().union(*[c[1] for c in corps.values()]) if corps else set()

    def sol(avant, apres):
        perdues, gagnees = avant - apres, apres - avant
        if corps and perdues <= nouveaux and gagnees <= anciens:
            expl.update(perdues | gagnees)
            return True
        return False
    for n in list(vb):
        srcs = [o for o in va if o["color_id"] == n["color_id"] and set(o["_cases"]) & set(n["_cases"])]
        if len(srcs) >= 2 and sol(set().union(*[set(o["_cases"]) for o in srcs]), set(n["_cases"])):
            for o in srcs:
                va.remove(o)
            vb.remove(n)
            continue
        if len(srcs) >= 2:
            ph.append((5, -n["size"], "merged: %s -> %s" % (" + ".join(_decrit(o) for o in srcs[:3]) +
                                                           (" + %d more" % (len(srcs) - 3) if len(srcs) > 3 else ""),
                                                           _decrit(n))))
            for o in srcs:
                va.remove(o)
            vb.remove(n)
    for o in list(va):
        dsts = [n for n in vb if n["color_id"] == o["color_id"] and set(o["_cases"]) & set(n["_cases"])]
        if len(dsts) >= 2 and sol(set(o["_cases"]), set().union(*[set(n["_cases"]) for n in dsts])):
            va.remove(o)
            for n in dsts:
                vb.remove(n)
            continue
        if len(dsts) >= 2:
            ph.append((5, -o["size"], "split: %s -> %s" % (_decrit(o), " + ".join(_decrit(n) for n in dsts[:3]) +
                                                          (" + %d more" % (len(dsts) - 3) if len(dsts) > 3 else ""))))
            va.remove(o)
            for n in dsts:
                vb.remove(n)
    for o in list(va):
        cands = [n for n in vb if n["color_id"] == o["color_id"] and _recouvre(n["bbox"], o["bbox"])]
        if cands:
            n = max(cands, key=lambda n: n["size"])
            if sol(set(o["_cases"]), set(n["_cases"])):
                va.remove(o)
                vb.remove(n)
                continue
            if _decrit(o) != _decrit(n):
                perdues = set(o["_cases"]) - set(n["_cases"])
                gagnees = set(n["_cases"]) - set(o["_cases"])
                if max(o["size"], n["size"]) < 40:
                    expl.update(perdues | gagnees)        # un petit objet : sa boite dit ou il a change
                mot = "grew" if n["size"] > o["size"] else "shrank" if n["size"] < o["size"] else "reshaped"
                dessus = _sous(L_b, perdues, o["color_id"], fond) if perdues and not gagnees else None
                dessous = _sous(L_a, gagnees, o["color_id"], fond) if gagnees and not perdues else None
                if dessus:
                    mot = "partly covered by %s (%d cells):" % (dessus, len(perdues))
                    expl.update(perdues)
                elif dessous:
                    mot = "partly uncovered (%d cells were under %s):" % (len(gagnees), dessous)
                    expl.update(gagnees)
                ph.append((5, -max(o["size"], n["size"]), "%s %s -> %s" % (mot, _decrit(o), _decrit(n))))
            va.remove(o)
            vb.remove(n)
    # 7. le reste : apparitions et disparitions, les pieces collees reunies
    for objs, mot in ((va, "disappeared"), (vb, "appeared")):
        for amas in _amas(objs):
            for x in amas:
                expl.update(x["_cases"])
            ph.append((3, -sum(x["size"] for x in amas), "%s: %s" % (mot, _decrit_amas(amas))))
    ph.sort(key=lambda p: (p[0], p[1]))
    phrases = [p[2] for p in ph]
    if len(phrases) > limit:
        phrases = phrases[:limit] + ["... and %d more object changes" % (len(phrases) - limit)]
    # les cases changees qu'aucune phrase n'explique (une poche du fond qui suit le joueur, une region qui grandit sans
    # dire ou) : case par case, si elles sont peu nombreuses
    reste = m.copy()
    for r, c in expl:
        reste[r, c] = False
    if 0 < int(reste.sum()) <= 80:
        phrases.append(_transitions(a, b, reste, entete="cells changed besides the objects above: "
                                    if ph else "cells: "))
    return phrases + barres


def _ligne_courte2(l, budget=230):
    """v4.40 : une ligne de sequence raccourcie ENTRE deux phrases (les deplacements viennent en tete), jamais au
    milieu d'une ; les suites (« | ANIMATION... ») deviennent un renvoi court, un clignotement garde sa zone. Une mort
    ou un niveau franchi reste entier (rejeu de S4d, sp80 : le renvoi vers H[-2] tombait dans la coupe)."""
    if len(l) <= budget or "GAME OVER" in l[:80] or "LEVEL COMPLETED" in l[:80]:
        return l
    tete, _, reste = l.partition(" | ")
    nom, sep, corps = tete.partition(": ")
    clauses = corps.split("; ") if sep else [tete]
    garde, n = [], len(nom) + len(sep)
    for c in clauses:
        if garde and n + len(c) + 2 > budget:
            break
        garde.append(c if len(c) <= budget else c[:budget - 3] + "...")
        n += len(c) + 2
    out = (nom + sep if sep else "") + "; ".join(garde)
    if len(garde) < len(clauses):
        sortes = []
        for c in clauses[len(garde):]:
            mot = c.split(" ")[0]
            if mot not in sortes:
                sortes.append(mot)
        out += "; +%d more (%s)" % (len(clauses) - len(garde), ", ".join(sortes[:4]))
    for s in (reste.split(" | ") if reste else []):
        if s.startswith("FLASHED"):
            j = s.find(" - a flash")
            out += " | " + s[:j if j > 0 else 150][:150]
        elif s.startswith("ANIMATION"):
            out += " | ANIMATION: see frames() / timeline()"
    return out


def _cible(g, r, c):
    """v4.40 : ce qu'un clic touche (dc22 : trois clics a cote du bouton, rapportes « nothing changed » sans dire ou
    ils etaient tombes ; le modele en a conclu que les boutons n'en etaient pas)."""
    try:
        o = _objet_en(np.asarray(g), int(r), int(c))
    except (TypeError, ValueError):
        o = None
    if o is None:
        return "outside the board"
    coul, taille, (h, w) = o
    if coul == _fond(np.asarray(g)):
        return "on the background (%s)" % COULEURS[coul % 16]
    if taille > 600:
        return "on %s (large area)" % COULEURS[coul % 16]
    return "on %s %dx%d" % (COULEURS[coul % 16], h, w)


# ---------------------------------------------------------------- les vraies actions
# Noms parlants (v4.1) : le modele connait « UP » et « cliquer en (ligne, colonne) » depuis son entrainement ;
# « ACTION3 » et « x = colonne » ne lui evoquent rien, et l'axe des clics a ete confondu (v3, lp85). La
# documentation d'ARC-AGI-3 attache cette semantique aux actions : 1-4 = haut, bas, gauche, droite ;
# 5 = l'action propre au jeu ; 6 = clic ; 7 = annuler. FREUD_NOMS_PARLANTS=1 : tout ce que le modele lit
# (H, check, plan, rapports) parle ces noms ; en interne, les codes ACTIONn restent la seule verite.
SEMANTIQUE = os.environ.get("FREUD_NOMS_PARLANTS", "0") == "1"
ALIAS = {"UP": "ACTION1", "DOWN": "ACTION2", "LEFT": "ACTION3", "RIGHT": "ACTION4", "SPACE": "ACTION5",
         "CLICK": "ACTION6", "MOUSE": "ACTION6", "UNDO": "ACTION7"}
NOM = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE",
       "ACTION6": "CLICK", "ACTION7": "UNDO", "RESET": "RESET"}


def _code_action(action):
    a = str(action).strip().upper()
    return ALIAS.get(a, a)


def _nom_modele(code):
    return NOM.get(code, code) if SEMANTIQUE else code


def _clic_texte(e):
    """v4.24 : un clic ecrit en TEXTE -> (ACTION6, x, y), ou None. « CLICK:33,21 », « CLICK 33 21 », « CLICK(33, 21) »
    se lisent ligne puis colonne, comme ("CLICK", row, col) (en codes bruts, « ACTION6:x,y ») ; « CLICK(row=33,
    col=21) » par les noms. 36 erreurs « unknown action 'CLICK:33,21' » en v55 + v56."""
    if not (_tolerant() and isinstance(e, str)):
        return None
    m = re.match(r"^\s*(CLICK|MOUSE|ACTION6)\b(.*)$", e, re.I)
    if not m:
        return None
    reste = m.group(2)
    noms = dict((k.lower(), int(v)) for k, v in re.findall(r"\b(row|col|x|y)\s*=\s*(-?\d+)", reste, re.I))
    if noms:
        rang, colonne = noms.get("row", noms.get("y")), noms.get("col", noms.get("x"))
        if rang is None or colonne is None:
            return None
        return "ACTION6", colonne, rang
    nombres = [int(n) for n in re.findall(r"-?\d+", reste)]
    if len(nombres) != 2:
        return None
    return ("ACTION6", nombres[1], nombres[0]) if SEMANTIQUE else ("ACTION6", nombres[0], nombres[1])


def _une(e):
    """Un element de sequence -> (code, x, y). Un clic : ("CLICK", ligne, colonne) en noms parlants (("ACTION6",
    x, y) sinon), ou dict(action="CLICK", row=.., col=..)."""
    clic = _clic_texte(e)
    if clic is not None:
        return clic
    if isinstance(e, dict):
        a = _code_action(e.get("action", ""))
        if a == "ACTION6":
            return a, e.get("col", e.get("x")), e.get("row", e.get("y"))
        return a, None, None
    if isinstance(e, (list, tuple)):
        a = _code_action(e[0])
        if a == "ACTION6":
            if len(e) < 3:
                raise ValueError("a click in a sequence is ('CLICK', row, col)")
            return (a, e[2], e[1]) if SEMANTIQUE else (a, e[1], e[2])
        return a, None, None
    return _code_action(e), None, None


def _sequence(action):
    """Vrai si `action` est une SEQUENCE d'actions (et non un clic isole ecrit en tuple)."""
    if isinstance(action, list):
        return True
    if isinstance(action, tuple):
        return not (len(action) == 3 and _code_action(action[0]) == "ACTION6"
                    and not isinstance(action[1], (str, tuple, list, dict)))
    return False


def _bande_bougeante():
    """Lignes/colonnes qui changent a (presque) CHAQUE transition du niveau et touchent un bord : une jauge ou un
    compteur. Sans la condition « deux actions distinctes » d'interface() : ici on ne montre rien au modele, on
    mesure seulement si l'etat utile a bouge."""
    h, w = M.grille.shape
    n = 0
    lig = np.zeros(h)
    col = np.zeros(w)
    for t in M.H[-12:]:
        if t["g0"].shape != t["g1"].shape or np.asarray(t["g0"]).shape != M.grille.shape:
            continue
        m = np.asarray(t["g0"]) != np.asarray(t["g1"])
        lig += m.any(axis=1)
        col += m.any(axis=0)
        n += 1
    if n < 3:
        return [], []
    bord_l = lambda r: r < BANDE_INTERFACE or r >= h - BANDE_INTERFACE
    bord_c = lambda c: c < BANDE_INTERFACE or c >= w - BANDE_INTERFACE
    rows = [int(r) for r in np.nonzero(lig / n > 0.9)[0] if bord_l(r)]
    cols = [int(c) for c in np.nonzero(col / n > 0.9)[0] if bord_c(c)]
    if len(rows) > h // 4:
        rows = []
    if len(cols) > w // 4:
        cols = []
    return rows, cols


def _etat_utile(g):
    """Le plateau prive de la bande qui bouge a chaque action : deux etats utiles egaux = rien n'a avance."""
    rows, cols = _bande_bougeante()
    m = np.array(g, dtype=np.int16, copy=True)
    if rows:
        m[rows, :] = -1
    if cols:
        m[:, cols] = -1
    return hash(m.tobytes())


def _stagne():
    """Vrai si le jeu pietine : au moins SEUIL_STAGNATION actions SANS effet visible ET sans mise a jour du
    carnet, et le carnet a deja ete commence (sinon le tout premier geste serait refuse)."""
    n = M.stats["actions"]
    # un carnet JAMAIS ouvert compte comme la plus vieille des mises a jour : le modele qui ignore la theorie est
    # justement celui qu'il faut arreter (quatre dossiers de mesures : il n'appelle jamais les outils de modelisation).
    maj = M.carnet.derniere_maj if M.carnet.derniere_maj >= 0 else 0
    return (n - M.dernier_effet) >= SEUIL_STAGNATION and (n - maj) >= SEUIL_STAGNATION


def act(action, x=None, y=None, row=None, col=None, force=False):
    """De VRAIES actions : act("UP") ; act("CLICK", row=5, col=7) ; une SEQUENCE : act(["UP", "UP", ("CLICK", 5, 7)]).
    Une sequence s'arrete d'elle-meme au premier niveau franchi ou GAME OVER ; apres l'un ou l'autre, plus aucune
    action dans la meme execution (il faut d'abord regarder le nouveau plateau). Rend le rapport (une ligne par
    action) ; il est aussi rendu au modele s'il ne l'imprime pas."""
    if M.bloque:
        raise RuntimeError("%s during this call: look at the new board before acting again" % M.bloque)
    if M.actions_execution >= ACTIONS_PAR_EXECUTION:
        raise RuntimeError("action quota for this call reached (%d): look at the result, then continue in a new call"
                           % ACTIONS_PAR_EXECUTION)
    if THEORIE and force and M.revisions > 0:
        M.stagnation_off = True       # il insiste malgre la revision : ce jeu a un etat cache, on ne l'arrete plus
    if THEORIE and not force and not M.stagnation_off and M.revisions < 2 and _stagne():
        M.revisions += 1
        raise RuntimeError(
            "STAGNATION: %d actions with no new effect and no change to the theory notebook. The game is "
            "deterministic; repeating blindly will not help. Before acting again, REVISE your theory: refute an "
            "open hypothesis that failed (carnet.refute('H..')), or add a new one with the experiment that would "
            "settle it (carnet.hypothese('...', test='...')). To override this once, pass force=True."
            % (M.stats["actions"] - M.carnet.derniere_maj))
    n_debut, niveau_debut, effet, etat = M.actions_execution, M.niveau, False, None   # v4.25 : le Rapport
    if _sequence(action):
        etapes = [_une(e) for e in action]
    elif isinstance(action, (tuple, dict)) or _clic_texte(action) is not None:
        etapes = [_une(action)]
    else:
        a = _code_action(action)
        if a == "ACTION6" and (row is not None or col is not None):
            x, y = col, row
        etapes = [(a, x, y)]
    lignes = []
    for i, (a, xx, yy) in enumerate(etapes):
        if M.actions_execution >= ACTIONS_PAR_EXECUTION:
            lignes.append("STOPPED after %d actions: quota for this call reached (%d)" % (i, ACTIONS_PAR_EXECUTION))
            break
        # v4.3 : un jeu est deterministe ; un geste deja vu SANS effet dans exactement le meme etat (hors jauge)
        # n'en aura pas davantage. Sur sp80 (v4.1), le modele recliquait 3-4 fois les memes cases inertes.
        if GARDES and not force and M.refus < REFUS_MAX and INERTES > 0 and a == "ACTION6" and xx is not None:
            sorte = _cle_effet(a, xx, yy, M.grille)
            e = M.registre.get(sorte)
            if e and e["n"] >= INERTES and e["rien"] == e["n"]:
                M.stats["sautes"] += 1
                M.refus += 1
                lignes.append("SKIPPED %s: %s never had any effect on this level (%d tries) - treated as inert (not "
                              "played, no action spent; act(..., force=True) to insist)" % (_nom_geste(a, xx, yy), sorte,
                                                                                             e["n"]))
                if i + 1 < len(etapes):
                    lignes.append("(sequence stopped: %d actions not played)" % (len(etapes) - i - 1))
                break
        cle_in = (_cle_etat(M.grille), a, xx, yy)
        if (GARDES and not force and M.refus < REFUS_MAX and M.inutiles.get(cle_in, 0) == 2):
            M.inutiles[cle_in] = 3            # DEUX observations sans effet avant de refuser, et UNE seule fois :
            # un compteur non detecte suffit a rendre deux etats differents, et l'invisible peut compter.
            M.stats["sautes"] += 1
            M.refus += 1
            lignes.append("SKIPPED %s: already tried in this exact board state with no effect (not played, no action "
                          "spent). If you believe it matters anyway -- a game can have hidden state (a recording, a "
                          "counter, a timer) that an invisible action still advances -- just ask again, or pass "
                          "force=True: the next attempt WILL be played." % _nom_geste(a, xx, yy))
            if i + 1 < len(etapes):
                lignes.append("(sequence stopped: %d actions not played)" % (len(etapes) - i - 1))
            break
        M.actions_execution += 1
        niveau0 = M.niveau
        try:
            rapport, rep = _act_brut(a, xx, yy)
        except RuntimeError as e:
            M.actions_execution -= 1          # refusee : rien n'a ete joue
            if not lignes:
                raise
            lignes.append("STOPPED at step %d: %s" % (i + 1, e))
            break
        lignes.append(rapport)
        effet = effet or not _sans_effet(rapport)
        etat = rep.get("etat")
        if GARDES and i + 1 < len(etapes) and _sans_effet(rapport):
            M.stats["coupees"] += 1
            # v4.3 : le plan supposait un effet ; le reste de la sequence repose sur une hypothese fausse
            # (sp80, v4.1 : 8 UP de suite dont 5 contre un mur)
            lignes.append("(sequence stopped: this action had no visible effect; %d actions not played)"
                          % (len(etapes) - i - 1))
            break
        if M.niveau > niveau0 or rep.get("etat") in ("GAME_OVER", "WIN"):
            M.bloque = "level completed" if M.niveau > niveau0 else rep.get("etat", "").lower().replace("_", " ")
            if i + 1 < len(etapes):
                lignes.append("(sequence stopped: %d actions not played)" % (len(etapes) - i - 1))
            break
    if len(lignes) > 3:                   # une longue sequence : une ligne courte par action
        lignes = [(_ligne_courte2 if RAPPORT2 else _ligne_courte)(l) for l in lignes]
    texte = chr(10).join(lignes)
    M.rapports.append(texte)
    if os.environ.get("FREUD_UN_APPEL", "0") == "1":
        return Rapport(texte, played=M.actions_execution - n_debut, changed=effet,
                       level_completed=M.niveau > niveau_debut, game_over=(etat == "GAME_OVER"), level=M.niveau)
    return texte


def _ligne_courte(l):
    """Une ligne de rapport coupee a ~170 caracteres ; v4.36 : un clignotement signale y reste (sinon il tombait)."""
    if len(l) <= 170:
        return l
    i = l.find(" | FLASHED") if CLIGNOTE else -1
    if i >= 0:
        j = l.find(" - a flash", i)
        fl = l[i:j if j > i else i + 150][:150]
        return l[:max(40, min(i, 167 - len(fl)))] + "..." + fl
    return l[:167] + "..."


class Rapport(str):
    """v4.25 : le rapport d'act() reste un TEXTE (print, `in`, split marchent comme avant), et le code peut y lire le
    resultat sans rendre la main : r.played (actions jouees), r.changed (un effet visible), r.level_completed,
    r.game_over, r.level. Solution publique : son action() rend un dict (state, executed, level_completed), et ses
    programmes enchainent agir -> lire -> agir dans UN appel ; notre texte, fait pour etre lu par le modele,
    appelait un appel de plus pour decider."""
    def __new__(cls, texte, **attributs):
        s = str.__new__(cls, texte)
        s.__dict__.update(attributs)
        return s


def click(row, col):
    """Un clic sur la case (ligne, colonne)."""
    return act("ACTION6", x=col, y=row)


def _act_brut(action, x=None, y=None):
    """L'action elle-meme, sans quota (act() et explore() s'en servent). Rend (rapport, reponse du harnais)."""
    code = _code_action(action)
    envoie(dict(type="action", action=code, x=x, y=y))
    rep = recoit()                       # {"type": "resultat_action", "grille", "grille_transition", "niveau", ...}
    if rep.get("erreur"):                # refusee par le harnais : rien n'a ete joue, rien n'est enregistre
        raise RuntimeError(rep["erreur"])
    return _enregistre(code, x, y, rep), rep


def _transition(g0, code, x, y, g1, changed):
    """Une entree de H : le nom que lit le modele (action), le code interne, et le clic des deux facons."""
    return dict(g0=g0, action=_nom_modele(code), code=code, x=x, y=y, row=y, col=x, g1=g1, changed=changed)


def _sans_effet(rapport):
    return "nothing changed" in rapport or "only the INTERFACE" in rapport


def _nom_geste(code, x, y):
    if code == "ACTION6":
        return ("%s(row %s, col %s)" % (_nom_modele(code), y, x)) if SEMANTIQUE else "ACTION6(%s,%s)" % (x, y)
    return _nom_modele(code)


def _cle_etat(g):
    """L'etat du plateau sans la jauge : deux etats egaux ici reagissent pareil a un meme geste."""
    itf = interface()
    m = np.array(g, dtype=np.int16, copy=True)
    if itf["rows"]:
        m[itf["rows"], :] = -1
    if itf["cols"]:
        m[:, itf["cols"]] = -1
    return hash(m.tobytes())


def _objet_en(g, r, c):
    """Couleur et taille de l'objet (4-connexe, une couleur) sous la case (r, c)."""
    h, w = g.shape
    if not (0 <= r < h and 0 <= c < w):
        return None
    L = g.tolist()
    col = L[r][c]
    vu, pile = {(r, c)}, [(r, c)]
    while pile:
        a, b = pile.pop()
        for p, q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= p < h and 0 <= q < w and (p, q) not in vu and L[p][q] == col:
                vu.add((p, q))
                pile.append((p, q))
    rs = [p[0] for p in vu]
    cs = [p[1] for p in vu]
    return col, len(vu), (max(rs) - min(rs) + 1, max(cs) - min(cs) + 1)


def _cle_effet(code, x, y, g0):
    """La « sorte » d'un geste pour le registre : la direction, ou le clic selon l'objet clique."""
    nom = _nom_modele(code)
    if code != "ACTION6":
        return nom
    try:
        o = _objet_en(np.asarray(g0), int(y), int(x))
    except (TypeError, ValueError):
        o = None
    if o is None:
        return nom
    col, taille, (h, w) = o
    if taille > 600:
        return "%s on %s (large area)" % (nom, COULEURS[col % 16])
    return "%s on %s %dx%d" % (nom, COULEURS[col % 16], h, w)


def _note_effet(cle, rapport, niveau0):
    M.compteur += 1
    e = M.registre.setdefault(cle, dict(n=0, rien=0, fins=0, gagne=0, dernier="", ordre=0))
    e["n"] += 1
    e["ordre"] = M.compteur
    if M.niveau > niveau0:
        e["gagne"] += 1
        M.registre_prec = _resume_registre()
        M.registre = {}
    elif "GAME OVER" in rapport:
        e["fins"] += 1
    elif _sans_effet(rapport):
        e["rien"] += 1
    else:
        e["dernier"] = (rapport.split(": ", 1)[1] if ": " in rapport else rapport)[:120]


def _resume_registre():
    """Le registre des effets du niveau, le plus recent d'abord (14 sortes au plus)."""
    L = []
    for cle, e in sorted(M.registre.items(), key=lambda kv: -kv[1]["ordre"])[:14]:
        t = "%s x%d" % (cle, e["n"])
        if e["rien"]:
            t += ", no effect %d" % e["rien"]
        if e["fins"]:
            t += ", GAME OVER %d" % e["fins"]
        if e["gagne"]:
            t += ", LEVEL COMPLETED %d" % e["gagne"]
        if e["dernier"]:
            t += " | last effect: " + e["dernier"]
        L.append(t)
    return chr(10).join(L)


def _masque_interface(forme):
    itf = interface()
    m = np.zeros(forme, dtype=bool)
    if itf["rows"]:
        m[itf["rows"], :] = True
    if itf["cols"]:
        m[:, itf["cols"]] = True
    return m


def _trajectoire(suite, limite=10):
    """v4.17 : la suite des deplacements de chaque objet d'une image a la suivante pendant une animation, en une ligne
    par objet (« yellow 4x4: down 4, right 4, down 4, right 4, right 4, back (-8,-12) »). tn36 joue a la main : le
    bouton execute un programme pas a pas ; la derniere image (l'objet revenu au depart) n'en dit rien."""
    pas = {}
    for a, b in zip(suite, suite[1:]):
        a, b = np.asarray(a, dtype=np.int16), np.asarray(b, dtype=np.int16)
        if a.shape != b.shape or not (a != b).any():
            continue
        for p in changes(a, b, limit=8):
            m = re.match(r"moved by \(([+-]\d+),([+-]\d+)\) \[rows, cols\]: (.+?) at ", p)
            if m:
                pas.setdefault(m.group(3), []).append((int(m.group(1)), int(m.group(2))))
    lignes = []
    for obj, mv in pas.items():
        if len(mv) < 2:
            continue
        mots = []
        for dr, dc in mv[:limite]:
            if dc == 0 and dr:
                mots.append("%s %d" % ("down" if dr > 0 else "up", abs(dr)))
            elif dr == 0 and dc:
                mots.append("%s %d" % ("right" if dc > 0 else "left", abs(dc)))
            else:
                mots.append("(%+d,%+d)" % (dr, dc))
        lignes.append("%s: %s%s" % (obj, ", ".join(mots), ", ..." if len(mv) > limite else ""))
    return lignes[:3]


def _effet_lointain(g0, g1):
    """v4.16 : les cases changees LOIN de l'avatar (ni pres de son ancienne place, ni de la nouvelle). Lecon de g50t
    joue a la main : marcher sur un bouton en haut a droite deplacait un bloc 30 cases plus bas ; et dans ls20, la
    cle dessinee dans un coin change quand l'avatar passe sur une case speciale. Le modele doit relier la cause
    (sous l'avatar) et l'effet (la-bas) ; on le lui dit. Muet dans les jeux ou tout bouge a chaque action."""
    if not (RELATIONS and MONDE_ACTIF and MONDE.motif is not None):
        return ""
    try:
        a, b = np.asarray(g0), np.asarray(g1)
        if a.shape != b.shape:
            return ""
        m = a != b
        itf = interface()
        if itf["rows"]:
            m[itf["rows"], :] = False
        if itf["cols"]:
            m[:, itf["cols"]] = False
        if not m.any():
            return ""
        hm = max(r for r, _ in MONDE.motif) + 1
        wm = max(c for _, c in MONDE.motif) + 1
        pres = np.zeros_like(m)
        for p in (MONDE.localise(a), MONDE.localise(b)):
            if p is not None:
                pres[max(0, p[0] - 3):p[0] + hm + 3, max(0, p[1] - 3):p[1] + wm + 3] = True
        loin = m & ~pres
        M.stats["essais_lointains"] = M.stats.get("essais_lointains", 0) + 1
        if int(loin.sum()) <= 4:
            return ""                                  # une jauge ou un compteur : 1 ou 2 cases par geste
        M.stats["lointains"] = M.stats.get("lointains", 0) + 1
        if M.stats["essais_lointains"] >= 6 and M.stats["lointains"] > 0.5 * M.stats["essais_lointains"]:
            return ""                                  # tout bouge a chaque action : le signal ne dit plus rien
        rr, cc = np.nonzero(loin)
        return ("REMOTE EFFECT: %d cells changed FAR from your avatar (rows %d-%d, cols %d-%d): what is under or next "
                "to you (a button, a plate, a special tile) may have caused it" % (
                    len(rr), rr.min(), rr.max(), cc.min(), cc.max()))
    except Exception:
        return ""


def _enregistre(code, x, y, rep):
    """Une vraie action jouee : le rapport, puis le registre des effets et la memoire des gestes inutiles (v4.3),
    puis le modele de l'avatar (v4.5)."""
    g0 = M.grille
    etat0 = _cle_etat(g0)
    cle = _cle_effet(code, x, y, g0)
    niveau0 = M.niveau
    rapport = _enregistre_brut(code, x, y, rep)
    anim = rep.get("animation")
    if anim and anim.get("suite"):
        # v4.34c : toutes les images de la derniere animation restent lisibles (frames(), timeline())
        M.anim_suite = anim["suite"]
        M.anim_geste = _nom_geste(code, x, y)
        M.anim_indices = anim.get("indices")
        if TIMELINE and "LEVEL COMPLETED" not in rapport:
            if anim.get("indices"):
                rapport += (" | %d of its %d frames kept (repeated frames merged): frames() ; step by step: "
                            "timeline()" % (len(anim["suite"]), anim["images"]))
            else:
                rapport += (" | all %d frames of this animation: frames() ; step by step: timeline()"
                            % len(anim["suite"]))
    if CLIGNOTE and anim and anim.get("clignote") and "LEVEL COMPLETED" not in rapport:
        # une zone deja signalee pour ce geste et ce niveau ne l'est plus (ft09 fait clignoter chaque clic)
        sig = tuple((z["r0"], z["r1"], z["c0"], z["c1"]) for z in anim["clignote"])
        deja_c = M.__dict__.setdefault("clignotes_vus", {}).setdefault((M.niveau, code), set())
        if sig not in deja_c:
            deja_c.add(sig)
            rapport += (" | FLASHED during the animation (changed and changed back; unchanged at the end): "
                        + "; ".join("rows %d-%d cols %d-%d (%d cells, %s, frames %d-%d)" % (
                            z["r0"], z["r1"], z["c0"], z["c1"], z["cases"],
                            "/".join(COULEURS[v] for v in z["couleurs"]), z["debut"], z["fin"])
                            for z in anim["clignote"])
                        + " - a flash can be a mere visual effect, or the game signalling a REJECTED move")
    if anim and "LEVEL COMPLETED" not in rapport:
        # v4.17 : ce que l'animation a montre et que la derniere image ne montre plus (liquide qui coule, objet qui
        # traverse, eclair) : decrit par objets, de l'image finale vers l'image du pic
        try:
            fin = np.asarray(rep.get("grille_transition", rep["grille"]), dtype=np.int16)
            # v4.40 (relecture n° 10, Argon) : chaque moment compare au plateau d'AVANT l'action, dans l'ordre du temps ;
            # compare a l'image finale, un objet qui allait a gauche etait rapporte « moved by (+0,+3) »
            ref = np.asarray(g0, dtype=np.int16) if RAPPORT2 else fin
            vus, sig = [], []
            for mo in anim.get("moments", []):
                ph = changes(ref, np.asarray(mo["grille"], dtype=np.int16), limit=3)
                if RAPPORT2:
                    ph = [p for p in ph if not p.startswith("bar at ")]
                if ph:
                    vus.append("at frame %d: %s" % (mo["image"], "; ".join(ph)))
                    sig += [re.sub(r"at rows \d+-\d+ cols \d+-\d+|at \(\d+,\d+\)", "", p) for p in ph]
            # une animation deja rapportee (meme forme, positions mises a part) pour ce geste et ce niveau ne l'est plus :
            # ft09 rejoue le meme eclair a chaque clic ; dans sp80, chaque nouveau trajet du liquide reste rapporte
            deja = M.__dict__.setdefault("anim_vues", {}).setdefault((M.niveau, code), set())
            cle_sig = " | ".join(sorted(sig))
            if anim.get("suite"):
                try:
                    traj = _trajectoire(anim["suite"])
                except Exception:
                    traj = []
                if traj:
                    vus.append("MOVES frame by frame: " + " ; ".join(traj))
                    sig += traj
                    cle_sig = " | ".join(sorted(sig))
            if cle_sig in deja or len(deja) >= 6:
                vus = []
            deja.add(cle_sig)
            if vus:
                rapport = rapport.replace("the action itself had NO visible effect",
                                          "no LASTING effect, but see the animation")
                rapport += ((" | ANIMATION (%d frames; NOT visible in the final image), each moment compared with the "
                             "board BEFORE the action - %s" if RAPPORT2 else
                             " | ANIMATION (%d frames; NOT visible in the final image), compared with the final image - "
                             "%s") % (anim["images"], " || ".join(vus)))
        except Exception:
            pass
    if MONDE_ACTIF and M.niveau == niveau0 and rep.get("etat") not in ("GAME_OVER", "WIN"):
        try:
            g1 = np.asarray(rep.get("grille_transition", rep["grille"]), dtype=np.int16)
            MONDE.observe(g0, code, g1, _masque_interface(g0.shape) if g0.shape == g1.shape else None)
            lointain = _effet_lointain(g0, g1)
            if lointain and not _sans_effet(rapport):
                rapport += " | " + lointain
        except Exception:
            pass
    M.stats["actions"] += 1
    M.carnet.actions = M.stats["actions"]
    if _sans_effet(rapport):
        M.stats["sans_effet"] += 1
    # v4.20b : « effet » pour la stagnation = l'etat UTILE a change (hors jauge), independamment d'interface()
    try:
        utile = _etat_utile(M.grille)
    except Exception:
        utile = None
    if utile is None or utile != getattr(M, "etat_utile", None):
        M.etat_utile = utile
        M.dernier_effet = M.stats["actions"]
    try:
        _note_effet(cle, rapport, niveau0)
    except Exception:
        pass
    if M.niveau == niveau0 and _sans_effet(rapport):
        cle = (etat0, code, x, y)
        n = M.inutiles.get(cle, 0)
        M.inutiles[cle] = n + 1 if n < 2 else max(2, n)       # 2 observations sans effet -> le prochain est refuse
    elif M.niveau > niveau0:
        M.inutiles = {}
        M.refus = 0
        M.revisions = 0
        M.stagnation_off = False
    return rapport


def _enregistre_brut(code, x, y, rep):
    g0 = M.grille
    g1 = np.asarray(rep.get("grille_transition", rep["grille"]), dtype=np.int16)
    t = _transition(g0, code, x, y, g1, bool(g0.shape != g1.shape or (g0 != g1).any()))
    nom = t["action"] + (("(row %s, col %s)" % (y, x)) if (code == "ACTION6" and SEMANTIQUE) else
                         ("(%s,%s)" % (x, y)) if code == "ACTION6" else "")
    if RAPPORT2 and code == "ACTION6" and SEMANTIQUE:
        nom += " " + _cible(g0, y, x)                 # v4.40 : ou le clic est tombe
    niveau_avant = M.niveau
    M.grille = np.asarray(rep["grille"], dtype=np.int16)
    M.niveau, M.disponibles = rep["niveau"], rep.get("disponibles", M.disponibles)
    M.etat = rep.get("etat", M.etat)
    if M.niveau > niveau_avant:
        coup = ""
        if COUP_GAGNANT and rep.get("grille_fin_niveau") is not None:
            # v4.36 (relecture n° 8, Argon, cn04) : ce que le coup gagnant a fait sur l'ancien plateau, avant que le
            # nouveau niveau n'apparaisse ; l'agent public le dit, nous ne disions que « LEVEL COMPLETED »
            try:
                ph = changes(g0, np.asarray(rep["grille_fin_niveau"], dtype=np.int16), limit=4)
                if ph:
                    coup = (" What your winning action did on the old board, just before the new level appeared: %s."
                            % "; ".join(ph))
            except Exception:
                coup = ""
        if ORCHESTRE and rep.get("grille_fin_niveau") is not None:
            # v5.1 : le plateau qui a gagne, avant que le nouveau niveau n'apparaisse : goal() doit y etre vrai
            M.plateau_gagnant = (niveau_avant, np.array(rep["grille_fin_niveau"], dtype=np.int16, copy=True))
        if PORTAGE:                       # v4.42 : de quoi reconnaitre un solve_level() qui ne lit pas le plateau
            M.debut_prec = np.array(M.H[0]["g0"] if M.H else g0, dtype=np.int16, copy=True)
            M.liste_prec = [(h["code"], h.get("x"), h.get("y")) for h in M.H if not h.get("auto")] + [(code, x, y)]
        M.H = []                          # nouveau niveau : nouvelle experience (les notes restent)
        if THEORIE:
            M.transfert = M.carnet.nouveau_niveau(garder_transfert=True)
            M.dernier_effet = M.stats["actions"]
            extra = ""
            if M.transfert and (M.transfert["regles"] or M.transfert["confirmees"]):
                extra = (" Rules you confirmed on the previous level are kept in the theory notebook as 'to verify' "
                         "-- check they still hold on the first moves here before relying on them.")
            return "%s: LEVEL COMPLETED (now level %d).%s The board changed; H was reset. notes and theory are kept.%s" % (
                nom, M.niveau + 1, coup, extra)
        return "%s: LEVEL COMPLETED (now level %d).%s The board changed; H was reset. notes are kept." % (
            nom, M.niveau + 1, coup)
    M.H.append(t)
    if rep["etat"] == "GAME_OVER" and RAPPORT2:
        # v4.40 (relecture n° 10, Argon, tu93) : ce que le coup fatal a fait, lu sur l'image de la mort, et ou la
        # retrouver ; l'agent public recoit le meme renvoi, et c'est en lisant l'image de la mort qu'il a compris
        # les gardes de tu93
        try:
            ph = changes(g0, g1, limit=4)
        except Exception:
            ph = []
        quoi = (" On the death frame, your action did: %s." % "; ".join(ph)) if ph else ""
        film = "; frames() shows the death animation" if (rep.get("animation") or {}).get("suite") else ""
        if H_MORT:
            M.H.append(dict(_transition(g1, "RESET", None, None, M.grille, True), auto=True))
            return ("%s: GAME OVER.%s The level was reset (the reset counts as an action). H[-2] is this fatal action "
                    "(H[-2]['g0'] the board before it, H[-2]['g1'] the death frame), H[-1] the automatic RESET%s."
                    % (nom, quoi, film))
        return ("%s: GAME OVER.%s The level was reset (the reset counts as an action). H[-1] is this fatal action "
                "(H[-1]['g1'] is the death frame)%s." % (nom, quoi, film))
    if rep["etat"] == "GAME_OVER":
        if H_MORT:
            # v4.36 : le RESET automatique entre dans H (la chaine g1 -> g0 ne se rompt plus a la mort)
            M.H.append(dict(_transition(g1, "RESET", None, None, M.grille, True), auto=True))
            return ("%s: GAME OVER. The level was reset (the reset counts as an action; H has an entry for this automatic "
                    "RESET)." % nom)
        return "%s: GAME OVER. The level was reset (the reset counts as an action)." % nom
    if rep["etat"] == "WIN":
        return "%s: GAME WON (all levels completed)." % nom
    if not t["changed"]:
        return "%s: nothing changed" % nom
    d = diff(g0, g1)
    itf = interface()
    dans = [c for c in d if c[0] in itf["rows"] or c[1] in itf["cols"]]
    hors = [c for c in d if not (c[0] in itf["rows"] or c[1] in itf["cols"])]
    if dans and not hors:
        return ("%s: only the INTERFACE changed (%d cells in rows %s / cols %s: a counter or energy bar that "
                "changes at every action) -> the action itself had NO visible effect" % (nom, len(dans),
                itf["rows"], itf["cols"]))
    if SEMANTIQUE:
        try:
            ph = changes(g0, g1, itf=itf)
        except Exception:
            ph = []
        if RAPPORT2 and ph and all(p.startswith("bar at ") for p in ph):
            # v4.40 : seule une barre pres d'un bord a bouge (dc22 : un clic a cote du bouton, rapporte « grew darkgray,
            # shrank white », a ete pris pour un effet) ; meme regime qu'une jauge reconnue par interface()
            return ("%s: only the INTERFACE changed (%s: a timer or a move counter) -> the action itself had NO "
                    "visible effect" % (nom, "; ".join(ph)))
        if ph:
            return "%s: %s%s" % (nom, "; ".join(ph), (" (+%d interface cells)" % len(dans)) if dans else "")
    return "%s: %d cells changed%s; first: %s" % (nom, len(hors),
        (" (+%d interface cells)" % len(dans)) if dans else "", hors[:12])


def _propositions(k=6):
    """Les plans prets : pour les objets saillants (petits, hors avatar et hors jauge, couleur ou forme rare), le
    plus court chemin connu pour que l'avatar les couvre (ou, a defaut, les touche). Rend des lignes de texte."""
    if not (PROPOSITIONS and MONDE_ACTIF) or MONDE.motif is None or MONDE.mouvements < 2:
        return ""
    g = M.grille
    pos = MONDE.localise(g)
    if pos is None:
        return ""
    couleurs_avatar = set(MONDE.motif.values())
    itf = interface()
    lig, col = set(itf["rows"]), set(itf["cols"])
    seg = segmentation(g)
    from collections import Counter as _C
    freq = _C((o["color_id"], o["shape"]) for o in seg["nodes"])
    cands = []
    for o in seg["nodes"]:
        r0, c0, r1, c1 = o["bbox"]
        if o["size"] > 60 or o["color_id"] in couleurs_avatar:
            continue
        if set(range(r0, r1 + 1)) <= lig or set(range(c0, c1 + 1)) <= col:
            continue
        rare = freq[(o["color_id"], o["shape"])]
        cands.append((rare, o["size"], o))
    cands.sort(key=lambda t: (t[0], t[1]))
    lignes, vus = [], set()
    for rare, taille, o in cands:
        if len(lignes) >= k:
            break
        r, c = o["center"]
        if (o["color_id"], o["shape"]) in vus:
            continue
        vus.add((o["color_id"], o["shape"]))
        ch = MONDE.chemin(g, (r, c), toucher=False, actions=list(M.disponibles), max_etats=20000)
        mode = ""
        if ch is None:
            ch = MONDE.chemin(g, (r, c), toucher=True, actions=list(M.disponibles), max_etats=20000)
            mode = ", touch=True"
        if ch is None:
            continue
        lignes.append("goto(%d, %d%s) -> %s %s at rows %d-%d cols %d-%d (%s): %d moves"
                      % (r, c, mode, o["color"], "%dx%d" % (o["bbox"][2] - o["bbox"][0] + 1, o["bbox"][3] - o["bbox"][1] + 1),
                         o["bbox"][0], o["bbox"][2], o["bbox"][1], o["bbox"][3],
                         "unique" if rare == 1 else "%d alike" % rare, len(ch)))
    return chr(10).join(lignes)


def avatar():
    """Ce que le code a appris de l'avatar (v4.5) : motif, pas par fleche, couleurs passables et bloquantes."""
    t = MONDE.resume(NOM if SEMANTIQUE else {})
    if not t:
        print("no avatar established yet (it needs two successful arrow moves of the same object)")
        return None
    pos = MONDE.localise(M.grille)
    print(t)
    print("current top-left of the avatar:", pos)
    return pos


def goto(row, col, touch=False, dry=False):
    """Le plus court chemin CONNU pour que l'avatar couvre la case (row, col) — ou la touche par un cote si
    touch=True — calcule dans le modele appris par le code, puis joue (sauf dry=True). La sequence s'arrete au
    premier pas qui ne fait pas ce que le modele prevoit, et ce pas corrige le modele."""
    if not MONDE_ACTIF:
        raise RuntimeError("goto() is disabled in this run")
    if MONDE.motif is None or not MONDE.pas:
        raise RuntimeError("no avatar known yet: move it with the arrows first (two successful moves)")
    chemin = MONDE.chemin(M.grille, (int(row), int(col)), toucher=bool(touch), actions=list(M.disponibles))
    if chemin is None:
        print("goto: no known path to (%s, %s) (walls in the way, or the target is unreachable in the learned model)"
              % (row, col))
        return None
    noms = [_nom_modele(c) for c in chemin]
    print("goto: planned %d moves: %s" % (len(noms), " ".join(noms) if noms else "(already there)"))
    if dry or not chemin:
        return noms
    return act(noms)


def undo():
    if "ACTION7" not in M.disponibles:
        raise RuntimeError("UNDO (ACTION7) is not available in this game")
    return act("ACTION7")


class _Image(object):
    """Une « frame » minimale, comme le moteur la rend, pour notre explorateur."""
    def __init__(self, g, disponibles, etat="NOT_FINISHED", niveau=0):
        from arcengine.enums import GameAction, GameState
        self.frame = [np.asarray(g).tolist()]
        self.available_actions = [GameAction[a].value for a in disponibles if a in GameAction.__members__]
        self.state = GameState[etat] if etat in GameState.__members__ else GameState.NOT_FINISHED
        self.levels_completed = niveau


class _InfoNulle(object):
    game_id = "?"
    baseline_actions = []


_EXPLO = {"agent": None}
EXPLORE_MAX = 30


def explore(n=20):
    """Confie n vraies actions (30 au plus) a notre explorateur systematique (graphe d'etats, categories
    d'objets, interface masquee) : la facon la moins chere de recueillir des transitions dans H quand on ne
    sait pas quoi essayer. Rend un resume ; le detail est dans H."""
    from freud_arc.agents.explorateur import AgentExplorateur
    if M.bloque:
        raise RuntimeError("%s during this call: look at the new board before exploring" % M.bloque)
    n = max(1, min(EXPLORE_MAX, int(n)))
    if _EXPLO["agent"] is None:
        _EXPLO["agent"] = AgentExplorateur(1)
        _EXPLO["agent"].debut_jeu(_InfoNulle(), _Image(M.grille, M.disponibles, niveau=M.niveau))
    agent = _EXPLO["agent"]
    effets, niveaux, fins, par_action = 0, 0, 0, {}
    for _ in range(n):
        avant = _Image(M.grille, M.disponibles, niveau=M.niveau)
        action, data = agent.choisit(avant)
        if action.name == "RESET":
            break
        x, y = (data or {}).get("x"), (data or {}).get("y")
        niveau0 = M.niveau
        try:
            rapport, rep = _act_brut(action.name, x, y)
        except RuntimeError as e:
            print("explore stopped: %s" % e)
            break
        apres = _Image(rep.get("grille_transition", rep["grille"]), M.disponibles, rep.get("etat", "NOT_FINISHED"),
                       M.niveau)
        agent.observe(avant, action, data, apres)
        cle = _nom_modele(action.name)
        par_action.setdefault(cle, [0, 0])[0] += 1
        if M.niveau > niveau0:            # v4.1 : on s'arrete, le modele doit voir le nouveau plateau
            niveaux += 1
            M.bloque = "level completed"
            break
        elif rep.get("etat") == "GAME_OVER":
            fins += 1
            M.bloque = "game over"
            break
        elif "nothing changed" not in rapport and "only the INTERFACE" not in rapport:
            effets += 1
            par_action[cle][1] += 1
    resume = ", ".join("%s %d/%d with visible effect" % (k, v[1], v[0]) for k, v in sorted(par_action.items()))
    print("explore: %d actions ; %d with a visible effect ; levels completed %d ; game overs %d ; %s"
          % (sum(v[0] for v in par_action.values()), effets, niveaux, fins, resume))
    return dict(effets=effets, niveaux=niveaux, game_overs=fins)


def check(predict, transitions=None):
    """Rejoue l'experience avec predict ; rend (exactes, total, premiers echecs)."""
    tr = M.H if transitions is None else transitions
    ok, echecs = 0, []
    # v4.1 : les cases d'interface (jauge, compteur) ne comptent pas — le modele doit predire le JEU, pas la jauge
    itf = interface()
    masque = np.zeros(M.grille.shape, dtype=bool)
    masque[itf["rows"], :] = True
    masque[:, itf["cols"]] = True
    for i, t in enumerate(tr):
        if SEMANTIQUE:
            arg1, arg2 = t.get("row"), t.get("col")
            nom = t["action"] + ("(row %s, col %s)" % (arg1, arg2) if arg1 is not None else "")
        else:
            arg1, arg2 = t["x"], t["y"]
            nom = t["action"] + ("(%s,%s)" % (arg1, arg2) if arg1 is not None else "")
        try:
            p = np.asarray(predict(t["g0"].copy(), t["action"], arg1, arg2))
        except Exception as e:
            echecs.append((i, nom, "error: %r" % e))
            continue
        egal = p == t["g1"] if p.shape == t["g1"].shape else None
        if egal is not None and (egal.all() or (egal.shape == masque.shape and (egal | masque).all())):
            ok += 1
        elif len(echecs) < 5:
            if p.shape != t["g1"].shape:
                echecs.append((i, nom, "predicted shape %s, actual %s" % (p.shape, t["g1"].shape)))
            elif SEMANTIQUE:
                faux = [d for d in diff(p, t["g1"]) if not (masque.shape == p.shape and masque[d[0], d[1]])]
                echecs.append((i, nom, "actual change: %s | %d cells wrong, first (row, col, predicted, actual): %s"
                               % ("; ".join(changes(t["g0"], t["g1"], limit=3)) or "none", len(faux), faux[:6])))
            else:
                vrai = diff(t["g0"], t["g1"])
                pred = diff(t["g0"], p)
                echecs.append((i, nom, "expected %s / predicted %s" % (vrai[:8], pred[:8])))
    print("check: %d/%d transitions reproduced exactly%s" % (ok, len(tr), (" (interface rows %s cols %s ignored)"
                                                                         % (itf["rows"], itf["cols"]))
                                                                        if (itf["rows"] or itf["cols"]) else ""))
    for e in echecs:
        print("  mismatch at step %s %s: %s" % e)
    return ok, len(tr)


def plan(predict, goal, actions=None, max_depth=30, max_states=20000):
    """Recherche en largeur DANS LE MODELE (aucune vraie action) : plus court chemin vers goal(grid)."""
    if actions is None:
        actions = [(_nom_modele(a), None, None) for a in M.disponibles if a not in ("ACTION6", "ACTION7", "RESET")]
    else:
        actions = [(tuple(a) + (None, None))[:3] if isinstance(a, (tuple, list)) else (a, None, None) for a in actions]
    pas = lambda a: a[0] if a[1] is None and a[2] is None else a      # chemin rendu jouable tel quel : act(chemin)
    depart = M.grille.copy()
    if goal(depart):
        return []
    vus = {depart.tobytes()}
    file = deque([(depart, [])])
    while file and len(vus) < max_states:
        g, chemin = file.popleft()
        if len(chemin) >= max_depth:
            continue
        for a in actions:
            try:
                g2 = np.asarray(predict(g.copy(), a[0], a[1], a[2]))
            except Exception:
                continue
            k = g2.tobytes()
            if k in vus:
                continue
            vus.add(k)
            if goal(g2):
                return chemin + [pas(a)]
            file.append((g2, chemin + [pas(a)]))
    if RAPPORT2:
        # v4.40 (relecture n° 10, Sonnet D12) : un None muet coutait de longues reflexions (tu93, appel 6 : 6 151 jetons)
        print("plan: no path (%d states explored%s; the goal was never reached)" % (
            len(vus), ", state limit reached" if len(vus) >= max_states else ", every state within depth %d visited"
            % max_depth))
    return None


notes = {}
MONDE = ModeleAvatar()

def available():
    """Les actions disponibles, sous les noms que lit le modele."""
    return [_nom_modele(a) for a in M.disponibles]


# v4.38 (relecture n° 9 : Argon L4-L5, Sonnet A1-A3) -- OUTILS DE RENDEMENT PAR APPEL, derriere FREUD_OUTILS9.
# Audit de l74 : la sonde groupee (plusieurs commandes dans un meme programme) ne sert que dans 41 programmes sur 2 328,
# alors que l'agent public lit en UN tour l'effet de ses 8 boutons (lp85) ; check() et plan() servent 5 fois sur 2 328 :
# plan() exige de predire TOUTE la grille, alors que le modele, quand il reussit, raisonne sur quelques nombres (les
# positions de trois blocs, les longueurs de quatre barres) et ecrit lui-meme un petit BFS.

def probe(commands=None, orbit=False, limit=10):
    """Joue UNE fois chaque commande et imprime commande -> effet, en un seul appel. Par defaut : chaque direction et
    SPACE disponibles, puis un clic sur chaque SORTE d'objet (couleur et forme), les plus petits d'abord ; 10 actions
    au plus. orbit=True : une commande qui change le plateau est repetee jusqu'au retour de l'etat (12 fois au plus),
    ce qui donne la longueur de son cycle. Ce sont de VRAIES actions, comptees au score : au premier contact avec une
    mecanique, pas a chaque appel."""
    if commands is None:
        commands = [n for n in ("UP", "DOWN", "LEFT", "RIGHT", "SPACE") if n in available()]
        if "CLICK" in available():
            try:
                noeuds = segmentation(M.grille)["nodes"]
            except Exception:
                noeuds = []
            itf = interface()
            # les points de 1 a 3 cases sont presque toujours du decor ; les gros objets, des murs ou des cadres
            cands = [o for o in noeuds if not o.get("background") and 4 <= o.get("size", 0) <= 400
                     and o["center"][0] not in itf["rows"] and o["center"][1] not in itf["cols"]]
            # une couleur RARE d'abord (un bouton est seul ou presque ; les pieces d'un puzzle se repetent)
            freq = {}
            for o in cands:
                freq[o.get("color_id")] = freq.get(o.get("color_id"), 0) + 1
            vus, sortes = set(), []
            for o in sorted(cands, key=lambda o: (freq[o.get("color_id")], o.get("size", 0))):
                cle = (o.get("color_id"), o.get("shape"))
                if cle not in vus:
                    vus.add(cle)
                    sortes.append(("CLICK", int(o["center"][0]), int(o["center"][1])))
            commands += sortes[:6]
            if len(sortes) > 6:
                print("probe: %d other kinds of objects not tried; pass commands=[('CLICK', row, col), ...] to choose"
                      % (len(sortes) - 6))
    table = {}
    joues = 0
    n_rapports = len(M.rapports)
    for cmd in commands:
        if joues >= limit or M.bloque:
            break
        etat0 = _cle_etat(M.grille)
        try:
            rapport = str(act(cmd))
        except RuntimeError as e:
            table[cmd] = "not played: %s" % e
            break
        joues += 1
        ligne = rapport.split(chr(10))[0]
        ligne = (ligne.split(": ", 1)[1] if ": " in ligne else ligne)[:120]
        effet = not _sans_effet(rapport)
        if orbit and effet and not M.bloque:
            periode = None
            for k in range(2, 13):
                if joues >= limit or M.bloque:
                    break
                try:
                    act(cmd)
                except RuntimeError:
                    break
                joues += 1
                if _cle_etat(M.grille) == etat0:
                    periode = k
                    break
            ligne += " | cycle: %s" % ("back to the start after %d presses" % periode if periode else "no return yet")
        if M.bloque:
            ligne += " | %s DURING THE PROBE" % M.bloque.upper()
        table[cmd] = ligne
    del M.rapports[n_rapports:]               # resumes dans le tableau : pas de recopie des rapports bruts
    print("probe: %d real actions" % joues)
    for cmd, effet in table.items():
        nom = cmd if isinstance(cmd, str) else "CLICK(row %s, col %s)" % (cmd[1], cmd[2])
        print("  %-24s -> %s" % (nom, effet))
    return table


def solve(start, moves, goal, h=None, limit=200000):
    """Plus court chemin sur un etat ABSTRAIT (BFS ; A* si h(state) est donne) : start est hachable (un tuple de
    positions, de longueurs, de couleurs...), moves = {nom: fonction(state) -> nouvel etat, ou None si interdit},
    goal(state) -> bool. Rend la liste des noms (des noms d'actions : act(chemin) la joue telle quelle), ou None."""
    import heapq
    if goal(start):
        print("solve: the start already satisfies the goal")
        return []
    vus = {start: None}
    if h is None:
        file = deque([start])
    else:
        file = [(h(start), 0, 0, start)]
    n = 0
    while file and len(vus) < limit:
        if h is None:
            s = file.popleft()
        else:
            _, prof, _, s = heapq.heappop(file)
        for nom, f in moves.items():
            try:
                s2 = f(s)
            except Exception:
                s2 = None
            if s2 is None or s2 in vus:
                continue
            vus[s2] = (s, nom)
            if goal(s2):
                chemin = [nom]
                while vus[s] is not None:
                    s, a = vus[s]
                    chemin.append(a)
                chemin.reverse()
                print("solve: path of %d moves (%d states explored)" % (len(chemin), len(vus)))
                return chemin
            if h is None:
                file.append(s2)
            else:
                n += 1
                heapq.heappush(file, (prof + 1 + h(s2), prof + 1, n, s2))
    print("solve: no path (%d states explored%s)" % (len(vus), ", limit reached" if len(vus) >= limit else ""))
    return None


def check_model(abstract, step, transitions=None):
    """Verifie un modele ABSTRAIT sur toute l'experience du niveau : abstract(grid) -> etat ; step(etat, action, row,
    col) -> etat predit. Pour chaque transition de H : step(abstract(g0), ...) == abstract(g1) ? Imprime le taux et les
    3 premiers ecarts. Rend (exactes, total)."""
    tr = M.H if transitions is None else transitions
    ok, ecarts = 0, []
    for i, t in enumerate(tr):
        try:
            s0, s1 = abstract(t["g0"]), abstract(t["g1"])
            p = step(s0, t["action"], t.get("row"), t.get("col"))
        except Exception as e:
            if len(ecarts) < 3:
                ecarts.append("H[%d] %s: error %r" % (i, t["action"], e))
            continue
        if p == s1:
            ok += 1
        elif len(ecarts) < 3:
            ecarts.append("H[%d] %s: predicted %r, actual %r" % (i, t["action"], p, s1))
    print("check_model: %d / %d transitions exact" % (ok, len(tr)))
    for e in ecarts:
        print("  " + str(e)[:300])
    return ok, len(tr)


def canon(a):
    """Forme canonique d'un motif sous les 8 symetries du carre (4 rotations, et leurs miroirs) : deux motifs egaux a
    rotation ou miroir pres ont le meme canon(). Rend un tuple de tuples (hachable, comparable)."""
    a = np.asarray(a)
    formes = []
    for k in range(4):
        r = np.rot90(a, k)
        formes += [r, r[:, ::-1]]
    return min(tuple(map(tuple, f.tolist())) for f in formes)


# v4.42 — L'ESSAI A BLANC DE solve_level() (FREUD_PORTAGE ; voir DEBRIEF en tete)
class _FinEssai(BaseException):
    """L'essai a blanc depasse son temps, sa longueur, ou veut explorer (BaseException : le code du modele attrape les
    Exception)."""


_ESSAI = {"actif": False}


def _hors_delai(*_):
    if _ESSAI["actif"]:
        raise _FinEssai("time")


def _plan_de(valeur):
    """Ce que rend solve_level() -> [(code, x, y)] : une sequence d'actions, ou une seule action ; un couple
    d'entiers est un clic (ligne, colonne) dans un jeu a clics."""
    if valeur is None:
        return []
    if isinstance(valeur, str) or (isinstance(valeur, (tuple, dict)) and not _sequence(valeur)):
        valeur = [valeur]
    plan = []
    for e in list(valeur)[:PORTAGE_MAX + 1]:
        if (isinstance(e, (tuple, list)) and len(e) == 2 and "ACTION6" in M.disponibles
                and all(isinstance(v, (int, np.integer)) for v in e)):
            plan.append(("ACTION6", int(e[1]), int(e[0])))
        else:
            plan.append(_une(e))
    return plan


def _appelle(f):
    """solve_level() sans argument ; solve_level(g) recoit le plateau courant."""
    try:
        requis = [p for p in inspect.signature(f).parameters.values()
                  if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        requis = []
    return f(G()) if len(requis) == 1 else f()


def _essai_a_blanc(f, grille=None):
    """Execute f (solve_level) SANS JOUER, sur le plateau courant ou sur `grille` : act/click/undo/goto ENREGISTRENT,
    explore/probe/rerun arretent l'essai ; H, notes, g et le plateau sont rendus tels quels. Rend (plan, erreur)."""
    enregistre = []

    def _note(etapes):
        enregistre.extend(etapes)
        if len(enregistre) > PORTAGE_MAX:
            raise _FinEssai("length")
        return Rapport("(dry run: not played)", played=len(etapes), changed=True, level_completed=False,
                       game_over=False, level=M.niveau)

    def act_(action, x=None, y=None, row=None, col=None, force=False):
        if _sequence(action):
            return _note([_une(e) for e in action])
        if isinstance(action, (tuple, dict)) or _clic_texte(action) is not None:
            return _note([_une(action)])
        a = _code_action(action)
        if a == "ACTION6" and (row is not None or col is not None):
            x, y = col, row
        return _note([(a, x, y)])

    def goto_(row, col, touch=False, dry=False):
        noms = goto(row, col, touch=touch, dry=True)
        if noms and not dry:
            act_(list(noms))
        return noms

    def explore_(*a, **k):
        raise _FinEssai("explore")

    noms = ("act", "click", "undo", "goto", "explore", "probe", "rerun", "H", "g")
    sauve = dict((k, ESPACE[k]) for k in noms if k in ESPACE)
    grille0, h0, ref_notes = M.grille, M.H, ESPACE.get("notes")
    notes0 = dict(ref_notes) if isinstance(ref_notes, dict) else None     # les cles ; les valeurs gardent leur identite
    alarme = hasattr(signal, "setitimer")
    ancien, debut, valeur, erreur = None, time.time(), None, None
    tampon = io.StringIO()
    try:
        ESPACE.update(act=act_, click=lambda row, col: act_("ACTION6", x=col, y=row), undo=lambda: act_("ACTION7"),
                      goto=goto_, explore=explore_, probe=explore_, rerun=explore_, H=list(h0))
        if grille is not None:
            M.grille = np.array(grille, dtype=np.int16, copy=True)
        if isinstance(sauve.get("g"), np.ndarray):
            ESPACE["g"] = M.grille.copy()         # comme au debut d'un appel (FREUD_EFFACE=2 rafraichit g)
        _ESSAI["actif"] = True
        if alarme:
            ancien = signal.signal(signal.SIGALRM, _hors_delai)
            signal.setitimer(signal.ITIMER_REAL, PORTAGE_S, 0.05)   # puis toutes les 50 ms : un except nu ne suffit pas
        else:                                                        # Windows (tests locaux)
            compte = [0]

            def trace(frame, event, arg):
                compte[0] += 1
                if compte[0] % 1000 == 0 and time.time() - debut > PORTAGE_S:
                    raise _FinEssai("time")
                return trace
            sys.settrace(trace)
        with contextlib.redirect_stdout(tampon):
            valeur = _appelle(f)
    except _FinEssai as e:
        erreur = {"time": "it did not finish within %g s" % PORTAGE_S,
                  "length": "it asked for more than %d actions" % PORTAGE_MAX}.get(
            str(e), "it calls explore()/probe(), which play: a solver must not explore")
    except Exception as e:
        erreur = "%s: %s" % (type(e).__name__, str(e)[:200])
    finally:
        _ESSAI["actif"] = False
        if alarme:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, ancien if ancien is not None else signal.SIG_DFL)
        else:
            sys.settrace(None)
        ESPACE.update(sauve)
        for k in noms:
            if k not in sauve:
                ESPACE.pop(k, None)
        M.grille, M.H = grille0, h0
        if notes0 is not None:
            ESPACE["notes"] = ref_notes
            ref_notes.clear()
            ref_notes.update(notes0)
    if erreur:
        return [], erreur
    try:
        plan = enregistre if enregistre else _plan_de(valeur)
    except Exception as e:
        return [], "its result is not a list of actions (%s)" % str(e)[:120]
    if len(plan) > PORTAGE_MAX:
        return [], "it asked for more than %d actions" % PORTAGE_MAX
    return plan, None


def _texte_plan(plan, k=24):
    noms = [_nom_geste(c, x, y) for c, x, y in plan[:k]]
    return ", ".join(noms) + (" ... (+%d more)" % (len(plan) - k) if len(plan) > k else "")


def _portage():
    """v4.42 : l'essai a blanc de solve_level() sur le plateau courant ; le texte que lit le modele."""
    f = ESPACE.get("solve_level")
    M.stats["portages"] = M.stats.get("portages", 0) + 1
    plan, err = _essai_a_blanc(f)
    if err:
        M.stats["portages_erreur"] = M.stats.get("portages_erreur", 0) + 1
        conseil = (" Make the search smaller (a compact abstract state)." if "did not finish" in err else
                   "" if ("explore" in err or "more than" in err) else
                   " It must read the board it is given (G(), segmentation()), not assume the old one.")
        return "CARRY-OVER: your solve_level() failed on this board (dry run, nothing played): %s.%s" % (err, conseil)
    if not plan:
        return "CARRY-OVER: your solve_level() returns no action on this board (dry run, nothing played)."
    txt = ("CARRY-OVER: your solve_level(), run on this board without playing, returns %d actions: %s. rerun() plays "
           "them for real (it stops at the first action with no visible effect, at level completion or at GAME OVER)."
           % (len(plan), _texte_plan(plan)))
    hors = sorted(set(c for c, _, _ in plan if c not in M.disponibles and c != "RESET"))
    if hors:
        txt += " Not available in this game: %s." % ", ".join(_nom_modele(c) for c in hors)
    n = len(plan)
    if n >= 2 and [tuple(e) for e in M.liste_prec[-n:]] == [tuple(e) for e in plan]:
        M.stats["portages_litteraux"] = M.stats.get("portages_litteraux", 0) + 1
        return txt + (" WARNING: this is exactly how you ended the previous level -- solve_level() replays a fixed "
                      "list. Make it find the pieces on the board and compute the moves.")
    if M.debut_prec is not None and not np.array_equal(M.debut_prec, M.grille):
        plan_prec, err_prec = _essai_a_blanc(f, grille=M.debut_prec)
        if not err_prec and plan_prec == plan:
            M.stats["portages_litteraux"] = M.stats.get("portages_litteraux", 0) + 1
            return txt + (" WARNING: it returns the same %d actions on the previous level's starting board: the plan "
                          "does not depend on the board. Make it find the pieces on the board and compute the moves."
                          % n)
    return txt


DEBRIEF_TXT = ("DEBRIEF: you just solved level %d, and you know its mechanics best right now. Write `def solve_level():` "
               "-- it reads the CURRENT board (G(), segmentation()) and RETURNS the list of actions that solves a level "
               "built like this one: find the pieces by code and compute the moves (%s), never a list copied from the "
               "level you just played. It must not play. As soon as it is defined, the REPL runs it on the board "
               "without playing and shows you its plan; rerun() plays that plan.")


def _debrief(niveau0, f_avant):
    """v4.42 : apres l'execution d'un appel. Un niveau franchi -> l'essai a blanc du solve_level() qui existe deja, ou
    la demande de debrief ; un solve_level() nouveau ou redefini -> son essai a blanc."""
    if M.etat == "WIN":
        return ""
    f = ESPACE.get("solve_level")
    franchi = M.niveau > niveau0
    txt = ""
    if PORTAGE and inspect.isfunction(f) and (franchi or f is not f_avant) and M.etat != "GAME_OVER":
        if M.portage_vu != (M.niveau, f):
            M.portage_vu = (M.niveau, f)
            # l'essai voit ce que verra l'appel suivant (et rerun) : les variables effacees le sont des maintenant
            if EFFACE:
                _efface_variables()
            elif EFFACE_NIVEAU and franchi:
                _efface_variables()
                M.niveau_purge = M.niveau
            txt += chr(10) + _portage()
    if DEBRIEF and franchi:
        if PORTAGE and inspect.isfunction(f):
            txt += (chr(10) + "DEBRIEF: if this plan does not fit the new level, improve solve_level() so that it "
                    "computes the plan from the board; then rerun().")
        else:
            txt += chr(10) + DEBRIEF_TXT % (niveau0 + 1, "for instance solve(start, moves, goal) on your own abstract "
                                            "state" if OUTILS9 else "for instance a breadth-first search over your own "
                                            "abstract state")
    return txt


def rerun(n=None):
    """v4.42 : joue POUR DE VRAI le plan que solve_level() calcule sur le plateau COURANT (essai a blanc, puis act ;
    la sequence s'arrete au premier geste sans effet visible, au niveau franchi ou au GAME OVER). n : les n premieres
    actions seulement."""
    f = ESPACE.get("solve_level")
    if not inspect.isfunction(f):
        raise RuntimeError("rerun(): define solve_level() first (it returns the list of actions for the current board)")
    try:
        plan, err = _essai_a_blanc(f)
    except _FinEssai:                     # un signal tardif de la minuterie : l'essai etait de toute facon trop long
        plan, err = [], "it did not finish within %g s" % PORTAGE_S
    if err:
        raise RuntimeError("rerun(): solve_level() failed on this board: %s" % err)
    if not plan:
        return "rerun(): solve_level() returns no action on this board"
    if n is not None:
        plan = plan[:max(0, int(n))]
    M.stats["reruns"] = M.stats.get("reruns", 0) + 1
    niveau0 = M.niveau
    r = act([dict(action=c, x=x, y=y) for c, x, y in plan])
    if M.niveau > niveau0:
        M.stats["reruns_gagnants"] = M.stats.get("reruns_gagnants", 0) + 1
    return r


# v5.0 — LE CHEF D'ORCHESTRE (FREUD_ORCHESTRE ; 20/10, objectif de l'utilisateur : « viser 100, pas optimiser autour
# de 20 »). Le seul mecanisme qui MULTIPLIE le score : quand un jeu a un modele EXACT en code, ses niveaux restants
# tombent en quelques appels et au plus court (recherche). L'agent public le fait a la main (etat abstrait, BFS,
# verification) ; nos programmes n'en ont jamais tenu un (T0 : 0 portage sur 50 ; check et plan : 5 programmes sur
# 2 328). Le script ne pense pas a la place du modele : il tient l'etat scientifique du jeu et fait le travail
# mecanique, sans appel au modele :
#   - le modele ecrit abstract(g) -> etat compact hachable, step(etat, action, row, col) -> etat predit, goal(etat) ->
#     niveau gagne, et s'il le faut moves(etat) -> actions a essayer (les clics surtout) ;
#   - apres CHAQUE appel, le code verifie abstract/step sur TOUTES les transitions du niveau et montre les premiers
#     ecarts ; si le modele est exact et goal ecrit, il cherche le plus court plan (BFS borne) ;
#   - run_plan() joue ce plan en verifiant chaque pas contre le modele ; au premier ecart il s'arrete (la transition
#     fautive est dans H : le modele corrige step) ; si le but du modele est atteint sans que le niveau tombe, goal est
#     faux, et c'est dit ;
#   - au niveau suivant, les memes fonctions sont re-verifiees et le plan recalcule : un modele qui tient fait tomber
#     le niveau en un appel.
ORCHESTRE = os.environ.get("FREUD_ORCHESTRE", "0") == "1"
ORCHESTRE_S = float(os.environ.get("FREUD_ORCHESTRE_S", "4") or 4)      # secondes au plus : verification, recherche
ORCHESTRE_ETATS = 200000                                                # etats explores au plus par la recherche
ORCHESTRE_MIN = 3                                                       # transitions exactes avant de chercher


def _modele_du_jeu():
    """(abstract, step, goal, moves) definis par le modele dans le REPL, ou None pour chacun."""
    return tuple(ESPACE.get(k) if inspect.isfunction(ESPACE.get(k)) else None
                 for k in ("abstract", "step", "goal", "moves"))


def _sous_cloche(appel, secondes):
    """Execute appel() (du code du modele : abstract, step, goal, moves) SANS qu'il puisse jouer (act, click, undo,
    goto, explore, probe, rerun, run_plan levent une erreur), en temps borne, sortie imprimee jetee ; H, notes, g et le
    plateau sont rendus tels quels. Rend (valeur, erreur ou None)."""
    def interdit(*a, **k):
        raise _FinEssai("act")

    noms = ("act", "click", "undo", "goto", "explore", "probe", "rerun", "run_plan", "H", "g")
    sauve = dict((k, ESPACE[k]) for k in noms if k in ESPACE)
    grille0, h0, ref_notes = M.grille, M.H, ESPACE.get("notes")
    notes0 = dict(ref_notes) if isinstance(ref_notes, dict) else None
    alarme = hasattr(signal, "setitimer")
    ancien, debut, valeur, erreur = None, time.time(), None, None
    tampon = io.StringIO()
    try:
        ESPACE.update(act=interdit, click=interdit, undo=interdit, goto=interdit, explore=interdit, probe=interdit,
                      rerun=interdit, run_plan=interdit, H=list(h0))
        if isinstance(sauve.get("g"), np.ndarray):
            ESPACE["g"] = M.grille.copy()
        _ESSAI["actif"] = True
        if alarme:
            ancien = signal.signal(signal.SIGALRM, _hors_delai)
            signal.setitimer(signal.ITIMER_REAL, secondes, 0.05)
        else:                                                        # Windows (tests locaux)
            compte = [0]

            def trace(frame, event, arg):
                compte[0] += 1
                if compte[0] % 1000 == 0 and time.time() - debut > secondes:
                    raise _FinEssai("time")
                return trace
            sys.settrace(trace)
        with contextlib.redirect_stdout(tampon):
            valeur = appel()
    except _FinEssai as e:
        erreur = ("it took more than %g s (make the state smaller)" % secondes if str(e) == "time" else
                  "it tried to play (act/click...): these functions must only compute")
    except Exception as e:
        erreur = "%s: %s" % (type(e).__name__, str(e)[:200])
    finally:
        _ESSAI["actif"] = False
        if alarme:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, ancien if ancien is not None else signal.SIG_DFL)
        else:
            sys.settrace(None)
        ESPACE.update(sauve)
        for k in noms:
            if k not in sauve:
                ESPACE.pop(k, None)
        M.grille, M.H = grille0, h0
        if notes0 is not None:
            ESPACE["notes"] = ref_notes
            ref_notes.clear()
            ref_notes.update(notes0)
    return valeur, erreur


def _court(v, n=90):
    s = repr(v)
    return s if len(s) <= n else s[:n - 3] + "..."


def _arite(f):
    """Parametres positionnels de f (99 avec *args) : le modele n'ecrit pas toujours la signature demandee."""
    try:
        ps = list(inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return 99
    if any(p.kind == p.VAR_POSITIONAL for p in ps):
        return 99
    return sum(1 for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))


def _abs(abstract, g):
    """v5.1 : abstract(g) ; un abstract() sans argument lit G() : on lui montre g comme plateau courant (sous cloche, le
    plateau est rendu ensuite)."""
    if _arite(abstract) == 0:
        M.grille = np.asarray(g, dtype=np.int16)
        return abstract()
    return abstract(g)


def _pas(step, s, nom, r, c):
    """v5.1 : step(etat, action, row, col) ; tolere step(etat, action) (un clic devient ('CLICK', row, col)) et
    step(etat, action, (row, col))."""
    n = _arite(step)
    if n >= 4:
        return step(s, nom, r, c)
    if n == 3:
        return step(s, nom, (r, c) if nom == "CLICK" else None)
    return step(s, ("CLICK", r, c) if nom == "CLICK" else nom)


def _verifie_modele(abstract, step):
    """step(abstract(g0), action, row, col) == abstract(g1) sur chaque transition du niveau (hors RESET automatique).
    Rend (exactes, total, ecarts [(index dans H, action, predit, reel)], erreur)."""
    trs = [(i, t) for i, t in enumerate(M.H) if not t.get("auto") and t.get("code") != "RESET"]

    def tout():
        ok, ecarts = 0, []
        for i, t in trs:
            try:
                s0, s1 = _abs(abstract, t["g0"]), _abs(abstract, t["g1"])
                p = _pas(step, s0, t["action"], t.get("row"), t.get("col"))
            except Exception as e:
                if len(ecarts) < 2:
                    ecarts.append((i, _nom_geste(t["code"], t.get("x"), t.get("y")), "error %s" % type(e).__name__,
                                   str(e)[:60]))
                continue
            if p == s1:
                ok += 1
            elif len(ecarts) < 2:
                ecarts.append((i, _nom_geste(t["code"], t.get("x"), t.get("y")), _court(p), _court(s1)))
        return ok, ecarts
    valeur, err = _sous_cloche(tout, ORCHESTRE_S)
    if err:
        return 0, len(trs), [], err
    return valeur[0], len(trs), valeur[1], None


def _decompose(a):
    """Une action du modele -> (nom lu par step, ligne, colonne, forme jouable par act)."""
    if isinstance(a, (tuple, list)) and a and str(a[0]).upper() in ("CLICK", "ACTION6") and len(a) >= 3:
        return "CLICK", int(a[1]), int(a[2]), ("CLICK", int(a[1]), int(a[2]))
    if isinstance(a, dict):
        nom = _nom_modele(_code_action(a.get("action", "")))
        if nom in ("CLICK", "ACTION6"):
            r, c = a.get("row", a.get("y")), a.get("col", a.get("x"))
            return "CLICK", r, c, ("CLICK", r, c)
        return nom, None, None, nom
    nom = _nom_modele(_code_action(a))
    return nom, None, None, nom


def _cherche_plan(abstract, step, goal, moves):
    """Le plus court plan dans le modele du joueur, depuis abstract(G()). Rend (dict(etat=..., plan=[...],
    etats=[...], explores=n), erreur). plan vide + 'deja' : goal est deja vrai."""
    def calcule():
        s0 = _abs(abstract, G())
        try:
            hash(s0)
        except TypeError:
            raise TypeError("abstract() must return a hashable value (a tuple of numbers), not a %s" % type(s0).__name__)
        if goal(s0):
            return dict(deja=True, plan=[], etats=[], explores=1)
        fixes = [n for n in ("UP", "DOWN", "LEFT", "RIGHT", "SPACE") if n in available()]
        if moves is None and "CLICK" in available():
            # v5.1 : sans moves(), un clic au centre de chaque objet (hors fond), les plus petits d'abord, 40 au plus
            try:
                noeuds = sorted((n for n in segmentation(G())["nodes"] if not n.get("background")),
                                key=lambda n: n["size"])
                fixes += [("CLICK", int(n["center"][0]), int(n["center"][1])) for n in noeuds[:40]]
            except Exception:
                pass

        def candidats(s):
            if moves is not None:
                return list(moves(s))
            return fixes
        vus = {s0: None}
        file = deque([s0])
        while file and len(vus) < ORCHESTRE_ETATS:
            s = file.popleft()
            for a in candidats(s):
                nom, r, c, jouable = _decompose(a)
                try:
                    s2 = _pas(step, s, nom, r, c)
                except Exception:
                    continue
                if s2 is None or s2 in vus:
                    continue
                vus[s2] = (s, jouable)
                if goal(s2):
                    plan, etats, x = [], [], s2
                    while vus[x] is not None:
                        p, j = vus[x]
                        plan.append(j)
                        etats.append(x)
                        x = p
                    plan.reverse()
                    etats.reverse()
                    return dict(deja=False, plan=plan, etats=etats, explores=len(vus))
                file.append(s2)
        return dict(deja=False, plan=None, etats=[], explores=len(vus))
    return _sous_cloche(calcule, ORCHESTRE_S)


def _nom_plan(plan, k=16):
    noms = [("CLICK(row %s, col %s)" % (a[1], a[2])) if isinstance(a, tuple) else str(a) for a in plan[:k]]
    return ", ".join(noms) + (" ... (+%d more)" % (len(plan) - k) if len(plan) > k else "")


def _science(niveau0):
    """v5.0 : la ligne d'etat du chef d'orchestre, a la fin de la sortie de chaque appel."""
    if M.etat == "WIN":
        return ""
    abstract, step, goal, moves = _modele_du_jeu()
    n = sum(1 for t in M.H if not t.get("auto") and t.get("code") != "RESET")
    vus = M.__dict__.setdefault("science_dite", set())
    if not (abstract and step):
        if n >= ORCHESTRE_MIN and M.niveau not in vus:
            vus.add(M.niveau)
            return ("SCIENCE: no model of this game in your REPL yet. Write abstract(g) -> a compact hashable state "
                    "(a tuple: positions, colors, counts), step(state, action, row, col) -> the state you predict "
                    "after that action, and goal(state) -> True when the level is won (moves(state) -> the actions "
                    "worth trying, if clicks matter). The code then checks them on every transition of this level and "
                    "searches the shortest plan; run_plan() plays it, checking each step.")
        return "SCIENCE: no model yet (abstract, step, goal)." if n >= ORCHESTRE_MIN else ""
    ok, total, ecarts, err = _verifie_modele(abstract, step)
    M.stats["science_verifs"] = M.stats.get("science_verifs", 0) + 1
    if err:
        return "SCIENCE: checking abstract/step on this level's transitions failed: %s." % err
    if total == 0:
        txt = ("SCIENCE: new level - your model is not checked on it yet" if M.niveau > 0 else
               "SCIENCE: no transition on this level yet to check your model against")
    else:
        txt = "SCIENCE: your model is exact on %d/%d transitions of this level" % (ok, total)
    if ecarts:
        txt += "; wrong on " + " ; ".join("H[%d] %s: predicted %s, actual %s" % e for e in ecarts)
    exact = ok == total
    if exact and total >= ORCHESTRE_MIN:
        M.science_exact_avant = True              # le transfert : au niveau suivant on cherche des le premier appel
    if not goal:
        return txt + ". goal(state): missing - write it (what makes the level complete, or your best hypothesis)."
    # v5.1 : le but se verifie aussi sur les donnees. Vrai sur le plateau qui a gagne le niveau precedent ; faux sur
    # tous les etats deja vus de ce niveau (aucun n'a gagne).
    gagnant = M.__dict__.get("plateau_gagnant")
    if gagnant is not None and gagnant[0] == M.niveau - 1 and M.niveau > niveau0:
        v, e = _sous_cloche(lambda: bool(goal(_abs(abstract, gagnant[1]))), ORCHESTRE_S)
        if e:
            txt += "; goal() on the board that completed level %d: error %s" % (M.niveau, e)
        else:
            txt += ("; goal() is TRUE on the board that completed level %d (consistent)" % M.niveau if v else
                    "; goal() is FALSE on the board that completed level %d: goal() is wrong (what was special about "
                    "that board?)" % M.niveau)
    trs = [(i, t) for i, t in enumerate(M.H) if not t.get("auto") and t.get("code") != "RESET"]

    def faux_positif():
        for i, t in trs:
            if goal(_abs(abstract, t["g1"])):
                return i
        return None
    i_faux, e = _sous_cloche(faux_positif, ORCHESTRE_S)
    if i_faux is not None and not e:
        return txt + (". goal() is TRUE after H[%d] (%s), yet the level was NOT won there: goal() is too weak - what "
                      "else must hold?" % (i_faux, trs[[i for i, _ in trs].index(i_faux)][1]["action"]))
    if not exact:
        return txt + ". Fix step() first: the plan search only runs on an exact model."
    if total < ORCHESTRE_MIN and not M.__dict__.get("science_exact_avant"):
        return txt + ". Too few transitions to trust it: play a few more distinct actions."
    res, err = _cherche_plan(abstract, step, goal, moves)
    if err:
        return txt + "; plan search failed: %s." % err
    if res.get("deja"):
        return txt + ". goal(state) is ALREADY true for the current board: goal() is wrong (the level is not won)."
    if not res.get("plan"):
        return txt + ("; no plan found (%d states explored%s): in your model the goal is unreachable - check goal(), or "
                      "moves()/step() miss an action that matters." % (
                          res["explores"], ", limit reached" if res["explores"] >= ORCHESTRE_ETATS else ""))
    M.stats["science_plans"] = M.stats.get("science_plans", 0) + 1
    return txt + ("; PLAN found by search (%d actions): %s -> run_plan() plays it, checking each step against your "
                  "model (it stops at the first surprise)." % (len(res["plan"]), _nom_plan(res["plan"])))


def run_plan(n=None):
    """v5.0 : cherche le plus court plan dans le modele du joueur (abstract, step, goal, moves) depuis le plateau
    COURANT, puis le joue POUR DE VRAI, pas a pas : apres chaque action, l'etat reel abstract(G()) est compare a l'etat
    predit ; au premier ecart, arret (step se trompe : la transition est dans H). n : les n premieres actions."""
    abstract, step, goal, moves = _modele_du_jeu()
    if not (abstract and step and goal):
        raise RuntimeError("run_plan(): define abstract(g), step(state, action, row, col) and goal(state) first")
    res, err = _cherche_plan(abstract, step, goal, moves)
    if err:
        raise RuntimeError("run_plan(): the plan search failed: %s" % err)
    if res.get("deja"):
        return "run_plan(): goal(state) is already true for the current board, yet the level is not won: goal() is wrong"
    if not res.get("plan"):
        return "run_plan(): no plan in your model (%d states explored)" % res["explores"]
    plan, etats = res["plan"], res["etats"]
    if n is not None:
        plan, etats = plan[:max(0, int(n))], etats[:max(0, int(n))]
    M.stats["science_runs"] = M.stats.get("science_runs", 0) + 1
    niveau0, lignes, k0, n0 = M.niveau, [], len(M.rapports), M.actions_execution
    for i, (a, attendu) in enumerate(zip(plan, etats)):
        try:
            r = act(a, force=True)
        except RuntimeError as e:
            lignes.append("run_plan STOPPED before action %d: %s" % (i + 1, e))
            break
        lignes.append(r)
        if M.niveau > niveau0:
            M.stats["science_gagnants"] = M.stats.get("science_gagnants", 0) + 1
            break
        if M.bloque:
            break
        reel, err2 = _sous_cloche(lambda: _abs(abstract, G()), ORCHESTRE_S)
        if err2 or reel != attendu:
            lignes.append("run_plan STOPPED after %d of %d actions: your step() predicted %s, the game gave %s "
                          "(this transition is H[%d]): fix step(), the next plan will use it." % (
                              i + 1, len(plan), _court(attendu), _court(reel) if not err2 else err2, len(M.H) - 1))
            break
    else:
        if len(plan) == len(res["plan"]):
            lignes.append("run_plan: the plan reached the state where your goal() is true, but the level is NOT complete: "
                          "goal() is wrong - what is still missing on the board?")
    if len(lignes) > 3:
        lignes = [(_ligne_courte2 if RAPPORT2 else _ligne_courte)(l) for l in lignes]
    texte = chr(10).join(lignes)
    del M.rapports[k0:]                   # les rapports de chaque action sont dans ce texte : pas de doublon
    M.rapports.append(texte)
    return Rapport(texte, played=M.actions_execution - n0, changed=True, level_completed=M.niveau > niveau0,
                   game_over=M.etat == "GAME_OVER", level=M.niveau)


# v5.3 — LE MODELE DU MONDE DEMANDE PAR LE CODE (FREUD_AUTO_MODELE, avec FREUD_ORCHESTRE ; 27/10). Constat sur l83o
# (24/10, chef d'orchestre) : 33 appels sur 1 898 (1,7 %) ecrivent abstract/step, 84 % des lignes SCIENCE disent « no
# model » ; un modele exact sur 2 jeux sur 25. Le reflexe passe au code : des que le niveau a FREUD_AUTO_MODELE_MIN
# transitions et qu'aucun modele exact n'est dans le REPL, le travailleur demande lui-meme, EN ARRIERE-PLAN (le jeu
# continue), au meme serveur un modele du monde avec l'invite de D1 v2 (freud_arc/d1.py : celle des donnees
# d'entrainement ; ici toutes les transitions sont montrees), le juge sur TOUTES les transitions du niveau (exact et non
# trivial, comme D1) et l'installe dans le REPL. Seconde demande du niveau : la correction de son meilleur essai, avec le
# detail de ses erreurs (le retour de D1 v2). Tant que rien n'est installe, le joueur n'en voit rien (pas de bruit).
AUTO = ORCHESTRE and os.environ.get("FREUD_AUTO_MODELE", "0") == "1"
AUTO_MIN = int(os.environ.get("FREUD_AUTO_MODELE_MIN", "6") or 6)            # transitions du niveau avant la 1re demande
AUTO_N = int(os.environ.get("FREUD_AUTO_MODELE_N", "4") or 4)                # modeles par demande
AUTO_MAX = int(os.environ.get("FREUD_AUTO_MODELE_MAX", "2") or 2)            # demandes par niveau
AUTO_JETONS = int(os.environ.get("FREUD_AUTO_MODELE_JETONS", "16000") or 16000)
AUTO_ATTENTE = float(os.environ.get("FREUD_AUTO_MODELE_ATTENTE", "0") or 0)  # tests : attendre la reponse (s)
AUTO_FENETRE = 40                                                            # transitions montrees au plus (D1 v2 : 40)
_AUTO_NOM_SERVI = []


def _auto_trs():
    return [t for t in M.H if not t.get("auto") and t.get("code") != "RESET"]


def _auto_nom(t):
    n = NOM.get(t["code"], t["code"])
    return "CLICK(row %s, col %s)" % (t.get("y"), t.get("x")) if n == "CLICK" else n


def _auto_invite(trs):
    """L'invite de D1 v2 sur les AUTO_FENETRE dernieres transitions du niveau ; rend (texte, fenetre)."""
    from freud_arc.d1 import invite
    f = trs[-AUTO_FENETRE:]
    lignes = []
    for i, t in enumerate(f):
        try:
            ph = changes(t["g0"], t["g1"], limit=4)
        except Exception:
            ph = []
        lignes.append("%d. %s: %s" % (i, _auto_nom(t), "; ".join(ph) if ph else "nothing changed"))
    depart = ["".join("0123456789abcdef"[int(v) % 16] for v in ligne) for ligne in np.asarray(f[0]["g0"])]
    return invite(dict(depart=depart, resumes=lignes), cachees=0), f


def _egal(a, b):
    try:
        r = a == b
        return bool(r.all()) if hasattr(r, "all") else bool(r)
    except Exception:
        return False


def _auto_charge(code):
    """Le code d'un modele propose, execute a part (bac a sable du REPL, sous cloche) -> (abstract, step, erreur)."""
    ns = {"np": np, "__builtins__": ESPACE.get("__builtins__", __builtins__)}
    _v, err = _sous_cloche(lambda: exec(compile(code, "<auto_model>", "exec"), ns), ORCHESTRE_S)
    if err:
        return None, None, err
    a, s = ns.get("abstract"), ns.get("step")
    if not (inspect.isfunction(a) and inspect.isfunction(s)):
        return None, None, "abstract(grid) and step(state, action, row, col) must both be defined"
    return a, s, None


def _auto_juge(a, s, trs):
    """Sur toutes les transitions du niveau, comme le verificateur de D1 : (exactes, voit, changements, erreur)."""
    def tout():
        ok = voit = ch = 0
        for t in trs:
            s0, s1 = _abs(a, t["g0"]), _abs(a, t["g1"])
            if (np.asarray(t["g0"]) != np.asarray(t["g1"])).sum() > 2:     # un vrai changement (au-dela d'un compteur)
                ch += 1
                voit += not _egal(s0, s1)
            ok += _egal(_pas(s, s0, NOM.get(t["code"], t["code"]), t.get("row"), t.get("col")), s1)
        return ok, voit, ch
    v, err = _sous_cloche(tout, ORCHESTRE_S)
    return (0, 0, 0, err) if err else (v[0], v[1], v[2], None)


def _auto_detail(a, s, f):
    """Le detail des erreurs sur les transitions montrees (la fenetre de l'invite), pour freud_arc.d1.message_retour."""
    out = dict(erreur=None, vues=len(f), exactes=0, types=None, plantages=[], fausses=[], invisibles=[])

    def tout():
        for i, t in enumerate(f):
            try:
                s0, s1 = _abs(a, t["g0"]), _abs(a, t["g1"])
                if out["types"] is None and not isinstance(s0, (tuple, int, str, frozenset)):
                    out["types"] = type(s0).__name__
                p = _pas(s, s0, NOM.get(t["code"], t["code"]), t.get("row"), t.get("col"))
            except Exception as e:
                out["plantages"].append("transition %d (%s): %s: %s" % (i, _auto_nom(t), type(e).__name__, str(e)[:200]))
                continue
            if _egal(p, s1):
                out["exactes"] += 1
            else:
                out["fausses"].append("transition %d (%s): abstract(before) = %s ; your step gives %s ; but "
                                      "abstract(after) = %s" % (i, _auto_nom(t), _court(s0, 300), _court(p, 300),
                                                                _court(s1, 300)))
            if (np.asarray(t["g0"]) != np.asarray(t["g1"])).sum() > 2 and _egal(s0, s1):
                out["invisibles"].append("transition %d (%s): the grid changed, but abstract(before) == "
                                         "abstract(after) = %s" % (i, _auto_nom(t), _court(s0, 300)))
    _v, err = _sous_cloche(tout, ORCHESTRE_S)
    if err:
        out["erreur"] = err
    return out


def _auto_requete(messages):
    """Une demande au serveur du modele (le meme que le joueur), comme D1 v2 : AUTO_N modeles, reflexion."""
    import urllib.request
    base = (os.environ.get("FREUD_LLM_URL") or "http://127.0.0.1:8000/v1").rstrip("/")
    if not _AUTO_NOM_SERVI:
        try:
            _AUTO_NOM_SERVI.append(json.loads(urllib.request.urlopen(base + "/models", timeout=30).read())["data"][0]["id"])
        except Exception:
            _AUTO_NOM_SERVI.append("freud")
    corps = {"model": _AUTO_NOM_SERVI[0], "messages": messages, "n": AUTO_N, "temperature": 0.8, "top_p": 0.95,
             "max_tokens": AUTO_JETONS, "chat_template_kwargs": {"enable_thinking": True}}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(corps).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return [((c.get("message") or {}).get("reasoning_content") or "", (c.get("message") or {}).get("content") or "")
            for c in r.get("choices") or []]


def _auto_noms(s):
    """Noms bruts (ACTION1...) dans le REPL : le modele de D1 lit UP, DOWN... (NOM)."""
    def step(state, action, row=None, col=None):
        return _pas(s, state, NOM.get(action, action), row, col)
    return step


def _auto_examine(e, trs):
    """Les modeles d'une demande finie : le premier exact et non trivial est installe ; sinon le meilleur est garde
    pour la correction."""
    from freud_arc.d1 import code_de
    res = e["res"] or {}
    if "erreur" in res:
        M.stats["auto_erreurs"] = M.stats.get("auto_erreurs", 0) + 1
        return ""
    meilleur = None
    for raisonnement, texte in res.get("choix") or []:
        code = code_de(texte) or code_de(raisonnement)
        if not code:
            continue
        a, s, err = _auto_charge(code)
        if err:
            continue
        ok, voit, ch, err = _auto_juge(a, s, trs)
        if err:
            continue
        non_trivial = ch > 0 and voit >= 0.8 * ch
        if trs and ok == len(trs) and non_trivial:
            ESPACE["abstract"], ESPACE["step"] = a, (s if SEMANTIQUE else _auto_noms(s))
            ESPACE["auto_model_src"] = code
            e["installe"] = True
            M.stats["auto_installes"] = M.stats.get("auto_installes", 0) + 1
            return ("AUTO-MODEL: while you played, the code asked for a world model of this level and checked it on "
                    "all %d transitions: exact, and it sees %d of the %d real changes. It is now abstract() and step() "
                    "in your REPL (print(auto_model_src) to read it). Write goal(state) - what completes the level - "
                    "and the code searches the shortest plan." % (len(trs), voit, ch))
        cle = (non_trivial, ok)
        if meilleur is None or cle > meilleur[0]:
            meilleur = (cle, code)
    if meilleur:
        e["meilleur"] = meilleur[1]
    return ""


def _auto_modele():
    """v5.3 : apres chaque appel, avant la ligne SCIENCE. Rend la ligne AUTO-MODEL quand un modele est installe."""
    import threading
    if M.etat == "WIN":
        return ""
    e = M.__dict__.setdefault("auto_niveaux", {}).setdefault(
        M.niveau, dict(demandes=0, fil=None, res=None, n=0, meilleur=None, installe=False))
    if e["installe"]:
        return ""
    ligne = ""
    if e["fil"] is not None:
        if AUTO_ATTENTE > 0:
            e["fil"].join(AUTO_ATTENTE)
        if e["fil"].is_alive():
            return ""
        e["fil"] = None
        ligne = _auto_examine(e, _auto_trs())
        if e["installe"]:
            return ligne
    trs = _auto_trs()
    a, s, _g, _m = _modele_du_jeu()
    if a and s:
        ok, total, _ec, err = _verifie_modele(a, s)
        if not err and total and ok == total:
            return ligne                                   # le joueur a deja un modele exact
    if e["demandes"] >= AUTO_MAX or len(trs) < max(AUTO_MIN, e["n"] + 2):
        return ligne
    texte, f = _auto_invite(trs)
    messages = [{"role": "user", "content": texte}]
    if e["meilleur"]:                                      # seconde demande : la correction du meilleur essai
        from freud_arc.d1 import message_retour
        a2, s2, err = _auto_charge(e["meilleur"])
        detail = (dict(erreur=err, vues=len(f), exactes=0, types=None, plantages=[], fausses=[], invisibles=[]) if err
                  else _auto_detail(a2, s2, f))
        messages += [{"role": "assistant", "content": "```python\n" + e["meilleur"].rstrip("\n") + "\n```"},
                     {"role": "user", "content": message_retour(detail, int(ORCHESTRE_S))}]
    res = {}

    def demande():
        try:
            res["choix"] = _auto_requete(messages)
        except Exception as x:
            res["erreur"] = "%s: %s" % (type(x).__name__, str(x)[:200])
    e.update(demandes=e["demandes"] + 1, n=len(trs), res=res)
    e["fil"] = threading.Thread(target=demande, daemon=True)
    e["fil"].start()
    M.stats["auto_demandes"] = M.stats.get("auto_demandes", 0) + 1
    if AUTO_ATTENTE > 0:                                   # tests : la reponse dans le meme appel
        e["fil"].join(AUTO_ATTENTE)
        if not e["fil"].is_alive():
            e["fil"] = None
            ligne = _auto_examine(e, _auto_trs()) or ligne
    return ligne


ESPACE = dict(np=np, G=G, show=show, diff=diff, objects=objects, act=act, undo=undo, check=check, plan=plan,
              notes=notes, M=M, interface=interface, explore=explore, segmentation=segmentation, click=click,
              relations=relations, carnet=M.carnet,
              changes=changes, available=available, coarse=coarse, goto=goto, avatar=avatar,
              frames=frames, timeline=timeline)
OUTILS9 = os.environ.get("FREUD_OUTILS9", "0") == "1"
if OUTILS9:
    ESPACE.update(probe=probe, solve=solve, check_model=check_model, canon=canon)
if ASCII:
    ESPACE.update(letters=letters)                                # v4.40 (FREUD_ASCII)
if PORTAGE:
    ESPACE.update(rerun=rerun)                                    # v4.42 (FREUD_PORTAGE)
if ORCHESTRE:
    ESPACE.update(run_plan=run_plan, solve=solve, check_model=check_model)   # v5.0 (FREUD_ORCHESTRE)

# v4.26 — BAC A SABLE (FREUD_BAC_A_SABLE). Audit du 14/10 (analyse/audit_fouille.py, 15 453 appels des vagues v52 a
# v56) : notre modele a LU LE CODE SOURCE des jeux pendant nos repetitions -- tn36 (v52b), puis 2 niveaux ; sb26
# (v53b), puis 2 niveaux -- par open(), os.walk, subprocess (find /), glob, importlib, sys.modules. C'est le defaut qui
# a invalide un 100 % de Kepler (relecture « Intelligence fluide »). En soumission, les jeux caches ne sont pas sur
# notre disque ; mais la fouille gaspille des appels et fausse le banc. La solution publique execute le Python du
# modele dans un bac a sable (python -I -S, import filtre, repertoire temporaire) : 0 fouille sur 1 108 blocs.
# Ici : import filtre et open() borne au repertoire de travail du REPL et au dossier temporaire. Contre la fouille
# opportuniste, pas contre un adversaire (act.__globals__ reste atteignable) : l'audit des journaux reste le controle.
# Mesure de l'effet de bord sur v55 + v56 : os importe 2 fois, sys 3 fois sur 4 166 appels.
MODULES_INTERDITS = {"os", "posix", "nt", "subprocess", "shutil", "glob", "pathlib", "io", "_io", "importlib", "gc",
                     "ctypes", "socket", "urllib", "http", "requests", "pty", "multiprocessing", "signal", "linecache",
                     "tempfile", "zipfile", "tarfile", "builtins", "code", "codeop", "runpy", "fileinput", "mmap",
                     "sqlite3", "webbrowser", "ftplib", "smtplib", "asyncio", "threading", "pickle", "marshal",
                     "shelve", "dbm", "arc_agi", "arcengine", "freud_arc"}
REFUS_BAC = ("sandbox: %s is not available in this REPL (no file system or process access; the game's files are not "
             "reachable): learn the game by playing it with act()")


class _SysSur(object):
    """sys reduit (v4.26) : ce dont un programme de jeu a besoin (recursion, tailles), sans sys.modules ni chemins.
    Lu a chaque acces : sys.stdout est celui de l'instant (redirige pendant l'execution d'un tour)."""
    _PERMIS = ("setrecursionlimit", "getrecursionlimit", "maxsize", "version", "version_info", "float_info",
               "int_info", "getsizeof", "stdout", "stderr")

    def __getattr__(self, k):
        if k in self._PERMIS:
            return getattr(sys, k)
        raise AttributeError(REFUS_BAC % ("sys." + k))


def _builtins_surs():
    import builtins
    import tempfile
    origine_import, origine_open = builtins.__import__, builtins.open
    repertoire = os.path.realpath(tempfile.mkdtemp(prefix="freud_repl_"))
    temporaire = os.path.realpath(tempfile.gettempdir())
    sys_sur = _SysSur()

    def import_sur(name, globals=None, locals=None, fromlist=(), level=0):
        racine = str(name).split(".")[0]
        if level == 0 and racine in MODULES_INTERDITS:
            raise ImportError(REFUS_BAC % ("module '%s'" % racine))
        if level == 0 and racine == "sys":
            return sys_sur
        return origine_import(name, globals, locals, fromlist, level)

    def open_sur(fichier, *a, **k):
        if isinstance(fichier, int):
            raise PermissionError(REFUS_BAC % "a raw file descriptor")
        chemin = os.path.realpath(os.path.join(repertoire, os.fspath(fichier)))
        if not any(chemin == d or chemin.startswith(d + os.sep) for d in (repertoire, temporaire)):
            raise PermissionError(REFUS_BAC % ("the file %r (only this REPL's working directory is)" % str(fichier)))
        return origine_open(chemin, *a, **k)

    b = dict(vars(builtins))
    b["__import__"], b["open"] = import_sur, open_sur
    return b


if os.environ.get("FREUD_BAC_A_SABLE", "0") == "1":
    ESPACE["__builtins__"] = _builtins_surs()

# v4.33 — H10a, L'EFFACEMENT DES VARIABLES (FREUD_EFFACE). Lecture des traces de la solution publique a 2 h (17/10 :
# 21 appels par niveau contre 67 chez nous) : chez elle, les variables Python sont effacees entre deux appels et seules
# les fonctions survivent ; la comprehension du jeu doit donc vivre dans du CODE reutilisable (un modele du monde
# qu'on rappelle), pas dans des variables perimees des que le plateau change. Ici : avant chaque appel, le code efface
# les variables du modele ; ses fonctions, ses imports, ses constantes litterales et `notes` restent.
EFFACE = os.environ.get("FREUD_EFFACE", "0") == "1"
# v4.39 (relecture n° 9, Argon L3) : FREUD_EFFACE=2, les variables vivent pendant un NIVEAU (purge au changement de
# niveau) ; `g`, si le modele l'utilise, est remise sur la grille courante avant chaque appel (le defaut qui avait
# motive la purge : tr87, gl() lisait un g fige). La purge a chaque appel coutait 45 NameError dans l74.
EFFACE_NIVEAU = os.environ.get("FREUD_EFFACE", "0") == "2"
BASE_ESPACE = set(ESPACE) | {"H", "__builtins__"}


def _efface_variables():
    """Les noms que le modele a crees et qui ne sont ni des fonctions, ni des modules, ni des classes, ni des
    constantes litterales retenues : effaces. Rend la liste (pour le test)."""
    partis = []
    for k in list(ESPACE):
        if k in BASE_ESPACE or k.startswith("__") or k in CONSTANTES_RETENUES:
            continue
        v = ESPACE[k]
        if inspect.isfunction(v) or inspect.ismodule(v) or isinstance(v, type):
            continue
        del ESPACE[k]
        partis.append(k)
    return partis


def _propositions_sures():
    try:
        return _propositions()
    except Exception:
        return ""


RETENUES = {}                      # nom -> dict(src, sig, doc, ordre)
# v4.21b : ce dont les fonctions ont besoin pour revivre apres un redemarrage du REPL. Exemple reel (Franzen, lp85) :
# SLOTS_CW = [(19, 12), ...] puis def ring(): ... SLOTS_CW ... Sans la constante, la fonction rejouee plante.
IMPORTS_RETENUS = {}               # source -> ordre
CONSTANTES_RETENUES = {}           # nom -> source (affectations a une valeur LITTERALE seulement)
_ORDRE_FONCTIONS = [0]


def _retient_fonctions(code):
    """Apres l'execution de `code` : garde le source de chaque fonction de premier niveau qu'il definit et qui existe
    vraiment dans l'espace de travail (meme si la fin du code a plante : ce qui precede a ete execute)."""
    try:
        arbre = ast.parse(code)
    except SyntaxError:
        return
    for noeud in arbre.body:
        if isinstance(noeud, (ast.Import, ast.ImportFrom)):
            src = ast.get_source_segment(code, noeud) or ""
            if src and len(IMPORTS_RETENUS) < 30:
                IMPORTS_RETENUS.setdefault(src, len(IMPORTS_RETENUS))
            continue
        if (isinstance(noeud, ast.Assign) and len(noeud.targets) == 1 and isinstance(noeud.targets[0], ast.Name)):
            try:
                ast.literal_eval(noeud.value)          # une table, une liste de coordonnees, un dict de couleurs
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue                               # pas une constante : un etat de jeu, un resultat de calcul
            src = ast.get_source_segment(code, noeud) or ""
            if src and len(src) <= 4000:
                CONSTANTES_RETENUES[noeud.targets[0].id] = src
            continue
        if not isinstance(noeud, ast.FunctionDef):
            continue
        f = ESPACE.get(noeud.name)
        if not inspect.isfunction(f):
            continue
        try:
            src = ast.get_source_segment(code, noeud) or ""
            sig = str(inspect.signature(f))
        except (ValueError, TypeError):
            continue
        if not src or len(src) > FONCTION_SRC_MAX:
            continue
        doc = (inspect.getdoc(f) or "").strip().split(chr(10))[0][:110]
        _ORDRE_FONCTIONS[0] += 1
        RETENUES[noeud.name] = dict(src=src, sig=sig, doc=doc, ordre=_ORDRE_FONCTIONS[0])
    # une fonction ecrasee par autre chose (ou supprimee) n'est plus a annoncer
    for nom in list(RETENUES):
        if not inspect.isfunction(ESPACE.get(nom)):
            del RETENUES[nom]
    for nom in sorted(RETENUES, key=lambda n: RETENUES[n]["ordre"])[:-FONCTIONS_MAX]:
        if PORTAGE and nom == "solve_level":
            continue                      # v4.42 : le solveur porte d'un niveau a l'autre ne tombe jamais de la liste
        del RETENUES[nom]


def _fonctions_pour_le_harnais():
    liste = [dict(nom=n, sig=r["sig"], doc=r["doc"]) for n, r in sorted(RETENUES.items(),
                                                                       key=lambda kv: -kv[1]["ordre"])]
    sources = {n: r["src"] for n, r in RETENUES.items()}
    # les dependances voyagent avec, sous des cles reservees (rejouees AVANT les fonctions). En LISTES, pas en texte
    # joint : une constante peut tenir sur plusieurs lignes (la table SLOTS_CW de lp85 en fait quatre).
    sources["__imports__"] = sorted(IMPORTS_RETENUS, key=IMPORTS_RETENUS.get)
    sources["__constantes__"] = [CONSTANTES_RETENUES[n] for n in sorted(CONSTANTES_RETENUES) if n not in RETENUES]
    return liste, sources


def _rejoue_fonctions(sources):
    """Apres un redemarrage du REPL : imports, puis constantes, puis fonctions (chacune isolement : une qui casse
    n'empeche pas les autres)."""
    sources = dict(sources or {})
    for cle in ("__imports__", "__constantes__"):
        for src in (sources.pop(cle, None) or []):
            if not str(src).strip():
                continue
            try:
                exec(compile(src, "<retenue>", "exec"), ESPACE)
                if cle == "__imports__":
                    IMPORTS_RETENUS.setdefault(src, len(IMPORTS_RETENUS))
                else:
                    CONSTANTES_RETENUES[src.split("=")[0].strip()] = src
            except Exception:
                pass
    for nom, src in sources.items():
        try:
            exec(compile(src, _source_nommee(src, "<retenue %s>" % nom), "exec"), ESPACE)
            RETENUES[nom] = dict(src=src, sig=str(inspect.signature(ESPACE[nom])), ordre=_ORDRE_FONCTIONS[0] + 1,
                                 doc=(inspect.getdoc(ESPACE[nom]) or "").strip().split(chr(10))[0][:110])
            _ORDRE_FONCTIONS[0] += 1
        except Exception:
            pass


_TOURS = [0]


def _source_nommee(code, nom):
    """v4.24 : le code d'un tour (ou d'une fonction rejouee) est inscrit dans linecache sous un nom propre ;
    inspect.getsource retrouve alors les fonctions tapees dans le REPL (10 « could not get source code » en v55 +
    v56 : le modele voulait relire SES fonctions), et les tracebacks montrent la ligne fautive."""
    if not _tolerant():
        return "<turn>" if nom.startswith("<turn") else nom
    import linecache
    linecache.cache[nom] = (len(code), None, code.splitlines(True), nom)
    return nom


class _TropLong(BaseException):
    """Le predict du modele depasse SURPRISE_S (BaseException : check() attrape les Exception de chaque transition)."""


def _trop_long(*_):
    raise _TropLong()


def _surprise():
    """H4 : le predict du modele, verifie par le code sur ses SURPRISE_K dernieres actions du niveau ; texte court."""
    p = ESPACE.get("predict")
    if not SURPRISE or not callable(p) or not M.H:
        return ""
    tampon = io.StringIO()
    alarme = hasattr(signal, "SIGALRM")
    ancien = None
    try:
        if alarme:
            ancien = signal.signal(signal.SIGALRM, _trop_long)
            signal.alarm(SURPRISE_S)
        with contextlib.redirect_stdout(tampon):
            ok, n = check(p, M.H[-SURPRISE_K:])
    except _TropLong:
        return "YOUR WORLD MODEL predict() is too slow to be checked (over %d s): make it simpler." % SURPRISE_S
    except Exception as e:
        return "YOUR WORLD MODEL predict() could not be checked: %r" % (e,)
    finally:
        if alarme:
            signal.alarm(0)
            if ancien is not None:
                signal.signal(signal.SIGALRM, ancien)
    if ok == n:
        return "YOUR WORLD MODEL predict() reproduces your last %d actions of this level exactly." % n
    ecarts = [l.strip() for l in tampon.getvalue().splitlines() if l.strip().startswith("mismatch")]
    return ("YOUR WORLD MODEL predict() reproduces %d of your last %d actions of this level. SURPRISES (a rule you do "
            "not know yet, or one that changed): %s" % (ok, n, " | ".join(e[:300] for e in ecarts[:2])))


PIECE_MAX = 100                    # H3 : au-dela, un objet est du DECOR (sol, murs) dont la forme change a chaque niveau


def _objets_jeu(g):
    """Les objets du plateau, jauge exclue (une barre qui raccourcit change de forme a chaque action)."""
    try:
        itf = interface()
        lignes, colonnes = set(itf["rows"]), set(itf["cols"])
        return [o for o in segmentation(g)
                if not (o["bbox"][0] in lignes and o["bbox"][2] in lignes)
                and not (o["bbox"][1] in colonnes and o["bbox"][3] in colonnes)]
    except Exception:
        return []


def _nouveautes():
    """H3 : au premier appel d'un niveau neuf, ce qui est NOUVEAU par rapport aux niveaux precedents : les couleurs
    jamais vues, et les PIECES (au plus PIECE_MAX cases) de forme jamais vue ; le decor, dont la forme change a chaque
    niveau, n'est pas une nouveaute. A chaque appel, le plateau courant rejoint ce qui a ete vu."""
    if not NOUVEAU:
        return ""
    vus = M.__dict__.setdefault("signatures_vues", set())
    couleurs = M.__dict__.setdefault("couleurs_vues", set())
    objets = _objets_jeu(M.grille)
    texte = ""
    if M.niveau > M.__dict__.get("niveau_signale", M.niveau) and vus:
        neuves = [o for o in objets if o["color"] not in couleurs]
        pieces = [o for o in objets if o["color"] in couleurs and o["size"] <= PIECE_MAX
                  and (o["color"], o["shape"]) not in vus]

        def decrit(o):
            return "%s (%d cells) at rows %d-%d cols %d-%d" % (o["color"], o["size"], o["bbox"][0], o["bbox"][2],
                                                                o["bbox"][1], o["bbox"][3])
        morceaux = []
        if neuves:
            morceaux.append("NEW COLORS: " + "; ".join(decrit(o) for o in neuves[:6]))
        if pieces:
            morceaux.append("NEW PIECES (known color, new shape): " + "; ".join(decrit(o) for o in pieces[:6]))
        if morceaux:
            texte = ("NEW ON THIS LEVEL, compared with earlier levels - " + " | ".join(morceaux) + ". The rest is "
                     "familiar (layouts change). Levels reuse earlier mechanics: first try your functions, then probe "
                     "the NEW elements.")
        else:
            texte = ("NOTHING NEW ON THIS LEVEL: no new color and no new piece compared with earlier levels (only the "
                     "layout changed). Your functions and notes should apply: try them first.")
    M.niveau_signale = M.niveau
    vus |= {(o["color"], o["shape"]) for o in objets}
    couleurs |= {o["color"] for o in objets}
    return texte


def _boites(masque, maxi=8):
    """Les regions 4-connexes d'un masque : (r0, r1, c0, c1, cases), les plus grandes d'abord."""
    h, w = masque.shape
    vu = np.zeros_like(masque, dtype=bool)
    out = []
    for r0, c0 in zip(*np.nonzero(masque)):
        if vu[r0, c0]:
            continue
        pile, cases = [(int(r0), int(c0))], []
        vu[r0, c0] = True
        while pile:
            a, b = pile.pop()
            cases.append((a, b))
            for p, q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= p < h and 0 <= q < w and masque[p, q] and not vu[p, q]:
                    vu[p, q] = True
                    pile.append((p, q))
        rs, cs = [x[0] for x in cases], [x[1] for x in cases]
        out.append((min(rs), max(rs), min(cs), max(cs), len(cases)))
    return sorted(out, key=lambda b: -b[4])[:maxi]


def _formes_repetees(g, maxi=4):
    """L'inventaire de la scene : les objets de MEME forme (au moins 2, de 4 a 400 cases), avec couleurs et positions
    (pieces, emplacements, cases d'un panneau de reference : c'est la que se lisent les correspondances)."""
    try:
        objets = [o for o in _objets_jeu(g) if 4 <= o["size"] <= 400]
    except Exception:
        return []
    groupes = {}
    for o in objets:
        groupes.setdefault(o["shape"], []).append(o)
    out = []
    for forme, L in sorted(groupes.items(), key=lambda kv: (-len(kv[1]), kv[1][0]["bbox"][0])):
        if len(L) < 2:
            continue
        b = L[0]["bbox"]
        L = sorted(L, key=lambda o: (o["bbox"][0], o["bbox"][1]))
        out.append("%d x %dx%d (%d cells): %s" % (len(L), b[2] - b[0] + 1, b[3] - b[1] + 1, L[0]["size"],
                                                  ", ".join("%s at (%d,%d)" % (o["color"], o["bbox"][0], o["bbox"][1])
                                                            for o in L[:6]) + (" ..." if len(L) > 6 else "")))
        if len(out) >= maxi:
            break
    return out


def _compteurs(H, forme):
    """Les lignes (ou colonnes) COMPTEURS, comme Sonnet et Argon les trouvaient (sb26 : « row 53, 1 cell per costly
    action ») : une ligne dont chaque changement touche au plus 2 cases, au moins 3 fois, en avancant toujours dans le
    meme sens (une remise a zero permise). interface() ne les voit pas toujours : elles ne changent qu'aux actions
    COUTEUSES (la moitie des actions dans sb26) et peuvent etre loin du bord."""
    h, w = forme
    out = {"rows": [], "cols": []}
    for axe, n in (("rows", h), ("cols", w)):
        for i in range(n):
            positions, ok = [], True
            for t in H:
                if t["g0"].shape != forme or t["g1"].shape != forme:
                    continue
                a = t["g0"][i, :] if axe == "rows" else t["g0"][:, i]
                b = t["g1"][i, :] if axe == "rows" else t["g1"][:, i]
                idx = np.nonzero(a != b)[0]
                if len(idx) == 0:
                    continue
                if len(idx) > 2:
                    ok = False
                    break
                positions.append(float(idx.mean()))
            if not ok or len(positions) < 3:
                continue
            pas = np.diff(positions)
            sens = np.sign(pas[np.abs(pas) > 0])
            if len(sens) and (max((sens > 0).sum(), (sens < 0).sum()) >= len(sens) - 1):
                out[axe].append(i)
    return out


def _analyse():
    """H7b : ce que les raisonneurs de pointe calculaient d'abord, calcule par le code, sur les transitions du niveau."""
    if not ANALYSE:
        return ""
    lignes = []
    itf = interface()
    cpt = _compteurs(M.H, M.grille.shape) if M.H else {"rows": [], "cols": []}
    gr = sorted(set(itf["rows"]) | set(cpt["rows"]))
    gc = sorted(set(itf["cols"]) | set(cpt["cols"]))
    if M.H:
        h, w = M.grille.shape
        jauge = np.zeros((h, w), dtype=bool)
        if gr:
            jauge[gr, :] = True
        if gc:
            jauge[:, gc] = True
        dyn = np.zeros((h, w), dtype=bool)
        par_action = {}
        for t in M.H:
            g0, g1 = t["g0"], t["g1"]
            if g0.shape != (h, w) or g1.shape != (h, w):
                continue
            m = g0 != g1
            jeu = m & ~jauge
            dyn |= jeu
            cle = t["action"]
            if t.get("row") is not None and t.get("col") is not None:
                o = _objet_en(g0, int(t["row"]), int(t["col"]))
                if o:
                    cle = "%s on %s %dx%d" % (t["action"], COULEURS[int(o[0]) % 16], o[2][0], o[2][1])
            e = par_action.setdefault(cle, {"n": 0, "issues": {}})
            e["n"] += 1
            issue = (int(jeu.sum()), int((m & jauge).sum()))      # (cases changees hors jauge, cout sur la jauge)
            e["issues"][issue] = e["issues"].get(issue, 0) + 1
        boites = _boites(dyn)
        if boites:
            lignes.append("cells that have changed so far: " + "; ".join("rows %d-%d cols %d-%d (%d cells)" % b
                                                                         for b in boites[:6])
                          + ". Every other cell has NEVER changed on this level: a static panel may show the target.")
        else:
            lignes.append("nothing outside the gauge has changed yet on this level.")
        acts = []
        for cle, e in sorted(par_action.items(), key=lambda kv: -kv[1]["n"])[:8]:
            issues = sorted(e["issues"].items(), key=lambda kv: -kv[1])[:3]
            if gr or gc:
                texte = ", ".join("%d cells, gauge %s x%d" % (k, ("0 (FREE)" if c == 0 else "+%d" % c), v)
                                  for (k, c), v in issues)
            else:
                texte = ", ".join("%d cells x%d" % (k, v) for (k, c), v in issues)
            acts.append("%s x%d -> %s" % (cle, e["n"], texte))
        lignes.append("per kind of action, its outcomes (cells changed outside the gauge, gauge cost): "
                      + " | ".join(acts) + (". A FREE outcome is a safe probe; when one action has two outcomes, "
                                            "the board state decides which (e.g. something selected or not)."
                                            if (gr or gc) else ""))
    if gr or gc:
        lignes.append("gauge or counter (thin bar, moves a few cells per costly action): rows %s cols %s" % (gr, gc))
    formes = _formes_repetees(M.grille)
    if formes:
        lignes.append("repeated shapes on the board (compare their colors and order): " + " | ".join(formes))
    if not lignes:
        return ""
    return ("ANALYSIS BY THE CODE (this level):" + chr(10) + chr(10).join("- " + l for l in lignes))[:1800]


def _budget_jeu():
    """v4.34 (FREUD_BUDGET_JEU) : la phrase du budget, recalculee quand H a grandi d'au moins 4 transitions."""
    if not BUDGET_JEU or len(M.H) < 6:
        return ""
    if _BUDGET["niveau"] == M.niveau and _BUDGET["app"] is not None and len(M.H) - _BUDGET["n"] < 4:
        app = _BUDGET["app"]
    else:
        from freud_arc.apprenant import Apprenant
        T, t, prec = [], 0, None
        for x in M.H:
            g0, g1 = np.asarray(x["g0"]), np.asarray(x["g1"])
            if prec is not None and (prec.shape != g0.shape or (prec != g0).any()):
                t = 0                                  # un GAME OVER est passe : le jeu (et sa barre) repart de zero
            T.append(dict(g0=g0, g1=g1, a=0, x=None, y=None, t=t))
            t += 1
            prec = g1
        app = Apprenant()
        app.barre, app.jauge, app.notes = None, None, []
        try:
            app._ajuste_barre(T, n_paires=4, n_q=61, n_phi=40)
        except Exception:
            app.barre = None
        _BUDGET.update(n=len(M.H), niveau=M.niveau, app=app)
    r = app.reste_barre(np.asarray(M.grille)) if app.barre is not None else None
    if not r:
        return ""
    pleines, q, total = r
    if RAPPORT2 and (total < 16 or pleines < 1 or q <= 0):
        return ""          # v4.40 (tu93) : « a bar of 3 cells ... 0 left, so about 0 more actions » : pas une barre
    return ("GAME BUDGET (measured by the code on this level): a bar of %d cells loses about %.2f cell per action; %d "
            "left, so about %d more actions before GAME OVER (the level would restart from its beginning). Plan within "
            "it." % (total, q, pleines, int(pleines / q) if q > 0 else 0))


def _budget_sur():
    try:
        return _budget_jeu()
    except Exception:
        return ""


def executer(code):
    M.actions_execution = 0
    M.bloque = None
    M.rapports = []
    tampon = io.StringIO()
    erreur = None
    ESPACE["H"] = M.H
    if EFFACE:
        _efface_variables()                                       # v4.33 (H10a)
    elif EFFACE_NIVEAU:
        if getattr(M, "niveau_purge", None) not in (None, M.niveau):
            _efface_variables()
        M.niveau_purge = M.niveau
        if isinstance(ESPACE.get("g"), np.ndarray) and ESPACE["g"].shape == M.grille.shape:
            ESPACE["g"] = M.grille.copy()
    niveau0, solveur0 = M.niveau, ESPACE.get("solve_level")               # v4.42
    _TOURS[0] += 1
    try:
        with contextlib.redirect_stdout(tampon):
            exec(compile(code, _source_nommee(code, "<turn %d>" % _TOURS[0]), "exec"), ESPACE)
    except Exception:
        erreur = traceback.format_exc(limit=3)[-1500:]
    sortie = tampon.getvalue()
    if ASCII and _CHIFFRES_COLLES.search(code):
        # v4.40 : le defaut se voit dans le code ; on le dit tout de suite, une fois par appel
        sortie += ("NOTE: this code turns grid values into digits (str(...) joined, or % 10): colors 10-15 have two digits "
                   "and shift the columns, and % 10 turns 14 into 4. letters(g, r0, r1, c0, c1) gives one letter per "
                   "cell (letters()[r][c])." + chr(10))
    if FONCTIONS or EFFACE or EFFACE_NIVEAU:
        _retient_fonctions(code)                                  # (avec EFFACE : les constantes litterales restent)
    # v4.1 : une vraie action dont le code n'imprime pas le rapport ne doit pas passer inapercue du modele
    oublies = [r for r in M.rapports if r and r not in sortie]
    if oublies:
        sortie += "[reports of your real actions]" + chr(10) + chr(10).join(oublies) + chr(10)
    if len(sortie) > SORTIE_MAX:
        sortie = sortie[:SORTIE_MAX // 2] + "\n...[output truncated]...\n" + sortie[-SORTIE_MAX // 2:]
    if DEBRIEF or PORTAGE:
        try:
            sortie += _debrief(niveau0, solveur0)                 # v4.42 : apres la coupe, jamais coupe
        except (Exception, _FinEssai):
            pass
    if AUTO:
        try:
            s = _auto_modele()                                    # v5.3 : le modele du monde demande par le code
            if s:
                sortie += chr(10) + s
        except (Exception, _FinEssai):
            pass
    if ORCHESTRE:
        try:
            s = _science(niveau0)                                 # v5.0 : la ligne d'etat du chef d'orchestre
            if s:
                sortie += chr(10) + s
        except (Exception, _FinEssai):
            pass
    # les notes repartent au harnais a chaque tour : elles survivent a une relance du REPL
    try:
        notes_txt = json.dumps(ESPACE.get("notes", {}), default=str)[:40000]
    except Exception:
        notes_txt = "{}"
    try:
        registre = _resume_registre()
    except Exception:
        registre = ""
    fonctions, fonctions_src = _fonctions_pour_le_harnais() if FONCTIONS else ([], {})
    try:
        nouveau = _nouveautes()                                   # v4.29 (H3)
    except Exception:
        nouveau = ""
    surprise = _surprise()                                        # v4.29 (H4)
    try:
        analyse = _analyse()                                      # v4.31 (H7b)
    except Exception:
        analyse = ""
    envoie(dict(type="fin", sortie=sortie, erreur=erreur, actions=M.actions_execution, notes=notes_txt,
                registre=registre, registre_prec=M.registre_prec, stats=M.stats,
                fonctions=fonctions, fonctions_src=fonctions_src, nouveau=nouveau, surprise=surprise, analyse=analyse,
                budget=_budget_sur(),
                carnet=(M.carnet.resume() if THEORIE else ""),
                monde=(MONDE.resume(NOM if SEMANTIQUE else {}) if MONDE_ACTIF else ""),
                propositions=_propositions_sures()))


def main():
    while True:
        msg = recoit()
        if msg["type"] == "etat":
            M.grille = np.asarray(msg["grille"], dtype=np.int16)
            M.niveau = msg.get("niveau", 0)
            M.disponibles = msg.get("disponibles", [])
            M.H = [_transition(np.asarray(t["g0"], dtype=np.int16), _code_action(t["action"]), t.get("x"), t.get("y"),
                               np.asarray(t["g1"], dtype=np.int16), t.get("changed", True)) for t in msg.get("H", [])]
            try:
                notes.clear()
                notes.update(json.loads(msg.get("notes") or "{}"))
            except ValueError:
                pass
            if FONCTIONS:
                _rejoue_fonctions(msg.get("fonctions_src"))
            envoie(dict(type="pret"))
        elif msg["type"] == "code":
            executer(msg["code"])


if __name__ == "__main__":
    main()
