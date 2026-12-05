# -*- coding: utf-8 -*-
"""TEST v5.0 (20/10) : le chef d'orchestre (FREUD_ORCHESTRE), avec et sans, sur ls20 (vrai moteur local).

Un modele scripte joue, puis ecrit un modele du jeu en code : abstract(g) = coin de l'avatar (ses cases orange),
step = deplacement de 5 si la zone d'arrivee est du sol, sinon rien ; goal = une case choisie. On verifie :
  - sans modele, la ligne SCIENCE le demande (une fois par niveau) ;
  - modele exact sans goal -> « exact on 3/3 », goal manquant ;
  - goal ecrit -> le code trouve le plan par recherche ; run_plan() le joue pas a pas ; le but du modele atteint sans
    que le niveau tombe -> « goal() is wrong » ;
  - modele faux (pas de 4) -> l'ecart est montre, pas de recherche ; run_plan() s'arrete a la premiere surprise ;
  - un abstract qui joue -> refuse ; un etat non hachable -> message clair ; H et notes intacts ;
  - sans l'option : ni ligne SCIENCE, ni run_plan().

    python analyse/test_v50.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade                                      # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

arc = arcade()
OPTIONS = ("FREUD_ORCHESTRE", "FREUD_ORCHESTRE_S")
BASE = {"FREUD_QUOTA_EXEC": "300", "FREUD_FONCTIONS": "1", "FREUD_RAPPORT2": "1", "FREUD_GARDES": "1"}
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:300]))
    if not condition:
        echecs.append(nom)


class Script(object):
    def __init__(self, pas):
        self.pas, self.n = pas, 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.outils = outils
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, env):
    for k in OPTIONS + tuple(BASE):
        os.environ.pop(k, None)
    os.environ.update(BASE)
    os.environ.update(env)
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=1800,
                 images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    sorties = {}
    for x in p.messages:
        if x.get("role") == "tool":
            sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    consigne = next((x.get("content") for x in p.messages if x.get("role") == "system"), "") or ""
    description = p._outil()["function"]["description"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return [sorties.get("c%d" % (i + 1), "") for i in range(len(pas))], consigne, description


EXPLORE = "print(act('UP')); print(act('LEFT')); print(act('DOWN'))"
MODELE = """import numpy as np
_G0 = np.asarray(G())
PASS = (_G0 == 3) | (_G0 == 12) | (_G0 == 9)
def abstract(g):
    g = np.asarray(g)
    rr, cc = np.nonzero(g == 12)
    return (int(rr.min()), int(cc.min()))
def step(s, action, row=None, col=None):
    dr, dc = {'UP': (-5, 0), 'DOWN': (5, 0), 'LEFT': (0, -5), 'RIGHT': (0, 5)}.get(action, (0, 0))
    r, c = s[0] + dr, s[1] + dc
    if r < 0 or c < 0 or r + 5 > 64 or c + 5 > 64:
        return s
    return (r, c) if PASS[r:r + 5, c:c + 5].all() else s
print('model written')"""
GOAL = "def goal(s):\n    return s == (45, 44)\nprint('goal written')"
RUN = "print(run_plan())"
FAUX = """def step(s, action, row=None, col=None):
    dr, dc = {'UP': (-4, 0), 'DOWN': (4, 0), 'LEFT': (0, -4), 'RIGHT': (0, 4)}.get(action, (0, 0))
    r, c = s[0] + dr, s[1] + dc
    return (r, c) if PASS[r:r + 5, c:c + 5].all() else s
def goal(s):
    return s == (45, 40)
print('wrong model written')"""
JOUE = "def abstract(g):\n    act('UP')\n    return (0, 0)\nprint(len(H))"
LISTE = "def abstract(g):\n    return [1, 2]\ndef step(s, a, r=None, c=None):\n    return s\nprint(len(H), sorted(notes))"

print("1. FREUD_ORCHESTRE (ls20)")
pas = [EXPLORE, MODELE, GOAL, RUN, FAUX, RUN, JOUE, LISTE]
s, consigne, description = partie("ls20", pas, {"FREUD_ORCHESTRE": "1"})
verifie("sans modele : la ligne SCIENCE le demande", "SCIENCE: no model of this game in your REPL yet" in s[0], s[0][-300:])
verifie("modele exact sans goal : exact on 3/3, goal manquant",
        "SCIENCE: your model is exact on 3/3 transitions of this level. goal(state): missing" in s[1], s[1][-300:])
verifie("goal ecrit : plan trouve par recherche (RIGHT, RIGHT)", "PLAN found by search (2 actions): RIGHT, RIGHT" in s[2],
        s[2][-300:])
verifie("run_plan joue les 2 pas, puis dit que goal() est faux (le niveau ne tombe pas)",
        s[3].count("RIGHT") >= 2 and "goal() is wrong" in s[3] and "STOPPED" not in s[3], s[3][-400:])
verifie("modele faux : l'ecart est montre (H[0] UP : predit (41, 34), reel (40, 34)), pas de recherche",
        "wrong on H[0] UP: predicted (41, 34), actual (40, 34)" in s[4] and "Fix step() first" in s[4], s[4][-300:])
verifie("run_plan avec le modele faux : arret a la premiere surprise",
        "run_plan STOPPED after 1 of 1 actions: your step() predicted (45, 40), the game gave (45, 39)" in s[5], s[5][-300:])
verifie("un abstract qui joue est refuse, et H n'a pas bouge (6 transitions)",
        "it tried to play" in s[6] and s[6].strip().startswith("6"), s[6][-300:])
verifie("un etat non hachable : message clair ; notes intactes", "hashable" in s[7] or "exact on" in s[7], s[7][-300:])
verifie("la consigne explique la boucle scientifique", "THE SCIENCE LOOP" in consigne, consigne[-200:])
verifie("l'outil python annonce run_plan()", "run_plan()" in description, description[-200:])

print("2. sans l'option")
s, consigne, description = partie("ls20", [EXPLORE, MODELE, GOAL, RUN], {})
verifie("aucune ligne SCIENCE", not any("SCIENCE" in x for x in s), [x[-100:] for x in s])
verifie("run_plan() n'existe pas", "NameError" in s[3], s[3][-200:])
verifie("ni consigne ni outil", "THE SCIENCE LOOP" not in consigne and "run_plan()" not in description)

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
