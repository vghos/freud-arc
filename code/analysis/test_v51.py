# -*- coding: utf-8 -*-
"""TEST v5.1 (21/10) : le chef d'orchestre plus tolerant et le but verifie par les donnees.

  1. ls20 : step(etat, action) a DEUX arguments et abstract() SANS argument (qui lit G()) marchent comme les formes
     demandees (exact 3/3, plan trouve) ;
  2. ls20 : un goal() vrai apres un etat deja vu (UP), qui n'a pas gagne -> « goal() is too weak » ;
  3. ft09 : au niveau franchi (les 6 clics de l74), goal() est evalue sur le plateau gagnant : vrai -> « consistent »,
     faux -> « goal() is wrong ».

    python analyse/test_v51.py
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
from rejoue_journal import arcade                                  # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                     # noqa: E402

arc = arcade()
BASE = {"FREUD_QUOTA_EXEC": "300", "FREUD_FONCTIONS": "1", "FREUD_RAPPORT2": "1", "FREUD_GARDES": "1"}
echecs = []
EXPLORE = "print(act('UP')); print(act('LEFT')); print(act('DOWN'))"


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:300]))
    if not condition:
        echecs.append(nom)


class Script(object):
    def __init__(self, pas):
        self.pas, self.n = pas, 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, env):
    for k in ("FREUD_ORCHESTRE", "FREUD_COUP_GAGNANT") + tuple(BASE):
        os.environ.pop(k, None)
    os.environ.update(BASE)
    os.environ.update(env)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=Script(pas), actions_max=3000, tours_max=len(pas) + 2,
                 echeance_jeu_s=1800, images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    sorties = {x.get("tool_call_id"): x.get("content") or "" for x in p.messages if x.get("role") == "tool"}
    try:
        p.repl.tue()
    except Exception:
        pass
    return [sorties.get("c%d" % (i + 1), "") for i in range(len(pas))], None, None


def gestes(jeu):
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
    f = os.path.join(d, [x for x in os.listdir(d) if x.startswith(jeu + "-")][0])
    par, cur = {}, 0
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = int(x.get("niveau") or 0)
        elif "sortie" in x:
            par.setdefault(cur, []).extend(x.get("gestes") or [])
    return par


SEQ0 = [dict(action=g[0], x=g[1], y=g[2]) for g in gestes("ft09")[0]]

DEUX_ARGS = """import numpy as np
_G0 = np.asarray(G())
PASS = (_G0 == 3) | (_G0 == 12) | (_G0 == 9)
def abstract():
    g = G()
    rr, cc = np.nonzero(g == 12)
    return (int(rr.min()), int(cc.min()))
def step(s, action):
    dr, dc = {'UP': (-5, 0), 'DOWN': (5, 0), 'LEFT': (0, -5), 'RIGHT': (0, 5)}.get(action, (0, 0))
    r, c = s[0] + dr, s[1] + dc
    return (r, c) if PASS[r:r + 5, c:c + 5].all() else s
def goal(s):
    return s == (45, 44)
print('model written')"""
FAIBLE = "def goal(s):\n    return s[0] == 40\nprint('goal written')"
FT_VRAI = ("import numpy as np\ndef abstract(g):\n    return np.asarray(g).tobytes()\ndef step(s, a, r=None, c=None):\n"
           "    return s\ndef goal(s):\n    return True\nprint('ok')")
FT_FAUX = FT_VRAI.replace("return True", "return False")
JOUE_N1 = ("for e in %r:\n    r = act(e, force=True)\n    if 'LEVEL COMPLETED' in r:\n        break\nprint(r)" % (SEQ0,))
ENV = {"FREUD_ORCHESTRE": "1", "FREUD_COUP_GAGNANT": "1"}

print("1. signatures tolerees (ls20)")
s, _, _ = partie("ls20", [EXPLORE, DEUX_ARGS], ENV)
verifie("step(s, action) et abstract() : exact 3/3 et plan RIGHT, RIGHT",
        "exact on 3/3" in s[1] and "PLAN found by search (2 actions): RIGHT, RIGHT" in s[1], s[1][-300:])

print("2. but trop faible (ls20)")
s, _, _ = partie("ls20", [EXPLORE, DEUX_ARGS, FAIBLE], ENV)
verifie("goal() vrai apres H[0] (UP), niveau non gagne -> too weak",
        "goal() is TRUE after H[0] (UP), yet the level was NOT won there" in s[2], s[2][-300:])

print("3. but contre le plateau gagnant (ft09)")
s, _, _ = partie("ft09", [FT_VRAI, JOUE_N1], ENV)
verifie("niveau franchi : goal() vrai sur le plateau gagnant -> consistent",
        "LEVEL COMPLETED (now level 2)" in s[1] and "goal() is TRUE on the board that completed level 1 (consistent)" in s[1],
        s[1][-300:])
s, _, _ = partie("ft09", [FT_FAUX, JOUE_N1], ENV)
verifie("niveau franchi : goal() faux sur le plateau gagnant -> wrong",
        "goal() is FALSE on the board that completed level 1: goal() is wrong" in s[1], s[1][-300:])

print("4. v5.2 : ecrire le modele n'est jamais refuse par l'anti-paralysie (ls20, FREUD_AGIR=2)")
RIEN = ["print('a')", "print('b')", DEUX_ARGS, "print('c')"]
os.environ["FREUD_AGIR"] = "2"
s, _, _ = partie("ls20", RIEN, ENV)
verifie("avec le chef d'orchestre : l'appel qui ecrit le modele passe, le suivant sans action est refuse",
        "model written" in s[2] and "REFUSED" not in s[2] and "REFUSED" in s[3], [x[-80:] for x in s])
s, _, _ = partie("ls20", RIEN, {})
verifie("sans : l'appel qui ecrit le modele est refuse comme avant", "REFUSED" in s[2], s[2][-120:])
os.environ.pop("FREUD_AGIR", None)

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
