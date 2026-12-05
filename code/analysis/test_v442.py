# -*- coding: utf-8 -*-
"""TEST v4.42 (20/10) : FREUD_DEBRIEF et FREUD_PORTAGE, avec et sans, sur ft09 (moteur local, gestes de l74).

Un modele scripte franchit le niveau 1 (les 6 clics de l74), puis definit des solve_level() de plusieurs sortes :
  - litteral (la fin du niveau precedent)                -> plan montre + AVERTISSEMENT « exactly how you ended »
  - fixe mais different                                   -> AVERTISSEMENT « same actions on the previous level's board »
  - qui lit le plateau (rend les 7 clics du niveau 2)      -> plan montre, sans avertissement ; RIEN n'est joue
  - rerun()                                               -> le niveau 2 est franchi ; l'essai a blanc repart seul au 3
  - boucle sans fin, act() a l'interieur, explore(), effets de bord sur notes et H
Sans les options : ni debrief, ni plan, ni rerun().

    python analyse/test_v442.py
"""
import json
import logging
import os
import sys
import time

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import numpy as np                                                      # noqa: E402
from rejoue_journal import arcade, joue as joue_geste                  # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

arc = arcade()
OPTIONS = ("FREUD_DEBRIEF", "FREUD_PORTAGE", "FREUD_PORTAGE_S")
BASE = {"FREUD_QUOTA_EXEC": "300", "FREUD_FONCTIONS": "1", "FREUD_RAPPORT2": "1", "FREUD_OUTILS9": "1"}
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:300]))
    if not condition:
        echecs.append(nom)


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.vus = pas, 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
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
    t0 = time.time()
    p.joue()
    duree = time.time() - t0
    sorties = {}
    for vus in m.vus:
        for x in vus:
            if x.get("role") == "tool":
                sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    for x in p.messages:
        if x.get("role") == "tool":
            sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    description = p._outil()["function"]["description"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return [sorties.get("c%d" % (i + 1), "") for i in range(len(pas))], description, duree


def gestes(jeu, bras="l74"):
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", bras, "journal")
    f = os.path.join(d, [x for x in os.listdir(d) if x.startswith(jeu + "-")][0])
    par, cur = {}, 0
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = int(x.get("niveau") or 0)
        elif "sortie" in x:
            par.setdefault(cur, []).extend(x.get("gestes") or [])
    return par


par = gestes("ft09")
SEQ0 = [dict(action=g[0], x=g[1], y=g[2]) for g in par[0]]
SEQ1 = [dict(action=g[0], x=g[1], y=g[2]) for g in par[1]]
# la somme du plateau de depart du niveau 2 : ce que lira le solveur « qui lit le plateau »
env = arc.make("ft09")
fd = env.reset()
for g in par[0]:
    fd = joue_geste(env, g)
assert (fd.levels_completed or 0) == 1, "le rejeu de l74 ne franchit pas le niveau 1 de ft09"
K1 = int(np.asarray(fd.frame[-1]).sum())

JOUE_N1 = ("for e in %r:\n    r = act(e, force=True)\n    if 'LEVEL COMPLETED' in r:\n        break\nprint(r)" % (SEQ0,))
LITTERAL = "def solve_level():\n    return %r" % (SEQ0,)
FIXE = "def solve_level():\n    return [('CLICK', 1, 1), ('CLICK', 2, 2)]"
LIT_PLATEAU = ("def solve_level():\n    g = G()\n    return %r if int(g.sum()) == %d else []" % (SEQ1, K1))
ETAT = "print(len(H), M.stats['actions'], act.__name__, click.__name__)"
BOUCLE = "def solve_level():\n    while True:\n        pass"
INTERIEUR = "def solve_level():\n    act('CLICK', row=3, col=3)\n    click(5, 5)\n    return 'done'"
EXPLORE = "def solve_level():\n    explore(5)\n    return []"
EFFETS = "def solve_level():\n    notes['trace'] = 1\n    H.append('x')\n    return []"
EFFETS_LU = "print('trace' in notes, len(H))"

print("1. DEBRIEF + PORTAGE (ft09)")
pas = [JOUE_N1, LITTERAL, FIXE, LIT_PLATEAU, ETAT, "print(rerun())", BOUCLE, INTERIEUR, EXPLORE, EFFETS, EFFETS_LU,
       "print(act('CLICK', row=0, col=0))"]
s, description, duree = partie("ft09", pas, {"FREUD_DEBRIEF": "1", "FREUD_PORTAGE": "1", "FREUD_PORTAGE_S": "2"})
verifie("niveau 1 franchi, et le debrief le demande (avec solve(start, moves, goal))",
        "LEVEL COMPLETED (now level 2)" in s[0] and "DEBRIEF: you just solved level 1" in s[0]
        and "solve(start, moves, goal)" in s[0], s[0][-400:])
verifie("solve_level litteral : plan montre + avertissement « exactly how you ended »",
        "CARRY-OVER: your solve_level(), run on this board without playing, returns 6 actions" in s[1]
        and "exactly how you ended the previous level" in s[1], s[1][-400:])
verifie("solve_level fixe : avertissement « same 2 actions on the previous level's starting board »",
        "returns 2 actions" in s[2] and "same 2 actions on the previous level's starting board" in s[2], s[2][-400:])
verifie("solve_level qui lit le plateau : 7 actions, sans avertissement",
        "returns 7 actions" in s[3] and "WARNING" not in s[3], s[3][-400:])
verifie("les essais a blanc n'ont rien joue ni touche (H vide, 6 actions, act et click rendus)",
        s[4].strip() == "0 6 act click", s[4])
verifie("rerun() joue le plan : niveau 2 franchi", "LEVEL COMPLETED (now level 3)" in s[5], s[5][:300])
verifie("au niveau 3, l'essai a blanc repart seul (le solveur ne rend rien) + le rappel du debrief",
        "returns no action on this board" in s[5] and "DEBRIEF: if this plan does not fit the new level" in s[5]
        and "do the DEBRIEF above first" in s[5], s[5][-400:])
verifie("boucle sans fin : arretee (« did not finish within 2 s »), conseil adapte",
        "did not finish within 2 s. Make the search smaller" in s[6], s[6][-300:])
verifie("act() et click() dans solve_level : enregistres (2 actions), pas joues",
        "returns 2 actions" in s[7] and "CLICK(row 3, col 3), CLICK(row 5, col 5)" in s[7], s[7][-300:])
verifie("explore() dans solve_level : l'essai s'arrete", "a solver must not explore." in s[8]
        and "It must read" not in s[8], s[8][-300:])
verifie("effets de bord sur notes et H : annules", s[10].strip() == "False 0", s[10])
verifie("apres tout cela, act() joue pour de vrai", "dry run" not in s[11] and "CLICK(row 0, col 0)" in s[11],
        s[11][:200])
verifie("rerun() est annonce dans l'outil python", "rerun()" in description, description[-200:])
verifie("duree raisonnable (< 90 s)", duree < 90, "%.1f s" % duree)

print("2. sans les options")
s, description, _ = partie("ft09", [JOUE_N1, LIT_PLATEAU, "print(rerun())"], {})
verifie("niveau franchi, sans debrief (et la banniere d'avant)", "LEVEL COMPLETED (now level 2)" in s[0]
        and "DEBRIEF" not in s[0] and "record what worked in notes" in s[0], s[0][-200:])
verifie("solve_level defini : aucun essai a blanc", "CARRY-OVER" not in s[1], s[1][-200:])
verifie("rerun() n'existe pas", "NameError" in s[2], s[2][-200:])
verifie("l'outil python n'annonce pas rerun()", "rerun()" not in description)

print("3. DEBRIEF seul")
s, _, _ = partie("ft09", [JOUE_N1, LIT_PLATEAU], {"FREUD_DEBRIEF": "1"})
verifie("le debrief est demande, la banniere y renvoie", "DEBRIEF: you just solved level 1" in s[0]
        and "do the DEBRIEF above first" in s[0] and "record what worked" not in s[0], s[0][-200:])
verifie("mais aucun essai a blanc", "CARRY-OVER" not in s[1], s[1][-200:])

print("4. PORTAGE avec FREUD_EFFACE=2 : l'essai voit ce que verra l'appel suivant")
VARIABLE = "pos = [int(v) for v in G().shape]\ndef solve_level():\n    return [('CLICK', pos[0] - 60, pos[1] - 60)]"
s, _, _ = partie("ft09", [VARIABLE, JOUE_N1, "print(rerun())"],
                 {"FREUD_DEBRIEF": "1", "FREUD_PORTAGE": "1", "FREUD_EFFACE": "2"})
verifie("au niveau 1, la variable existe : 1 action", "returns 1 actions: CLICK(row 4, col 4)" in s[0], s[0][-300:])
verifie("niveau franchi : variables effacees AVANT l'essai -> NameError dit au modele",
        "LEVEL COMPLETED (now level 2)" in s[1] and "NameError" in s[1] and "It must read the board" in s[1],
        s[1][-300:])
verifie("rerun() au niveau 2 : la meme erreur (coherent)", "rerun(): solve_level() failed" in s[2]
        and "NameError" in s[2], s[2][-200:])
os.environ.pop("FREUD_EFFACE", None)

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
