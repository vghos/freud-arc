# -*- coding: utf-8 -*-
"""TEST v4.38, FREUD_OUTILS9 (relecture n° 9 : sonde groupee, solveur sur etats abstraits, verification, canon), sans GPU.

1. canon() : un motif, ses 4 rotations et leurs miroirs ont le meme canon ; un autre motif non.
2. solve() : labyrinthe abstrait 5 x 5 avec murs ; BFS et A* rendent un plus court chemin de longueur connue ;
   un but inatteignable rend None.
3. Dans le REPL (faux modele) :
   - ls20 : probe() joue chaque direction une fois (au plus 10 actions) et imprime un tableau commande -> effet ;
   - check_model() : un modele abstrait EXACT (le plateau ne change pas hors de l'objet joue... ici : la grille entiere
     comme etat, step = la transition observee) obtient 100 % ; un modele faux (l'etat ne change jamais) moins ;
   - lp85 : probe(orbit=True) clique une sorte d'objet par sorte et donne au moins un cycle.
4. La consigne et la description de l'outil annoncent probe/solve/check_model/canon avec l'option, pas sans.

    python analyse/test_outils9.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_QUOTA_EXEC"] = "40"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade                                # noqa: E402

arc = arcade()
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:220]))
    if not condition:
        echecs.append(nom)


os.environ["FREUD_OUTILS9"] = "1"
import freud_arc.repl.travailleur as T                           # noqa: E402

print("1. canon()")
import numpy as np                                               # noqa: E402
m = np.array([[1, 2, 0], [0, 3, 0], [0, 0, 0]])
variantes = [np.rot90(m, k) for k in range(4)] + [np.rot90(m, k)[:, ::-1] for k in range(4)]
verifie("les 8 symetries ont le meme canon", len({T.canon(v) for v in variantes}) == 1)
verifie("un autre motif a un autre canon", T.canon(np.array([[1, 2, 3], [0, 0, 0], [0, 0, 0]])) != T.canon(m))

print("2. solve()")
murs = {(1, 1), (1, 2), (1, 3), (3, 1), (3, 2), (3, 3)}
pas = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


def bouge(d):
    def f(s):
        r, c = s[0] + d[0], s[1] + d[1]
        return (r, c) if 0 <= r < 5 and 0 <= c < 5 and (r, c) not in murs else None
    return f


moves = {n: bouge(d) for n, d in pas.items()}
chemin = T.solve((0, 0), moves, lambda s: s == (4, 4))
verifie("BFS : plus court chemin de 8 coups", chemin is not None and len(chemin) == 8, chemin)
chemin_a = T.solve((0, 0), moves, lambda s: s == (4, 4), h=lambda s: abs(4 - s[0]) + abs(4 - s[1]))
verifie("A* : meme longueur", chemin_a is not None and len(chemin_a) == 8, chemin_a)
verifie("but inatteignable : None", T.solve((0, 0), moves, lambda s: s == (9, 9)) is None)

print("3. dans le REPL")
from freud_arc.repl.harnais_v4 import PartieV4                   # noqa: E402


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.vus, self.outils = pas, 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(x) for x in messages])
        self.outils.append(outils)
        x = self.pas[min(self.n, len(self.pas) - 1)]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, outils9="1"):
    os.environ["FREUD_OUTILS9"] = outils9
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas), echeance_jeu_s=600,
                 images=False, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    s = [x["content"] for x in p.messages if x.get("role") == "tool"]
    p.repl.tue()
    return p, m, s


exact = ("def ab(g):\n    return np.asarray(g).tobytes()\n"
         "TR = {}\nfor t in H:\n    TR[(ab(t['g0']), t['action'], t.get('row'), t.get('col'))] = ab(t['g1'])\n"
         "print(check_model(ab, lambda s, a, r, c: TR[(s, a, r, c)]))")
faux = "print(check_model(lambda g: np.asarray(g).tobytes(), lambda s, a, r, c: s))"
p, m, s = partie("ls20", ["probe()", exact, faux])
verifie("ls20 : probe() joue 4 directions au plus et imprime le tableau", "probe: " in s[0] and "UP" in s[0] and
        "->" in s[0] and int(s[0].split("probe: ")[1].split()[0]) <= 10, s[0][:220])
verifie("check_model : 100 % avec le modele exact", "check_model: 4 / 4" in s[1] or
        ("check_model:" in s[1] and s[1].split("check_model: ")[1].split(" / ")[0] ==
         s[1].split(" / ")[1].split()[0]), s[1][:160])
verifie("check_model : moins de 100 % avec un modele faux", "check_model:" in s[2] and
        s[2].split("check_model: ")[1].split(" / ")[0] != s[2].split(" / ")[1].split()[0], s[2][:200])
p, m, s = partie("lp85", ["probe(orbit=True)"])
verifie("lp85 : probe(orbit=True) clique des sortes d'objets, au plus 10 actions", "CLICK(row" in s[0] and
        int(s[0].split("probe: ")[1].split()[0]) <= 10, s[0][:300])
print(s[0][:900])

print("4. consigne et description")
verifie("avec l'option : la consigne annonce probe() et solve()", "probe()" in m.vus[0][0]["content"] and
        "solve(start, moves, goal)" in m.vus[0][0]["content"])
verifie("avec l'option : la description de l'outil python les nomme",
        "probe()" in json.dumps(m.outils[0]))
p2, m2, s2 = partie("ls20", ["print(1)"], outils9="0")
verifie("sans l'option : ni la consigne ni l'outil ne les nomment", "probe()" not in m2.vus[0][0]["content"] and
        "probe()" not in json.dumps(m2.outils[0]))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
