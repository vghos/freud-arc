# -*- coding: utf-8 -*-
"""TEST v4.34 : les trois correctifs tires de l'autopsie du 18/10 (dossier n° 7).

1. FREUD_ROTATIONS : sur cn04, SPACE fait tourner la piece blanche et ses pieces rouges ; le rapport doit dire
   « ROTATED 90 degrees CLOCKWISE » en une phrase (et plus « reshaped » + deplacements incoherents).
2. FREUD_BUDGET_JEU : sur sp80 (barre de 64 cases, ~2,1 par action), apres une vingtaine d'actions, le message d'etape
   doit porter « GAME BUDGET » avec un reste plausible, et la ligne de statut ne plus dire « budget 3000 ».
3. FREUD_AGIR=3 : un faux modele qui ne fait qu'inspecter ; a partir du 4e appel sans action, ses appels python sans
   act/click sont REFUSES sans etre executes ; l'outil `play` joue ; un programme qui appelle act() passe.
Et sans les options : rien ne change.

    python analyse/test_autopsie_v434.py
"""
import importlib
import json
import logging
import os
import re
import sys

import numpy as np

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from arcengine import GameAction                                  # noqa: E402

arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:160]))
    if not condition:
        echecs.append(nom)


def texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


print("1. ROTATIONS (cn04, SPACE)")
e = arc.make("cn04")
g0 = np.asarray(e.reset().frame[-1])
g1 = np.asarray(e.step(GameAction.ACTION5).frame[-1])
for opt in ("1", "0"):
    os.environ["FREUD_ROTATIONS"] = opt
    import freud_arc.repl.travailleur as T
    T = importlib.reload(T)
    ph = T.changes(g0, g1, itf={"rows": [0], "cols": []})
    if opt == "1":
        verifie("avec l'option : une seule phrase ROTATED 90 CLOCKWISE", len(ph) == 1 and "ROTATED 90 degrees CLOCKWISE"
                in ph[0], ph)
    else:
        verifie("sans l'option : l'ancien rapport (reshaped)", any("reshaped" in p for p in ph), ph)
os.environ["FREUD_ROTATIONS"] = "0"

from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402


class Script(object):
    """Rejoue une liste de reponses : ('py', code), ('play', [actions]) ou ('fin', texte)."""
    def __init__(self, pas):
        self.pas, self.n, self.vus, self.outils = pas, 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        self.outils.append([o["function"]["name"] for o in (outils or [])])
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        sorte, x = self.pas[self.n]
        self.n += 1
        if sorte == "fin":
            return dict(texte=x, appels=[], raisonnement="", fin="stop")
        nom, args = ("python", {"code": x}) if sorte == "py" else ("play", {"actions": x})
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": nom, "arguments": json.dumps(args)}}])


def joue(jeu, pas, env, tours):
    for k in ("FREUD_BUDGET_JEU", "FREUD_AGIR"):
        os.environ[k] = env.get(k, "0")
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=tours, echeance_jeu_s=300,
                 images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    sorties = [x["content"] for x in p.messages if x.get("role") == "tool"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, m, sorties


print("2. BUDGET DU JEU (sp80)")
mouvements = [("py", "act(%r)" % a) for a in ["UP", "DOWN", "LEFT", "RIGHT"] * 6] + [("fin", "next")] + \
             [("py", "print('look')")] + [("fin", "done")]
p, m, s = joue("sp80", mouvements, {"FREUD_BUDGET_JEU": "1"}, 30)
etapes = [texte(x) for ctx in m.vus for x in ctx if x["role"] == "user"]
avec = [t for t in etapes if "GAME BUDGET" in t]
verifie("le message d'etape porte GAME BUDGET apres ~20 actions", bool(avec), avec[-1][:200] if avec else etapes[-1][:200])
if avec:
    mm = re.search(r"(\d+) left, so about (\d+) more actions", avec[-1])
    verifie("reste plausible (sp80 : barre de 64, ~2,1 par action)", mm and 0 < int(mm.group(1)) < 64 and
            0 < int(mm.group(2)) < 32, mm.group(0) if mm else None)
verifie("la ligne de statut ne dit plus « budget 3000 »", not any("(budget" in t for t in etapes))
p2, m2, s2 = joue("sp80", mouvements, {}, 30)
etapes2 = [texte(x) for ctx in m2.vus for x in ctx if x["role"] == "user"]
verifie("sans l'option : statut d'avant, pas de GAME BUDGET", any("(budget 3000)" in t for t in etapes2) and
        not any("GAME BUDGET" in t for t in etapes2))

print("3. ANTI-PARALYSIE (FREUD_AGIR=3, ls20)")
pas = [("py", "print('look %d')" % i) for i in range(1, 6)] + [("play", ["UP", "UP"])] + \
      [("py", "print('look 7')"), ("py", "print('look 8')"), ("py", "print('look 9')"), ("py", "print('look 10')"),
       ("py", "x = 1\nprint(act('DOWN'))")]
p3, m3, s3 = joue("ls20", pas, {"FREUD_AGIR": "3"}, 12)
verifie("les deux outils sont offerts (python, play)", m3.outils and m3.outils[0] == ["python", "play"], m3.outils[:1])
verifie("appels 1 a 3 executes (look 1-3)", all("look %d" % i in s3[i - 1] for i in (1, 2, 3)), s3[:3])
verifie("appels 4 et 5 refuses sans etre executes", all("REFUSED" in s3[i] and "look" not in s3[i] for i in (3, 4)),
        s3[3:5])
verifie("l'outil play joue (UP, UP)", "UP" in s3[5] and "REFUSED" not in s3[5], s3[5][:160])
verifie("apres l'action : inspections permises a nouveau (look 7-9)", all("look %d" % i in s3[5 + i - 6] for i in
                                                                          (7, 8, 9)), s3[6:9])
verifie("puis refus (look 10), puis un programme avec act() passe", "REFUSED" in s3[9] and "REFUSED" not in s3[10]
        and "DOWN" in s3[10], (s3[9][:60], s3[10][:80]))
verifie("le compte des refus est tenu", getattr(p3, "refus_agir", 0) == 3, getattr(p3, "refus_agir", 0))
p4, m4, s4 = joue("ls20", pas, {}, 12)
verifie("sans l'option : un seul outil, aucun refus", m4.outils[0] == ["python"] and not any("REFUSED" in x for x in s4))
print("4. VUE EN LETTRES (FREUD_VUE_LETTRES, cn04)")
import contextlib, io                                             # noqa: E402
for opt in ("1", "0"):
    os.environ["FREUD_VUE_LETTRES"] = opt
    T = importlib.reload(T)
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        T.show(g0, 25, 29, 8, 28)
    sortie = tampon.getvalue().split(chr(10))
    if opt == "1":
        verifie("lettres : legende, reperes, rangee 26 = LLLLLLRRRLLLRRRLLLLL", "R=red(8)" in sortie[0] and "|" in sortie[2]
                and sortie[4].endswith("LLLLLLRRRLLLRRRLLLLL"), sortie[:5])
    else:
        verifie("sans l'option : l'ancien affichage hexadecimal", "hex digit" in sortie[0], sortie[:1])
os.environ["FREUD_VUE_LETTRES"] = "0"
print("5. IMAGES DE L'ANIMATION (FREUD_TIMELINE, sp80 : SPACE fait couler le liquide)")
os.environ["FREUD_ANIMATIONS"] = "1"
for opt in ("1", "0"):
    os.environ["FREUD_TIMELINE"] = opt
    p5, m5, s5 = joue("sp80", [("py", "print(act('SPACE'))"), ("py", "timeline()"), ("py", "print(len(frames()))")],
                      {}, 4)
    if opt == "1":
        verifie("le rapport annonce frames() et timeline()", "timeline()" in s5[0], s5[0][-160:])
        verifie("timeline() decrit l'animation pas a pas", "step 1:" in s5[1] and s5[1].count("step ") >= 5, s5[1][:200])
        verifie("frames() rend toutes les images (> 10)", s5[2].strip().isdigit() and int(s5[2].strip()) > 10, s5[2])
        verifie("la consigne annonce timeline()", "timeline()" in m5.vus[0][0]["content"])
    else:
        verifie("sans l'option : rapport et consigne d'avant", "timeline()" not in s5[0] and "timeline()" not in
                m5.vus[0][0]["content"])
os.environ["FREUD_TIMELINE"] = "0"
os.environ["FREUD_ANIMATIONS"] = "0"
print("6. SEGMENTATION ENRICHIE (FREUD_SEG2, cn04 : la fente de la prise)")
for opt in ("1", "0"):
    os.environ["FREUD_SEG2"] = opt
    os.environ["FREUD_TOLERANT"] = opt
    T = importlib.reload(T)
    sg = T.segmentation(g0)
    noeuds = sg["nodes"]
    if opt == "1":
        trou = [n for n in noeuds if n.get("background") and n["size"] == 45]
        vert = [n for n in noeuds if n["color"] == "green"]
        verifie("le trou (fond, 45 cases) est un objet, enfant du vert", trou and vert and trou[0]["inside"] == vert[0]["id"]
                and trou[0]["id"] in vert[0]["children"], [(n["id"], n["color"], n["size"], n.get("inside")) for n in noeuds])
        rouges = [n for n in noeuds if n["color"] == "red"]
        verifie("shape_rot identique pour les quatre pieces rouges", len(set(n["shape_rot"] for n in rouges)) == 1)
        verifie("seg[:3] marche (interface tolerante)", len(sg[:3]) == 3)
    else:
        verifie("sans l'option : pas d'objet de fond", not any(n.get("background") for n in noeuds) and
                not any(n["color"] == "lightblue" for n in noeuds))
os.environ["FREUD_SEG2"] = "0"
os.environ["FREUD_TOLERANT"] = "0"
T = importlib.reload(T)
print("7. LE TOUR SE FERME A LA PREMIERE ACTION (FREUD_TOUR_FERME, ls20)")
for opt in ("1", "0"):
    os.environ["FREUD_TOUR_FERME"] = opt
    p7, m7, s7 = joue("ls20", [("py", "print('look')"), ("py", "print(act('UP'))"), ("py", "print('again')")], {}, 4)
    dernier = m7.vus[2][-1] if len(m7.vus) >= 3 else {}
    if opt == "1":
        verifie("apres l'appel qui joue : un message frais (image + statut) avant l'appel suivant",
                dernier.get("role") == "user" and "the board after your last actions" in texte(dernier) and
                isinstance(dernier.get("content"), list), (dernier.get("role"), texte(dernier)[:80]))
        verifie("compteur tenu", getattr(p7, "tours_fermes", 0) == 1, getattr(p7, "tours_fermes", 0))
    else:
        verifie("sans l'option : l'appel suivant suit la reponse d'outil", dernier.get("role") == "tool")
os.environ["FREUD_TOUR_FERME"] = "0"
for k in ("FREUD_BUDGET_JEU", "FREUD_AGIR"):
    os.environ[k] = "0"
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
