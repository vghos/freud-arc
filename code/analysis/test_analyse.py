# -*- coding: utf-8 -*-
"""TEST v4.31 (H7) : la jauge mince (FREUD_JAUGE_MINCE) et l'analyse par le code (FREUD_ANALYSE).

Sur les transitions REELLES du banc de synthese (vrai moteur, niveau 1) :
  - vc33 : interface() retenait deux bandes de 8 lignes (0-7 et 56-63) ; avec la jauge mince, plus aucune bande de
    plus de 2 lignes ; ls20 garde sa vraie jauge (lignes 61-62) ;
  - sb26 : l'analyse dit quelles cases ont change, la taille des changements et le cout sur la jauge par sorte
    d'action (des clics GRATUITS : la selection), et l'inventaire des formes repetees (les 4 pieces, les 4 cases) ;
  - dans une partie (PartieV4, faux modele qui clique) : le message d'etape porte le bloc ANALYSIS seulement avec
    l'option.

    python analyse/test_analyse.py
"""
import importlib
import json
import logging
import os
import sys

import numpy as np

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from freud_arc.repl import travailleur as T                       # noqa: E402

echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def charge(jeu):
    d = np.load(os.path.join(RACINE, "resultats", "banc_synthese", jeu + "_n1.npz"))
    H = []
    for i in range(len(d["g0"])):
        if d["retenue"][i]:
            continue
        a, x, y = (int(v) for v in d["action"][i])
        g0, g1 = d["g0"][i].astype(np.int16), d["g1"][i].astype(np.int16)
        H.append(T._transition(g0, "ACTION%d" % a, (x if x >= 0 else None), (y if y >= 0 else None), g1,
                               bool((g0 != g1).any())))
    T.M.H = H
    T.M.grille = H[-1]["g1"]


print("JAUGE MINCE")
for jeu, attendu_avant in (("vc33", True), ("ls20", False)):
    charge(jeu)
    T.JAUGE_MINCE = False
    avant = T.interface()
    T.JAUGE_MINCE = True
    apres = T.interface()
    epais = [r for r in avant["rows"]]
    if jeu == "vc33":
        verifie("vc33 : sans l'option, des bandes de 8 lignes passent pour une jauge", len(avant["rows"]) >= 16,
                str(avant["rows"]))
        verifie("vc33 : avec l'option, aucune bande de plus de 2 lignes", len(apres["rows"]) <= 2, str(apres["rows"]))
    else:
        verifie("ls20 : la vraie jauge (lignes 61-62) est gardee", apres["rows"] == avant["rows"] == [61, 62],
                str(apres["rows"]))
print("ANALYSE (sb26)")
charge("sb26")
T.ANALYSE = True
a = T._analyse()
print("   " + a.replace(chr(10), chr(10) + "   ")[:1500])
verifie("les cases qui ont change, et le reste statique", "cells that have changed so far" in a and "NEVER changed" in a)
verifie("la taille des changements par sorte d'action", "per kind of action" in a and "CLICK on" in a)
verifie("des clics gratuits reperes (la selection)", "FREE" in a)
verifie("l'inventaire des formes repetees (4 pieces ou 4 cases)", "repeated shapes" in a and "4 x " in a)
T.ANALYSE = False
verifie("sans l'option : rien", T._analyse() == "")

print("DANS UNE PARTIE")
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

CODES = ["print(click(29, 22))", "print(click(29, 28))", "print(click(57, 18))", "print('look')"]


class Modele(object):
    def __init__(self):
        self.n, self.vus = 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        u = [m for m in messages if m["role"] == "user"][-1]
        c = u.get("content")
        self.vus.append("".join(p.get("text", "") for p in c if p.get("type") == "text") if isinstance(c, list) else c)
        if self.n > len(CODES):
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
        if self.n == 3:
            return dict(texte="next", appels=[], raisonnement="", fin="stop")
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": CODES[self.n - 1]})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
for option in (True, False):
    os.environ["FREUD_ANALYSE"] = "1" if option else "0"
    os.environ["FREUD_JAUGE_MINCE"] = "1" if option else "0"
    m = Modele()
    p = PartieV4(arc.make("sb26"), "sb26", raisonneur=m, actions_max=40, tours_max=len(CODES) + 2, echeance_jeu_s=300,
                 images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    porte = any("ANALYSIS BY THE CODE" in (v or "") for v in m.vus)
    verifie(("avec" if option else "sans") + " l'option : bloc ANALYSIS dans le message d'etape " +
            ("present" if option else "absent"), porte == option)
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
