# -*- coding: utf-8 -*-
"""TEST v4.33 (H10a) : l'effacement des variables entre deux appels (FREUD_EFFACE=1).

Un faux modele, sur ls20 : 1er appel, il cree une variable x, une constante litterale TABLE, une fonction f et une
note ; 2e appel, il regarde ce qui reste. Avec l'option : x est efface, TABLE, f et notes restent, la consigne et
l'outil le disent. Sans l'option : x reste (REPL persistant, comme avant).

    python analyse/test_efface.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

CODES = ["x = G().shape\nTABLE = {'UP': (-1, 0)}\ndef f(a):\n    return a + 1\nnotes['vu'] = 1\nprint('cree')",
         "print('x' in globals(), 'TABLE' in globals(), f(1), notes.get('vu'))"]


class Faux(object):
    def __init__(self):
        self.n, self.vus, self.outils = 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        self.vus.append(messages)
        self.outils.append(outils)
        if self.n > len(CODES):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": CODES[self.n - 1]})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-66s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def joue(option):
    os.environ["FREUD_EFFACE"] = "1" if option else "0"
    m = Faux()
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=50, tours_max=3, echeance_jeu_s=120,
                 images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    sortie = [x["content"] for x in p.messages if x.get("role") == "tool"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return m, sortie


print("AVEC l'effacement")
m, s = joue(True)
verifie("x efface, TABLE (constante litterale), f et notes restent", len(s) >= 2 and "False True 2 1" in s[1], s[1:2])
verifie("la consigne le dit", "VARIABLES ARE CLEARED" in m.vus[0][0]["content"])
verifie("l'outil le dit", "cleared before each call" in m.outils[0][0]["function"]["description"])
print("SANS l'option")
m2, s2 = joue(False)
verifie("x reste (REPL persistant)", len(s2) >= 2 and "True True 2 1" in s2[1], s2[1:2])
verifie("consigne inchangee", "VARIABLES ARE CLEARED" not in m2.vus[0][0]["content"]
        and "persistent REPL" in m2.vus[0][0]["content"])
os.environ["FREUD_EFFACE"] = "0"
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
