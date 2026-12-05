# -*- coding: utf-8 -*-
"""TEST v4.25 : « un appel = observer + decider + agir » (FREUD_UN_APPEL).

Un faux modele joue ls20 : trois appels qui ne font que regarder, puis la partie gagnante (niveau 1 en 14 actions),
puis deux appels qui regardent le nouveau plateau. On verifie :
  - la consigne change avec l'option (l'horloge, le cycle observer-decider-agir) et seulement avec elle ;
  - le rappel apparait a partir du 2e appel de suite sans action, jamais au 1er ;
  - une action remet le compte a zero ; un niveau franchi aussi (regarder le nouveau plateau est voulu) ;
  - sans l'option : aucun rappel, consigne inchangee.

    python analyse/test_un_appel.py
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
from freud_arc.repl import harnais_v4                            # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

GAGNANTE = ["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP", "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]
# le rapport d'act() lisible par le code (v4.25) : un geste, une sequence de trois, et le geste qui franchit le niveau
CODES = (["print('look 1')", "print('look 2')", "print('look 3')"]
         + ["r = act('DOWN')\nprint(r)\nprint('ATTR', r.played, r.changed, r.level_completed, r.game_over)"]
         + ["print('look 4')"]
         + ["r = act(['LEFT', 'LEFT', 'LEFT'])\nprint(r)\nprint('SEQ', r.played, r.changed)"]
         + ["print(act(%r))" % a for a in GAGNANTE[4:-1]]
         + ["r = act('UP')\nprint(r)\nprint('FIN', r.played, r.level_completed, r.level)"]
         + ["print('new board 1')", "print('new board 2')"])


class Modele(object):
    def __init__(self):
        self.n = 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        if self.n > len(CODES):
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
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
    os.environ["FREUD_UN_APPEL"] = "1" if option else "0"
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=Modele(), actions_max=40, tours_max=len(CODES) + 2,
                 echeance_jeu_s=300, images=True, noms=True, pensee=1, contexte_max=65536, epoques=False)
    r = p.joue()
    sorties = [m["content"] for m in p.messages if m.get("role") == "tool"]
    return p, r, sorties


print("AVEC l'option")
p, r, S = joue(True)
c = p._consigne()
verifie("la consigne parle de l'horloge et du cycle observer-decider-agir",
        harnais_v4.UN_APPEL_SCORE in c and "OBSERVE-DECIDE-ACT" in c and "use them a lot" not in c)
verifie("le niveau 1 est franchi", r["niveau"] >= 1, str(r["niveau"]))
rappel = [("without a real action" in s) for s in S]
verifie("1er appel sans action : pas de rappel", not rappel[0])
verifie("2e et 3e appels sans action : rappel (2, puis 3)",
        rappel[1] and "2 python calls" in S[1] and rappel[2] and "3 python calls" in S[2])
verifie("l'action remet le compte a zero : pas de rappel au regard qui suit", not rappel[3] and not rappel[4])
i_niveau = next(i for i, s in enumerate(S) if "LEVEL COMPLETED" in s)
verifie("apres le niveau franchi : 1er regard sans rappel, 2e avec",
        not rappel[i_niveau + 1] and rappel[i_niveau + 2], str(rappel[i_niveau:]))
verifie("le rapport d'un geste se lit par le code : played, changed, level_completed, game_over",
        "ATTR 1 True False False" in S[3], S[3][-120:])
verifie("...d'une sequence : played = 3", "SEQ 3 True" in S[5], S[5][-120:])
verifie("...du geste qui franchit le niveau : level_completed, et le niveau courant",
        "FIN 1 True 1" in S[i_niveau], S[i_niveau][-160:])
verifie("...et il reste un texte (le rapport s'imprime comme avant)", S[3].startswith("DOWN:"), S[3][:120])
print("SANS l'option")
q, r2, S2 = joue(False)
verifie("aucun rappel", not any("without a real action" in s for s in S2))
verifie("consigne inchangee", "use them a lot" in q._consigne() and "OBSERVE-DECIDE-ACT" not in q._consigne())
for x in (p, q):
    try:
        x.repl.tue()
    except Exception:
        pass
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
