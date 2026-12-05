# -*- coding: utf-8 -*-
"""TEST v4.28 (H1) : l'etape sans etat (FREUD_SANS_ETAT).

Un faux modele joue ls20 : il ecrit une note et une fonction en regardant (trois appels sans action), puis joue un
geste, puis la partie gagnante par sequences, puis regarde le nouveau plateau. On verifie, sur ce que le modele RECOIT :
  - la consigne change avec l'option (etapes neuves, memoire = notes et fonctions) et seulement avec elle ;
  - le rappel arrive au 3e appel de suite sans action dans l'etape, pas avant ;
  - un appel qui joue des actions termine l'etape : l'appel suivant voit un contexte NEUF (consigne + un message) ;
  - ce message porte les notes, la fonction du modele, les derniers rapports, le dernier programme ;
  - apres le niveau franchi, l'etape neuve le dit et demande de l'ecrire dans les notes ; le niveau 1 est franchi ;
  - aucune compaction ; sans l'option, la conversation s'allonge comme avant.

    python analyse/test_sans_etat.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_FONCTIONS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl import harnais_v4                            # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

CODES = ["notes['rule'] = 'UP moves the avatar'\ndef avance(n):\n    return act(['UP'] * n)\nprint('look 1')",
         "print('look 2')",
         "print('look 3')",
         "print(act('DOWN'))",
         "print(act(['LEFT', 'LEFT', 'LEFT']))",
         "print(act(['UP', 'UP', 'UP', 'UP']))",
         "print(act(['RIGHT', 'RIGHT', 'RIGHT']))",
         "print(act(['UP', 'UP', 'UP']))",
         "print('new board')"]


def texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


class Modele(object):
    def __init__(self):
        self.n, self.vus = 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        self.vus.append([dict(role=m["role"], texte=texte(m)) for m in messages])
        if self.n > len(CODES):
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
        return dict(texte="", raisonnement="thinking %d" % self.n, fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": CODES[self.n - 1]})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def joue(option):
    os.environ["FREUD_SANS_ETAT"] = "1" if option else "0"
    m = Modele()
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=60, tours_max=len(CODES) + 3,
                 echeance_jeu_s=300, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    r = p.joue()
    return p, r, m


print("AVEC l'option")
p, r, m = joue(True)
c = p._consigne()
verifie("la consigne : etapes neuves, memoire = notes et fonctions",
        "EACH STEP STARTS FRESH" in c and harnais_v4.FIN_D_ETAPE_41 not in c and "use them a lot" not in c)
sorties = [x["texte"] for x in m.vus[3] if x["role"] == "tool"]
verifie("rappel au 3e appel sans action, pas aux deux premiers",
        len(sorties) == 3 and "without a real action" not in sorties[0] and "without a real action" not in sorties[1]
        and "3 python calls without a real action" in sorties[2], str([s[-90:] for s in sorties]))
neuf = m.vus[4]
verifie("apres l'appel qui joue : contexte NEUF (consigne + un message)",
        [x["role"] for x in neuf] == ["system", "user"], str([x["role"] for x in neuf]))
u = neuf[1]["texte"]
verifie("...qui porte les notes du modele", "YOUR NOTES" in u and "UP moves the avatar" in u)
verifie("...sa fonction (annoncee par le code)", "YOUR FUNCTIONS" in u and "avance" in u)
verifie("...les derniers rapports (le geste DOWN)", "LAST REPORTS" in u and "DOWN" in u.split("LAST REPORTS")[1][:1500])
verifie("...le dernier programme", "YOUR LAST PROGRAM" in u and "act('DOWN')" in u)
verifie("...et la fin de la derniere reflexion", "END OF YOUR PREVIOUS REASONING" in u and "thinking 4" in u)
verifie("chaque appel qui joue termine son etape (contextes de 2 messages ensuite)",
        all([x["role"] for x in m.vus[i]] == ["system", "user"] for i in (5, 6, 7, 8)),
        str([len(m.vus[i]) for i in range(4, min(9, len(m.vus)))]))
verifie("le niveau 1 est franchi", r["niveau"] >= 1, str(r["niveau"]))
apres = m.vus[8][1]["texte"] if len(m.vus) > 8 else ""
verifie("l'etape neuve apres le niveau le dit et demande de l'ecrire", "LEVEL 1 COMPLETED" in apres
        and "write in notes" in apres, apres[:160])
verifie("aucune compaction", p.n_epoques == 0, str(p.n_epoques))
print("SANS l'option")
q, r2, m2 = joue(False)
verifie("consigne inchangee", harnais_v4.FIN_D_ETAPE_41 in q._consigne() and "EACH STEP STARTS FRESH" not in q._consigne())
verifie("la conversation s'allonge comme avant (5e appel : plus de 2 messages)", len(m2.vus[4]) > 2, str(len(m2.vus[4])))
verifie("aucune etape neuve", q.n_etapes_neuves == 0)
for x in (p, q):
    try:
        x.repl.tue()
    except Exception:
        pass
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
