# -*- coding: utf-8 -*-
"""TEST v4.22 : au franchissement d'un niveau, le modele est invite a ecrire son manuel, puis le contexte repart a
zero (epoque neuve) avec le manuel en tete et ses fonctions annoncees.

On rejoue la partie gagnante de ls20 (niveau 1 en 14 actions) ; le faux modele, quand il voit la demande de manuel,
ecrit notes['manual'] et definit une fonction.

    python analyse/test_reset_niveau.py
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
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

GAGNANTE = ["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP", "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]
MANUEL = ("{'controls': 'arrows move the orange-blue block by 5', 'win': 'carry the key, rotated by the white cross, "
          "into the lock box', 'functions': 'aller(r, c)'}")


class Modele(object):
    def __init__(self):
        self.i = 0
        self.manuel_vu = False
        self.n = 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        dernier = messages[-1]
        contenu = dernier.get("content")
        texte = contenu if isinstance(contenu, str) else " ".join(
            x.get("text", "") for x in (contenu or []) if isinstance(x, dict))
        if "write a short MANUAL" in texte and not self.manuel_vu:
            self.manuel_vu = True
            code = ("notes['manual'] = %r\ndef aller(r, c):\n    '''va vers (r, c)'''\n    return (r, c)\n"
                    "print('manuel ecrit')" % MANUEL)
        elif self.i < len(GAGNANTE):
            code = "print(act(%r))" % GAGNANTE[self.i]
            self.i += 1
        elif self.n > 40:
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
        else:
            code = "print('rien')"
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": code})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
journal = os.path.join(RACINE, "analyse", "test_reset.jsonl")
if os.path.exists(journal):
    os.remove(journal)
m = Modele()
p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=40, tours_max=30, echeance_jeu_s=200, journal=journal,
             images=True, noms=True, pensee=1, contexte_max=65536, epoques=True, reset_niveau=True)
r = p.joue()
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-60s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


L = [json.loads(l) for l in open(journal, encoding="utf-8")]
verifie("le niveau 1 est franchi", r["niveau"] >= 1, str(r["niveau"]))
verifie("le harnais demande le manuel apres le niveau", any("manuel_demande" in e for e in L))
verifie("le modele a vu la demande et ecrit le manuel", m.manuel_vu)
verifie("une compaction a eu lieu (epoque neuve)", any("compaction" in e for e in L), str(r["stats"].get("epoques")))
premier = p.messages[1] if len(p.messages) > 1 else {}
c = premier.get("content")
txt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
verifie("l'epoque neuve commence par le manuel", "YOUR MANUAL OF THIS GAME" in txt and "lock box" in txt)
verifie("...et annonce la fonction ecrite", "aller(r, c)" in txt)
# la conversation a ete RECONSTRUITE : consigne, puis le resume de l'epoque neuve ; tout ce qui suit est posterieur
# (les derniers rapports du niveau 1, dont le coup gagnant, ne survivent que DANS le resume, a dessein)
verifie("...et la conversation du niveau 1 a ete remplacee par le resume",
        p.messages[0].get("role") == "system" and "CONTEXT COMPACTED (epoch 1)" in txt)
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
