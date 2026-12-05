# -*- coding: utf-8 -*-
"""TEST v4.30 (H6) : la relance au point mort (FREUD_RELANCE=40).

Un faux modele pietine sur ls20 (il regarde, sans franchir le niveau) : etapes de 3 appels d'outil puis une reponse.
On verifie, sur ce que le modele RECOIT :
  - le message STALL n'arrive qu'a la premiere fin d'etape apres 40 appels sur le niveau, puis apres 70 ;
  - le modele y ecrit notes['inventory'] ; a la fin de cette etape, une compaction a lieu, et le contexte neuf
    porte l'inventaire ;
  - sans l'option : ni STALL, ni relance.

    python analyse/test_relance.py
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


def texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


class Pietine(object):
    """3 appels d'outil, puis une reponse (fin d'etape) ; ecrit l'inventaire quand on le lui demande."""
    def __init__(self):
        self.n, self.vus, self.k = 0, [], 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        self.vus.append([texte(m) for m in messages])
        dernier_user = next((texte(m) for m in reversed(messages) if m["role"] == "user"), "")
        if "STALL:" in dernier_user and not any("inventory" in t for t in self.vus[-1][-3:]):
            code = "notes['inventory'] = 'CONFIRMED: UP moves; TRIED: clicks; HYPOTHESES: H1 H2 H3'\nprint('ok')"
        else:
            self.k += 1
            if self.k % 4 == 0:
                return dict(texte="next", appels=[], raisonnement="", fin="stop")
            code = "print('look %d')" % self.n
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def joue(option):
    os.environ["FREUD_RELANCE"] = "40" if option else "0"
    m = Pietine()
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=200, tours_max=110,
                 echeance_jeu_s=600, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    r = p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, r, m


print("AVEC la relance (40, puis tous les 30)")
p, r, m = joue(True)
stall = [i for i, v in enumerate(m.vus) if v and "STALL:" in v[-1]]
verifie("au moins deux relances", r["stats"].get("relances", 0) >= 2, str(r["stats"].get("relances")))
verifie("la 1re relance arrive apres 40 appels (et pas avant)", stall and 40 <= stall[0] <= 44, str(stall[:3]))
verifie("la 2e relance arrive apres 70 appels", len(stall) >= 2 and 70 <= [s for s in stall if s > stall[0] + 3][0] <= 76,
        str(stall[:6]))
apres = [i for i, v in enumerate(m.vus) if i > stall[0] and len(v) == 2]
verifie("une compaction suit la 1re relance (contexte neuf de 2 messages)", bool(apres), str(apres[:2]))
verifie("...et le contexte neuf porte l'inventaire", bool(apres) and "inventory" in m.vus[apres[0]][1]
        and "CONFIRMED" in m.vus[apres[0]][1])
print("SANS l'option")
q, r2, m2 = joue(False)
verifie("ni STALL ni relance", not any(v and "STALL:" in v[-1] for v in m2.vus) and r2["stats"].get("relances", 0) == 0)
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
