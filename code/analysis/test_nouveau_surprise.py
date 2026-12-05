# -*- coding: utf-8 -*-
"""TEST v4.29 : H3 (FREUD_NOUVEAU, ce qui est nouveau au niveau suivant) et H4 (FREUD_SURPRISE, le predict du modele
verifie par le code), avec H1 (etapes neuves : chaque message d'etape est lisible tel que le modele le recoit).

Un faux modele joue ls20 :
  1. il ecrit un predict IDENTITE (rien ne bouge) et joue DOWN : l'avatar bouge -> l'etape suivante montre une SURPRISE ;
  2. il remplace predict par une MEMOIRE de H (exacte sur ce qui a ete vu) et joue : plus de surprise ;
  3. il finit le niveau 1 (partie gagnante) : l'etape suivante dit ce qui est NOUVEAU (ou que rien ne l'est), et seulement
     elle ; sans les options, ni surprise ni nouveaute, et la consigne ne change pas.

    python analyse/test_nouveau_surprise.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_FONCTIONS"] = "1"
os.environ["FREUD_SANS_ETAT"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

IDENTITE = "def predict(g, a, r, c):\n    return g.copy()\nprint(act('DOWN'))"
MEMOIRE = ("def predict(g, a, r, c):\n    for t in H:\n        if t['action'] == a and (t['g0'] == g).all():\n"
           "            return t['g1'].copy()\n    return g.copy()\nprint(act(['LEFT', 'LEFT', 'LEFT']))")
CODES = [IDENTITE, MEMOIRE, "print(act(['UP', 'UP', 'UP', 'UP']))", "print(act(['RIGHT', 'RIGHT', 'RIGHT']))",
         "print(act(['UP', 'UP', 'UP']))", "print('new board')"]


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
        self.vus.append(texte(messages[1]) if len(messages) > 1 else "")
        if self.n > len(CODES):
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": CODES[self.n - 1]})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def joue(options):
    for k in ("FREUD_SURPRISE", "FREUD_NOUVEAU"):
        os.environ[k] = "1" if options else "0"
    m = Modele()
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=60, tours_max=len(CODES) + 3,
                 echeance_jeu_s=300, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    r = p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, r, m


print("AVEC H3 et H4")
p, r, m = joue(True)
c = p._consigne()
verifie("consigne : le modele du monde verifie, et le niveau neuf", "YOUR WORLD MODEL" in c and "At a NEW LEVEL" in c)
verifie("le niveau 1 est franchi", r["niveau"] >= 1, str(r["niveau"]))
verifie("predict identite + DOWN : l'etape suivante montre une SURPRISE",
        "SURPRISES" in m.vus[1] and "reproduces 0 of your last 1" in m.vus[1], m.vus[1][m.vus[1].find("YOUR WORLD"):][:200])
verifie("predict memoire : plus de surprise (il reproduit tout)",
        "reproduces your last" in m.vus[2] and "exactly" in m.vus[2] and "SURPRISES" not in m.vus[2])
apres = m.vus[5] if len(m.vus) > 5 else ""
verifie("apres le niveau franchi : ce qui est NOUVEAU (ou rien) est dit",
        "NEW ON THIS LEVEL" in apres or "NOTHING NEW ON THIS LEVEL" in apres, apres[apres.find("NEW"):][:220])
verifie("...et seulement a ce moment-la",
        not any(("NEW ON THIS LEVEL" in v or "NOTHING NEW" in v) for v in m.vus[:5]))
print("SANS les options")
q, r2, m2 = joue(False)
verifie("ni surprise ni nouveaute", not any(("YOUR WORLD MODEL" in v or "NEW ON THIS LEVEL" in v or "NOTHING NEW" in v)
                                           for v in m2.vus))
verifie("consigne inchangee", "YOUR WORLD MODEL" not in q._consigne() and "At a NEW LEVEL" not in q._consigne())
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
