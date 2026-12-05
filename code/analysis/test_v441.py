# -*- coding: utf-8 -*-
"""TEST v4.41 (20/10) : deux options, chacune avec et sans.

1. FREUD_PIED : la consigne d'action courte est la DERNIERE chose du message d'etape (apres le plateau), a chaque
   etape ; sans l'option, elle n'apparait jamais.
2. FREUD_AUDIT_APPELS : l'audit des croyances (FREUD_HORLOGE) part au seuil demande, une fois par niveau, et dit le bon
   nombre d'appels ; au seuil par defaut (24), rien dans les premiers appels.

    python analyse/test_v441.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade                                      # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

arc = arcade()
OPTIONS = ("FREUD_PIED", "FREUD_AUDIT_APPELS", "FREUD_HORLOGE", "FREUD_TOUR_FERME", "FREUD_BUDGET_JEU")
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-74s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.vus = pas, 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": self.pas[self.n - 1]})}}])


def partie(jeu, pas, env):
    for k in OPTIONS:
        os.environ.pop(k, None)
    os.environ.update(env)
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=600,
                 images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, m


def texte(contenu):
    if isinstance(contenu, list):
        return chr(10).join(c.get("text", "") for c in contenu if c.get("type") == "text")
    return contenu or ""


print("1. FREUD_PIED (ls20 : trois appels qui jouent, le tour se ferme a chaque action)")
pas = ["print(act('UP'))", "print(act('DOWN'))", "print(act('LEFT'))"]
p, m = partie("ls20", pas, {"FREUD_PIED": "1", "FREUD_TOUR_FERME": "1"})
derniers = [texte(vus[-1]["content"]) for vus in m.vus[1:] if vus and vus[-1].get("role") == "user"]
verifie("apres chaque appel qui joue, le message d'etape finit par la consigne d'action",
        len(derniers) >= 3 and all(d.rstrip().endswith("Print only what your next decision needs.") for d in derniers),
        [d[-80:] for d in derniers[:2]])
p, m = partie("ls20", pas, {"FREUD_TOUR_FERME": "1"})
verifie("sans l'option : jamais de consigne d'action",
        not any("YOUR NEXT CALL" in texte(x.get("content")) for vus in m.vus for x in vus if x.get("role") == "user"))

print("2. FREUD_AUDIT_APPELS (ls20 : six appels sans action sur le niveau 1)")
pas = ["print('regarde %d')" % i for i in range(6)]
p, m = partie("ls20", pas, {"FREUD_HORLOGE": "1", "FREUD_AUDIT_APPELS": "3"})
audits = [texte(x.get("content")) for x in m.vus[-1] if x.get("role") == "user" and "AUDIT" in texte(x.get("content"))]
verifie("au seuil 3 : un seul audit, qui dit 4 appels", len(audits) == 1 and "(4 calls on this level" in audits[0],
        audits[:1])
p, m = partie("ls20", pas, {"FREUD_HORLOGE": "1"})
verifie("au seuil par defaut : pas d'audit dans les 6 premiers appels",
        not any("AUDIT" in texte(x.get("content")) for x in m.vus[-1] if x.get("role") == "user"))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
