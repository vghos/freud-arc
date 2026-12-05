# -*- coding: utf-8 -*-
"""TEST v4.39 : FREUD_EFFACE=2 (variables gardees pendant un niveau, g rafraichie) et FREUD_HORLOGE (horloge d'appels,
audit a 25 appels), sans GPU.

1. EFFACE=2 sur cn04 : une variable survit d'un appel a l'autre ; `g` suit la grille apres une action ; au niveau
   suivant la variable est partie mais la fonction reste. Consigne et description de l'outil le disent.
2. HORLOGE sur ls20 : la ligne CALLS est dans le message d'etape ; un seul AUDIT, apres le 25e appel du niveau.

    python analyse/test_niveau_horloge.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_GARDES"] = "0"
os.environ["FREUD_QUOTA_EXEC"] = "500"
os.environ["FREUD_FONCTIONS"] = "1"
os.environ["FREUD_BUDGET_JEU"] = "1"
os.environ["FREUD_TOUR_FERME"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade, lit                           # noqa: E402

arc = arcade()
echecs = []
NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION7": "UNDO"}


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


def texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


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


from freud_arc.repl.harnais_v4 import PartieV4                   # noqa: E402


def partie(jeu, pas, env):
    for k in ("FREUD_EFFACE", "FREUD_HORLOGE"):
        os.environ.pop(k, None)
    os.environ.update(env)
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas), echeance_jeu_s=600,
                 images=False, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    s = [x["content"] for x in p.messages if x.get("role") == "tool"]
    p.repl.tue()
    return p, m, s


print("1. FREUD_EFFACE=2 (cn04)")
f = [x for x in os.listdir(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")) if x.startswith("cn04-")][0]
n1 = [g for a in lit(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal", f)) if a["niveau"] == 0
      for g in a["gestes"] if g[0] != "RESET"]
seq = [dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]] for g in n1]
pas = ["x = len('abcde')\ng = G()\ndef f():\n    return 7\nprint('ok')",
       "print('x', x)\nprint(act(%r))" % (seq[:1],),
       "print('g rafraichie', bool((g == G()).all()))",
       "print(act(%r))" % (seq[1:],),
       "print('x existe', 'x' in globals(), 'f', f())"]
p, m, s = partie("cn04", pas, {"FREUD_EFFACE": "2"})
verifie("la variable survit d'un appel a l'autre", "x 5" in s[1], s[1][:80])
verifie("g est remise sur la grille courante avant l'appel suivant", "g rafraichie True" in s[2], s[2][:80])
verifie("niveau franchi", "LEVEL COMPLETED" in s[3], s[3][-80:])
verifie("au niveau suivant : la variable est partie, la fonction reste", "x existe False f 7" in s[4], s[4][:80])
verifie("la consigne le dit", "SURVIVE BETWEEN CALLS DURING A LEVEL" in m.vus[0][0]["content"])
verifie("la description de l'outil le dit", "Variables persist during a level" in json.dumps(m.outils[0]))

print("2. FREUD_HORLOGE (ls20)")
p, m, s = partie("ls20", ["print('look %d')" % i for i in range(30)], {"FREUD_HORLOGE": "1"})
etapes = [texte(x) for x in m.vus[0] if x["role"] == "user"]
verifie("la ligne CALLS est dans le message d'etape", any("CALLS: " in t for t in etapes), etapes[0][:200])
audits = [x for x in p.messages if x.get("role") == "user" and "AUDIT (25 calls" in texte(x)]
verifie("un seul audit dans la partie", len(audits) == 1 and getattr(p, "audits", 0) == 1, len(audits))
i_audit = next(i for i, x in enumerate(p.messages) if x.get("role") == "user" and "AUDIT (25 calls" in texte(x))
avant = sum(1 for x in p.messages[:i_audit] if x.get("role") == "assistant")
verifie("l'audit vient apres le 25e appel du niveau", avant == 25, avant)

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
