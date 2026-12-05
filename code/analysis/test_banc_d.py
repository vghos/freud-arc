# -*- coding: utf-8 -*-
"""TEST DU BANC DIFFERENTIEL (FREUD_BANC, analyse/banc_d.py), sans GPU : un faux modele scripte.

1. Temoin ar25 n3 : la copie ar25t1 rejoue le prefixe (niveau 3 atteint), le premier message dit « level 3 », les
   notes et fonctions reconstituees sont dans le REPL ; le script joue les gestes de l74 sur ce niveau ; la partie
   s'ARRETE des que le niveau est franchi (« banc : niveau franchi »), sans appel de plus.
2. Bloquant cn04 n2 : un script qui ne fait qu'inspecter s'arrete au plafond d'appels.
3. Sans FREUD_BANC : le debut de partie d'avant (« A new game starts »).

    python analyse/test_banc_d.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_GARDES"] = "0"
os.environ["FREUD_QUOTA_EXEC"] = "500"
os.environ["FREUD_FONCTIONS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade, lit                          # noqa: E402

BANC = os.path.join(RACINE, "kaggle", "banc_d", "banc.json")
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


from freud_arc.repl.harnais_v4 import PartieV4                  # noqa: E402


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.vus = pas, 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        sorte, x = self.pas[min(self.n, len(self.pas) - 1)]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(copie, jeu, pas, tours, banc=True):
    if banc:
        os.environ["FREUD_BANC"] = BANC
    else:
        os.environ.pop("FREUD_BANC", None)
    import freud_arc.repl.harnais_v4 as H
    H._BANC.clear()
    m = Script(pas)
    p = PartieV4(arc.make(jeu), copie + "-0000", raisonneur=m, actions_max=3000, tours_max=tours, echeance_jeu_s=600,
                 images=False, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    sorties = [x["content"] for x in p.messages if x.get("role") == "tool"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, m, sorties


banc = json.load(open(BANC, encoding="utf-8"))
print("1. TEMOIN ar25 n3 (copie ar25t1)")
e = banc["ar25t1"]
f = [x for x in os.listdir(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")) if x.startswith("ar25-")][0]
gestes = [g for a in lit(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal", f))
          if a["niveau"] == e["cible"] for g in a["gestes"] if g[0] != "RESET"]
elems = [dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]] for g in gestes]
notes_attendues = sorted(json.loads(e["notes"]))
fonctions_attendues = sorted(n for n in e["fonctions_src"] if not n.startswith("__"))
pas = [("py", "print('NOTES', sorted(notes))\nprint('FN', sorted(n for n in %r if callable(globals().get(n))))"
        % fonctions_attendues), ("py", "print(act(%r))" % (elems,)), ("py", "print('encore')")]
p, m, s = partie("ar25t1", "ar25", pas, tours=20)
premier = texte(m.vus[0][1])
verifie("le premier message dit « level %d »" % (e["cible"] + 1), "You are now at level %d" % (e["cible"] + 1) in premier,
        premier[:120])
verifie("les notes reconstituees sont dans le REPL", ("NOTES %s" % notes_attendues) in s[0], s[0][:160])
verifie("les fonctions reconstituees sont definies", ("FN %s" % fonctions_attendues) in s[0], s[0][-160:])
verifie("les gestes de l74 franchissent le niveau", "LEVEL COMPLETED" in s[1], s[1][-120:])
verifie("la partie s'arrete des le niveau franchi (2 appels, pas 3)", p.raison_fin == "banc : niveau franchi" and
        p.appels_modele == 2, (p.raison_fin, p.appels_modele))

print("2. BLOQUANT cn04 n2 (copie cn04d1) : plafond d'appels")
p, m, s = partie("cn04d1", "cn04", [("py", "print('look')")], tours=5)
verifie("niveau 2 atteint par le prefixe", p.niveau == 1 and "You are now at level 2" in texte(m.vus[0][1]),
        (p.niveau, texte(m.vus[0][1])[:80]))
verifie("arret au plafond de 5 appels", p.raison_fin == "budget d'appels" and p.appels_modele == 5,
        (p.raison_fin, p.appels_modele))

print("3. SANS FREUD_BANC")
p, m, s = partie("cn04d1", "cn04", [("py", "print('look')")], tours=2, banc=False)
verifie("debut de partie d'avant, niveau 1", p.niveau == 0 and "A new game starts" in texte(m.vus[0][1]))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
