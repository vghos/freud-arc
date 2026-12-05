# -*- coding: utf-8 -*-
"""TEST DU BANC D v2 (18/10), sans GPU : la conversation et l'etat exact du REPL au debut d'un niveau.

1. Essai SOURCE (faux modele, ar25) avec FREUD_JOURNAL_CONTEXTE=1 et FREUD_JOURNAL_CODE=20000 : le script ecrit des
   notes et une fonction, joue les niveaux 1 et 2 avec les gestes de l74, et regarde le plateau au debut de chaque
   niveau. Le journal doit porter l'instantane de la conversation (premier appel de chaque niveau, images marquees)
   et l'etat du REPL a chaque changement de niveau.
2. Le constructeur du banc (analyse/banc_d.py) fait l'entree du niveau 3 depuis ce journal : etat « exact »,
   conversation presente.
3. La tentative de banc restaure tout : la conversation de la source (« look L2 » y est), la consigne du bras, un
   dernier message refait avec une vraie image, les notes exactes (« secret », « secret2 ») et la fonction aide().

    python analyse/test_banc_d_v2.py
"""
import json
import logging
import os
import sys
import tempfile

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_GARDES"] = "0"
os.environ["FREUD_QUOTA_EXEC"] = "500"
os.environ["FREUD_FONCTIONS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import banc_d                                                    # noqa: E402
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
        self.pas, self.n, self.vus = pas, 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        x = self.pas[min(self.n, len(self.pas) - 1)]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


import freud_arc.repl.harnais_v4 as H                            # noqa: E402

l74 = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
f74 = os.path.join(l74, [x for x in os.listdir(l74) if x.startswith("ar25-")][0])
par_niveau = {}
for a in lit(f74):
    par_niveau.setdefault(a["niveau"], []).extend(g for g in a["gestes"] if g[0] != "RESET")


def code_act(gestes):
    return "print(act(%r))" % ([dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]]
                                for g in gestes],)


print("1. ESSAI SOURCE avec l'instantane (ar25, niveaux 1 et 2)")
src = tempfile.mkdtemp(prefix="banc_v2_source_")
os.environ.update(FREUD_JOURNAL_CONTEXTE="1", FREUD_JOURNAL_CODE="20000")
H.JOURNAL_CONTEXTE, H.JOURNAL_CODE_MAX = True, 20000
pas = ["notes['secret'] = 'n1'\ndef aide():\n    return 42\n" + code_act(par_niveau[0]), "print('look L2')",
       "notes['secret2'] = 'n2'\n" + code_act(par_niveau[1]), "print('look L3')"]
jf = os.path.join(src, "ar25-0c556536.jsonl")
m = Script(pas)
p = H.PartieV4(arc.make("ar25"), "ar25-0c556536", raisonneur=m, actions_max=3000, tours_max=4, echeance_jeu_s=600,
               journal=jf, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
p.joue()
p.repl.tue()
L = [json.loads(l) for l in open(jf, encoding="utf-8")]
ctx = {x["niveau"]: x["contexte"] for x in L if "contexte" in x}
etats = {x["niveau"]: x for x in L if "notes_niveau" in x}
verifie("niveau 3 atteint par la source", p.niveau == 2, p.niveau)
verifie("instantanes de conversation aux niveaux 1, 2 et 3", sorted(ctx) == [0, 1, 2], sorted(ctx))
verifie("images marquees dans l'instantane", any("[IMAGE]" in json.dumps(c) for c in ctx.values()) and
        not any("image_url" in json.dumps(c) for c in ctx.values()))
verifie("etat du REPL journalise aux changements de niveau (2 et 3)", sorted(etats) == [1, 2] and
        "secret2" in etats[2]["notes_niveau"] and "aide" in etats[2]["fonctions_src"], sorted(etats))

print("2. ENTREE DE BANC v2 (ar25 n3)")
banc_d.SOURCE[0] = src
e = banc_d.cible("l74", "ar25", 2, arc)
verifie("etat exact et conversation presente", e["etat"] == "exact" and e.get("contexte"), (e["etat"], len(e.get("contexte") or [])))
fb = os.path.join(src, "banc.json")
json.dump({"ar25t9": e}, open(fb, "w", encoding="utf-8"))

print("3. TENTATIVE RESTAUREE")
os.environ["FREUD_BANC"] = fb
os.environ["FREUD_JOURNAL_CONTEXTE"] = "0"
H.JOURNAL_CONTEXTE = False
H._BANC.clear()
m2 = Script(["print(sorted(notes), callable(globals().get('aide')), aide())"])
p2 = H.PartieV4(arc.make("ar25"), "ar25t9-0c556536", raisonneur=m2, actions_max=3000, tours_max=1, echeance_jeu_s=600,
                images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
p2.joue()
sortie = [x["content"] for x in p2.messages if x.get("role") == "tool"]
p2.repl.tue()
vu = m2.vus[0]
verifie("la conversation de la source est restauree (« look L2 » y est)", any("look L2" in json.dumps(x) for x in vu),
        len(vu))
verifie("meme nombre de messages que l'instantane", len(vu) == len(e["contexte"]), (len(vu), len(e["contexte"])))
verifie("la consigne est celle du bras teste", vu[0]["role"] == "system" and vu[0]["content"] == p2._consigne())
verifie("le dernier message est refait, avec une vraie image", vu[-1]["role"] == "user" and
        isinstance(vu[-1]["content"], list) and any(c.get("type") == "image_url" for c in vu[-1]["content"]))
verifie("notes exactes et fonction aide() restaurees (sortie du nouvel appel)",
        sortie and "['secret', 'secret2'] True 42" in sortie[-1], sortie[-1:])

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
