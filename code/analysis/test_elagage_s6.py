# -*- coding: utf-8 -*-
"""S6 / S6b EN ERREUR TROIS FOIS, toujours ~1 h apres l'envoi : l'elagage du contexte (FREUD_ELAGUE, v4.38) avec les
messages de la v4.40 (banniere, avertissement anti-paralysie, consigne des appels) ? f1 avait teste l'elagage SANS la
v4.40. Ici : les reglages exacts de S6b, une fenetre reduite pour que l'elagage et la compaction arrivent vite, un
modele scripte qui reflechit longuement et joue a chaque appel (ls20, puis d'autres jeux). A CHAQUE appel, la
conversation envoyee au modele est controlee :
  - roles valides ; chaque message « tool » suit un message assistant qui porte un appel d'outil de meme id ;
  - chaque appel d'outil d'un message assistant a sa reponse ;
  - pas de message vide ; contenu de type texte ou liste de parties ;
et le harnais ne doit lever aucune exception.

    python analyse/test_elagage_s6.py [fenetre] [appels] [jeu ...]
"""
import json
import logging
import os
import sys
import traceback

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
FENETRE = sys.argv[1] if len(sys.argv) > 1 else "16000"
APPELS = int(sys.argv[2]) if len(sys.argv) > 2 else 80
JEUX = sys.argv[3:] or ["ls20", "ft09", "sb26"]
R = json.load(open(os.path.join(RACINE, "kaggle", "soumission_v5", "soumission_s6b", "reglages_agent.json")))
R.update(FREUD_CONTEXTE=FENETRE)
for k in [k for k in os.environ if k.startswith("FREUD_")]:
    os.environ.pop(k)
os.environ.update(R)
logging.disable(logging.INFO)
from rejoue_journal import arcade                                      # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

PENSEE = ("Let me think about the board. The avatar is at the bottom; the corridor goes up. " * 40)


def controle(messages):
    """Liste des defauts de structure d'une conversation."""
    d = []
    if not messages or messages[0].get("role") != "system":
        d.append("pas de message system en tete")
    attendus = {}
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            d.append("role inconnu %r en %d" % (role, i))
        c = m.get("content")
        if role in ("user", "system") and not c:
            d.append("message %s vide en %d" % (role, i))
        if c is not None and not isinstance(c, (str, list)):
            d.append("contenu de type %s en %d" % (type(c).__name__, i))
        if role == "assistant":
            if attendus:
                d.append("appels d'outil sans reponse avant le message %d : %s" % (i, sorted(attendus)))
                attendus = {}
            for a in (m.get("tool_calls") or []):
                attendus[a.get("id")] = i
            if not c and not m.get("tool_calls") and not m.get("reasoning_content"):
                d.append("message assistant vide en %d" % i)
        elif role == "tool":
            tid = m.get("tool_call_id")
            if tid not in attendus:
                d.append("reponse d'outil orpheline en %d (id %r)" % (i, tid))
            else:
                del attendus[tid]
        elif role == "user" and attendus:
            d.append("message user en %d alors que des appels d'outil attendent leur reponse : %s" % (i, sorted(attendus)))
            attendus = {}
    return d


class Script(object):
    def __init__(self, n):
        self.n, self.k, self.defauts, self.tailles = n, 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.tailles.append(sum(len(json.dumps(m, default=str)) for m in messages))
        for d in controle(messages):
            self.defauts.append((self.k, d))
        if self.k >= self.n:
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        self.k += 1
        code = "print(act(%r))" % (["UP", "DOWN", "LEFT", "RIGHT"][self.k % 4],) if self.k % 5 else "print(G().shape)"
        if "CLICK" in str(outils) and self.k % 3 == 0:
            code = "print(act(('CLICK', %d, %d)))" % (10 + self.k % 40, 12 + self.k % 37)
        return dict(texte="", raisonnement=PENSEE + str(self.k), fin="tool_calls", appels=[{
            "id": "c%d" % self.k, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
            usage=dict(prompt_tokens=self.tailles[-1] // 4, completion_tokens=len(PENSEE) // 4))


arc = arcade()
total_defauts = 0
for jeu in JEUX:
    m = Script(APPELS)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=APPELS + 5, echeance_jeu_s=3600,
                 images=True, noms=True, pensee=1, contexte_max=int(FENETRE), epoques=True, plafond=6000,
                 agrandi=4, image_diff=True)
    try:
        r = p.joue()
        exc = None
    except Exception:
        exc = traceback.format_exc()[-600:]
    try:
        p.repl.tue()
    except Exception:
        pass
    stats = getattr(p, "stats_repl", None) or {}
    print("%-5s appels %d ; elagages %s ; epoques (compactions + 1) %s ; taille max de la conversation %d car. ; defauts %d ; exception : %s" % (
        jeu, m.k, getattr(p, "n_elagages", "?"), getattr(p, "n_epoques", "?"),
        max(m.tailles or [0]), len(m.defauts), "OUI" if exc else "non"), flush=True)
    for k, d in m.defauts[:6]:
        print("     appel %d : %s" % (k, d))
    if exc:
        print(exc)
    total_defauts += len(m.defauts) + (1 if exc else 0)
print("ECHECS :", total_defauts or "aucun")
