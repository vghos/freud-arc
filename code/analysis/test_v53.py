# -*- coding: utf-8 -*-
"""TEST v5.3 (27/10) : le modele du monde demande par le code (FREUD_AUTO_MODELE, avec FREUD_ORCHESTRE), sur ls20 (vrai
moteur local) et un faux serveur du modele.

Le joueur scripte ne fait que jouer (il n'ecrit jamais abstract/step, comme l83o dans 98 % de ses appels). Le faux
serveur rend, a la premiere demande, un modele FAUX (pas de 4) et un modele constant ; a la seconde (la correction :
invite, essai, retour), le modele juste, ecrit a partir du plateau de l'invite. On verifie :
  - premiere demande apres FREUD_AUTO_MODELE_MIN transitions, avec l'invite de D1 v2 (toutes les transitions montrees) ;
  - rien d'installe si aucun modele n'est exact et non trivial (pas de ligne AUTO-MODEL ; SCIENCE dit toujours « no
    model ») ;
  - seconde demande = la correction du meilleur essai non trivial (FAUX), avec le detail de ses erreurs ;
  - le modele juste est installe : ligne AUTO-MODEL, SCIENCE « exact », auto_model_src lisible dans le REPL ;
  - goal ecrit par le joueur -> plan trouve par la recherche ;
  - au plus FREUD_AUTO_MODELE_MAX demandes par niveau ; sans l'option, aucune demande.

    python analyse/test_v53.py
"""
import http.server
import json
import logging
import os
import re
import sys
import threading

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade                                      # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402

arc = arcade()
OPTIONS = ("FREUD_ORCHESTRE", "FREUD_AUTO_MODELE", "FREUD_AUTO_MODELE_MIN", "FREUD_AUTO_MODELE_MAX",
           "FREUD_AUTO_MODELE_ATTENTE", "FREUD_LLM_URL")
BASE = {"FREUD_QUOTA_EXEC": "300", "FREUD_FONCTIONS": "1", "FREUD_RAPPORT2": "1", "FREUD_GARDES": "1"}
echecs = []
DEMANDES = []


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:300]))
    if not condition:
        echecs.append(nom)


def modele(pas_de, plateau):
    """Le modele du monde de ls20 (celui de test_v50), autonome : le sol lu sur le plateau de l'invite."""
    return ("```python\nimport numpy as np\nROWS = %r\nB = np.array([[int(ch, 16) for ch in r] for r in ROWS])\n"
            "PASS = (B == 3) | (B == 12) | (B == 9)\n"
            "def abstract(g):\n    g = np.asarray(g)\n    rr, cc = np.nonzero(g == 12)\n"
            "    return (int(rr.min()), int(cc.min()))\n"
            "def step(s, action, row=None, col=None):\n"
            "    dr, dc = {'UP': (-%d, 0), 'DOWN': (%d, 0), 'LEFT': (0, -%d), 'RIGHT': (0, %d)}.get(action, (0, 0))\n"
            "    r, c = s[0] + dr, s[1] + dc\n"
            "    if r < 0 or c < 0 or r + 5 > 64 or c + 5 > 64:\n        return s\n"
            "    return (r, c) if PASS[r:r + 5, c:c + 5].all() else s\n```" % (plateau, pas_de, pas_de, pas_de, pas_de))


CONSTANT = "```python\ndef abstract(g):\n    return 0\ndef step(s, action, row=None, col=None):\n    return 0\n```"


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self._json({"data": [{"id": "freud-essai"}]})

    def do_POST(self):
        corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        DEMANDES.append(corps)
        ms = corps["messages"]
        plateau = re.search(r"one row per line:\n((?:[0-9a-f]{64}\n){64})", ms[0]["content"]).group(1).split()
        if len(ms) == 1:
            ch = [modele(4, plateau), CONSTANT]
        else:
            ch = [modele(5, plateau)]
        self._json({"choices": [dict(message=dict(reasoning_content="r", content=c), finish_reason="stop")
                                for c in ch][:corps["n"]]})

    def _json(self, d):
        b = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class Script(object):
    def __init__(self, pas):
        self.pas, self.n = pas, 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, env):
    for k in OPTIONS + tuple(BASE):
        os.environ.pop(k, None)
    os.environ.update(BASE)
    os.environ.update(env)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=Script(pas), actions_max=3000, tours_max=len(pas) + 2,
                 echeance_jeu_s=1800, images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    sorties = {}
    for x in p.messages:
        if x.get("role") == "tool":
            sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    try:
        p.repl.tue()
    except Exception:
        pass
    return [sorties.get("c%d" % (i + 1), "") for i in range(len(pas))]


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d/v1" % srv.server_address[1]
AUTO = {"FREUD_ORCHESTRE": "1", "FREUD_AUTO_MODELE": "1", "FREUD_AUTO_MODELE_MIN": "3",
        "FREUD_AUTO_MODELE_ATTENTE": "20", "FREUD_LLM_URL": URL}
JOUE1 = "print(act('UP')); print(act('LEFT')); print(act('DOWN'))"
JOUE2 = "print(act('RIGHT')); print(act('UP'))"
LIT = "print(auto_model_src[:40])"
GOAL = "def goal(s):\n    return s == (45, 44)\nprint('goal written')"
JOUE3 = "print(act('DOWN')); print(act('DOWN')); print(act('LEFT'))"

print("1. FREUD_AUTO_MODELE (ls20)")
s = partie("ls20", [JOUE1, JOUE2, LIT, GOAL], AUTO)
verifie("premiere demande apres 3 transitions, invite de D1 v2 (toutes montrees)",
        len(DEMANDES) >= 1 and "Write a WORLD MODEL" in DEMANDES[0]["messages"][0]["content"]
        and "2. DOWN:" in DEMANDES[0]["messages"][0]["content"] and DEMANDES[0]["n"] == 4,
        DEMANDES[0]["messages"][0]["content"][-700:] if DEMANDES else "aucune demande")
verifie("rien d'installe (faux et constant) : pas de ligne AUTO-MODEL, SCIENCE dit « no model »",
        "AUTO-MODEL" not in s[0] and "SCIENCE: no model" in s[0], s[0][-300:])
verifie("seconde demande = correction du FAUX (invite, essai, retour detaille)",
        len(DEMANDES) == 2 and [m["role"] for m in DEMANDES[1]["messages"]] == ["user", "assistant", "user"]
        and "'UP': (-4, 0)" in DEMANDES[1]["messages"][1]["content"]
        and "your step gives" in DEMANDES[1]["messages"][2]["content"], DEMANDES[1]["messages"][2]["content"][:400]
        if len(DEMANDES) > 1 else len(DEMANDES))
verifie("modele juste installe : ligne AUTO-MODEL, SCIENCE exact sur 5/5, goal manquant",
        "AUTO-MODEL: while you played" in s[1] and "exact on 5/5 transitions" in s[1] and "goal(state): missing" in s[1],
        s[1][-500:])
verifie("auto_model_src lisible dans le REPL", "import numpy as np" in s[2], s[2][-200:])
verifie("goal ecrit par le joueur : plan trouve par la recherche", "PLAN found by search" in s[3], s[3][-300:])
verifie("deux demandes au plus pour ce niveau", len(DEMANDES) == 2, len(DEMANDES))

print("2. le modele du joueur deja exact : aucune demande")
DEMANDES.clear()
MODELE_JOUEUR = modele(5, ["%064x" % 0] * 64).replace("```python\n", "").replace("\n```", "").replace(
    "ROWS = ", "_inutile = ").replace("B = np.array([[int(ch, 16) for ch in r] for r in ROWS])",
                                      "B = np.asarray(G())") + "\nprint('ok')"
s = partie("ls20", [MODELE_JOUEUR, JOUE1, JOUE2], AUTO)
verifie("aucune demande quand le REPL a deja un modele exact", not DEMANDES and "exact on 5/5" in s[2],
        (len(DEMANDES), s[2][-200:]))

print("3. sans l'option")
DEMANDES.clear()
s = partie("ls20", [JOUE1, JOUE2, JOUE3], {"FREUD_ORCHESTRE": "1", "FREUD_LLM_URL": URL})
verifie("aucune demande, aucune ligne AUTO-MODEL", not DEMANDES and not any("AUTO-MODEL" in x for x in s),
        len(DEMANDES))

srv.shutdown()
print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
