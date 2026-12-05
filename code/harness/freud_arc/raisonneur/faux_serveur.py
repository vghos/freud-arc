# -*- coding: utf-8 -*-
"""
FAUX SERVEUR — TESTER LA PLOMBERIE SANS GPU

Un serveur HTTP minimal qui imite la route /v1/chat/completions de vLLM et rend
des plans JSON fabriques par une regle simple. Il ne joue pas bien, et ce n'est
pas son role : il prouve que l'agent lit la reponse, traduit les gestes et les
macros, compte les jetons et retombe sur l'explorateur quand il le faut.

Les reponses varient pour couvrir tous les chemins du code :
  - un plan de gestes simples, un plan avec macro, un clic sur un objet ;
  - une reponse SANS JSON (le raisonneur muet) ;
  - un raisonnement <think>...</think> suivi du JSON.

    python -m freud_arc.raisonneur.faux_serveur [--port 8000]
"""

import argparse
import json
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RNG = random.Random(7)


def plan_factice(invite):
    acts = re.findall(r"ACTION\d", invite.split("available actions:")[-1].split(chr(10))[0]) if "available actions:" in invite else []
    objets = re.findall(r"^(O\d+) ", invite, flags=re.M)
    tirage = RNG.random()
    if tirage < 0.10:
        return "I am not sure what to do."                                       # raisonneur muet
    plan = []
    if objets and "ACTION6" in acts and tirage < 0.45:
        plan.append({"macro": "click", "object": RNG.choice(objets)})
    elif tirage < 0.60:
        plan.append({"macro": "explore", "steps": 5})
    elif objets and tirage < 0.75:
        plan.append({"macro": "go_to", "object": RNG.choice(objets)})
    else:
        simples = [a for a in acts if a != "ACTION6"] or ["ACTION1"]
        plan += [{"action": RNG.choice(simples)} for _ in range(3)]
    rep = {"rules": ["test rule"], "avatar": None, "goal": "unknown", "prediction": "something moves", "plan": plan}
    return "<think>test reasoning</think>" + json.dumps(rep)


class Gestion(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        corps = json.loads(self.rfile.read(n) or b"{}")
        invite = corps.get("messages", [{}])[-1].get("content", "")
        texte = plan_factice(invite)
        rep = {"choices": [{"message": {"role": "assistant", "content": texte}}],
               "usage": {"prompt_tokens": len(invite) // 3, "completion_tokens": len(texte) // 3}}
        b = json.dumps(rep).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), Gestion).serve_forever()


if __name__ == "__main__":
    main()
