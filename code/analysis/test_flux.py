# -*- coding: utf-8 -*-
"""TEST v4.39, FREUD_FLUX (relecture n° 9 : coupe-boucle en flux), sans GPU.

1. Le detecteur boucle() : vrai sur un paragraphe repete ; FAUX (ou presque jamais) sur les reflexions reelles de l74.
2. Le client contre un faux serveur au format de flux d'OpenAI (celui de SGLang) :
   - flux normal : reflexion, appel d'outil en trois morceaux, fin « tool_calls », usage ;
   - flux qui boucle : le client coupe (fin « boucle ») en quelques secondes, et le serveur voit le client partir ;
   - flux illisible : repli sur la meme requete sans flux.
3. Le harnais : une reflexion qui boucle est coupee, puis une reponse forcee (sans reflexion, message LOOP) est
   demandee et son appel d'outil joue.

    python analyse/test_flux.py
"""
import glob
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from freud_arc.raisonneur.client import Raisonneur, boucle      # noqa: E402

echecs = []


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


print("1. LE DETECTEUR")
para = "What if the funnel at R3 is a pipe that drips the color of the slot above it into the box below? "
verifie("un paragraphe repete est une boucle", boucle("Let me think. " + para * 40))
n = vrais = 0
for f in glob.glob(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal", "*.jsonl")):
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        r = x.get("raisonnement") or ""
        if len(r) >= 1500:
            n += 1
            vrais += boucle(r)
verifie("reflexions reelles de l74 (3 000 premiers caracteres) : moins de 1 % jugees en boucle", n and vrais < 0.01 * n,
        "%d sur %d" % (vrais, n))

# ------------------------------------------------------------------ le faux serveur
ETAT = {"modes": [], "departs": 0, "requetes": []}


class Faux(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _ecrit(self, d):
        self.wfile.write(("data: %s\n\n" % json.dumps(d)).encode())
        self.wfile.flush()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ETAT["requetes"].append(req)
        mode = ETAT["modes"].pop(0) if ETAT["modes"] else "normal"
        appel = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "python", "arguments": ""}}
        code = json.dumps({"code": "print('bonjour du flux')"})
        if not req.get("stream"):
            corps = json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
                "content": "", "reasoning_content": "court", "tool_calls": [{"id": "call_9", "type": "function",
                "function": {"name": "python", "arguments": code}}]}}], "usage": {"prompt_tokens": 10,
                "completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if mode == "casse":
                self.wfile.write(b"data: {pas du json\n\n")
                self.wfile.flush()
                return
            if mode == "boucle":
                for i in range(20000):
                    self._ecrit({"choices": [{"index": 0, "delta": {"reasoning_content": para}}]})
                    time.sleep(0.002)
                return
            for mot in ["Let me ", "look at ", "the board ", "and act."]:
                self._ecrit({"choices": [{"index": 0, "delta": {"reasoning_content": mot}}]})
            self._ecrit({"choices": [{"index": 0, "delta": {"tool_calls": [appel]}}]})
            for part in (code[:10], code[10:25], code[25:]):
                self._ecrit({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": part}}]}}]})
            self._ecrit({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
            self._ecrit({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                                  "prompt_tokens_details": {"cached_tokens": 80}}})
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            ETAT["departs"] += 1


serveur = ThreadingHTTPServer(("127.0.0.1", 18771), Faux)
threading.Thread(target=serveur.serve_forever, daemon=True).start()
os.environ["FREUD_FLUX"] = "1"
r_ = Raisonneur(url="http://127.0.0.1:18771/v1", echeance_s=60)
outil = [{"type": "function", "function": {"name": "python", "parameters": {}}}]

print("2. LE CLIENT EN FLUX")
ETAT["modes"] = ["normal"]
r = r_.message([{"role": "user", "content": "go"}], outils=outil, max_jetons=1000)
verifie("flux normal : appel d'outil recolle, fin tool_calls, usage", r and r["fin"] == "tool_calls" and
        r["appels"][0]["function"]["arguments"] == json.dumps({"code": "print('bonjour du flux')"}) and
        r["raisonnement"] == "Let me look at the board and act." and r["usage"]["prompt_tokens"] == 100, r)
ETAT["modes"] = ["boucle"]
t0 = time.time()
r = r_.message([{"role": "user", "content": "go"}], outils=outil, max_jetons=1000)
duree = time.time() - t0
time.sleep(0.5)
verifie("flux qui boucle : coupe (fin boucle) en moins de 10 s", r and r["fin"] == "boucle" and duree < 10,
        (r and r["fin"], round(duree, 2)))
verifie("le serveur voit le client partir (generation abandonnee)", ETAT["departs"] >= 1, ETAT["departs"])
ETAT["modes"] = ["casse"]
r = r_.message([{"role": "user", "content": "go"}], outils=outil, max_jetons=1000)
verifie("flux illisible : repli sans flux, reponse valide", r and r["appels"] and getattr(r_, "replis_flux", 0) == 1,
        (r and r.get("fin"), getattr(r_, "replis_flux", 0)))

print("3. LE HARNAIS")
from rejoue_journal import arcade                                # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                   # noqa: E402
ETAT["modes"] = ["boucle", "normal"]
ETAT["requetes"] = []
r_ = Raisonneur(url="http://127.0.0.1:18771/v1", echeance_s=60)
p = PartieV4(arcade().make("ls20"), "ls20", raisonneur=r_, actions_max=3000, tours_max=1, echeance_jeu_s=300,
             images=False, noms=True, pensee=1, contexte_max=65536, epoques=True)
p.joue()
sorties = [x["content"] for x in p.messages if x.get("role") == "tool"]
p.repl.tue()
forcee = ETAT["requetes"][1] if len(ETAT["requetes"]) > 1 else {}
verifie("apres la boucle : une reponse forcee, sans reflexion, avec le message LOOP",
        forcee and not forcee.get("stream") and (forcee.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        and "LOOP:" in json.dumps(forcee.get("messages", [])[-1:]), [k for k in forcee][:6])
verifie("son appel d'outil est joue", sorties and "bonjour du flux" in sorties[0], sorties[:1])
verifie("la boucle est comptee", getattr(p, "boucles", 0) == 1, getattr(p, "boucles", 0))
serveur.shutdown()

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
