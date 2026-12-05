#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""faux_sglang.py : FAUX serveur SGLang pour repeter la sonde GPU sur CPU (stdlib seule). Utilise par test_sonde.py ; jamais envoye sur Kaggle.

Il imite ce que la sonde lit : /health (200 apres le "chargement"), /generate (logprobs d'entree avec top-1 ; generation avec
completion_tokens / spec_verify_ct), et les lignes de journal de SGLang 0.5.19 ("Load weight end ... mem usage", "KV Cache is allocated
... #tokens", "max_total_num_tokens=", "accept len", "gen throughput") plus les lignes [elagage] quand FREUD_ELAGAGE_PLAN est defini.
Le plan se lit dans le NOM du fichier (plan_elagage_K384.json -> K=384). Les logprobs sont deterministes (fonction des jetons) ; un
serveur "elague" retranche `degrade` nats a chaque jeton et change un peu de jetons top-1. Reglages par variables d'environnement :
  FAUX_CHARGE_S    secondes avant que le serveur ecoute (defaut 0.4)
  FAUX_DEGRADE     "384:0.01,448:0.002" : ecart de NLL par jeton selon K (defaut ci-contre)
  FAUX_SANS_LIGNES 1 : le serveur elague n'ecrit aucune ligne [elagage] (le patch n'a pas agi)
  FAUX_MEURT_ELAGUE 1 : le serveur elague plante au chargement
  FAUX_LATENCE_S   secondes de latence par requete de logprobs
  FAUX_REFUSE_TOP1 1 : repond HTTP 400 aux requetes qui demandent top_logprobs_num
  FAUX_SANS_API    1 : /server_info et /get_server_info repondent 404 (le moteur n'a pas cette API) ;
                   ancien : seul l'ancien nom /get_server_info repond
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reglages_depuis_env(env):
    plan = env.get("FREUD_ELAGAGE_PLAN", "")
    m = re.search(r"K(\d+)", os.path.basename(plan))
    k = int(m.group(1)) if plan and m else 512
    deg = {int(a): float(b) for a, b in (x.split(":") for x in env.get("FAUX_DEGRADE", "384:0.01,448:0.002").split(",") if x)}
    return {"plan": plan, "K": k, "degrade": deg.get(k, 0.0) if plan else 0.0, "charge_s": float(env.get("FAUX_CHARGE_S", "0.4")),
            "sans_lignes": env.get("FAUX_SANS_LIGNES") == "1", "meurt": bool(plan) and env.get("FAUX_MEURT_ELAGUE") == "1",
            "latence_s": float(env.get("FAUX_LATENCE_S", "0")), "refuse_top1": env.get("FAUX_REFUSE_TOP1") == "1",
            "sans_api": env.get("FAUX_SANS_API", "")}


def memoire_poids_gb(k):
    """Memoire des poids de la cible : 69,85 Go pour 512 experts (journaux reels), 14,6 Go de moins pour 384 (README)."""
    return 69.85 - 14.6 * (512 - k) / 128.0


def capacite_kv(k):
    """Jetons du cache KV (803 264 pour 512 experts, journaux reels) ; la memoire rendue par l'elagage va au cache."""
    return 803264 + (512 - k) * 8800


def lignes_demarrage(r):
    """Lignes de demarrage, dans l'ORDRE d'un journal reel (Kaggle, 24/10) : poids de la cible, poids du brouillon MTP, pool Mamba,
    cache KV de la cible, `Memory pool end`, cache KV du brouillon (SANS etiquette), `Memory pool end`, max_total_num_tokens."""
    k = r["K"]
    mem, kv = memoire_poids_gb(k), capacite_kv(k)
    horodatage = "[2026-10-26 12:00:00]"
    lignes = []
    if r["plan"] and not r["sans_lignes"]:
        lignes += ["[elagage] plan charge : K=%d sur 512 experts, 48 couches, plan 0123456789abcdef (%s)" % (k, r["plan"]),
                   "[elagage] config : num_experts 512 -> %d (K=%d sur 512 experts, 48 couches)" % (k, k),
                   "[elagage] flux elague : 165888 tenseurs d'experts gardes (renumerotes), 55296 ecartes (~14.6 Go non charges), "
                   "48 routeurs tranches a %d lignes (0123456789abcdef)" % k]
    lignes += ["%s Load weight end. elapsed=%.2f s, type=Qwen4ExpForConditionalGeneration, quant=auto-round, bits=4, avail mem=%.2f GB, "
               "mem usage=%.2f GB." % (horodatage, r["charge_s"], 94.17 - mem, mem),
               "%s Load weight end. elapsed=1.00 s, type=Qwen4ExpForCausalLMMTP, quant=compressed-tensors, avail mem=20.53 GB, "
               "mem usage=3.79 GB." % horodatage,
               "%s Mamba Cache is allocated (gdn_mtp_cache_mode=none). max_mamba_cache_size: 110, conv_state size: 0.23GB, "
               "ssm_state size: 5.85GB intermediate_ssm_state_cache size: 0.00GB intermediate_conv_window_cache size: 0.09GB " % horodatage,
               "%s KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: %d, K size: %.2f GB, V size: %.2f GB" % (
                   horodatage, kv, kv * 5.7e-6, kv * 5.7e-6),
               "%s Memory pool end. avail mem=4.60 GB" % horodatage,
               "%s KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: %d, K size: 0.38 GB, V size: 0.38 GB" % (horodatage, kv // 2),
               "%s Memory pool end. avail mem=3.76 GB" % horodatage,
               "%s max_total_num_tokens=%d, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=20, "
               "context_len=139264, available_gpu_mem=3.85 GB" % (horodatage, kv)]
    return lignes


class FauxSGLang(object):
    def __init__(self, reglages, sortie=None):
        self.r = reglages
        self.sortie = sortie or (lambda *a: print(*a, flush=True))
        self.compteur = 0
        self.longueur_vue = None  # longueur d'acceptation cumulee (apparait apres la 1re generation)
        self.verrou = threading.Lock()

    def etat_api(self):
        """Corps de /server_info, au format de SGLang 0.5.19 (internal_states[0] : memory_usage, last_gen_throughput, ...)."""
        r = self.r
        k = r["K"]
        mem, kv = memoire_poids_gb(k), capacite_kv(k)
        interne = {"memory_usage": {"weight": round(mem, 3), "kvcache": round(kv * 14e-6, 3), "startup_available": 3.21,
                                    "token_capacity": kv, "token_capacity_swa": None, "graph": {"decode": 1.2, "draft": 0.4}},
                   "last_gen_throughput": 0.0, "startup_time": 12.3, "effective_max_running_requests_per_dp": 20}
        if self.longueur_vue:
            interne["avg_spec_accept_length"] = self.longueur_vue
        return {"version": "0.5.19", "max_total_num_tokens": kv, "max_req_input_len": 139000, "context_length": 139264,
                "tp_size": 1, "internal_states": [interne]}

    def generate(self, corps):
        """(code HTTP, objet JSON) pour un POST /generate."""
        r = self.r
        with self.verrou:
            self.compteur += 1
            n_req = self.compteur
        ids = corps["input_ids"]
        sp = corps.get("sampling_params", {})
        if corps.get("return_logprob"):
            if corps.get("top_logprobs_num") and r["refuse_top1"]:
                return 400, {"error": "top_logprobs_num non gere par ce faux serveur"}
            if r["latence_s"]:
                time.sleep(r["latence_s"])
            accord = 1.0 - 4 * r["degrade"] if r["plan"] else 1.0
            h, il, tops = 7, [[None, ids[0], None]], [None]
            for t in ids[1:]:
                h = (h * 31 + int(t)) % 1000003
                lp = -(0.3 + 2.0 * (h % 1000) / 1000.0) - r["degrade"] + 0.0005 * (((n_req % 3) - 1) * ((h % 7) / 7.0))
                il.append([round(lp, 6), t, None])
                tops.append([[-0.01, h % 50 if (h % 100) >= 100 * (1 - accord) else (h % 50) + 1, None]])
            meta = {"input_token_logprobs": il}
            if corps.get("top_logprobs_num"):
                meta["input_top_logprobs"] = tops
            return 200, [{"meta_info": meta}]
        n = int(sp.get("max_new_tokens", 16))
        longueur = 3.0 - 8 * r["degrade"] if r["plan"] else 3.0
        time.sleep(0.001 * n)
        if n_req % 2 == 0:
            self.sortie("[2026-10-26 12:01:00] Decode batch, #running-req: 1, #token: %d, token usage: 0.01, accept len: %.2f, "
                        "accept rate: 0.70, cuda graph: True, gen throughput (token/s): %.2f, #queue-req: 0," % (
                            len(ids), longueur, 100 + 50 * longueur))
        self.longueur_vue = round(longueur, 3)
        verifs = max(1, int(round(n / longueur)))
        proposes = verifs * 3  # speculative_num_draft_tokens - 1
        return 200, [{"meta_info": {"completion_tokens": n, "spec_verify_ct": verifs, "spec_num_proposed_drafts": proposes,
                                    "spec_num_correct_drafts": int(round(proposes * (longueur - 1) / 3.0))}}]

    def handler(self):
        faux = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _rep(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                chemin, api = self.path.split("?")[0], faux.r["sans_api"]
                if self.path.startswith("/health"):
                    self._rep(200, {"ok": True})
                elif (chemin == "/server_info" and api == "") or (chemin == "/get_server_info" and api in ("", "ancien")):
                    self._rep(200, faux.etat_api())
                else:
                    self._rep(404, {"ok": False})

            def do_POST(self):
                corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, obj = faux.generate(corps) if self.path.startswith("/generate") else (404, {})
                self._rep(code, obj)

        return H

    def lancer_thread(self, port=0):
        """Demarre le serveur dans un fil (tests de verifie_elagage) ; renvoie (serveur HTTP, url)."""
        srv = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, "http://127.0.0.1:%d" % srv.server_address[1]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    port = int(argv[0])
    r = reglages_depuis_env(os.environ)
    if r["meurt"]:
        print("Traceback (most recent call last):", flush=True)
        print("RuntimeError: faux plantage au chargement du modele elague", flush=True)
        return 1
    for l in lignes_demarrage(r)[:2 if r["plan"] and not r["sans_lignes"] else 0]:
        print(l, flush=True)  # les lignes [elagage] de configuration viennent avant la fin du chargement
    time.sleep(r["charge_s"])
    for l in lignes_demarrage(r)[2 if r["plan"] and not r["sans_lignes"] else 0:]:
        print(l, flush=True)
    faux = FauxSGLang(r)
    srv = ThreadingHTTPServer(("127.0.0.1", port), faux.handler())
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
