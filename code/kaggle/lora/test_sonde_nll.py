"""Test local de kaggle/lora/sonde_nll_serveur.py : modele jouet Qwen4Exp, LoRA aleatoire, faux serveur qui respecte logprob_start_len."""
import argparse
import base64
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading

import torch

R = "E:/arc-agi-3/kaggle/lora"
sys.path.insert(0, R)
import fusion_push as fp  # noqa: E402
import train_lora as TL  # noqa: E402

TL.installe_indexeur_rapide()
dev = torch.device("cpu")
d = tempfile.mkdtemp(prefix="sonde_nll_test_")
base = TL.modele_jouet(0, dtype=torch.bfloat16)
ck = os.path.join(d, "ckpt")
base.save_pretrained(ck)
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Q4  # noqa: E402
tr = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
tr.eval()
for p in tr.parameters():
    p.requires_grad_(False)
TL.injecte_lora(tr, "attn", r=4, alpha=8, min_layer=0, seed=1)
gb = torch.Generator().manual_seed(11)
with torch.no_grad():
    for n_, p in tr.named_parameters():
        if n_.endswith(".lora_B"):
            p.copy_(torch.randn(p.shape, generator=gb) * 0.3)
lora_path = os.path.join(d, "lora.safetensors")
TL.exporte_safetensors(TL.etat_lora(tr), lora_path, 4, 8)
noms_lora = [k for k in TL.etat_lora(tr) if k.endswith(".lora_A")]
print("modules LoRA :", len(noms_lora), sorted({re.sub(r"\.\d+\.", ".N.", k) for k in noms_lora}))

# donnees d'evaluation : prompt (masque 0) puis cible (masques 1 et 2)
gg = torch.Generator().manual_seed(3)
ev = os.path.join(d, "eval.jsonl")
with open(ev, "w") as f:
    for i in range(5):
        n_p, n_c = 30 + 3 * i, 12
        ids = torch.randint(10, 290, (n_p + n_c,), generator=gg).tolist()
        mask = [0] * n_p + [1] * 8 + [2] * 4
        f.write(json.dumps({"ids": ids, "mask": mask, "w": 1.0, "game": "g%d" % (i % 2), "id": "e%d" % i}) + "\n")

srv_model = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
srv_model.eval()
TL.LORA_ACTIF[0] = False
params = dict(srv_model.named_parameters())
verrou = threading.Lock()


def calc(ids):
    with verrou:
        return TL.logprobs_sequence(srv_model, ids, dev)


from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
journal = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _rep(self, code, obj=None, texte=None):
        b = (texte if texte is not None else json.dumps(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._rep(200, texte="ok")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        corps = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/flush_cache":
            return self._rep(200, texte="Cache flushed.")
        if self.path == "/update_weights_from_tensor":
            named = pickle.loads(base64.b64decode(corps["serialized_named_tensors"][0]))
            inconnus = 0
            with torch.no_grad(), verrou:
                for nom, t in named:
                    if nom in params:
                        params[nom].copy_(t.to(params[nom].dtype))
                    else:
                        inconnus += 1
            journal.append(("update", len(named), inconnus))
            return self._rep(200, {"success": True, "message": "Success"})
        if self.path == "/generate":
            ids = corps["input_ids"]
            if corps.get("return_logprob"):
                k = int(corps.get("logprob_start_len", 0))
                lp = calc(ids)
                il = [[None, ids[0], None]] + [[lp[i], ids[i + 1], None] for i in range(len(ids) - 1)]
                return self._rep(200, {"text": "", "meta_info": {"input_token_logprobs": il[k:], "completion_tokens": 1}})
            k = int(corps["sampling_params"]["max_new_tokens"])
            return self._rep(200, {"text": "x", "meta_info": {"completion_tokens": k, "spec_verify_ct": max(1, k // 2)}})
        self._rep(404, texte="?")


httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d" % httpd.server_address[1]

ov = os.path.join(d, "overlay")
fp.commande_merge(argparse.Namespace(model=ck, lora=lora_path, out=ov, round="rn", gain=1.0, exclude=None, seed=0, shard_gb=0.0001))
fin = os.path.join(d, "fusion_terminee")
open(fin, "w").write("0")
out = os.path.join(d, "out")
r = subprocess.run([sys.executable, R + "/sonde_nll_serveur.py", "--url", url, "--fusion_push", R + "/fusion_push.py", "--model", ck,
                    "--overlay", ov, "--fusion_terminee", fin, "--eval", ev, "--out", out, "--n_spec", "2", "--device", "cpu"],
                   capture_output=True, text=True, timeout=1800)
print(r.stdout[-6000:])
print(r.stderr[-3000:])
res = json.load(open(os.path.join(out, "resultats.json")))
E = res["etapes"]
print("erreurs :", res["erreurs"])
print("familles :", res.get("familles"))
print({k: round(v["nll"], 6) for k, v in E.items() if "nll" in v})
print("ecarts :", res["ecarts_par_jeton"])
assert not res["erreurs"], res["erreurs"]
assert E["base_1"]["nll"] == E["base_2"]["nll"]
assert abs(E["lora"]["nll"] - E["base_1"]["nll"]) > 1e-4
assert E["base_3"]["nll"] == E["base_1"]["nll"] and E["base_4"]["nll"] == E["base_1"]["nll"]
assert res["ecarts_par_jeton"]["temoin_gdn_vs_base_1"] > 0 and res["ecarts_par_jeton"]["temoin_attn_vs_base_1"] > 0
assert abs(E["lora_gdn"]["nll"] - E["lora"]["nll"]) > 1e-6 and abs(E["lora_attn"]["nll"] - E["lora"]["nll"]) > 1e-6
assert all(j[2] == 0 for j in journal), journal[:5]
# controle independant : NLL de la base calculee directement (meme ponderation)
tot = wt = 0.0
for l in open(ev):
    dd = json.loads(l)
    lp = TL.logprobs_sequence(base, dd["ids"], dev)
    for p in range(1, len(dd["ids"])):
        if dd["mask"][p]:
            w = (0, 0.5, 1.0, 1.0)[dd["mask"][p]]
            tot += -lp[p - 1] * w
            wt += w
print("NLL base directe %.6f contre sonde %.6f" % (tot / wt, E["base_1"]["nll"]))
assert abs(tot / wt - E["base_1"]["nll"]) < 1e-3
print("TEST SONDE NLL : TOUT PASSE")
