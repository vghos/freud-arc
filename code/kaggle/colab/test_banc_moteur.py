#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_banc_moteur.py (30/10, E123) : le banc moteur execute de bout en bout, en local, contre un faux serveur HTTP.

Les cellules « outils » et « plan » du notebook genere tournent telles quelles ; sonde_effort.py et sonde_calibrage.py sont les vrais
scripts, lances comme sur Colab. Seuls sont simules : le serveur, nvidia-smi, la sonde NLL et la publication.

Verifie : (1) reglages de F7 dans la cellule du serveur ; (2) l'ordre du plan et le temoin repete ; (3) les arguments exacts de chaque
relance, drapeaux a valeur compris ; (4) les mesures client et serveur, les NLL, le calibrage ; (5) une configuration en panne n'arrete
pas les suivantes ; (6) une publication apres chaque configuration ; (7) un faux biais de distribution se voit au calibrage ;
(8) pas de nouvelle constante de chemin qui echapperait a la reecriture /kaggle -> /content/kaggle.

    python kaggle/colab/test_banc_moteur.py
"""
import glob
import json
import os
import random
import re
import shutil
import subprocess as vrai_subprocess
import sys
import tempfile
import threading
import time as vrai_temps
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ICI = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ICI, "freud-arc-colab-banc_moteur.ipynb")
SAILLANCE = os.path.join(os.path.dirname(ICI), "franzen_f7", "reap_saillance.json")
XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
         "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n")
REPONSE = "je reflechis</think>\n<tool_call>\n<function=python>\n<parameter=code>\naction('ACTION1')\n</parameter>\n</function>\n</tool_call>"


def tokenizer(dossier):
    """Un jeton par caractere : decodage exact, comme l'aller-retour que la sonde exige."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    alphabet = sorted(set(XHIGH + REPONSE + "".join(chr(c) for c in range(32, 127))))
    vocab = {c: i for i, c in enumerate(alphabet)}
    vocab["[UNK]"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tk.decoder = decoders.Fuse()
    tk.save(os.path.join(dossier, "tokenizer.json"))
    return tk


class Serveur:
    """Le faux processus : il se dit mort si la configuration doit tomber en panne."""
    pid = 4242

    def __init__(self, mort):
        self.mort = mort

    def poll(self):
        return 1 if self.mort else None

    def wait(self, timeout=None):
        return 0


def faux_http(etat, ids_reponse):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _rep(self, corps):
            b = json.dumps(corps).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._rep({"ok": True})

        def do_POST(self):
            c = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if c.get("return_logprob"):
                d = c["logprob_start_len"]
                # le biais simule : les sorties de R finissent par un jeton marque, et le modele les trouve plus surprenantes
                nll = 1.3 if c["input_ids"][-1] == etat["marque"] else 1.0
                il = [[None if i == 0 else -nll, t] for i, t in enumerate(c["input_ids"][d:])]
                self._rep({"meta_info": {"input_token_logprobs": il}, "text": ""})
                return
            with etat["verrou"]:
                with open(etat["ns"]["JOURNAL"], "a", encoding="utf-8") as f:
                    f.write("Decode batch, #running-req: %d, #full token: 1, full token usage: 0.5, mamba num: 48, mamba usage: 0.67, "
                            "accept len: %.2f, accept rate: 0.6, cuda graph: True, gen throughput (token/s): %.1f, #queue-req: 0\n"
                            % (16, etat["accept"], etat["debit"]))
            vrai_temps.sleep(0.01)
            sortie = etat["sortie"]
            n = len(sortie)
            self._rep({"text": REPONSE, "output_ids": sortie, "meta_info": {"completion_tokens": n, "spec_verify_ct": int(n / etat["accept"]),
                                                                            "finish_reason": {"type": "stop"}}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    nb = json.load(open(NB, encoding="utf-8"))
    cellules = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    serveur_f7 = next(c for c in cellules if "# 5. CELLULE 2 DE S8" in c)
    for texte in ("MAXREQ, CTX, GDN, MAMBA, LECTEURS = 16, 139264, 'none', 72, 4", "'--mem-fraction-static', '0.97'", "'extra_buffer_lazy'",
                  "'--max-total-tokens', '1600000'", "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"):
        assert texte in serveur_f7, texte
    print("1. serveur aux reglages de F7")

    outils = next(c for c in cellules if "# 5 bis. OUTILS DU BANC" in c)
    plan = next(c for c in cellules if "# 6. LE PLAN" in c)
    copie = next(c for c in cellules if "# 3 bis. POIDS SUR LE DISQUE LOCAL" in c)
    assert "/content/content" not in outils + plan + copie and "/content/modeles_banc" in copie
    tmp = tempfile.mkdtemp(prefix="test_banc_")
    racine = os.path.join(tmp, "kaggle").replace("\\", "/")
    for d in ("working", "input/x"):
        os.makedirs(os.path.join(racine, d))
    for f in ("fusion_push.py", "lora_retenue.safetensors", "eval_petit_texte.jsonl"):
        open(os.path.join(racine, "input/x", f), "w").write("x")
    dossier_tk = os.path.join(tmp, "modele")
    os.makedirs(dossier_tk)
    tk = tokenizer(dossier_tk)
    with open(os.path.join(racine, "input/x", "eval_texte.jsonl"), "w", encoding="utf-8") as f:
        for i in range(100):
            invite = tk.encode(XHIGH + "partie %d" % i, add_special_tokens=False).ids
            reference = tk.encode(REPONSE, add_special_tokens=False).ids
            f.write(json.dumps({"ids": invite + reference, "n_prompt": len(invite)}) + "\n")
    ids_reponse = tk.encode(REPONSE, add_special_tokens=False).ids

    marque = tk.encode("Z", add_special_tokens=False).ids[0]
    etat = dict(verrou=threading.Lock(), accept=2.6, debit=1000.0, marque=marque, sortie=ids_reponse, ns=None)
    srv = faux_http(etat, ids_reponse)
    url = "http://127.0.0.1:%d" % srv.server_address[1]
    relances, publications = [], []

    def popen(a, env=None, stdout=None, stderr=None, start_new_session=None):
        relances.append(list(a))
        texte = " ".join(a)
        rejet = "--speculative-use-rejection-sampling" in a
        etat.update(accept=3.1 if rejet else 2.6, debit=1200.0 if rejet else 1000.0, sortie=ids_reponse + [marque] if rejet else ids_reponse)
        etat["nll"] = 0.70 if (etat.get("casse_384") and '"num_experts": 384' in texte) or (etat.get("casse_416") and '"num_experts": 416' in texte) else 0.63
        stdout.write("max_total_num_tokens=1550000, x\nCapture end, avail mem=3.60 GB\n")
        if rejet:
            stdout.write("Rejection sampling is enabled for speculative decoding\n")
        stdout.flush()
        return Serveur('"num_experts_per_tok": 6' in texte)

    def run(cmd, **k):
        cmd = [str(c) for c in cmd]
        if cmd[0] == "nvidia-smi":
            sortie = "500" if "memory.used" == cmd[1].split("=")[1] else "99, 90000, 400.0, 2000, 14000, 70"
            return types.SimpleNamespace(stdout=sortie, stderr="", returncode=0)
        if any("sonde_nll_serveur" in c for c in cmd):
            out = cmd[cmd.index("--out") + 1]
            e = dict(nll=etat.get("nll", 0.63), nll_reflexion=0.82, nll_appels=0.31, n_cibles=63488)
            json.dump({"etapes": {"base_1": e, "base_2": e, "spec_base": {}}}, open(out + "/resultats.json", "w"))
            return types.SimpleNamespace(stdout="", stderr="", returncode=0)
        return vrai_subprocess.run(cmd, **k)

    faux_sub = types.SimpleNamespace(run=run, Popen=popen, PIPE=vrai_subprocess.PIPE, STDOUT=vrai_subprocess.STDOUT)
    faux_temps = types.SimpleNamespace(time=vrai_temps.time, sleep=lambda s: vrai_temps.sleep(min(s, 0.2)))
    journal = os.path.join(racine, "working", "serveur.log").replace("\\", "/")
    open(journal, "w").write("max_total_num_tokens=1550000\nCapture end, avail mem=3.60 GB\n")
    base = ["sglang", "serve", "--model-path", "m", "--mem-fraction-static", "0.97", "--weight-loader-drop-cache-after-load", "--gdn-mtp-cache-mode",
            "none", "--speculative-num-steps", "3", "--speculative-num-draft-tokens", "4", "--speculative-token-map", "carte.pt", "--port", "8000"]
    ns = dict(os=os, sys=sys, glob=glob, json=json, time=faux_temps, shutil=shutil, subprocess=faux_sub, urllib=urllib, NL="\n",
              signal=types.SimpleNamespace(SIGTERM=15, SIGKILL=9), env={}, PY=sys.executable, MODELE=dossier_tk, args=base,
              serveur=Serveur(False), JOURNAL=journal, RES=os.path.join(racine, "working", "res"), NOM_SEANCE="essai",
              DEBUT_SEANCE=vrai_temps.time(), publie=publications.append)
    etat["ns"] = ns

    def adapte(c):
        return c.replace("/content/kaggle", racine).replace("http://127.0.0.1:8000", url)

    exec(compile(adapte(outils), "outils", "exec"), ns)
    exec(compile(adapte(plan), "plan", "exec"), ns)
    R = ns["RESULTATS"]
    assert list(R) == ["A", "R", "A2", "K8", "K6", "M", "S2", "G"], list(R)
    print("2. plan execute dans l'ordre, temoin repete apres le levier principal")

    par_cfg = dict(zip(["R", "A2", "K8", "K6", "M", "S2", "G"], relances))
    sans_chargement = [a for a in base if a != "--weight-loader-drop-cache-after-load"]
    assert par_cfg["A2"] == sans_chargement
    assert "--speculative-token-map" not in par_cfg["R"] and "carte.pt" not in par_cfg["R"] and "--speculative-use-rejection-sampling" in par_cfg["R"]
    assert par_cfg["M"] == [a for a in sans_chargement if a not in ("--speculative-token-map", "carte.pt")]
    assert par_cfg["K8"][:len(sans_chargement)] == sans_chargement and json.loads(par_cfg["K8"][par_cfg["K8"].index("--json-model-override-args") + 1]) == {
        "text_config": {"num_experts_per_tok": 8}} and par_cfg["K8"][par_cfg["K8"].index("--speculative-draft-model-override-args") + 1] == "{}"
    s2 = par_cfg["S2"]
    assert s2[s2.index("--speculative-num-steps") + 1] == "2" and s2[s2.index("--speculative-num-draft-tokens") + 1] == "3"
    assert par_cfg["G"][par_cfg["G"].index("--gdn-mtp-cache-mode") + 1] == "full"
    print("3. arguments exacts de chaque relance")

    m = R["A"]["mesures"]["t07"]
    assert set(R["A"]["mesures"]) == {"t07", "t03", "seul"} and m["n"] == 200 and m["serveur_pleines"] > 0 and m["serveur_debit"] == 1000.0
    assert m["acceptation_mtp"] and m["debit_client"] > 0 and m["serveur_accept"] == 2.6 and R["R"]["mesures"]["t07"]["serveur_accept"] == 3.1
    assert R["R"]["demarrage"]["rejet"] and not R["A"]["demarrage"]["rejet"] and R["A"]["nll"]["base_1"]["nll_appels"] == 0.31
    assert R["A"]["mesures"]["seul"]["serveur_lignes"] >= 1 and os.path.exists(racine + "/working/banc_moteur/sorties_A.jsonl")
    print("4. mesures client et serveur, NLL et sorties enregistrees")

    assert "panne" in R["K6"] and not R["K6"]["mesures"] and R["M"]["mesures"]["t07"]["n"] == 200
    assert len(publications) == len(R)
    print("5. K6 en panne : notee, M et la suite tournent ; 6. une publication par configuration (%d)" % len(publications))

    a2, r = R["A2"]["calibrage_A"], R["R"]["calibrage_A"]
    assert a2["paires"] == 60 and r["paires"] == 60
    assert a2["ecart_apparie"] == 0 and 0.2 < r["ecart_apparie"] < 0.4 and r["ecart_relatif"] > 0.2, (a2, r)
    print("7. calibrage : A contre A2 %+.4f, A contre R %+.4f sur %d paires : le biais simule est detecte" % (a2["ecart_apparie"], r["ecart_apparie"], r["paires"]))

    # 8. le plan 2 (E124), dans la meme session : memes outils, arguments propres, machine rendue a la fin
    site = os.path.join(racine, "venv", "lib", "python3.12", "site-packages", "sglang", "srt", "models")
    os.makedirs(site)
    espace_g = {}
    exec(open(os.path.join(ICI, "cellule_plan2.py"), encoding="utf-8").read().split("_ple = sorted")[0], espace_g)
    open(os.path.join(site, "qwen4_exp.py"), "w", encoding="utf-8").write("avant\n" + espace_g["PLE_VIEUX"] + "apres\n")
    rendu = []
    colab = types.ModuleType("google.colab")
    colab.runtime = types.SimpleNamespace(unassign=lambda: rendu.append(1))
    sys.modules.update({"google": types.ModuleType("google"), "google.colab": colab})
    from pathlib import Path
    relances.clear()
    publications.clear()
    base2 = ["sglang", "serve", "--max-running-requests", "16", "--cuda-graph-max-bs-decode", "16", "--cuda-graph-bs-decode", "1", "2", "4", "6", "8", "10", "12",
             "14", "16", "--mamba-ssm-dtype", "bfloat16", "--max-mamba-cache-size", "72", "--mem-fraction-static", "0.97", "--max-total-tokens", "1600000", "--gdn-mtp-cache-mode", "none",
             "--speculative-num-steps", "3", "--speculative-num-draft-tokens", "4", "--speculative-token-map", "carte.pt"]
    ns.update(args=base2, VENV=os.path.join(racine, "venv"), Path=Path)
    exec(compile(open(os.path.join(ICI, "cellule_plan2.py"), encoding="utf-8").read().replace("http://127.0.0.1:8000", url).replace("/content/kaggle", racine), "plan2", "exec"), ns)
    corrige = open(os.path.join(site, "qwen4_exp.py"), encoding="utf-8").read()
    assert espace_g["PLE_NEUF"] in corrige and espace_g["PLE_VIEUX"] not in corrige
    assert all(k in R for k in ("P", "S20", "S24", "G", "S2")), list(R)
    assert not R["P"].get("panne") and R["P"]["nll"] and len(publications) == 5 and rendu == [1], (R["P"], publications, rendu)
    assert "R" in R and R["G"].get("mesures") and len(relances) == 5
    s24 = relances[2]
    i = s24.index("--cuda-graph-bs-decode") + 1
    assert s24[i:i + 13] == [str(x) for x in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24)] and s24[i + 13] == "--mamba-ssm-dtype"
    assert s24[s24.index("--max-running-requests") + 1] == "24" and s24[s24.index("--mem-fraction-static") + 1] == "0.98"
    assert s24[s24.index("--max-total-tokens") + 1] == "1800000" and relances[0] == base2
    print("8. plan 2 : correctif applique, liste de capture jusqu'a 24, arguments propres entre deux relances, machine rendue")

    # 9. le plan 3 (E125), apres le plan 2 ou seul : filtre REAP applique une fois, surcharges exactes, manifeste controle
    espace_r = {}
    plan3 = open(os.path.join(ICI, "cellule_plan3.py"), encoding="utf-8").read()
    exec(plan3[plan3.index("BOUCLE_VIEUX = "):plan3.index("_moteur = sorted")], espace_r)
    fichier = os.path.join(site, "qwen4_exp.py")
    open(fichier, "a", encoding="utf-8").write(espace_r["BOUCLE_VIEUX"])
    couche = os.path.join(os.path.dirname(site), "layers", "moe", "fused_moe_triton", "layer.py")
    os.makedirs(os.path.dirname(couche))
    open(couche, "w", encoding="utf-8").write("avant\n" + espace_r["COUCHE_VIEUX"] + "apres\n")
    url_reap = re.search(r"REAP_URL = '([^']+)'", plan3).group(1)
    relances.clear()
    publications.clear()
    rendu.clear()
    faux_url = types.SimpleNamespace(urlopen=lambda u, timeout=None: types.SimpleNamespace(read=lambda: open(SAILLANCE, "rb").read()))
    sys.modules["urllib.request"].urlopen, ancien = faux_url.urlopen, sys.modules["urllib.request"].urlopen
    try:
        exec(compile(plan3.replace("/content/kaggle", racine), "plan3", "exec"), ns)
    finally:
        sys.modules["urllib.request"].urlopen = ancien
    corrige = open(fichier, encoding="utf-8").read()
    assert corrige.count("def _freud_reap_filtre") == 1 and espace_r["BOUCLE_VIEUX"] not in corrige
    assert open(couche, encoding="utf-8").read().count("FREUD-ARC E125") == 1
    assert url_reap.startswith("https://huggingface.co/sh0wie/") and rendu == [1] and len(publications) == 5 and len(relances) == 5, (
        url_reap, rendu, publications, len(relances), {k: v.get("panne") for k, v in R.items() if k.startswith("H")})
    cfgs = dict(zip(["H448", "H448N28", "H384", "H384N40", "H320"], relances))
    a = cfgs["H384N40"]
    assert json.loads(a[a.index("--json-model-override-args") + 1]) == {"text_config": {"num_experts": 384}}
    assert a[a.index("--speculative-draft-model-override-args") + 1] == "{}" and a[a.index("--max-running-requests") + 1] == "40"
    assert a[a.index("--max-total-tokens") + 1] == "3600000" and a[a.index("--max-mamba-cache-size") + 1] == "132"
    assert a[a.index("--cuda-graph-bs-decode") + 1:a.index("--mamba-ssm-dtype")][-1] == "40"
    assert ns["env"]["FREUD_REAP_MANIFESTE"].endswith("reap_saillance.json") and R["H320"]["nll"] and R["H448N28"]["mesures"]["t07"]["n"] == 300
    # relance du plan 3 dans la meme session : pas de double application
    print("9. plan 3 : filtre applique une fois, K et places dans les arguments, manifeste verifie par empreinte, machine rendue")

    # 10. le notebook du banc REAP (31/10) : A puis le plan 3 ; une NLL ratee a K = 384 arrete K = 384 et plus bas, publication par configuration
    cellules_r = ["".join(c["source"]) for c in json.load(open(NB.replace("banc_moteur", "banc_reap"), encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert sum("# 5. CELLULE 2 DE S8" in c for c in cellules_r) == 1 and next(c for c in cellules_r if "# 5 bis. OUTILS DU BANC" in c).count("banc_moteur") == 0
    plan_a = next(c for c in cellules_r if "# 6. LE PLAN" in c)
    plan_h = next(c for c in cellules_r if "# PLAN 3 DU BANC MOTEUR" in c)
    ns.update(args=list(base2))
    etat["casse_384"] = True
    ns.pop("BASE_ARGS", None)
    relances.clear()
    publications.clear()
    rendu.clear()
    exec(compile(adapte(next(c for c in cellules_r if "# 5 bis. OUTILS DU BANC" in c)), "outils_r", "exec"), ns)
    exec(compile(adapte(plan_a), "plan_a", "exec"), ns)
    sys.modules["urllib.request"].urlopen, ancien = faux_url.urlopen, sys.modules["urllib.request"].urlopen
    try:
        exec(compile(plan_h.replace("/content/kaggle", racine), "plan_h", "exec"), ns)
    finally:
        sys.modules["urllib.request"].urlopen = ancien
    R = ns["RESULTATS"]
    assert list(R) == ["A", "H448", "H448N28", "H384", "H384N40", "H320"], list(R)
    assert R["H448"]["mesures"] and R["H448"]["calibrage_A"]["paires"] == 60 and R["H384"]["nll"] and not R["H384N40"]["mesures"], R["H384N40"]
    assert "saute" in R["H384N40"] and "saute" in R["H320"] and len(relances) == 3 and rendu == [1] and len(publications) == 4, (len(relances), rendu, publications)
    print("10. banc REAP : A, puis K = 448 et 384 ; NLL ratee a 384 : 384 N40 et 320 sautes, machine rendue")

    # 11. le banc du saut (E133) : la base sans saut de verrou, extra_buffer, profondeur 2 ; une NLL ratee a 416 saute les 416 suivants, pas B448S2
    cellules_s = ["".join(c["source"]) for c in json.load(open(NB.replace("banc_moteur", "banc_saut"), encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    plan_a = next(c for c in cellules_s if "# 6. LE PLAN" in c)
    plan_s = next(c for c in cellules_s if "# BANC DU SAUT" in c)
    assert "'--mamba-radix-cache-strategy'" in next(c for c in cellules_s if "# 5. CELLULE 2 DE S8" in c), "le drapeau de strategie doit exister dans le vrai notebook"
    ns.update(args=list(base2) + ["--mamba-radix-cache-strategy", "extra_buffer_lazy", "--speculative-num-steps", "3", "--speculative-num-draft-tokens", "4"])
    ns.pop("BASE_ARGS", None)
    ns["env"]["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] = "true"
    etat["casse_384"] = False
    etat["casse_416"] = True
    relances.clear()
    publications.clear()
    rendu.clear()
    exec(compile(adapte(next(c for c in cellules_s if "# 5 bis. OUTILS DU BANC" in c)), "outils_s", "exec"), ns)
    exec(compile(adapte(plan_a), "plan_a_s", "exec"), ns)
    sys.modules["urllib.request"].urlopen, ancien = faux_url.urlopen, sys.modules["urllib.request"].urlopen
    try:
        exec(compile(plan_s.replace("/content/kaggle", racine), "plan_s", "exec"), ns)
    finally:
        sys.modules["urllib.request"].urlopen = ancien
    R = ns["RESULTATS"]
    assert list(R) == ["A", "B448", "B416", "B416M152", "B448S2", "B416N26"], list(R)
    assert "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK" not in ns["env"], "le saut de verrou doit etre retire"
    assert "saute" in R["B416M152"] and "saute" in R["B416N26"] and R["B448S2"]["mesures"], (R["B416M152"], R["B448S2"])
    assert R["B448"]["mesures"]["t03"]["n"] and R["B416"]["nll"] and rendu == [1], (R["B448"]["mesures"].keys(), rendu)
    assert len(publications) == 6 and len(relances) == 3, (publications, len(relances))
    b448, b416, s2 = relances
    for a in (b448, b416, s2):
        assert a[a.index("--mamba-radix-cache-strategy") + 1] == "extra_buffer" and a[a.index("--max-running-requests") + 1] == "22"
        assert a[a.index("--max-mamba-cache-size") + 1] == "116" and a[a.index("--cuda-graph-bs-decode") + 1:a.index("--mamba-ssm-dtype")][-1] == "22"
    assert json.loads(b416[b416.index("--json-model-override-args") + 1]) == {"text_config": {"num_experts": 416}} and b416[b416.index("--max-total-tokens") + 1] == "3000000"
    assert s2[s2.index("--speculative-num-steps") + 1] == "2" and s2[s2.index("--speculative-num-draft-tokens") + 1] == "3"
    assert b448[b448.index("--speculative-num-steps") + 1] == "3", "la base garde la profondeur 3"
    print("11. banc du saut : sans saut de verrou, extra_buffer, 22 places, profondeur 2 ; NLL ratee a 416 : les 416 sautent, B448S2 part, tout est publie, machine rendue")
    shutil.rmtree(tmp, ignore_errors=True)
    srv.shutdown()
    print("TEST BANC MOTEUR : PASSE")


if __name__ == "__main__":
    random.seed(1)
    main()
