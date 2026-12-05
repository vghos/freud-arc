# -*- coding: utf-8 -*-
"""test_banc_jeux.py (1/11, relecture n22, phase 3) : tests du generateur du notebook Colab des jeux et de ses fonctions d'analyse, sur des journaux REELS de F8 et des journaux fabriques.

    python kaggle/colab/test_banc_jeux.py

Ce que les tests etablissent (sans GPU, sans Kaggle) :
  1. le notebook se genere, toutes ses cellules de code compilent (magics `%%writefile` retires), le script du harnais compile ;
  2. le script du harnais : chemins /kaggle -> /content/kaggle, plus de magics, serveur 8000/freud, flux parametres, facteurs surchargeables, `asyncio.run`, mode sec/fumee ;
  3. les fonctions du notebook (queue_reponse, paires_cache, compacte, analyse_fumee) lisent de VRAIS journaux de F8 (part de paires pleines ~51 %, attendue) ;
  4. analyse_fumee decide correctement sur des journaux fabriques avec le vrai _append_request_snapshot du harnais corrige : BLANKFIX allume pleine a 95 % -> ok ; a 60 % -> arret ; passes absentes -> arret ;
  5. tout ce que le notebook ecrit sous /content est coherent (aucun chemin /kaggle restant dans le script).
"""
import ast
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.join(RACINE, "kaggle", "franzen_banc"))
import genere_banc_jeux as G  # noqa: E402
import fabrique_facteurs as FAB  # noqa: E402

ECHECS = []


def verifie(cond, msg):
    print(("  ok  " if cond else "  ECHEC ") + msg)
    if not cond:
        ECHECS.append(msg)


print("1. generation et compilation")
nb, runner = G.assemble()
cells = nb["cells"]
verifie(len(cells) == 20, "%d cellules" % len(cells))
n_code = 0
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    t = "".join(c["source"])
    if t.startswith("%%writefile"):
        t = t.split("\n", 1)[1]
        if "run_jeux" in "".join(c["source"])[:60] or "harness-changes" in "".join(c["source"])[:60]:
            if "harness-changes" in "".join(c["source"])[:60]:
                continue                                             # le correctif est un patch git, pas du python
    try:
        compile(t, "cellule%d" % i, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        n_code += 1
    except SyntaxError as e:
        verifie(False, "la cellule %d ne compile pas : %s (ligne %s)" % (i, e.msg, e.lineno))
verifie(n_code >= 17, "%d cellules de code compilent" % n_code)

print("2. script du harnais")
verifie("/kaggle/" not in re.sub(r"/content/kaggle/", "", runner), "aucun chemin /kaggle/ non redirige dans le script")
verifie("!rm" not in runner and "!cp" not in runner, "plus de magics shell")
verifie("SERVED_MODEL_PORT = 8000" in runner and "SERVED_MODEL_NAME = 'freud'" in runner, "serveur local : port 8000, modele `freud`")
verifie("'ARC3_MAX_ACTIVE_STREAMS': int(os.environ.get('FREUD_FLUX', '26'))" in runner, "flux actifs parametres (FREUD_FLUX)")
verifie("os.environ.get('FREUD_FACTEURS_RUN'" in runner and "DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=on" in runner, "facteurs surchargeables, defaut du banc = DIFF/T/TOUR randomises, BLANKFIX allume, LIT eteint")
verifie("asyncio.run(bm.run(" in runner and "await bm.run" not in runner, "la partie se lance par asyncio.run")
verifie("FREUD SEC OK" in runner and "bm.n_passes = _N_PASSES" in runner and "bm.solver.concurrency = int(os.environ.get('FREUD_CONCURRENCE', '50'))" in runner, "mode sec, n_passes et concurrence parametres")
verifie("freud_facteurs.py" in runner and runner.count("_freud") >= 8, "le bloc des crochets (cellule 6 de la fabrique) est dans le script")
verifie(runner.index("# --- cellule 4") < runner.index("# --- cellule 6") < runner.index("# --- cellule 12") < runner.index("# --- cellule 18") < runner.index("# --- cellule 20") < runner.index("# --- cellule 24") < runner.index("# --- cellule 28") < runner.index("# --- cellule 30"), "ordre des cellules du banc Kaggle respecte")

print("3. fonctions d'analyse du notebook sur de VRAIS journaux de F8")
outils = [c for c in cells if c["cell_type"] == "code" and "5 ter. OUTILS DU BANC DE JEUX" in "".join(c["source"])][0]
RES = tempfile.mkdtemp()
ns = {"os": os, "glob": glob, "shutil": shutil, "json": json, "re": re, "time": time, "subprocess": subprocess, "sys": sys, "RES": RES, "RESULTATS": {}, "JOURNAL": "/nonexistent",
      "MOTIF_DECODE": re.compile(r"Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), .*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)"), "publie": lambda m: None}
exec("".join(outils["source"]), ns)
reel = os.path.join(RACINE, "resultats_kaggle", "banc_31", "banc-r416n22mem")
with tempfile.TemporaryDirectory() as tw:
    petit = sorted(glob.glob(os.path.join(reel, "*_p0_requests.jsonl")), key=os.path.getsize)[0]
    shutil.copy(petit, tw)
    t0 = time.time()
    pc = ns["paires_cache"](tw)
    n_na, p_na = pc.get("na", [0, 0])
    verifie(n_na > 30 and 0.30 < p_na / n_na < 0.75, "paires_cache sur %s : %d paires, %.0f %% pleines (attendu ~51 %% sans BLANKFIX) en %.1f s" % (os.path.basename(petit)[:12], n_na, 100 * p_na / max(n_na, 1), time.time() - t0))
    out = os.path.join(tw, "compact")
    k = ns["compacte"](tw, out)
    f = glob.glob(out + "/*.compact.jsonl.gz")[0]
    lignes = [json.loads(l) for l in gzip.open(f, "rt", encoding="utf-8")]
    verifie(len(lignes) == list(k.values())[0] and lignes and lignes[0]["p"] and lignes[0]["c"] is not None, "compacte : %d reponses, taille %.1f Mo -> %.2f Mo" % (len(lignes), os.path.getsize(petit) / 1e6, os.path.getsize(f) / 1e6))

print("4. analyse_fumee sur des journaux fabriques avec le vrai _append_request_snapshot du harnais corrige")
patche = FAB.applique(open(os.path.join(RACINE, "relectures", "n22", "travail", "harnais", "tool_agent_patche.py"), encoding="utf-8").read())
fn = [n for n in ast.parse(patche).body if isinstance(n, ast.FunctionDef) and n.name == "_append_request_snapshot"][0]
nsf = {"json": json, "Path": Path, "Any": object, "__builtins__": __builtins__}
exec("from __future__ import annotations\n" + ast.get_source_segment(patche, fn), nsf)


def fabrique_fumee(tw, taux_allume, taux_eteint, passes=(0, 1), n=60):
    import random
    rnd = random.Random(1)
    for jeu in ("ar25m-aaaaaaaa", "ft09m-bbbbbbbb", "lp85m-cccccccc"):
        for p in passes:
            cle = "%s_p%d" % (jeu, p)
            allume = (p == 0)
            fich = Path(tw) / ("%s_requests.jsonl" % cle)
            prompt = 6000
            for i in range(n):
                g = 800
                pleine = rnd.random() < (taux_allume if allume else taux_eteint)
                cached = prompt if i == 0 else (prev_p + prev_g - 40 if pleine else prev_p)
                usage = {"prompt_tokens": prompt, "completion_tokens": g, "prompt_tokens_details": {"cached_tokens": cached}}
                fr = {"cle": cle, "niveau": 1, "modes": {"BLANKFIX": "random"}, "tirages": {"BLANKFIX": int(allume), "DIFF": int(allume), "TOUR": int(allume), "T": int(allume)}, "temperature": 0.3 if allume else 0.7}
                ouv = "The code executed 1 action in the previous sequence.\nCurrent state: step 2, level 1.\n" + ("" if allume else "When calling `python`, emit exactly the tool-call format shown elsewhere.\n")
                msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": ouv}, {"role": "tool", "content": json.dumps({"tool": "python", "changes": "3 cells changed."}) if allume else "{}"}]
                nsf["_append_request_snapshot"](fich, messages=msgs, tools=[], event="response", finish_reason="tool_calls", analysis_step=i, action=i, request_index_within_turn=1, usage=usage, freud=fr)
                prev_p, prev_g = prompt, g
                prompt += 2400
    (Path(tw) / "benchmark.json").write_text(json.dumps({"game_runs": [{"started_at": "2026-11-01 12:00:00"}] * 6}))


for nom, ta, te, passes, attendu_ok in (("BLANKFIX allume a 95 %", 0.95, 0.5, (0, 1), True), ("BLANKFIX allume a 60 %", 0.60, 0.5, (0, 1), False), ("une seule passe (repli, non bloquant)", 0.95, 0.5, (0,), True)):
    with tempfile.TemporaryDirectory() as tw:
        fabrique_fumee(tw, ta, te, passes)
        jl = os.path.join(tw, "harnais_fumee.log")
        open(jl, "w").write("\n".join("FREUD_TIRAGE x niveau=1" for _ in range(8)) + "\nrun_jeux.py : fin du mode fumee\n")
        r = ns["analyse_fumee"](tw, 0, jl)
        verifie(r["ok"] == attendu_ok, "%s : ok=%s (pleines allume %s / eteint %s ; echecs %s)" % (nom, r["ok"], r["pleines_allume"], r["pleines_eteint"], [e[:60] for e in r["echecs"]]))
        if nom.startswith("une seule passe"):
            verifie(r["passes_concurrentes"] is False, "une seule passe : passes_concurrentes = False -> le banc replie sur n_passes = 1, 25 copies")
        if attendu_ok and not nom.startswith("une seule passe"):
            verifie(r["lignes_changes"] > 0 and r["ouvertures_tour"][0] > 0 and r["ouvertures_tour"][1] == 0, "DIFF : cle `changes` vue (%d) ; TOUR : phrase absente des %d ouvertures allumees, presente dans %d / %d eteintes" % (r["lignes_changes"], r["ouvertures_tour"][0], r["ouvertures_tour"][3], r["ouvertures_tour"][2]))
            verifie(r["temperatures"] == [0.3, 0.7], "temperatures 0,3 et 0,7 journalisees")

print()
print("TOUS LES TESTS PASSENT" if not ECHECS else "ECHECS : %d" % len(ECHECS))
sys.exit(1 if ECHECS else 0)
