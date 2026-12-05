# -*- coding: utf-8 -*-
"""test_banc_debit.py (1/11, relecture n23, E142) : tests hors GPU du generateur du notebook Colab du banc de debit de F10 et de ses fonctions.

    python kaggle/colab/test_banc_debit.py

Ce que les tests etablissent (sans GPU, sans Kaggle) :
  1. le notebook se genere (20 cellules), toutes ses cellules de code compilent, le script du harnais compile ;
  2. le script du harnais : facteurs par defaut = ceux de F10 (DIFF=off, T=on, TOUR=off, LIT=off, BLANKFIX=on), fenetre du harnais parametree (116 ou 108), flux parametres, aucun chemin /kaggle non redirige ;
  3. la cellule du serveur : configuration B (26 / 28 / 134 / 0,985 / 108) puis repli F9 (24 / 26 / 124 / 0,97 / 116), memoire libre minimale 2,5 Go ;
  4. lance_reap accepte `fraction` et regle --mem-fraction-static, --max-running-requests, --cuda-graph-max-bs-decode, --max-mamba-cache-size (fonctions extraites de la vraie cellule) ;
  5. analyse_fumee_debit decide correctement sur des journaux fabriques avec le vrai _append_request_snapshot du harnais corrige ;
  6. le garde-fou du serveur de lance_harnais arrete le harnais quand le processus du serveur est mort ;
  7. les facteurs de F10 sont bien ceux que le module freud_facteurs applique (T 0,3, BLANKFIX, DIFF et TOUR eteints) : tests sur le vrai module.
"""
import ast
import glob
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
import genere_banc_debit as D  # noqa: E402
import fabrique_facteurs as FAB  # noqa: E402

ECHECS = []
TMP = tempfile.mkdtemp()


def verifie(cond, msg):
    print(("  ok  " if cond else "  ECHEC ") + msg)
    if not cond:
        ECHECS.append(msg)


def local(src):
    """Les chemins /content/kaggle du notebook deviennent des chemins du dossier temporaire (le test ne cree rien ailleurs)."""
    return src.replace("/content/kaggle", TMP.replace("\\", "/") + "/kaggle")


print("1. generation et compilation")
nb, runner = D.assemble()
cells = nb["cells"]
verifie(len(cells) == 20, "%d cellules" % len(cells))
n_code = 0
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    t = "".join(c["source"])
    if t.startswith("%%writefile"):
        if "harness-changes" in t[:60]:
            continue                                                 # le correctif est un patch git
        t = t.split("\n", 1)[1]
    try:
        compile(t, "cellule%d" % i, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        n_code += 1
    except SyntaxError as e:
        verifie(False, "la cellule %d ne compile pas : %s (ligne %s)" % (i, e.msg, e.lineno))
verifie(n_code >= 17, "%d cellules de code compilent" % n_code)

print("2. script du harnais")
verifie("/kaggle/" not in re.sub(r"/content/kaggle/", "", runner), "aucun chemin /kaggle/ non redirige dans le script")
verifie("os.environ.get('FREUD_FACTEURS_RUN', 'DIFF=off,T=on,TOUR=off,LIT=off,BLANKFIX=on')" in runner, "facteurs par defaut = ceux de F10")
verifie("(int(os.environ.get('FREUD_FENETRE_KO', '116')) + 12) * 1024" in runner and "(116+12)*1024," not in runner, "fenetre du harnais parametree (116 par defaut)")
verifie("'ARC3_MAX_ACTIVE_STREAMS': int(os.environ.get('FREUD_FLUX', '26'))" in runner, "flux actifs parametres")
verifie("bm.n_passes = _N_PASSES" in runner and "FREUD_CONCURRENCE', '50'" in runner and "asyncio.run(bm.run(" in runner, "n_passes, concurrence 50, asyncio.run")
verifie("(budget_tokens * 5) // 8" in runner, "plafond de vidange a 5/8 du budget (110 080 -> 68 800)")
budget_b, budget_a = (108 + 12) * 1024 - 12 * 1024 - 512, (116 + 12) * 1024 - 12 * 1024 - 512
verifie((budget_a, budget_b) == (118272, 110080) and min(72 * 1024, budget_b * 5 // 8) == 68800 and min(72 * 1024, budget_a * 5 // 8) == 73728, "budgets 118 272 / 110 080 ; vidanges 73 728 / 68 800")

print("3. cellule du serveur")
cs = [c for c in cells if c["cell_type"] == "code" and "14. SERVEUR DU BANC DE DEBIT" in "".join(c["source"])][0]
ts = "".join(cs["source"])
m = re.search(r"CONFIGS = (\[.*\])\n", ts)
configs = ast.literal_eval(m.group(1))
verifie(configs[0] == dict(nom="B", places=26, flux=28, mamba=134, fraction=0.985, fenetre=108), "configuration B : %s" % configs[0])
verifie(configs[1] == dict(nom="F9", places=24, flux=26, mamba=124, fraction=0.97, fenetre=116), "repli F9 : %s" % configs[1])
verifie(all(c["mamba"] == 5 * c["places"] + 4 and c["flux"] == c["places"] + 2 for c in configs), "etats = 5 x places + 4 ; flux = places + 2")
verifie("LIBRE_MIN = 2.5" in ts and "libre < LIBRE_MIN" in ts and "fraction=cf['fraction']" in ts and "FENETRE_KO = OK['fenetre']" in ts, "repli si memoire libre < 2,5 Go ; fraction et fenetre passees")
verifie("gpu_mem.csv" in ts, "echantillonnage de la memoire GPU")

print("4. lance_reap avec fraction (fonctions extraites de la vraie cellule)")
c13 = [c for c in cells if c["cell_type"] == "code" and "def lance_reap" in "".join(c["source"])][0]
t13 = "".join(c13["source"])
arbre = ast.parse(t13.split("\n", 1)[1] if t13.startswith("#") else t13)
fonctions = [n for n in arbre.body if isinstance(n, ast.FunctionDef) and n.name in ("graphes", "lance_reap")]
verifie({f.name for f in fonctions} == {"graphes", "lance_reap"}, "fonctions graphes et lance_reap trouvees")
ns = {"json": json, "BASE_ARGS": ["serve", "--mem-fraction-static", "0.97", "--max-running-requests", "16", "--cuda-graph-max-bs-decode", "16", "--cuda-graph-bs-decode", "1", "2", "4", "8", "16",
                                  "--max-total-tokens", "3000000", "--max-mamba-cache-size", "72", "--mamba-radix-cache-strategy", "extra_buffer_lazy", "--page-size", "64"], "args": None}
appels = []
ns["relance_serveur"] = lambda cfg, ajoute=(), valeurs=None: appels.append((cfg, list(ajoute), dict(valeurs or {}), list(ns["args"])))
exec(compile(ast.Module(body=fonctions, type_ignores=[]), "lance_reap", "exec"), ns)
ns["lance_reap"]("t", 416, 26, 3000000, 134, fraction=0.985)
ns["lance_reap"]("t2", 416, 24, 3000000, 124, fraction=0.97)
ns["lance_reap"]("t3", 416, 24, 3000000, 124)
v1, v2, v3 = appels[0][2], appels[1][2], appels[2][2]
verifie(v1.get("--mem-fraction-static") == "0.985" and v1["--max-running-requests"] == "26" and v1["--cuda-graph-max-bs-decode"] == "26" and v1["--max-mamba-cache-size"] == "134" and v1["--max-total-tokens"] == "3000000",
        "B : valeurs %s" % {k: v1[k] for k in ("--mem-fraction-static", "--max-running-requests", "--max-mamba-cache-size")})
verifie(v2.get("--mem-fraction-static") == "0.97" and "--mem-fraction-static" not in v3, "repli : 0,97 ; sans `fraction` le drapeau n'est pas touche")
a1 = appels[0][3]
verifie(a1[a1.index("--cuda-graph-bs-decode") + 1:a1.index("--cuda-graph-bs-decode") + 15] == ["1", "2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "22", "24", "26"], "graphes captures jusqu'a 26")
src8 = "".join(cells[9]["source"]) + "".join(cells[8]["source"]) if False else "\n".join("".join(c["source"]) for c in cells[:10])
verifie(all(f in src8 for f in ("--mem-fraction-static", "--max-running-requests", "--cuda-graph-max-bs-decode", "--max-mamba-cache-size", "--max-total-tokens")), "tous ces drapeaux existent dans les arguments du serveur du notebook")

print("5. outils du notebook : analyse_fumee_debit et garde-fou du serveur")
outils = [c for c in cells if c["cell_type"] == "code" and "5 ter. OUTILS DU BANC DE DEBIT" in "".join(c["source"])][0]
src_outils = local("".join(outils["source"]))
base_ns = {"os": os, "glob": glob, "shutil": shutil, "json": json, "re": re, "time": time, "subprocess": subprocess, "sys": sys, "RES": TMP + "/res", "RESULTATS": {}, "JOURNAL": "/nonexistent",
           "MOTIF_DECODE": re.compile(r"Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), .*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)"), "publie": lambda m: None}
ns2 = dict(base_ns)
exec(src_outils, ns2)
verifie(ns2["FLUX"] == 28 and ns2["FENETRE_KO"] == 108 and ns2["HEURES_CREDIT"] == 3.3, "FLUX 28, FENETRE_KO 108, HEURES_CREDIT 3,3")
verifie("banc_debit" in src_outils and "banc_jeux" not in src_outils.replace("BANC_JEUX", ""), "dossier de publication banc_debit")

patche = FAB.applique(open(os.path.join(RACINE, "relectures", "n22", "travail", "harnais", "tool_agent_patche.py"), encoding="utf-8").read())
fn = [n for n in ast.parse(patche).body if isinstance(n, ast.FunctionDef) and n.name == "_append_request_snapshot"][0]
nsf = {"json": json, "Path": Path, "Any": object, "__builtins__": __builtins__}
exec("from __future__ import annotations\n" + ast.get_source_segment(patche, fn), nsf)


def fabrique(tw, passes=(0, 1), n=40, temperature=0.3, tirages=None, temp_mauvaise_une_fois=False, jeux=("ar25m-aaaaaaaa", "ft09m-bbbbbbbb", "lp85m-cccccccc")):
    tirages = {"BLANKFIX": 1, "T": 1} if tirages is None else tirages
    for jeu in jeux:
        for p in passes:
            cle = "%s_p%d" % (jeu, p)
            fich = Path(tw) / ("%s_requests.jsonl" % cle)
            prompt = 6000
            for i in range(n):
                t = 0.7 if (temp_mauvaise_une_fois and i == 3) else temperature
                fr = {"cle": cle, "niveau": 1, "modes": {"T": "on", "BLANKFIX": "on"}, "tirages": tirages, "temperature": t}
                usage = {"prompt_tokens": prompt, "completion_tokens": 800, "prompt_tokens_details": {"cached_tokens": prompt if i == 0 else prompt - 100}}
                nsf["_append_request_snapshot"](fich, messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], tools=[], event="response", finish_reason="tool_calls",
                                                analysis_step=i, action=i, request_index_within_turn=1, usage=usage, freud=fr)
                prompt += 2400
    (Path(tw) / "benchmark.json").write_text(json.dumps({"game_runs": [{"started_at": "2026-11-01 12:00:00"}] * 6}))


def essaie(nom, attendu_ok, trace=False, **kw):
    with tempfile.TemporaryDirectory() as tw:
        fabrique(tw, **kw)
        jl = os.path.join(tw, "harnais_fumee.log")
        open(jl, "w").write("\n".join("FREUD_TIRAGE x niveau=1" for _ in range(8)) + ("\nTraceback (most recent call last):\n  boum\n" if trace else "\n") + "run_jeux.py : fin du mode fumee\n")
        r = ns2["analyse_fumee_debit"](tw, 0, jl)
        verifie(r["ok"] == attendu_ok, "%s : ok=%s (echecs %s ; avertissements %s)" % (nom, r["ok"], [e[:70] for e in r["echecs"]], [a[:50] for a in r["avertissements"]]))
        return r


r = essaie("facteurs de F10 bien appliques", True)
verifie(r["temperatures"] == [0.3] and r["passes_concurrentes"] is True and r["pleines"] is not None, "temperatures [0,3], passes concurrentes, paires lues (%s)" % r["pleines"])
essaie("une temperature 0,7 apparait", False, temp_mauvaise_une_fois=True)
essaie("DIFF allume par erreur", False, tirages={"BLANKFIX": 1, "T": 1, "DIFF": 1})
essaie("trace d'erreur dans le harnais", False, trace=True)
r = essaie("une seule passe (repli non bloquant)", True, passes=(0,))
verifie(r["passes_concurrentes"] is False, "passes_concurrentes = False -> repli n_passes = 1")
with tempfile.TemporaryDirectory() as tw:
    jl = os.path.join(tw, "h.log")
    open(jl, "w").write("FREUD_TIRAGE\n" * 5)
    r = ns2["analyse_fumee_debit"](tw, 0, jl)
    verifie(not r["ok"] and any("aucun journal" in e for e in r["echecs"]), "aucun journal de requetes -> echec")


class Faux:
    """Processus factice : poll() rend la valeur courante."""
    def __init__(self, retour):
        self.retour, self.pid, self.returncode = retour, 4242, None

    def poll(self):
        return self.retour


class Horloge:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class SousProcess:
    Popen = None
    PIPE = subprocess.PIPE
    STDOUT = subprocess.STDOUT


def garde_fou(serveur_mort):
    h = Horloge()
    sp = SousProcess()
    harnais = Faux(None)
    sp.Popen = lambda *a, **k: harnais
    tues = []
    nsg = dict(base_ns)
    nsg.update(time=h, subprocess=sp, serveur=Faux(1 if serveur_mort else None))
    exec(src_outils, nsg)
    nsg["signal"] = type("S", (), {"SIGTERM": 15, "SIGKILL": 9})          # SIGKILL n'existe pas sous Windows
    nsg["os"] = type("O", (), {})()
    for k in dir(os):
        if not k.startswith("__"):
            setattr(nsg["os"], k, getattr(os, k))
    nsg["os"].killpg = lambda pid, sig: (tues.append((pid, sig)), setattr(harnais, "retour", -9))[0]
    nsg["lance_harnais"].__globals__.update(nsg)
    rc, jr, tr = nsg["lance_harnais"]("banc", 3600, travail=os.path.join(TMP, "w_banc"))
    return nsg["SERVEUR_MORT"][0], tues, h.t - 1000.0


mort, tues, ecoule = garde_fou(True)
verifie(mort and tues and ecoule < 400, "serveur mort : harnais arrete apres %.0f s (3 controles consecutifs apres 180 s), signaux %s" % (ecoule, [s for _, s in tues]))
mort, tues, ecoule = garde_fou(False)
verifie((not mort) and tues and ecoule >= 3600, "serveur vivant : le garde-fou ne declenche pas ; le delai de 3600 s arrete le harnais (apres %.0f s)" % ecoule)

print("6. facteurs de F10 : le vrai module freud_facteurs")
sys.path.insert(0, os.path.join(RACINE, "kaggle", "franzen_banc"))
import freud_facteurs as FF  # noqa: E402
os.environ["FREUD_FACTEURS"] = D.FACTEURS_F10
m = FF.modes()
verifie(m == {"DIFF": "off", "T": "on", "TOUR": "off", "LIT": "off", "BLANKFIX": "on"}, "modes lus : %s" % m)
Ag = type("A", (), {})()
e = FF.etat(Ag)
e.cle, e.niveau = "ar25m-x_p0", 1
e.tirages[1] = {f: (e.modes[f] == "on") for f in FF.FACTEURS}
verifie(FF.actif(Ag, "T") and FF.actif(Ag, "BLANKFIX") and not FF.actif(Ag, "DIFF") and not FF.actif(Ag, "TOUR"), "T et BLANKFIX actifs, DIFF et TOUR eteints")
verifie(FF.temperature(Ag, 0.7) == 0.3, "temperature rendue : 0,3")
verifie(FF.snapshot(Ag)["tirages"] == {"T": 1, "BLANKFIX": 1} or FF.snapshot(Ag)["tirages"] == {"BLANKFIX": 1, "T": 1}, "tirages journalises : %s" % FF.snapshot(Ag)["tirages"])

shutil.rmtree(TMP, ignore_errors=True)
print()
print("TOUS LES TESTS PASSENT" if not ECHECS else "ECHECS : %d" % len(ECHECS))
sys.exit(1 if ECHECS else 0)
