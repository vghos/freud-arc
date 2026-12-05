# -*- coding: utf-8 -*-
"""BANC DU 31/10 (E120) : F7 contre F5, puis la memoire et la temperature contre F7, et decisions selon les regles ecrites avant.

Lit resultats_kaggle/banc_31/banc-<bras>/ (benchmark.json, serve.log, artifacts/*_events.jsonl). Chaque famille de bras (nom sans
le suffixe -b) est moyennee ; le debit vient de `gen throughput` en charge, les tours des evenements d'analyse.

    python analyse/compare_banc.py [--racine <dossier>]
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "kaggle", "franzen_f7"))
from controles import DECODE                                                          # noqa: E402

REGLES = {"temoin": ("f5", lambda v: v("niveaux") >= 0.95, "F7 contre F5 : niveaux >= -5 %"),
          "mem": ("r448n22ebv", lambda v: v("niveaux") >= 0.95, "memoire contre la base : niveaux >= -5 % (E131)"),
          "eb": ("f5", lambda v: v("niveaux") >= 0.95, "extra_buffer contre F5 : niveaux >= -5 % (E129)"),
          "r416n22mem": ("r416n22ebv", lambda v: v("niveaux") >= 0.95, "416 experts et memoire contre 416 experts : niveaux >= -5 %, puis regles de mecanisme (E134)"),
          "r416n24mem": ("r416n22mem", lambda v: v("tours") >= 1.03 and v("niveaux") >= 0.95, "24 places contre 22 : tours >= +3 %, niveaux >= -5 %, puis regles de mecanisme (E134)"),
          "r416n22mem-d72e": ("r416n22mem", lambda v: v("niveaux") >= 1.0, "vidange 72 k et economie du texte : regle d'E137, analyse/regle_e137.py"),
          "r416n24mem-d72e": ("r416n24mem", lambda v: v("niveaux") >= 1.0, "vidange 72 k et economie du texte : regle d'E137, analyse/regle_e137.py"),
          "r416n22ebv": ("r448n22ebv", lambda v: v("tours") >= 1.05 and v("niveaux") >= 0.95, "416 experts contre 448 : tours >= +5 %, niveaux >= -5 %, puis NLL Colab (E131)"),
          "ebv": ("f5", lambda v: v("niveaux") >= 1.05, "extra_buffer sans saut de verrou contre F5 : niveaux >= +5 % (E130)"),
          "r448n22ebv": ("ebv", lambda v: v("tours") >= 1.1 and v("niveaux") >= 1.05, "448 experts, 22 places contre ebv : tours >= +10 %, niveaux >= +5 % (E130)"),
          "r448n28eb": ("eb", lambda v: v("tours") >= 1.2 and v("niveaux") >= 1.05, "448 experts, 28 places contre eb : tours >= +20 %, niveaux >= +5 % (E129)"),
          "tp": ("r448n22ebv", lambda v: v("debit") >= 1.05 and v("niveaux") >= 0.95, "temperature contre la base : debit >= +5 %, niveaux >= -5 % (E131)"),
          "k8": ("temoin", lambda v: v("debit") >= 1.05 and v("niveaux") >= 0.95, "8 experts contre F7 : debit >= +5 %, niveaux >= -5 % (E122)"),
          "k6": ("temoin", lambda v: v("debit") >= 1.05 and v("niveaux") >= 0.95, "6 experts contre F7 : debit >= +5 %, niveaux >= -5 % (E122)"),
          "pin": ("r448n22ebv", lambda v: v("niveaux") >= 0.95, "debut de niveau garde contre la base : niveaux >= -5 %, 0 panne (E122)")}
ANALYSE = re.compile(r'"type":\s*"analysis"')


def mesure(d):
    b = json.load(open(os.path.join(d, "benchmark.json"), encoding="utf-8"))["game_runs"]
    r = dict(score=statistics.mean(g["final_score"] for g in b), niveaux=sum(g["levels_completed"] for g in b), parties=len(b),
             gagnes=sum(g["levels_completed"] >= len(g["base_actions_per_level"]) for g in b),
             zero=sum(g["levels_completed"] == 0 for g in b), actions=sum(sum(g["actions_per_level"]) for g in b))
    journal = os.path.join(d, "serve.log")
    if os.path.exists(journal):
        lignes = DECODE.findall(open(journal, encoding="utf-8", errors="replace").read())
        charge = [(float(e), float(f)) for a, _, _, e, f, _ in lignes if int(a) >= 8]
        if charge:
            r.update(accept=statistics.mean(x[0] for x in charge), debit=statistics.mean(x[1] for x in charge))
    tours = 0
    for f in glob.glob(os.path.join(d, "artifacts", "*_events.jsonl")):
        tours += sum(1 for l in open(f, encoding="utf-8") if ANALYSE.search(l))
    r["tours"] = tours
    return r


def famille(nom):
    return nom[:-2] if nom.endswith("-b") else nom


def rapport(res, f, ref, cle):
    a = [m[cle] for n, m in res.items() if famille(n) == f and cle in m]
    b = [m[cle] for n, m in res.items() if famille(n) == ref and cle in m]
    return (statistics.mean(a) / statistics.mean(b)) if a and b and statistics.mean(b) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=os.path.join(RACINE, "resultats_kaggle", "banc_31"))
    a = ap.parse_args()
    res = {}
    for d in sorted(glob.glob(os.path.join(a.racine, "banc-*"))):
        if os.path.exists(os.path.join(d, "benchmark.json")):
            res[os.path.basename(d).replace("banc-", "", 1)] = mesure(d)
    print("%-10s %7s %8s %7s %6s %7s %7s %8s %7s" % ("bras", "score", "niveaux", "gagnes", "a 0", "actions", "tours", "debit", "accept"))
    for n, m in res.items():
        print("%-10s %7.2f %8d %7d %6d %7d %7d %8.0f %7.3f" % (n, m["score"], m["niveaux"], m["gagnes"], m["zero"], m["actions"], m["tours"],
                                                                 m.get("debit", 0), m.get("accept", 0)))
    print("\ncomparaisons (moyennes par famille ; un ecart de moins de 10 % sur 2 tirages est du bruit) :")
    for f, (ref, regle, texte) in REGLES.items():
        def v(cle, f=f, ref=ref):
            return rapport(res, f, ref, cle) or 0.0
        if v("niveaux") == 0.0:
            print("  %-7s pas encore de mesure" % f)
            continue
        print("  %-7s contre %-7s score x%.3f, niveaux x%.3f, tours x%.3f, debit x%.3f, acceptation x%.3f -> %s (%s)"
              % (f, ref, v("score"), v("niveaux"), v("tours"), v("debit"), v("accept"), "ADOPTE" if regle(v) else "ecarte", texte))


if __name__ == "__main__":
    main()
