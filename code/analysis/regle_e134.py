# -*- coding: utf-8 -*-
"""regle_e134.py (31/10) : applique les regles d'E134 aux deux candidats de l'envoi du 31/10, en une commande.

Lit la fiche de chaque bras (relectures/n20/travail/fiche_bras.py), le debit en regime sature (serveur pret + 5 min, 50 min) et les erreurs de la
memoire des niveaux. Un tirage ne departage pas : le verdict porte sur le mecanisme, la note ne sert qu'a ecarter une panne.

    python analyse/regle_e134.py
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIES = os.path.join(RACINE, "resultats_kaggle", "banc_31")


def lit(bras):
    d = os.path.join(SORTIES, "banc-" + bras)
    fiche = subprocess.run([sys.executable, os.path.join(RACINE, "relectures", "n20", "travail", "fiche_bras.py"), bras], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    x = lambda motif: float(re.search(motif, fiche).group(1))
    m = dict(score=x(r"score ([\d.]+)"), niveaux=int(x(r"niveaux (\d+)")), zero=int(x(r"jeux a zero (\d+)")), libre=x(r"libre apres les graphes ([\d.]+)"), kv=int(x(r"KV (\d+) jetons")),
             p99=x(r"p99 ([\d.]+)"), accept=x(r"acceptation MTP \(>= 18 requetes\) : ([\d.]+)"), pertes=x(r"SANS coupure \d+ \(([\d.]+) %"), recalcul=x(r"jetons recalcules ([\d.]+) M"), poids=x(r"poids charges en ([\d.]+) s"))
    resume = open(os.path.join(d, "summary.txt"), encoding="utf-8").read()
    t0 = datetime.strptime(re.search(r"started:\s+(\S+ \S+)", resume).group(1), "%Y-%m-%d %H:%M:%S")
    journal = open(os.path.join(d, "serve.log"), encoding="utf-8", errors="replace").read()
    pret = re.search(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] INFO:\s+Application startup complete", journal)
    m["pret"] = (datetime.strptime(pret.group(1), "%Y-%m-%d %H:%M:%S") - t0).total_seconds()
    ev = [(h.get("wallclock_seconds") or 0, h.get("generated_tokens") or 0) for g in json.load(open(os.path.join(d, "benchmark.json"), encoding="utf-8"))["game_runs"] for h in g["history"]]
    debut = max(m["pret"], 0) + 300
    m["sature"] = sum(t for w, t in ev if debut <= w < debut + 3000) / 3000
    noyau = open(os.path.join(d, "freud-arc-banc-%s.log" % bras), encoding="utf-8", errors="replace").read()
    m["err_mem"], m["pin"], m["traceback"] = noyau.count("SOLVED_LEVEL_MEMORY error"), noyau.count("SOLVED_LEVEL_MEMORY pinned"), noyau.count("Traceback (most recent")
    return m


def juge(m):
    r = {"libre >= 3,0 Go": m["libre"] >= 3.0, "pertes <= 1,5 %": m["pertes"] <= 1.5, "sature >= 850": m["sature"] >= 850, "acceptation >= 2,65": m["accept"] >= 2.65,
         "0 erreur de memoire": m["err_mem"] == 0 and m["pin"] > 0, "0 trace": m["traceback"] == 0, "niveaux >= 100": m["niveaux"] >= 100}
    return r


def main():
    res = {}
    for bras in ("r416n22mem", "r416n24mem"):
        if not os.path.exists(os.path.join(SORTIES, "banc-" + bras, "benchmark.json")):
            print(bras, ": pas encore la")
            continue
        m = res[bras] = lit(bras)
        r = juge(m)
        print("%s : score %.2f, niveaux %d, a zero %d | serveur pret a %+.0f s, poids %.0f s | KV %d, libre %.2f Go, p99 %.2f | accept %.2f | pertes %.1f %%, recalcul %.1f M | sature %.0f j/s | memoire : %d epinglages, %d erreurs" % (
            bras, m["score"], m["niveaux"], m["zero"], m["pret"], m["poids"], m["kv"], m["libre"], m["p99"], m["accept"], m["pertes"], m["recalcul"], m["sature"], m["pin"], m["err_mem"]))
        print("   ", " ; ".join("%s %s" % ("OK" if v else "ECHEC", k) for k, v in r.items()), "->", "PASSE" if all(r.values()) else "ne passe pas")
        m["passe"] = all(r.values())
    a, b = res.get("r416n22mem"), res.get("r416n24mem")
    if a and b:
        prefere = b["passe"] and b["p99"] <= 0.92 and b["sature"] >= 1.03 * a["sature"] and b["niveaux"] >= a["niveaux"] - 6
        print("24 places : p99 <= 0,92 %s ; sature +%.1f %% (>= +3 %%) ; niveaux %+d (>= -6)" % (b["p99"] <= 0.92, 100 * (b["sature"] / a["sature"] - 1), b["niveaux"] - a["niveaux"]))
        print("VERDICT E134 :", "r416n24mem" if prefere else "r416n22mem" if a["passe"] else "repli : r416n22ebv, puis r448n22ebv v1")


if __name__ == "__main__":
    main()
