# Debit reel en regime sature (tant que les flux sont pleins, comme au concours avec 110 jeux) et jetons par jeu attendus au concours.
import json, re, statistics, sys
sys.stdout.reconfigure(encoding="utf-8")
R = "E:/arc-agi-3/resultats_kaggle/banc_31/banc-"
BRAS = ["f5", "r448n22ebv", "mem", "r416n22ebv"]
from datetime import datetime
for b in BRAS:
    rr = json.load(open(R + b + "/benchmark.json", encoding="utf-8"))["game_runs"]
    ev = []
    for g in rr:
        for h in g["history"]:
            ev.append((h.get("wallclock_seconds") or 0, h.get("generated_tokens") or 0))
    ev.sort()
    tot = sum(e[1] for e in ev)
    tmax = ev[-1][0]
    # horloge du serveur : debut des parties et serveur pret
    s = open(R + b + "/summary.txt", encoding="utf-8").read()
    deb = re.search(r"started:\s+(\S+ \S+)", s).group(1)
    t0 = datetime.strptime(deb, "%Y-%m-%d %H:%M:%S")
    sv = open(R + b + "/serve.log", encoding="utf-8", errors="replace").read()
    m = re.search(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] INFO:\s+Application startup complete", sv)
    pret = (datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") - t0).total_seconds()
    tranche = []
    for a in range(0, 7200, 900):
        n = sum(t for w, t in ev if a <= w < a + 900)
        tranche.append(round(n / 900))
    # jeu en regime : apres le demarrage du serveur + 5 min (cache a froid) et jusqu'a la 1re baisse des flux
    debut = max(pret, 0) + 300
    fin = debut + 3000
    plein = sum(t for w, t in ev if debut <= w < fin) / (fin - debut)
    print("%-11s jetons %.2f M ; serveur pret a %+5.0f s du debut ; debit par tranche de 15 min : %s" % (b, tot / 1e6, pret, tranche))
    print("            regime sature (%d-%d s) : %.0f jetons/s ; au concours (8 h, 110 jeux) : %.0f k jetons par jeu" % (debut, fin, plein, plein * 28800 / 110 / 1000))
    print("            parties gagnees : %s" % sorted(round(g["history"][-1].get("wallclock_seconds", 0) / 60) for g in rr if g["state"] == "won"))
