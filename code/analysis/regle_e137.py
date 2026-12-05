# -*- coding: utf-8 -*-
"""regle_e137.py (31/10) : applique la regle d'E137 au bras -d72e contre le gagnant d'E134.

    python analyse/regle_e137.py r416n22mem r416n22mem-d72e

Le texte se juge sur les niveaux par jeton : jetons egaux, appaires par jeu, reference = moyenne des deux bras r416n22mem et r416n24mem. La vidange se juge sur sa mecanique.
"""
import json
import os
import statistics
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(RACINE, "resultats_kaggle", "banc_31")


def traj(g):
    fins, c = [], 0
    for a in g["actions_per_level"][:g["levels_completed"]]:
        c += a
        fins.append(c)
    cum, out, n, i, actions, reset = 0, [], 0, 0, 0, 0
    for h in g["history"][1:]:
        cum += h.get("generated_tokens") or 0
        if h["action"]["id"].startswith("RESET"):
            reset += 1
        else:
            n += 1
        while i < len(fins) and n >= fins[i]:
            out.append(cum)
            i += 1
    return dict(jeu=g["game_id"][:4], franchis=out, tmax=cum, actions=n, reset=reset)


def bras(nom):
    return {t["jeu"]: t for t in map(traj, json.load(open(os.path.join(R, "banc-" + nom, "benchmark.json"), encoding="utf-8"))["game_runs"])}


def niveaux(b, T):
    return sum(sum(x <= T for x in t["franchis"]) for t in b.values())


def main():
    g, v = sys.argv[1], sys.argv[2]
    B = {n: bras(n) for n in ("r416n22mem", "r416n24mem", v)}
    sys.stdout.flush()
    print(subprocess.run([sys.executable, os.path.join(RACINE, "relectures", "n20", "travail", "regle_d72.py"), g, v], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout[-900:])
    print("niveaux a T jetons par jeu :")
    for T in (100000, 150000, 200000, 240000):
        print("  %3dk : r416n22mem %3d | r416n24mem %3d | %s %3d" % (T // 1000, niveaux(B["r416n22mem"], T), niveaux(B["r416n24mem"], T), v, niveaux(B[v], T)))
    ref = (niveaux(B["r416n22mem"], 200000) + niveaux(B["r416n24mem"], 200000)) / 2
    d = niveaux(B[v], 200000)
    apj = lambda b: sum(t["actions"] for t in b.values()) / sum(t["tmax"] for t in b.values()) * 1000
    gain = apj(B[v]) / apj(B[g]) - 1
    rs = lambda b: sum(t["reset"] for t in b.values()) / len(b)
    print("actions par 1 000 jetons : %s %.3f, %s %.3f, %+.1f %%" % (g, apj(B[g]), v, apj(B[v]), 100 * gain))
    print("RESET par jeu : %s %.2f, %s %.2f" % (g, rs(B[g]), v, rs(B[v])))
    print("(c) actions par jeton >= +15 %% : %s" % (gain >= 0.15))
    print("(d) niveaux a 200 k %d >= %.1f + 3 : %s" % (d, ref, d >= ref + 3))
    print("(e) RESET par jeu <= max(2, 1,5 x gagnant) : %s ; le reste (score >= 40, 0 erreur) dans le bloc ci-dessus" % (rs(B[v]) <= max(2, 1.5 * rs(B[g]))))


if __name__ == "__main__":
    main()
