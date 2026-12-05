# Le vrai multiplicateur de score par niveau franchi, depuis benchmark.json (demande n° 1 de Kimi) : formule retrouvee, distribution, ce que vaut la dimension "actions".
import json, statistics, sys
sys.stdout.reconfigure(encoding="utf-8")
R = "resultats_kaggle/banc_31/"  # depuis la racine du depot
BRAS = ["banc-f5", "banc-eb", "banc-temoin", "banc-ebv", "banc-r448n28eb", "banc-r448n22ebv"]


def runs(b):
    return json.load(open(R + b + "/benchmark.json", encoding="utf-8"))["game_runs"]


g = runs("banc-r448n22ebv")[0]
print({k: g[k] for k in ("game_id", "number_of_levels", "levels_completed", "final_score")})
print("base", g["base_actions_per_level"], "agent", g["actions_per_level"])


def score(g, cap):
    N = g["number_of_levels"]
    h, a = g["base_actions_per_level"], g["actions_per_level"]
    tot = sum(range(1, N + 1))
    s = 0.0
    for i in range(g["levels_completed"]):
        if i < len(a) and a[i] and i < len(h):
            s += (i + 1) / tot * min((h[i] / a[i]) ** 2, cap)
    return 100 * min(s, 1.0) if cap > 1 else 100 * s


for cap in (1.0, 1.15):
    e = [abs(score(g, cap) - g["final_score"]) for b in BRAS for g in runs(b)]
    print("plafond %.2f : ecart moyen au final_score %.3f, max %.2f" % (cap, statistics.mean(e), max(e)))

for b in BRAS:
    M, P, gains = [], [], 0.0
    ech = []
    for g in runs(b):
        N = g["number_of_levels"]
        h, a = g["base_actions_per_level"], g["actions_per_level"]
        tot = sum(range(1, N + 1))
        for i in range(g["levels_completed"]):
            if i < len(a) and a[i] and i < len(h):
                m = (h[i] / a[i]) ** 2
                M.append(m)
                P.append((i + 1) / tot)
                ech.append(a[i] / h[i])
    plein = sum(p for p in P)                                  # score si tous les niveaux franchis valaient 1
    reel = sum(p * min(m, 1.0) for p, m in zip(P, M))
    print("%-16s niveaux %3d | a/h mediane %.2f | mult brut mediane %.2f | part < 1 : %.0f %% | part < 0,5 : %.0f %% | score perdu sur les niveaux FRANCHIS : %.1f %% de leur valeur" % (
        b, len(M), statistics.median(ech), statistics.median(M), 100 * sum(m < 1 for m in M) / len(M), 100 * sum(m < .5 for m in M) / len(M), 100 * (1 - reel / plein)))

print("\nbase, par jeu : valeur des niveaux franchis, score reel, perte d'efficacite, valeur des niveaux non franchis")
T = [0, 0, 0]
for g in runs("banc-r448n22ebv"):
    N = g["number_of_levels"]
    tot = sum(range(1, N + 1))
    v = 100 * sum(range(1, g["levels_completed"] + 1)) / tot
    r = g["final_score"]
    T[0] += r
    T[1] += v - r
    T[2] += 100 - v
    print("  %-6s %d/%d valeur %5.1f reel %5.1f perte eff. %5.1f non franchi %5.1f  a/h %s" % (g["game_id"][:5], g["levels_completed"], N, v, r, v - r, 100 - v,
          " ".join("%.1f" % (x / y) for x, y in zip(g["actions_per_level"], g["base_actions_per_level"]) if y)))
print("moyenne sur 25 jeux : score %.1f, perdu en efficacite %.1f, perdu en niveaux non franchis %.1f" % tuple(x / 25 for x in T))
