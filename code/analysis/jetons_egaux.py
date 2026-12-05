# Niveaux et score a jetons egaux par bras et par famille d'experts (question de GPT : l'elagage degrade-t-il la progression a budget egal ?).
import json, os, random, statistics, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "E:/arc-agi-3/relectures/n20/travail")
os.chdir("E:/arc-agi-3")
R = "resultats_kaggle/banc_31/"
BRAS = {"f5": 512, "temoin": 512, "eb": 512, "ebv": 512, "r448n28eb": 448, "r448n22ebv": 448, "mem": 448, "r416n22ebv": 416, "r416n22mem": 416, "r416n24mem": 416}


def traj(g):
    """Jetons cumules au franchissement de chaque niveau, depuis history et actions_per_level (une action de niveau par entree, RESET exclus)."""
    H = [h for h in g["history"]]
    cum, out, n = 0, [], 0
    fins, c = [], 0
    for a in g["actions_per_level"][:g["levels_completed"]]:
        c += a
        fins.append(c)
    i = 0
    for h in H[1:]:
        cum += h.get("generated_tokens") or 0
        if not h["action"]["id"].startswith("RESET"):
            n += 1
        while i < len(fins) and n >= fins[i]:
            out.append(cum)
            i += 1
    return dict(jeu=g["game_id"][:4], N=g["number_of_levels"], franchis=out, tmax=cum, final=g["final_score"], h=g["base_actions_per_level"], a=g["actions_per_level"])


def valeur(t, T):
    k = sum(x <= T for x in t["franchis"])
    tot = sum(range(1, t["N"] + 1))
    s = sum((i + 1) / tot * min((t["h"][i] / t["a"][i]) ** 2 if t["a"][i] else 0, 1.15) for i in range(k))
    return k, 100 * min(s, sum(i + 1 for i in range(k)) / tot)


D = {}
for b in BRAS:
    rr = json.load(open(R + "banc-" + b + "/benchmark.json", encoding="utf-8"))["game_runs"]
    D[b] = {t["jeu"]: t for t in map(traj, rr)}
Ts = (60000, 100000, 150000, 180000, 200000)
print("niveaux par bras a T jetons par jeu (somme sur 25 jeux), puis jetons moyens par jeu et par heure de jeu reelle")
print("%-12s" % "bras" + "".join("%9s" % ("%dk" % (T // 1000)) for T in Ts) + "   score@150k  score@200k  jetons/jeu")
for b in BRAS:
    L = [sum(valeur(t, T)[0] for t in D[b].values()) for T in Ts]
    s150 = statistics.mean(valeur(t, 150000)[1] for t in D[b].values())
    s200 = statistics.mean(valeur(t, 200000)[1] for t in D[b].values())
    print("%-12s" % b + "".join("%9d" % x for x in L) + "   %8.1f  %9.1f  %9.0f" % (s150, s200, statistics.mean(t["tmax"] for t in D[b].values())))
print()
for T in (100000, 150000, 200000):
    fam = {}
    for b, k in BRAS.items():
        fam.setdefault(k, []).append(sum(valeur(t, T)[0] for t in D[b].values()))
    print("T = %dk :" % (T // 1000), {k: (round(statistics.mean(v), 1), v) for k, v in sorted(fam.items(), reverse=True)})

# apparie jeu par jeu : 448 (2 bras sans saut : base et mem) contre 512 (eb, ebv, f5) puis 416 contre 448, a 150k et 200k, bootstrap
random.seed(3)


def apparie(A, B, T):
    jeux = sorted(set(D[A[0]]) & set(D[B[0]]))
    d = [statistics.mean(valeur(D[a][j], T)[0] for a in A) - statistics.mean(valeur(D[b][j], T)[0] for b in B) for j in jeux]
    tir = sorted(sum(random.choice(d) for _ in d) for _ in range(10000))
    return round(sum(d), 1), tir[250], tir[9750]


for T in (150000, 200000):
    print("T=%dk  448 (base, mem) - 512 (f5, eb, ebv) : %s | 416 - 448 (base, mem) : %s | 416 - 512 : %s" % (T // 1000, apparie(["r448n22ebv", "mem"], ["f5", "eb", "ebv"], T), apparie(["r416n22ebv"], ["r448n22ebv", "mem"], T), apparie(["r416n22ebv"], ["f5", "eb", "ebv"], T)))
