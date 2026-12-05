# Sante du banc Colab n° 22 (E140) : debit sature, KV p99, file, preremplissage, pertes de cache, et niveaux a jetons egaux contre F8.
# Usage : python analyse/sante_banc_jeux.py
import datetime as dt, glob, json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
R = "E:/arc-agi-3/resultats_kaggle/"
B = R + "colab_banc_jeux/banc_jeux/"
D = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), mamba num: (\d+), mamba usage: ([\d.]+), accept len: ([\d.]+), accept rate: ([\d.]+), cuda graph: \w+, gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
P = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
T = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def serveur(chemin, t0, t1, tranche=900):
    dec, pre = [], []
    for l in open(chemin, encoding="utf-8", errors="replace"):
        m = D.match(l)
        if m:
            t = T(m[1])
            if t0 <= t <= t1:
                dec.append((t, int(m[2]), float(m[4]), float(m[7]), int(m[10])))
            continue
        m = P.match(l)
        if m:
            t = T(m[1])
            if t0 <= t <= t1:
                pre.append((t, int(m[3])))
    d, p = np.array(dec), np.array(pre)
    duree = t1 - t0
    gen = 40 * d[:, 1] * d[:, 3]
    out = dict(duree=duree, debit=gen.sum() / duree, places=d[:, 1].mean(), file=d[:, 4].mean(), kv_p99=np.percentile(d[:, 2], 99),
               kv_max=d[:, 2].max(), accept=(d[:, 1] * d[:, 3]).sum() / d[:, 1].sum(), neuf=p[:, 1].sum() / duree, rapport=p[:, 1].sum() / gen.sum())
    tr = []
    for a in np.arange(t0, t1, tranche):
        s = (d[:, 0] >= a) & (d[:, 0] < a + tranche)
        if s.sum():
            tr.append("%.0f" % (gen[s].sum() / min(tranche, t1 - a)))
    out["tranches"] = " ".join(tr)
    return out


def pertes(fichiers, cle_p="p", cle_c="c"):
    tot = sans = 0
    for f in fichiers:
        prev = None
        for l in open(f, encoding="utf-8", errors="replace"):
            try:
                x = json.loads(l)
            except ValueError:
                continue
            p, c = x.get(cle_p), x.get(cle_c) or 0
            if p is None:
                continue
            tot += 1
            if prev is not None and c / max(p, 1) < 0.05 and p > 20000 and prev - p <= 20000:
                sans += 1
            prev = p
    return tot, sans


s = open(B + "working_banc_summary.txt", encoding="utf-8").read() if os.path.exists(B + "working_banc_summary.txt") else open(B + "harnais_banc.log", encoding="utf-8").read()
t_deb = T(re.search(r"started:\s+(\S+ \S+)", s).group(1))
t_fin = T(re.search(r"ended:\s+(\S+ \S+)", s).group(1))
c = serveur(B + "serveur_JEUX_N24.log", t_deb + 600, t_fin - 300)
print("BANC COLAB 24 places (hors 10 premieres et 5 dernieres minutes, %.0f s) :" % c["duree"])
print("  debit %.0f j/s | places %.2f sur 24 | file %.2f | KV p99 %.3f (max %.3f) | acceptation %.3f | preremplissage neuf %.0f j/s, %.2f par jeton genere" % (
    c["debit"], c["places"], c["file"], c["kv_p99"], c["kv_max"], c["accept"], c["neuf"], c["rapport"]))
print("  par quart d'heure :", c["tranches"])
fs = sorted(glob.glob(B + "working_banc/*_requests.compact.jsonl"))
tot, sans = pertes(fs)
print("  pertes de cache sans coupure : %d sur %d requetes = %.2f %%" % (sans, tot, 100 * sans / max(tot, 1)))
# reference F8, meme methode : +10 a +60 min (le banc de 25 jeux ne reste sature qu'en premiere heure)
f8 = R + "banc_31/banc-r416n22mem/"
s8 = open(f8 + "summary.txt", encoding="utf-8").read()
t8 = T(re.search(r"started:\s+(\S+ \S+)", s8).group(1))
r = serveur(f8 + "serve.log", t8 + 600, t8 + 3600)
print("F8 (22 places, +10 a +60 min) : debit %.0f j/s | places %.2f | file %.2f | KV p99 %.3f | acceptation %.3f | preremplissage neuf %.0f j/s, %.2f par jeton genere" % (
    r["debit"], r["places"], r["file"], r["kv_p99"], r["accept"], r["neuf"], r["rapport"]))
print("  rapport de debit Colab / F8 : x%.3f" % (c["debit"] / r["debit"]))

# niveaux a jetons egaux : pour chaque jeu, F8 tronque au budget moyen par passe que le banc Colab a donne a ce jeu
def franchissements(run):
    cum_t, cum_a, out = 0, 0, []
    seuils = np.cumsum(run.get("actions_per_level") or [])[: run["levels_completed"]]
    k = 0
    for h in run["history"]:
        cum_t += h.get("generated_tokens") or 0
        cum_a += 1
        while k < len(seuils) and cum_a >= seuils[k]:
            out.append(cum_t)
            k += 1
    return out


colab = json.load(open(B + "working_banc_benchmark.json", encoding="utf-8"))["game_runs"]
F8 = {g["game_id"][:4]: g for g in json.load(open(f8 + "benchmark.json", encoding="utf-8"))["game_runs"]}
par = {}
for g in colab:
    par.setdefault(g["game_id"][:4], []).append(g)
tc = t8_ = 0.0
w_c = w_8 = 0.0
lignes = []
for j, runs in sorted(par.items()):
    budget = np.mean([sum(h.get("generated_tokens") or 0 for h in r["history"]) for r in runs])
    niv_c = np.mean([r["levels_completed"] for r in runs])
    n = runs[0]["number_of_levels"]
    fr = franchissements(F8[j])
    niv_8 = sum(1 for t in fr if t <= budget)
    tc += niv_c
    t8_ += niv_8
    wt = n * (n + 1) / 2
    w_c += np.mean([sum(range(1, r["levels_completed"] + 1)) for r in runs]) / wt
    w_8 += sum(range(1, niv_8 + 1)) / wt
    lignes.append("%s %3.0f k : Colab %.1f, F8 %d" % (j, budget / 1000, niv_c, niv_8))
print("NIVEAUX A JETONS EGAUX PAR JEU (F8 tronque au budget de chaque jeu) : Colab %.1f contre F8 %d ; poids Colab %.2f contre F8 %.2f (sur 25)" % (tc, t8_, w_c, w_8))
print("  " + " | ".join(lignes))
