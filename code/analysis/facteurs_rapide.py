# Controle rapide et independant des facteurs du banc Colab n° 22 : rapport de taux de franchissement par jeton (Mantel-Haenszel),
# strates (jeu, niveau), IC a 80 % par reechantillonnage des jeux. Ce n'est pas l'estimateur d'E140 (risque de base Weibull) : un garde-fou.
import collections, glob, json, math, os, random, sys
sys.stdout.reconfigure(encoding="utf-8")
B = "E:/arc-agi-3/resultats_kaggle/colab_banc_jeux/banc_jeux/working_banc/"
tent = []          # (jeu, niveau, tirages, jetons, franchi, actions)
for f in sorted(glob.glob(B + "*_requests.compact.jsonl")):
    cle = os.path.basename(f).split("_requests")[0]
    jeu = cle.split("-")[0]
    lignes = []
    for l in open(f, encoding="utf-8"):
        try:
            x = json.loads(l)
        except ValueError:
            continue
        fr = x.get("freud") or {}
        if fr.get("niveau") is None:
            continue
        lignes.append((fr["niveau"], fr.get("tirages") or {}, x.get("g") or 0, x.get("act") or 0))
    par = collections.OrderedDict()
    for niv, tir, g, a in lignes:
        d = par.setdefault(niv, {"tir": tir, "jetons": 0, "act": 0})
        d["jetons"] += g
    niveaux = list(par)
    for i, niv in enumerate(niveaux):
        franchi = any(n > niv for n in niveaux[i + 1:])
        tent.append((jeu, niv, par[niv]["tir"], par[niv]["jetons"], franchi))
print("%d tentatives, %d franchies, %d jeux" % (len(tent), sum(t[4] for t in tent), len({t[0] for t in tent})))


def mh(ts, fac):
    st = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])
    for jeu, niv, tir, jet, fr in ts:
        b = tir.get(fac)
        if b is None:
            continue
        s = st[(jeu, niv)]
        if b:
            s[0] += fr; s[1] += jet
        else:
            s[2] += fr; s[3] += jet
    num = den = 0.0
    for e1, t1, e0, t0 in st.values():
        t = t1 + t0
        if t1 > 0 and t0 > 0:
            num += e1 * t0 / t
            den += e0 * t1 / t
    return num / den if den > 0 else float("nan")


jeux = sorted({t[0] for t in tent})
for fac in ("T", "TOUR", "DIFF"):
    on = [t for t in tent if t[2].get(fac) == 1]
    off = [t for t in tent if t[2].get(fac) == 0]
    rr = mh(tent, fac)
    random.seed(7)
    bs = []
    for _ in range(1000):
        tir = [random.choice(jeux) for _ in jeux]
        ts = [t for j in tir for t in tent if t[0] == j]
        v = mh(ts, fac)
        if v == v:
            bs.append(v)
    bs.sort()
    lo, hi = bs[int(0.1 * len(bs))], bs[int(0.9 * len(bs))]
    print("%-4s : allume %d tentatives, %d franchies, %.1f k jetons par franchissement | eteint %d, %d, %.1f k | rapport MH %.3f [IC80 %.3f ; %.3f]" % (
        fac, len(on), sum(t[4] for t in on), sum(t[3] for t in on) / max(1, sum(t[4] for t in on)) / 1000,
        len(off), sum(t[4] for t in off), sum(t[3] for t in off) / max(1, sum(t[4] for t in off)) / 1000, rr, lo, hi))
