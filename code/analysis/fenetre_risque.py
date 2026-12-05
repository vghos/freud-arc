# RESULTAT DU 1/11 (23:50 UTC) : INUTILISABLE. Le contexte croit avec le temps passe sur le niveau, et ce temps fait monter la chance de franchir ; strates grossieres = confusion (0,02 a 3,8), strates fines = groupes vides (0 ou 43). Ne pas en tirer de conclusion.
# Risque de la fenetre plus courte (F10 : 108 k au lieu de 116 k) : la chance de franchir un niveau, par jeton genere, depend-elle de la taille du contexte ?
# Rapport de taux de Mantel-Haenszel par classe de contexte (reference 50-80 k), strates (bras, jeu, niveau, jetons deja depenses sur le niveau) ;
# IC a 80 % par reechantillonnage des jeux. Donnees : relectures/n21/travail (11 bras, sans PRESERVE_THINKING=0). Lecture seule.
import collections, json, random, sys
sys.stdout.reconfigure(encoding="utf-8")
T = "E:/arc-agi-3/relectures/n21/travail/"
A = json.load(open(T + "tentatives.json", encoding="utf-8"))
corpus = {}
for x in A:
    if x["arm"] not in corpus:
        d = {}
        for l in open(T + "corpus/%s.jsonl" % x["arm"], encoding="utf-8"):
            r = json.loads(l)
            d[(r["jeu"], r["n"])] = (r.get("p") or 0, r.get("g") or 0)
        corpus[x["arm"]] = d
CTX = [(0, 50000), (50000, 80000), (80000, 100000), (100000, 110000), (110000, 10 ** 9)]
TPS = list(range(0, 200001, 5000)) + [10 ** 9]
lignes = []          # (jeu, strate, classe de contexte, evenement, jetons)
n_p = collections.Counter()
for x in A:
    if "p0" in x["arm"]:
        continue
    d = corpus[x["arm"]]
    reqs = x.get("reqs") or []
    avant = 0
    for k, q in enumerate(reqs):
        p, g = d.get((x["jeu"], q["n"]), (None, 0))
        if p is None or g <= 0:
            continue
        cl = next(i for i, (a, b) in enumerate(CTX) if a <= p < b)
        tb = next(i for i in range(len(TPS) - 1) if TPS[i] <= avant < TPS[i + 1])
        ev = 1 if (x["franchi"] and k == len(reqs) - 1) else 0
        lignes.append((x["jeu"], (x["arm"], x["jeu"], x["niveau"], tb), cl, ev, g))
        n_p[cl] += 1
        avant += g
print("%d requetes, %d franchissements ; part des requetes par classe de contexte :" % (len(lignes), sum(l[3] for l in lignes)),
      ", ".join("%s %.1f %%" % ("%d-%dk" % (a // 1000, min(b, 999999) // 1000) if b < 10 ** 9 else ">%dk" % (a // 1000), 100 * n_p[i] / len(lignes)) for i, (a, b) in enumerate(CTX)))


def mh(L, cl, ref=1):
    st = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])
    for jeu, s, c, ev, g in L:
        if c == cl:
            st[s][0] += ev; st[s][1] += g
        elif c == ref:
            st[s][2] += ev; st[s][3] += g
    num = den = 0.0
    for e1, t1, e0, t0 in st.values():
        if t1 > 0 and t0 > 0:
            num += e1 * t0 / (t1 + t0)
            den += e0 * t1 / (t1 + t0)
    return num / den if den > 0 else float("nan")


jeux = sorted({l[0] for l in lignes})
par_jeu = collections.defaultdict(list)
for l in lignes:
    par_jeu[l[0]].append(l)
random.seed(3)
for cl in (0, 2, 3, 4):
    rr = mh(lignes, cl)
    bs = []
    for _ in range(400):
        L = [l for j in (random.choice(jeux) for _ in jeux) for l in par_jeu[j]]
        v = mh(L, cl)
        if v == v:
            bs.append(v)
    bs.sort()
    a, b = CTX[cl]
    nom = ("%d-%d k" % (a // 1000, b // 1000)) if b < 10 ** 9 else ("> %d k" % (a // 1000))
    print("contexte %-10s contre 50-80 k : rapport de taux de franchissement par jeton %.3f [IC80 %.3f ; %.3f]" % (nom, rr, bs[len(bs) // 10], bs[9 * len(bs) // 10]))
