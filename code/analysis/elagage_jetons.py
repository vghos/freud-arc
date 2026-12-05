# L'elagage REAP change-t-il le cout en jetons d'un niveau ? Comparaison appariee par (jeu, niveau) entre bras a 512 experts et bras elagues.
# Donnees : relectures/n21/travail/tentatives.json (11 bras). Lecture seule.
import collections, json, math, random, sys
sys.stdout.reconfigure(encoding="utf-8")
A = json.load(open("E:/arc-agi-3/relectures/n21/travail/tentatives.json", encoding="utf-8"))
print("bras :", dict(collections.Counter(x["arm"] for x in A)))
K512 = {"temoin", "eb", "ebv", "f5", "mem"}
def groupe(a):
    return "512" if a in K512 else ("448" if a.startswith("r448") else ("416" if a.startswith("r416") else "?"))
par = collections.defaultdict(lambda: collections.defaultdict(list))
ouverts = collections.defaultdict(lambda: collections.defaultdict(list))
for x in A:
    g = groupe(x["arm"])
    k = (x["jeu"], x["niveau"])
    ouverts[k][g].append(x)
    if x["franchi"]:
        par[k][g].append(math.log(max(1, x["tot"])))


def compare(g1, g2, min_n=1):
    d = []
    for k, v in par.items():
        if len(v[g1]) >= min_n and len(v[g2]) >= min_n:
            d.append((k, sum(v[g2]) / len(v[g2]) - sum(v[g1]) / len(v[g1])))
    jeux = sorted({k[0] for k, _ in d})
    moy = sum(x for _, x in d) / len(d)
    random.seed(1)
    bs = []
    for _ in range(2000):
        t = [random.choice(jeux) for _ in jeux]
        v = [x for j in t for k, x in d if k[0] == j]
        bs.append(sum(v) / len(v))
    bs.sort()
    print("%s contre %s : %d niveaux, %d jeux, rapport de jetons x%.3f [IC80 x%.3f ; x%.3f], plus chers %.0f %%" % (
        g2, g1, len(d), len(jeux), math.exp(moy), math.exp(bs[200]), math.exp(bs[1800]), 100 * sum(x > 0 for _, x in d) / len(d)))


for g1, g2 in (("512", "448"), ("512", "416"), ("448", "416")):
    compare(g1, g2)
# taux de franchissement des tentatives ouvertes, a niveau egal
for g1, g2 in (("512", "448"), ("512", "416")):
    a = b = c = d = 0
    for k, v in ouverts.items():
        if v[g1] and v[g2]:
            a += sum(1 for x in v[g1] if x["franchi"]); b += len(v[g1])
            c += sum(1 for x in v[g2] if x["franchi"]); d += len(v[g2])
    print("franchies %s : %d/%d = %.3f ; %s : %d/%d = %.3f" % (g1, a, b, a / b, g2, c, d, c / d))
