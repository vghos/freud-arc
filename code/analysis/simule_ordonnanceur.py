"""Simulation de l'ordonnanceur de soumission : ~110 jeux, 12 places, ~8 h, avant de toucher au code.

    python analyse/simule_ordonnanceur.py [--difficulte 1.0] [--tirages 300]

LE MODELE (pris dans nos mesures v5, 13 jeux de developpement, 3 essais)
  - un jeu a n niveaux (6 a 10) et une APTITUDE h : la chance de franchir le niveau courant a chaque appel.
    Les aptitudes sont tirees parmi celles mesurees en v5.0 (niveaux franchis / appels : 0 a 0,068 par appel) ;
    --difficulte les multiplie (les jeux caches sont plus durs : l'explorateur fait 0,09 au classement contre 0,33 %
    en local) ;
  - la chance par appel ne baisse pas avec les appels deja passes sur le niveau (mesure, avec censure : 24 a 32 %
    par tranche de 15 appels jusqu'a 60 appels) ;
  - une etape tient la place 7 appels ; un appel dure 25 s ; les 12 places tournent en parallele ;
  - un niveau franchi rapporte son numero (poids) ; le score d'un jeu est la part ponderee franchie (efficacite
    supposee egale a celle de l'humain : la sensibilite montre que ce n'est pas le levier).

LES POLITIQUES (qui recoit la place qui se libere)
  actuelle   : classe 0 = a franchi un niveau, 1 = jeune (< 40 appels), 2 = pietine ; puis le plus profond ;
  tourniquet : le jeu servi depuis le plus longtemps ;
  bloques60  : comme actuelle, mais un jeu qui a passe 60 appels sur son niveau courant redescend en classe 2 ;
  reserve    : comme bloques60, et 4 places reservees aux jeunes tant qu'il en reste ;
  gain       : gain attendu par appel = aptitude estimee (Beta a priori sur ses niveaux / appels) x poids du
               prochain niveau / poids total ; un jeu jamais servi passe d'abord.
"""
import argparse
import heapq
import random
import statistics as st

APTITUDES_V50 = [0.068, 0.058, 0.038, 0.019, 0.030, 0.022, 0.016, 0.011, 0.014, 0.015, 0.0075, 0.0, 0.0]
# 14/10 : niveaux franchis par appel, mesures sur les 50 parties de v55 et v56 (10 a zero)
APTITUDES_V55 = [0.0] * 10 + [0.0085, 0.0097, 0.0104, 0.0104, 0.0119, 0.0119, 0.012, 0.0122, 0.0123, 0.013, 0.0135,
                             0.0139, 0.0147, 0.0152, 0.0172, 0.0185, 0.0187, 0.0189, 0.0192, 0.0194, 0.0204,
                             0.021, 0.0222, 0.0224, 0.0235, 0.0238, 0.0241, 0.0278, 0.0288, 0.032, 0.0323, 0.0375,
                             0.0388, 0.0388, 0.0392, 0.0404, 0.0412, 0.0444, 0.0459, 0.0459]
APTITUDES = APTITUDES_V50
PLACES, DUREE_S, APPEL_S, APPELS_ETAPE, JEUX = 12, 8.1 * 3600, 25.0, 7, 110


def tirage_jeux(rng, difficulte):
    jeux = []
    for _ in range(JEUX):
        n = rng.randint(6, 10)
        jeux.append(dict(n=n, h=rng.choice(APTITUDES) * difficulte, niveau=0, appels=0, appels_niveau=0,
                         dernier=-1.0, poids_total=n * (n + 1) / 2.0, gagne=0.0))
    return jeux


def cle(politique, j, t):
    jeune = j["appels"] < 40
    if politique == "tourniquet":
        return (j["dernier"],)
    if politique in ("gain", "gain28", "gain40", "gain60") or politique.startswith("niveau"):
        if politique.startswith("niveau"):
            # levier 8 : garantie PAR NIVEAU (la chance de franchir reste ~constante jusqu'a 40-60 appels)
            if j["appels_niveau"] < int(politique[6:] or 40):
                return (-1.0, j["appels_niveau"], j["dernier"])
            mini = 0
        else:
            mini = {"gain": 1, "gain28": 28, "gain40": 40, "gain60": 60}[politique]
        if j["appels"] < mini:
            return (-1.0, j["appels"], j["dernier"])          # exploration garantie : le moins servi d'abord
        h_est = (j["niveau"] + 0.5) / (j["appels"] + 25.0)         # a priori Beta : ~2 % par appel
        poids = (j["niveau"] + 1) / j["poids_total"] if j["niveau"] < j["n"] else 0.0
        return (-h_est * poids, 0, j["dernier"])
    classe = 0 if j["niveau"] >= 1 else (1 if jeune else 2)
    if politique in ("bloques60", "reserve") and classe == 0 and j["appels_niveau"] >= 60:
        classe = 2
    return (classe, -j["niveau"], j["dernier"])


def simule(politique, rng, difficulte):
    jeux = tirage_jeux(rng, difficulte)
    t = 0.0
    fin_places = [0.0] * PLACES
    occupes = set()
    while True:
        p = min(range(PLACES), key=lambda i: fin_places[i])
        t = fin_places[p]
        if t >= DUREE_S:
            break
        libres = [j for k, j in enumerate(jeux) if k not in occupes and j["niveau"] < j["n"]]
        if not libres:
            fin_places[p] = t + APPEL_S
            continue
        if politique == "reserve":
            jeunes = [j for j in libres if j["appels"] < 40]
            n_jeunes_servis = sum(1 for k in occupes if jeux[k]["appels"] < 40)
            if jeunes and n_jeunes_servis < 4:
                libres = jeunes
        j = min(libres, key=lambda j: cle(politique, j, t))
        k = jeux.index(j)
        # l'etape : jusqu'a APPELS_ETAPE appels, chacun avec la chance h de franchir le niveau courant
        for _ in range(APPELS_ETAPE):
            j["appels"] += 1
            j["appels_niveau"] += 1
            if rng.random() < j["h"]:
                j["niveau"] += 1
                j["gagne"] += j["niveau"]
                j["appels_niveau"] = 0
                if j["niveau"] >= j["n"]:
                    break
        j["dernier"] = t
        fin_places[p] = t + APPELS_ETAPE * APPEL_S
        # (simplification : la place est rendue a la fin de l'etape ; un jeu n'occupe qu'une place a la fois)
    return 100.0 * st.mean(min(j["gagne"], j["poids_total"]) / j["poids_total"] for j in jeux), \
        sum(1 for j in jeux if j["appels"] == 0), st.mean(j["niveau"] for j in jeux)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulte", type=float, default=1.0)
    ap.add_argument("--tirages", type=int, default=300)
    ap.add_argument("--aptitudes", default="v50", choices=["v50", "v55"])
    ap.add_argument("--places", type=int, default=12)
    ap.add_argument("--etape", type=int, default=7, help="appels par etape (place tenue)")
    ap.add_argument("--politiques", default="actuelle,bloques60,gain,gain28,gain40")
    a = ap.parse_args()
    global APTITUDES, PLACES, APPELS_ETAPE
    APTITUDES = APTITUDES_V55 if a.aptitudes == "v55" else APTITUDES_V50
    PLACES, APPELS_ETAPE = a.places, a.etape
    print("110 jeux, %d places, 8,1 h, 25 s par appel, etapes de %d appels ; aptitudes %s x %.2f ; %d tirages" % (
        PLACES, APPELS_ETAPE, a.aptitudes, a.difficulte, a.tirages))
    for pol in a.politiques.split(","):
        rs = [simule(pol, random.Random(1000 + i), a.difficulte) for i in range(a.tirages)]
        sc = [r[0] for r in rs]
        print("  %-10s score %5.2f %% (+- %.2f)  jeux jamais servis %4.1f  niveaux par jeu %.2f" % (
            pol, st.mean(sc), st.stdev(sc) / len(sc) ** 0.5, st.mean(r[1] for r in rs), st.mean(r[2] for r in rs)))


if __name__ == "__main__":
    main()
