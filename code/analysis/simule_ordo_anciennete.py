# -*- coding: utf-8 -*-
"""ORDONNANCEUR ET ANCIENNETE SUR LE NIVEAU (17/10 ; relecture n° 6 : Sonnet « valeur marginale + abandon », Argon
« hibernation a 45 appels »). Simulation avant d'y toucher.

LE MODELE, cale sur l67a (2 h, 3 821 appels) : la chance de franchir un niveau baisse avec les appels deja passes
dessus (2,35 % par appel avant 30 appels, 1,44 de 30 a 59, 0,96 de 60 a 89, 0,38 de 90 a 119). C'est ce que donne
une population de niveaux de difficultes inegales : chaque niveau a son taux h, tire d'une loi Gamma (forme k,
taux beta) ; la chance observee apres a appels est k / (beta + a). Ajuste a l67a : k ~ 1,1, beta ~ 32 appels. Les jeux
caches sont plus durs : --difficulte multiplie les taux.

LES POLITIQUES (qui recoit la place qui se libere ; 40 appels garantis a chaque jeu dans toutes)
  gain40     : la notre (chance estimee sur le JEU : (niveau + 0,5) / (appels + 25), fois le poids du prochain niveau) ;
  anciennete : chance estimee sur le NIVEAU : k / (beta + anciennete), fois le poids du prochain niveau ;
  abandonN   : gain40, mais un niveau a N appels sans progres ne recoit plus rien tant qu'un autre jeu peut jouer.

    python analyse/simule_ordo_anciennete.py [--difficulte 1.0] [--tirages 200]
"""
import argparse
import random
import statistics as st

JEUX, PLACES, DUREE_S, APPEL_S, ETAPE = 110, 20, 8.0 * 3600, 25.0, 12
K, BETA = 1.1, 32.0


def tire_jeu(rng, difficulte):
    n = rng.randint(6, 10)
    return dict(n=n, h=[rng.gammavariate(K, 1.0 / BETA) * difficulte for _ in range(n)], niveau=0, appels=0,
                anc=0, poids_total=n * (n + 1) / 2.0, gagne=0.0, dernier=-1.0)


def cle(pol, j):
    if j["appels"] < 40:
        return (-1.0, j["appels"], j["dernier"])
    poids = (j["niveau"] + 1) / j["poids_total"] if j["niveau"] < j["n"] else 0.0
    if pol == "anciennete":
        return (-(K / (BETA + j["anc"])) * poids, 0, j["dernier"])
    h = (j["niveau"] + 0.5) / (j["appels"] + 25.0)
    if pol.startswith("abandon") and j["anc"] >= int(pol[7:]):
        return (1.0, -h * poids, j["dernier"])               # en hibernation : seulement si personne d'autre
    return (-h * poids, 0, j["dernier"])


def simule(pol, rng, difficulte):
    jeux = [tire_jeu(rng, difficulte) for _ in range(JEUX)]
    fin = [0.0] * PLACES
    occupes = {}
    while True:
        p = min(range(PLACES), key=lambda i: fin[i])
        t = fin[p]
        if t >= DUREE_S:
            break
        occupes.pop(p, None)
        libres = [k for k, j in enumerate(jeux) if k not in occupes.values() and j["niveau"] < j["n"]]
        if not libres:
            fin[p] = t + APPEL_S
            continue
        k = min(libres, key=lambda k: cle(pol, jeux[k]))
        j = jeux[k]
        occupes[p] = k
        for _ in range(ETAPE):
            j["appels"] += 1
            j["anc"] += 1
            if rng.random() < j["h"][j["niveau"]]:
                j["niveau"] += 1
                j["gagne"] += j["niveau"]
                j["anc"] = 0
                if j["niveau"] >= j["n"]:
                    break
        j["dernier"] = t
        fin[p] = t + ETAPE * APPEL_S
    return 100.0 * st.mean(min(j["gagne"], j["poids_total"]) / j["poids_total"] for j in jeux), \
        st.mean(j["niveau"] for j in jeux)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulte", type=float, default=1.0)
    ap.add_argument("--tirages", type=int, default=200)
    ap.add_argument("--politiques", default="gain40,anciennete,abandon45,abandon80,abandon120")
    a = ap.parse_args()
    print("110 jeux, %d places, 8 h, %d appels par etape ; niveaux Gamma(k=%.1f, beta=%.0f) x %.2f ; %d tirages" % (
        PLACES, ETAPE, K, BETA, a.difficulte, a.tirages))
    for pol in a.politiques.split(","):
        rs = [simule(pol, random.Random(500 + i), a.difficulte) for i in range(a.tirages)]
        sc = [r[0] for r in rs]
        print("  %-11s score %6.2f (+- %.2f)  niveaux par jeu %.2f" % (pol, st.mean(sc), st.stdev(sc) / len(sc) ** 0.5,
                                                                    st.mean(r[1] for r in rs)))


if __name__ == "__main__":
    main()
