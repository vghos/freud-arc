# -*- coding: utf-8 -*-
"""L'ORDONNANCEUR, SIMULE SUR NOS VRAIES TRAJECTOIRES (relecture n° 11 : Argon L5, GPT L9 ; 20/10).

Question : avec le meme budget (10 places, 2 h, 25 jeux du banc), une autre facon de distribuer les places rapporte-
t-elle plus de score ? Argon : « mettre en sommeil un jeu enlise a 18 appels sur un niveau » ; GPT : « rendement
marginal R = gain attendu / temps » ; notre gain40 : 40 appels pour chacun, puis chance x poids.

LE MODELE (discret, a evenements ; tout vient des journaux de l71, l72, l73, l74)
  - pour chaque jeu et chaque niveau, on tire UNE des parties qui l'ont tente : le nombre d'appels qu'il lui a fallu
    (franchi), ou, s'il est reste bloque apres c appels, c + une queue (A : jamais ; B : 1,5 % par appel, la chance
    plate mesuree au-dela de 40 appels) ; la duree d'un appel et les actions jouees viennent de la meme partie ;
  - un niveau qu'aucune partie n'a atteint est infranchissable (prudent) ;
  - 10 places ; un jeu ne tient qu'une place a la fois (sa conversation est sequentielle) ; 7 200 s ;
  - score d'un niveau : min(1,15, (h/a)^2) (h : actions humaines du niveau, a : les notres) x son numero ; score d'un
    jeu : somme / somme des numeros de tous ses niveaux ; banc : moyenne des 25 jeux, en %.

    python analyse/ordonnanceur_banc.py [--tirages 400]
"""
import argparse
import heapq
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectoires_banc import trajectoires                              # noqa: E402

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = ["l71", "l72", "l73", "l74"]
PLACES, DUREE = 10, 7200.0


def bases():
    b = json.load(open(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h", "benchmark.json"),
                       encoding="utf-8"))
    return {g["game_id"].split("-")[0]: (g["number_of_levels"], g["base_actions_per_level"]) for g in b["game_runs"]}


def observations(runs):
    obs = {}
    for r in runs:
        for jeu, t in trajectoires(r).items():
            for e in t["niveaux"]:
                if e["appels"] == 0:
                    continue
                obs.setdefault((jeu, e["niveau"]), []).append(dict(
                    appels=e["appels"], franchi=e["franchi"], s=e["secondes"] / e["appels"], actions=e["actions"]))
    return obs


def tire(rng, obs, jeu, niveaux, base, queue):
    """Pour chaque niveau : (appels necessaires ou None, duree d'un appel, efficacite)."""
    plan = []
    for k in range(niveaux):
        o = obs.get((jeu, k))
        if not o:
            plan.append((None, 30.0, 0.0))
            continue
        x = rng.choice(o)
        if x["franchi"]:
            a = max(1, x["actions"])
            eff = min(1.15, (base[k] / float(a)) ** 2) if k < len(base) else 1.0
            plan.append((x["appels"], max(1.0, x["s"]), eff))
        else:
            if queue <= 0:
                plan.append((None, max(1.0, x["s"]), 0.0))
            else:
                n = x["appels"]
                while rng.random() > queue:
                    n += 1
                    if n > 2000:
                        break
                eff = st.mean([min(1.15, (base[k] / float(max(1, y["actions"]))) ** 2)
                               for y in o if y["franchi"]] or [0.6]) if k < len(base) else 0.6
                plan.append((n, max(1.0, x["s"]), eff))
    return plan


def hasard_empirique(obs):
    """Chance de franchir au prochain appel, selon (niveau 0 ou non, appels deja passes : tranches)."""
    tranches = [0, 10, 20, 30, 45, 60, 10 ** 6]
    comp = {}
    for (jeu, k), lst in obs.items():
        for x in lst:
            for c in range(x["appels"]):
                t = next(i for i in range(len(tranches) - 1) if tranches[i] <= c < tranches[i + 1])
                cle = (min(k, 1), t)
                n, f = comp.get(cle, (0, 0))
                comp[cle] = (n + 1, f + (1 if (x["franchi"] and c == x["appels"] - 1) else 0))
    return tranches, {k: (f + 0.5) / (n + 25.0) for k, (n, f) in comp.items()}


def simule(rng, obs, bases_, politique, queue, h_emp):
    tranches, haz = h_emp
    jeux = []
    for jeu, (n, base) in sorted(bases_.items()):
        jeux.append(dict(nom=jeu, n=n, W=n * (n + 1) / 2.0, plan=tire(rng, obs, jeu, n, base, queue), k=0, c=0,
                         total=0, score=0.0, dernier=-1.0, vitesses=[]))
    attente = list(range(len(jeux)))
    places = []                                                    # (fin, jeu)
    t = 0.0

    def cle(j):
        g = jeux[j]
        if politique == "tourniquet":
            return (g["dernier"],)
        if politique.startswith("gain") or politique.startswith("argon") or politique == "cap60":
            mini = int(politique[4:]) if politique.startswith("gain") else 40
            if g["total"] < mini:
                base = (0, g["total"])
            else:
                poids = (g["k"] + 1) / g["W"] if g["k"] < g["n"] else 0.0
                chance = (g["k"] + 0.5) / (g["total"] + 25.0)
                base = (1, -chance * poids)
            if politique.startswith("argon") and g["c"] >= int(politique[5:]):
                return (5,) + base                                  # en sommeil : servi seulement si personne d'autre
            if politique == "cap60" and g["c"] >= 60:
                return (5,) + base
            return base
        if politique.startswith("voi"):
            mini = int(politique[3:] or 0)
            if g["total"] < mini:
                return (0, g["total"])                              # comme gain40 : chacun ses premiers appels
            ti = next(i for i in range(len(tranches) - 1) if tranches[i] <= g["c"] < tranches[i + 1])
            h = haz.get((min(g["k"], 1), ti), 0.01)
            poids = (g["k"] + 1) / g["W"] if g["k"] < g["n"] else 0.0
            # la suite : un jeu qui franchit vite garde son elan (2e niveau et suivants en peu d'appels)
            elan = 1.0 + (0.5 if g["vitesses"] and min(g["vitesses"][-2:]) <= 15 else 0.0)
            return (1, -h * poids * elan)
        raise ValueError(politique)

    def lance(j, t):
        g = jeux[j]
        if g["k"] >= g["n"]:
            return False
        dur = g["plan"][g["k"]][1]
        heapq.heappush(places, (t + dur, j))
        return True

    while attente and len(places) < PLACES:
        attente.sort(key=cle)
        j = attente.pop(0)
        lance(j, t)
    while places:
        t, j = heapq.heappop(places)
        if t > DUREE:
            break
        g = jeux[j]
        g["c"] += 1
        g["total"] += 1
        g["dernier"] = t
        besoin, _, eff = g["plan"][g["k"]]
        if besoin is not None and g["c"] >= besoin:
            g["score"] += (g["k"] + 1) * eff
            g["vitesses"].append(g["c"])
            g["k"] += 1
            g["c"] = 0
        if g["k"] < g["n"]:
            attente.append(j)
        while attente and len(places) < PLACES:
            attente.sort(key=cle)
            j2 = attente.pop(0)
            lance(j2, t)
    niveaux = sum(g["k"] for g in jeux)
    score = 100.0 * st.mean(g["score"] / g["W"] for g in jeux)
    appels = sum(g["total"] for g in jeux)
    return niveaux, score, appels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tirages", type=int, default=400)
    a = ap.parse_args()
    b = bases()
    obs_tous = observations(RUNS)
    h_emp = hasard_empirique(obs_tous)
    # calibrage : la partie l74 seule, rejouee avec gain40 et la queue A (ce qui n'a pas ete franchi ne l'est pas)
    obs74 = observations(["l74"])
    n, s, c = simule(random.Random(0), obs74, b, "gain40", 0.0, hasard_empirique(obs74))
    print("calibrage (l74 rejoue, gain40, queue A) : %d niveaux, score %.2f, %d appels  [reel : 81 niveaux, 32,07, "
          "2 346 appels]" % (n, s, c))
    print()
    for queue, nom in ((0.0, "A (bloque = jamais)"), (0.015, "B (1,5 %/appel au-dela)")):
        print("queue %s, %d tirages sur l71-l74 :" % (nom, a.tirages))
        res = {}
        for pol in ("gain40", "gain20", "gain60", "tourniquet", "argon18", "argon30", "cap60", "voi", "voi40"):
            rng = random.Random(12345)
            xs = [simule(rng, obs_tous, b, pol, queue, h_emp) for _ in range(a.tirages)]
            res[pol] = xs
        ref = res["gain40"]
        for pol, xs in res.items():
            diffs = [x[1] - r[1] for x, r in zip(xs, ref)]
            print("  %-10s niveaux %5.1f  score %5.2f  (ecart a gain40 : %+5.2f, ecart-type de l'ecart %.2f, %.0f %% des "
                  "tirages meilleurs)  appels %4.0f" % (
                      pol, st.mean(x[0] for x in xs), st.mean(x[1] for x in xs), st.mean(diffs),
                      st.pstdev(diffs), 100.0 * sum(d > 0 for d in diffs) / len(diffs), st.mean(x[2] for x in xs)))
        print()


if __name__ == "__main__":
    main()
