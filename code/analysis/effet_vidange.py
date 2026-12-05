# -*- coding: utf-8 -*-
"""EFFET D'UNE VIDANGE DE L'HISTORIQUE (30/10/2026) : la chance de franchir un niveau baisse-t-elle juste apres ?

POURQUOI. Tous les harnais a 95-100 % gardent une memoire qui survit a la limite du contexte (E116, regle R1). Chez nous, une
partie dure ~41 tours et une vidange arrive tous les ~20 tours. Si la vidange efface ce que le modele avait compris, la
chance de franchir un niveau doit baisser dans les tours qui suivent, a anciennete du niveau egale. Sinon, ni le resume
roulant ni une fenetre plus grande ne rapporteront.

Pour chaque tour d'analyse : anciennete sur le niveau (tours depuis le dernier niveau franchi), niveau franchi a ce tour ou
non, tours ecoules depuis la derniere vidange. On compare la chance par tour, par tranche d'anciennete, entre les K tours
suivant une vidange et les autres, avec l'ecart-type binomial. Une vidange ne touche que ce qui est plus vieux que la moitie
de la fenetre : on distingue aussi les niveaux commences AVANT la zone videe (leur debut a disparu).

    python analyse/effet_vidange.py
"""
import collections
import glob
import json
import math
import os
import re

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = [os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")]
HISTO = re.compile(r"^history_messages: (\d+)", re.M)
K = 5                                    # tours suivant une vidange
TRANCHES = [(1, 5), (6, 10), (11, 15), (16, 25), (26, 99)]


def tours(chemin):
    """[(anciennete sur le niveau, franchi a ce tour, tours depuis la derniere vidange)] d'une partie."""
    franchis, etapes = set(), []
    for ligne in open(chemin, encoding="utf-8"):
        e = json.loads(ligne)
        # le dernier niveau d'un jeu gagne est marque run_complete, pas level_completed
        if e.get("type") == "action" and (str(e.get("level_completed")) == "True" or str(e.get("run_complete")) == "True"):
            franchis.add(str(e.get("analysis_step")))
        elif e.get("type") == "analysis" and e.get("transcript"):
            h = HISTO.search(e["transcript"])
            etapes.append((str(e.get("analysis_step")), int(h.group(1)) if h else None))
    # un meme pas d'analyse peut couvrir plusieurs echanges avec le modele : le franchissement va au dernier
    dernier = {pas: i for i, (pas, _) in enumerate(etapes)}
    res, age, prec, depuis = [], 0, None, 10 ** 6
    for i, (pas, n) in enumerate(etapes):
        age += 1
        if n is not None:
            if prec is not None and n < prec - 4:
                depuis = 0
            prec = n
        ok = pas in franchis and dernier[pas] == i
        res.append((age, ok, depuis))
        depuis += 1
        if ok:
            age = 0
    return res


def taux(xs):
    n = len(xs)
    p = sum(xs) / n if n else 0.0
    return p, (math.sqrt(p * (1 - p) / n) if n else 0.0), n


def main():
    toutes = []
    for p in PASSES:
        for f in sorted(glob.glob(os.path.join(p, "artifacts", "*_events.jsonl"))):
            toutes.append(tours(f))
    plat = [t for partie in toutes for t in partie]
    print("%d parties, %d tours, %d franchissements, %d tours dans les %d suivant une vidange"
          % (len(toutes), len(plat), sum(t[1] for t in plat), sum(t[2] < K for t in plat), K))
    print("chance de franchir PAR TOUR, par anciennete sur le niveau :")
    print("  anciennete    apres vidange (%d tours)      autres tours                ecart" % K)
    somme_ap = somme_au = poids = 0.0
    for lo, hi in TRANCHES:
        ap = [t[1] for t in plat if lo <= t[0] <= hi and t[2] < K]
        au = [t[1] for t in plat if lo <= t[0] <= hi and t[2] >= K]
        pa, ea, na = taux(ap)
        pu, eu, nu = taux(au)
        print("  %3d-%3d       %5.1f %% +- %.1f (n=%4d)        %5.1f %% +- %.1f (n=%4d)     %+.1f pts" % (lo, hi, 100 * pa, 100 * ea, na, 100 * pu, 100 * eu, nu, 100 * (pa - pu)))
        if na:
            somme_ap += pa * na
            somme_au += pu * na
            poids += na
    print("a anciennete egale (ponderee par les tours apres vidange) : apres vidange %.1f %%, autres %.1f %%, rapport %.2f"
          % (100 * somme_ap / poids, 100 * somme_au / poids, (somme_ap / poids) / (somme_au / poids)))
    prof = collections.defaultdict(list)
    for t in plat:
        prof[min(t[2], 12)].append(t[1])
    print("chance par tour selon les tours ecoules depuis la vidange (toutes anciennetes) :")
    for k in sorted(prof):
        p, e, n = taux(prof[k])
        if n >= 30:
            print("  %s%2d tours : %5.1f %% +- %.1f (n=%d)" % ("> =" if k == 12 else "   ", k, 100 * p, 100 * e, n))


if __name__ == "__main__":
    main()
