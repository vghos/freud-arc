# -*- coding: utf-8 -*-
"""STAGNATION DANS LE HARNAIS DE FRANZEN (30/10/2026) : le superviseur d'AVO (R2, E116) a-t-il de quoi agir ?

POURQUOI. Le superviseur d'AVO detecte la stagnation et reoriente l'agent. Chez nous, un rappel n'a de valeur que si
beaucoup de jetons partent dans de longs blocages ET que ces blocages finissent mal. Si les niveaux longs se debloquent
quand meme (le modele finit par trouver), un rappel ne ferait que parasiter son raisonnement.

Mesure, par niveau joue (partie, niveau) sur les 3 passes locales de Franzen :
  - appels d'analyse consacres au niveau, jetons generes estimes, niveau franchi ou non ;
  - au-dela de 40 appels : part des appels et des jetons, chance de franchir par tranche de 40 appels ;
  - jetons des niveaux jamais franchis (ceux que la partie abandonne en fin de budget).

    python analyse/stagnation_franzen.py
"""
import collections
import glob
import json
import os
import re

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = [os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")]
CAR_PAR_JETON = 3.2
SECTION = re.compile(r"^\[(THINKING|TOOL CALL: [^\]]+)\]$\n(.*?)(?=^\[[A-Z][A-Z :_\-a-z]+\]$|\Z)", re.M | re.S)
TRANCHE = 5


def niveaux(chemin):
    """Par niveau joue : (appels, jetons, franchi), dans l'ordre de la partie."""
    res = []
    appels = jetons = 0
    niveau = None
    for ligne in open(chemin, encoding="utf-8"):
        e = json.loads(ligne)
        if e.get("type") == "analysis" and e.get("transcript"):
            appels += 1
            jetons += sum(len(m.group(2)) for m in SECTION.finditer(e["transcript"])) / CAR_PAR_JETON
        elif e.get("type") == "action":
            # le dernier niveau d'un jeu gagne est marque run_complete, pas level_completed (101 + 8 = 109, le compte officiel)
            if str(e.get("level_completed")) == "True" or str(e.get("run_complete")) == "True":
                res.append((appels, jetons, True))
                appels = jetons = 0
            niveau = e.get("level")
    if appels:
        res.append((appels, jetons, False))
    return res, niveau


def main():
    tous = []
    for p in PASSES:
        for f in sorted(glob.glob(os.path.join(p, "artifacts", "*_events.jsonl"))):
            r, _ = niveaux(f)
            tous += r
    n_app = sum(a for a, _, _ in tous)
    n_jet = sum(j for _, j, _ in tous)
    fr = [x for x in tous if x[2]]
    nf = [x for x in tous if not x[2]]
    print("%d niveaux joues : %d franchis, %d non franchis | %d appels, %.2f M jetons estimes" % (len(tous), len(fr), len(nf), n_app, n_jet / 1e6))
    print("niveaux NON franchis : %.1f %% des appels, %.1f %% des jetons" % (100 * sum(a for a, _, _ in nf) / n_app, 100 * sum(j for _, j, _ in nf) / n_jet))
    au_dela = sum(max(0, a - TRANCHE) for a, _, _ in tous)
    print("appels au-dela du %de sur un meme niveau : %.1f %% du total" % (TRANCHE, 100 * au_dela / n_app))
    print("chance de franchir, sachant le niveau encore ouvert au debut de la tranche :")
    for k in range(0, 9):
        lo, hi = k * TRANCHE, (k + 1) * TRANCHE
        ouverts = [x for x in tous if x[0] > lo]
        ok = [x for x in ouverts if x[2] and x[0] <= hi]
        if ouverts:
            print("  appels %3d-%3d : %3d niveaux ouverts, %3d franchis dans la tranche (%.0f %%)" % (lo + 1, hi, len(ouverts), len(ok), 100 * len(ok) / len(ouverts)))
    longs = [x for x in tous if x[0] > TRANCHE]
    print("niveaux depassant %d appels : %d (%d finissent franchis, %.0f %%)" % (TRANCHE, len(longs), sum(x[2] for x in longs), 100 * sum(x[2] for x in longs) / max(1, len(longs))))
    med = sorted(a for a, _, _ in fr)
    print("appels par niveau franchi : mediane %d, 75e centile %d, 90e centile %d, max %d" % (med[len(med) // 2], med[3 * len(med) // 4], med[9 * len(med) // 10], med[-1]))


if __name__ == "__main__":
    main()
