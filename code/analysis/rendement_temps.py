# -*- coding: utf-8 -*-
"""Le rendement s'epuise-t-il avec le temps ? Pour chaque partie, la part des niveaux franchis dans la 1re moitie de
ses appels contre la 2e moitie ; nous (journaux) contre la solution publique (transcripts, appels du modele). En
soumission, chaque jeu a ~2,3 fois plus d'appels que sur le banc : un agent qui cale en 2e moitie n'en profite pas."""
import glob
import json
import os
import re
import sys


def moities(niveaux_par_appel):
    """niveaux_par_appel : liste du niveau courant a chaque appel -> (franchis 1re moitie, 2e moitie, appels)."""
    n = len(niveaux_par_appel)
    if n < 2:
        return 0, 0, n
    h = n // 2
    a = niveaux_par_appel[h - 1] - niveaux_par_appel[0]
    b = niveaux_par_appel[-1] - niveaux_par_appel[h - 1]
    return a, b, n


def nous(d):
    tot = [0, 0, 0]
    for f in glob.glob(os.path.join(d, "journal", "*.jsonl")):
        niv = [int(json.loads(l)["niveau"]) for l in open(f, encoding="utf-8") if '"jetons_sortie"' in l]
        a, b, n = moities(niv)
        tot[0] += a; tot[1] += b; tot[2] += n
    return tot


def franzen(d):
    tot = [0, 0, 0]
    for f in glob.glob(os.path.join(d, "transcripts", "*_p0.txt")):
        texte = open(f, encoding="utf-8", errors="replace").read()
        blocs = re.split(r"\n--- analysis_step=\d+ \| action=\d+ \| [0-9:]+ \| [a-z-]+ ---\n", "\n" + texte)
        niv = []
        for b in blocs[1:]:
            m = re.search(r"Current state: step \d+, level (\d+)\.", b)
            if m:
                niv += [int(m.group(1))] * max(1, b.count("[MODEL RESPONSE META]"))
        a, b, n = moities(niv)
        tot[0] += a; tot[1] += b; tot[2] += n
    return tot


for nom, t in [("solution publique", franzen(sys.argv[1]))] + [(os.path.basename(d), nous(d)) for d in sys.argv[2:]]:
    print("%-18s niveaux franchis : 1re moitie des appels %3d, 2e moitie %3d (%.0f %% en 2e moitie) ; %d appels" % (
        nom, t[0], t[1], 100 * t[1] / max(1, t[0] + t[1]), t[2]))
