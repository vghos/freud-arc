# -*- coding: utf-8 -*-
"""Pourquoi notre rendement baisse au fil de la partie ? Le rendement (niveaux franchis pour 100 appels) selon
(1) la taille du contexte au moment de l'appel, (2) le nombre de compactions deja subies dans le niveau, (3) le rang du
niveau et l'anciennete dans le niveau (appels deja passes sur ce niveau)."""
import glob
import json
import os
import sys
from collections import defaultdict

par_ctx, par_comp, par_anc = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, "journal", "*.jsonl")):
        L = [json.loads(l) for l in open(f, encoding="utf-8")]
        comp_niveau, anc, niv_prec = 0, 0, None
        appels = []
        for x in L:
            if "compaction" in x:
                comp_niveau += 1
                continue
            if "jetons_sortie" not in x:
                continue
            n = int(x["niveau"])
            if n != niv_prec:
                comp_niveau, anc, niv_prec = 0, 0, n
            appels.append((x, comp_niveau, anc))
            anc += 1
        for i, (x, comp, anc) in enumerate(appels):
            franchi = i + 1 < len(appels) and int(appels[i + 1][0]["niveau"]) > int(x["niveau"])
            ctx = int(x.get("jetons_entree") or 0)
            k_ctx = "<15k" if ctx < 15000 else ("15-30k" if ctx < 30000 else ("30-45k" if ctx < 45000 else ">=45k"))
            k_comp = min(comp, 3)
            k_anc = "0-19" if anc < 20 else ("20-39" if anc < 40 else ("40-79" if anc < 80 else ">=80"))
            for tab, k in ((par_ctx, k_ctx), (par_comp, k_comp), (par_anc, k_anc)):
                tab[k][0] += 1
                tab[k][1] += franchi
for nom, tab, ordre in (("taille du contexte", par_ctx, ["<15k", "15-30k", "30-45k", ">=45k"]),
                        ("compactions deja subies dans le niveau", par_comp, [0, 1, 2, 3]),
                        ("appels deja passes sur le niveau", par_anc, ["0-19", "20-39", "40-79", ">=80"])):
    print(nom + " :")
    for k in ordre:
        n, f = tab[k]
        if n:
            print("   %-8s %5d appels, %3d niveaux franchis -> %.2f par 100 appels" % (k, n, f, 100.0 * f / n))
