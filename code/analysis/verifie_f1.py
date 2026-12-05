# -*- coding: utf-8 -*-
"""VERIFICATION DE L'ESSAI DE PLOMBERIE f1 (18/10 ; criteres ecrits AVANT, journal E79).

Criteres :
  1. aucune trace d'erreur Python dans le journal du cadre ; feuille fermee par le cadre (pas par inactivite) ;
  2. les appels d'outils recolles en flux : >= 95 % des reponses « tool_calls » portent un appel lisible (JSON avec code
     ou actions) ;
  3. replis du flux rares (sans flux apres un flux illisible) ;
  4. pas de MemoryError a l'import (plafond memoire des REPL) ;
  5. des instantanes de conversation au debut des niveaux.
Comptes : elagages, boucles coupees, audits, reponses forcees, usage de probe/solve/check_model/canon.

    python analyse/verifie_f1.py resultats_kaggle/f1
"""
import glob
import json
import os
import statistics
import sys
from collections import Counter


def main(d):
    ok_tout = True
    cadre = open(os.path.join(d, "cadre.log"), encoding="utf-8", errors="replace").read() if os.path.exists(
        os.path.join(d, "cadre.log")) else ""
    tb = cadre.count("Traceback")
    feuilles = [json.loads(l) for l in open(os.path.join(d, "feuilles.jsonl"), encoding="utf-8")] if os.path.exists(
        os.path.join(d, "feuilles.jsonl")) else []
    inactif = any(f.get("_inactivite") for f in feuilles)
    print("1. traces d'erreur dans le cadre : %d ; feuilles : %d ; fermee par inactivite : %s" % (tb, len(feuilles), inactif))
    ok_tout &= tb == 0 and feuilles and not inactif
    rep_tc = lisibles = 0
    bilans, ctx, memoire, outils = [], 0, 0, Counter()
    jetons, durees, n_appels = [], [], 0
    for f in sorted(glob.glob(os.path.join(d, "journal", "*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if "bilan" in x:
                bilans.append(x["bilan"])
            if "contexte" in x:
                ctx += 1
            if "jetons_sortie" in x:
                n_appels += 1
                jetons.append(int(x.get("jetons_sortie") or 0))
                durees.append(float(x.get("duree_s") or 0))
                if x.get("fin") == "tool_calls":
                    rep_tc += 1
                    try:
                        a = json.loads((x.get("appels") or [""])[0])
                        lisibles += bool(a.get("code") or a.get("actions"))
                    except (ValueError, IndexError):
                        pass
                for brut in x.get("appels") or []:
                    for o in ("probe(", "solve(", "check_model(", "canon("):
                        if o in brut:
                            outils[o] += 1
            if "sortie" in x and "MemoryError" in (x.get("sortie") or ""):
                memoire += 1
    taux = lisibles / max(1, rep_tc)
    print("2. reponses tool_calls : %d ; appel lisible : %d (%.1f %%)" % (rep_tc, lisibles, 100 * taux))
    ok_tout &= taux >= 0.95
    s = Counter()
    for b in bilans:
        for k, v in b.items():
            if isinstance(v, (int, float)):
                s[k] += v
    print("3. bilans de %d parties : %s" % (len(bilans), dict(s)))
    ok_tout &= s.get("replis_flux", 0) <= max(3, 0.02 * n_appels)
    print("4. sorties avec MemoryError : %d" % memoire)
    ok_tout &= memoire == 0
    print("5. instantanes de conversation : %d" % ctx)
    ok_tout &= ctx > 0
    print("comptes : %d appels ; jetons ecrits mediane %s, max %s ; duree mediane %.1f s ; outils %s" % (
        n_appels, statistics.median(jetons) if jetons else "-", max(jetons) if jetons else "-",
        statistics.median(durees) if durees else 0, dict(outils)))
    print("VERDICT : %s" % ("plomberie VALIDEE" if ok_tout else "a examiner"))


if __name__ == "__main__":
    main(sys.argv[1])
