# -*- coding: utf-8 -*-
"""COMPARAISON DES BRAS D'UNE SERIE (v57/v58, Colab ou Kaggle) SELON LES CRITERES ECRITS AVANT L'ESSAI (14/10/2026)

Pour chaque bras (un dossier avec journal/*.jsonl et feuilles.jsonl) :
  - niveaux enregistres par la passerelle (le verdict), par jeu ; feuille fermee pour inactivite ?
  - processus : part d'appels sans action, appels par niveau franchi (analyse/appels_sans_action.py) ;
  - audit de fouille (analyse/audit_fouille.py : un jeu qui lit son propre code ne compte pas).
Puis, pour chaque traitement contre son temoin : critere de processus (part d'appels sans action -15 points ET appels
par niveau en baisse), resultat (test du signe sur les jeux qui different, total de niveaux), detail dev / controle.

    python analyse/compare_bras.py <dossier des resultats> [--paires v57b:v57a,v58b:v58a]
    (les resultats Colab : kaggle datasets download cakpovital/freud-arc-resultats-colab -p ... --unzip)
"""
import argparse
import glob
import json
import math
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from appels_sans_action import appels_de, classe                  # noqa: E402
from audit_fouille import audite                                   # noqa: E402
from survie_niveaux import niveaux_tentes                          # noqa: E402

RACINE = os.path.dirname(ICI)


def niveaux_passerelle(dossier):
    """{jeu: niveaux} d'apres les feuilles fermees (la plus recente par jeu), et fermeture pour inactivite."""
    f = os.path.join(dossier, "feuilles.jsonl")
    par_jeu, inactivite = {}, False
    if not os.path.exists(f):
        return par_jeu, None
    for ligne in open(f, encoding="utf-8"):
        c = json.loads(ligne)
        inactivite = inactivite or bool(c.get("_inactivite"))
        for e in c.get("environments") or []:
            par_jeu[(e.get("id") or "?")[:4]] = max([r.get("levels_completed") or 0 for r in e.get("runs") or []] or [0])
    return par_jeu, inactivite


def processus(dossier):
    n, sans, niv = 0, 0, 0
    for f in glob.glob(os.path.join(dossier, "journal", "*.jsonl")):
        A = appels_de(f)
        for a in A:
            if a["joue"] is None:
                continue
            n += 1
            sans += classe(a) != "joue"
        niv += max([int(a["niveau"]) for a in A] or [0])
    franchis = sorted(x for f in glob.glob(os.path.join(dossier, "journal", "*.jsonl"))
                      for (_, x, ok) in niveaux_tentes(f) if ok)
    mediane = franchis[len(franchis) // 2] if franchis else float("nan")
    return dict(appels=n, part_sans_action=sans / max(1, n), appels_par_niveau=n / max(1, niv),
                mediane_par_niveau_franchi=mediane)


def signe(gagne, perd):
    """p bilateral du test du signe."""
    n = gagne + perd
    if n == 0:
        return 1.0
    k = min(gagne, perd)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dossier")
    ap.add_argument("--paires", default="v57b:v57a,v58b:v58a")
    a = ap.parse_args()
    partage = json.load(open(os.path.join(RACINE, "jeux_partage.json"), encoding="utf-8"))
    dev = set(j[:4] for j in partage["developpement"])
    bras = {}
    for d in sorted(glob.glob(os.path.join(a.dossier, "**", "feuilles.jsonl"), recursive=True)):
        nom = os.path.basename(os.path.dirname(d))
        dossier = os.path.dirname(d)
        niveaux, inact = niveaux_passerelle(dossier)
        n_aud, k_aud, _, lect = audite(os.path.join(dossier, "journal"))
        propres = [l for l in lect if l[0] in l[1] and l[3]]
        bras[nom] = dict(niveaux=niveaux, inactivite=inact, proc=processus(dossier), fouille=k_aud, lu_soi=propres)
        p = bras[nom]["proc"]
        print("%-5s %3d niveaux | sans action %.0f %% | mediane %s appels par niveau franchi (%.1f au total) | %d appels"
              " | fouille %d%s%s" % (
            nom, sum(niveaux.values()), 100 * p["part_sans_action"], p["mediane_par_niveau_franchi"],
            p["appels_par_niveau"], p["appels"], k_aud,
            " | FEUILLE FERMEE POUR INACTIVITE" if inact else "", " | LECTURE DE SON CODE : %s" % propres if propres else ""))
    for paire in a.paires.split(","):
        b, t = paire.split(":")
        if b not in bras or t not in bras:
            continue
        B, T = bras[b], bras[t]
        jeux = sorted(set(B["niveaux"]) | set(T["niveaux"]))
        mieux = [j for j in jeux if B["niveaux"].get(j, 0) > T["niveaux"].get(j, 0)]
        moins = [j for j in jeux if B["niveaux"].get(j, 0) < T["niveaux"].get(j, 0)]
        d_sans = 100 * (B["proc"]["part_sans_action"] - T["proc"]["part_sans_action"])
        d_app = B["proc"]["mediane_par_niveau_franchi"] - T["proc"]["mediane_par_niveau_franchi"]
        print("\n%s contre %s" % (b, t))
        print("  processus : sans action %+.0f points (critere <= -15), mediane des appels par niveau franchi %+.1f (critere < 0) -> %s" % (
            d_sans, d_app, "TENU" if (d_sans <= -15 and d_app < 0) else "non tenu"))
        tb, tt = sum(B["niveaux"].values()), sum(T["niveaux"].values())
        print("  resultat : %d contre %d niveaux ; mieux sur %d jeux %s, moins bien sur %d %s ; signe p = %.2f" % (
            tb, tt, len(mieux), mieux, len(moins), moins, signe(len(mieux), len(moins))))
        for nom_part, part in (("developpement", dev), ("controle", set(jeux) - dev)):
            print("    %s : %d contre %d" % (nom_part, sum(B["niveaux"].get(j, 0) for j in part),
                                         sum(T["niveaux"].get(j, 0) for j in part)))


if __name__ == "__main__":
    main()
