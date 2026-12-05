# -*- coding: utf-8 -*-
"""MESURE HORS LIGNE DU LEVIER « COSINUS » (27/10, recherche_geometrie_27-10.md § 2.5 ; l'utilisateur : « tout doit
etre teste ») : nos reflexions tournent-elles en rond, et combien de jetons un arret a convergence economiserait-il ?

Sans GPU, sur les journaux : chaque reflexion est coupee en morceaux (~40 mots) ; un morceau est REDONDANT si son cosinus
(sac de mots) avec un morceau anterieur depasse --seuil. L'arret simule coupe la reflexion au premier endroit ou
--suite morceaux redondants se suivent (la famille RCPD / PUMA : la reflexion a converge, elle se repete). On compte :
la part des jetons ecrits dans des morceaux redondants, la part qu'un tel arret economiserait, et les reflexions coupees
par le plafond (fin = length), ou tout l'appel est perdu.

    python analyse/mesure_redondance.py [--seuil 0.8] [--suite 3] [dossiers de journaux...]
"""
import argparse
import collections
import glob
import json
import math
import os
import re

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAUT = [os.path.join(RACINE, "resultats_kaggle", "par4m", b, "journal") for b in ("l78", "l78x10")] + \
    [os.path.join(RACINE, "resultats_kaggle", "par_24", p, b, "journal")
     for p, bs in (("par1", ("l74r", "l80", "l81p", "l83o")), ("par2", ("l75s", "l76", "l78", "l79"))) for b in bs]
MOTS_VIDES = set("the a an of to and or is are be it this that in on at for with as by so if then i we let me my "
                 "maybe but not no yes do does did was were has have had can could would should will just".split())


def morceaux(texte, taille=40):
    mots = re.findall(r"[a-z]+|\d+", (texte or "").lower())
    return [mots[i:i + taille] for i in range(0, len(mots), taille)]


def vecteur(mots):
    return collections.Counter(m for m in mots if m not in MOTS_VIDES)


def cosinus(a, b):
    num = sum(v * b.get(k, 0) for k, v in a.items())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seuil", type=float, default=0.8)
    ap.add_argument("--suite", type=int, default=3)
    ap.add_argument("dossiers", nargs="*", default=DEFAUT)
    a = ap.parse_args()
    C = collections.Counter()
    par_bras = collections.defaultdict(collections.Counter)
    for d in a.dossiers:
        bras = os.path.basename(os.path.dirname(d))
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                if "raisonnement" not in r or not isinstance(r.get("raisonnement"), str):
                    continue
                jetons = int(r.get("jetons_sortie") or 0)
                ms = morceaux(r["raisonnement"])
                vs = [vecteur(m) for m in ms]
                red = [i > 0 and len(ms[i]) >= 20 and max(cosinus(vs[i], vs[j]) for j in range(i)) >= a.seuil
                       for i in range(len(ms))]
                n_mots = sum(len(m) for m in ms) or 1
                part_red = sum(len(ms[i]) for i in range(len(ms)) if red[i]) / n_mots
                coupe = next((i for i in range(len(ms)) if all(red[i:i + a.suite]) and len(red[i:i + a.suite]) == a.suite),
                             None)
                part_eco = sum(len(m) for m in ms[coupe:]) / n_mots if coupe is not None else 0.0
                for c in (C, par_bras[bras]):
                    c["appels"] += 1
                    c["jetons"] += jetons
                    c["jetons_redondants"] += jetons * part_red
                    c["jetons_economises"] += jetons * part_eco
                    c["appels_arretes"] += coupe is not None
                    if r.get("fin") == "length":
                        c["coupes_plafond"] += 1
                        c["jetons_coupes"] += jetons
                    if jetons > 4000:
                        c["appels_4000"] += 1
                        c["jetons_4000"] += jetons
    def ligne(nom, c):
        j = max(1, c["jetons"])
        return ("%-8s %6d appels, %5.1f M jetons ecrits ; redondants %4.1f %% ; arret a convergence : %4.1f %% des appels, "
                "%4.1f %% des jetons ; coupes par le plafond %4d (%4.1f %% des jetons) ; > 4 000 jetons : %4.1f %% des "
                "appels, %4.1f %% des jetons" % (
                    nom, c["appels"], c["jetons"] / 1e6, 100 * c["jetons_redondants"] / j,
                    100.0 * c["appels_arretes"] / max(1, c["appels"]), 100 * c["jetons_economises"] / j,
                    c["coupes_plafond"], 100.0 * c["jetons_coupes"] / j, 100.0 * c["appels_4000"] / max(1, c["appels"]),
                    100.0 * c["jetons_4000"] / j))
    print("seuil cosinus %.2f, %d morceaux redondants de suite pour l'arret" % (a.seuil, a.suite))
    for b in sorted(par_bras):
        print(ligne(b, par_bras[b]))
    print(ligne("TOUS", C))


if __name__ == "__main__":
    main()
