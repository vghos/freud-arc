# -*- coding: utf-8 -*-
"""cache_manques.py (31/10, E130) : qu'ont en commun les requetes qui perdent tout le cache ?

Pour chaque suite (l'invite prolonge la precedente) : manque total si moins de 10 % en cache. On croise avec la longueur de la reponse
precedente, sa fin (finish_reason), la position dans le tour, le jeu, le rang de la requete dans le jeu, et le manque de la requete d'avant.

    python analyse/cache_manques.py banc-eb
"""
import glob
import json
import os
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def champ(ligne, cle):
    i = ligne.rfind('"%s":' % cle)
    if i < 0:
        return None
    j = i + len(cle) + 3
    k = j
    while k < len(ligne) and ligne[k] not in ",}":
        k += 1
    return ligne[j:k].strip().strip('"')


def lit(f):
    """Sans decoder les images : le champ usage est en fin de ligne."""
    for ligne in open(f, encoding="utf-8", errors="replace"):
        fin = ligne[-1500:]
        p, c, g = champ(fin, "prompt_tokens"), champ(fin, "cached_tokens"), champ(fin, "completion_tokens")
        if p and p.isdigit():
            yield dict(p=int(p), c=int(c) if c and c.isdigit() else 0, g=int(g) if g and g.isdigit() else 0, fin=champ(fin, "finish_reason"), rang=champ(fin, "request_index_within_turn"),
                       ev=champ(fin, "event"))


def tranche(v, bornes):
    for b in bornes:
        if v < b:
            return "<%d" % b
    return ">=%d" % bornes[-1]


def main():
    for bras in sys.argv[1:] or ("banc-eb",):
        lignes = []
        par_jeu = {}
        for f in sorted(glob.glob(os.path.join(RACINE, "resultats_kaggle", "banc_31", bras, "*_p0_requests.jsonl"))):
            jeu = os.path.basename(f)[:5]
            prec, rang = None, 0
            for r in lit(f):
                rang += 1
                if prec is not None and r["p"] >= prec["p"] + prec["g"] * 0.5:
                    r.update(total=r["c"] < 0.1 * r["p"], g_prec=prec["g"], fin_prec=prec["fin"], jeu=jeu, rang_jeu=rang, total_prec=prec.get("total", False), neuf=r["p"] - prec["p"] - prec["g"],
                             taille=r["p"])
                    lignes.append(r)
                    par_jeu.setdefault(jeu, []).append(r["total"])
                prec = r
        n = len(lignes)
        t = sum(r["total"] for r in lignes)
        print("\n%s : %d suites, %d manques totaux (%.1f %%)" % (bras, n, t, 100 * t / max(1, n)))

        def croise(nom, cle):
            d = {}
            for r in lignes:
                d.setdefault(cle(r), []).append(r["total"])
            print(" ", nom, " | ".join("%s: %d/%d=%.0f%%" % (k, sum(v), len(v), 100 * sum(v) / len(v)) for k, v in sorted(d.items(), key=lambda x: str(x[0]))))

        croise("reponse precedente (jetons)", lambda r: tranche(r["g_prec"], (64, 256, 1024, 4096)))
        croise("taille de l'invite", lambda r: tranche(r["taille"], (20000, 50000, 80000, 110000)))
        croise("neuf depuis la precedente", lambda r: tranche(r["neuf"], (500, 2000, 8000)))
        croise("fin precedente", lambda r: r["fin_prec"])
        croise("manque juste avant", lambda r: r["total_prec"])
        croise("rang dans le jeu", lambda r: tranche(r["rang_jeu"], (10, 30, 60, 100)))
        print("  par jeu :", " ".join("%s %d/%d" % (j, sum(v), len(v)) for j, v in sorted(par_jeu.items())))


if __name__ == "__main__":
    main()
