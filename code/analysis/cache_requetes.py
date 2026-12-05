# -*- coding: utf-8 -*-
"""cache_requetes.py (31/10, E130) : le cache de prefixe requete par requete, depuis les *_p0_requests.jsonl d'un bras.

Pour chaque requete : jetons d'invite, jetons en cache, et position par rapport a la requete precedente du meme jeu. Separe :
  - suite : l'invite prolonge la precedente, le cache devrait couvrir toute la conversation ;
  - rupture : l'invite est plus courte que la precedente (le harnais a coupe le contexte) ;
  - manque total : moins de 10 % en cache, manque partiel : l'invite est prolongee mais une grande part est recalculee.

    python analyse/cache_requetes.py banc-f5 banc-eb banc-temoin banc-r448n28eb
"""
import glob
import json
import os
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def requetes(f):
    for ligne in open(f, encoding="utf-8", errors="replace"):
        try:
            j = json.loads(ligne)
        except ValueError:
            continue
        u = j.get("usage")
        if isinstance(u, dict) and u.get("prompt_tokens"):
            yield dict(p=u["prompt_tokens"], c=(u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, g=u.get("completion_tokens") or 0,
                       img=(u.get("prompt_tokens_details") or {}).get("image_tokens") or 0, ev=j.get("event"), tour=j.get("request_index_within_turn"))


def main():
    for bras in sys.argv[1:] or ("banc-f5", "banc-eb"):
        lignes = []
        jeux = sorted(glob.glob(os.path.join(RACINE, "resultats_kaggle", "banc_31", bras, "*_p0_requests.jsonl")))
        for f in jeux:
            prec = None
            for r in requetes(f):
                r["sorte"] = "premiere" if prec is None else ("rupture" if r["p"] < prec["p"] + prec["g"] * 0.5 else "suite")
                r["manque"] = r["p"] - r["c"]
                r["attendu"] = 0 if prec is None else max(0, r["p"] - prec["p"] - prec["g"])   # ce qui est vraiment neuf : l'outil, l'image
                lignes.append(r)
                prec = r
        n = len(lignes)
        P, C = sum(r["p"] for r in lignes), sum(r["c"] for r in lignes)
        print("\n%s : %d jeux, %d requetes, invite moyenne %.0f, generes %.2f M, cache %.1f %%, recalcule %.1f M" % (
            bras, len(jeux), n, P / n, sum(r["g"] for r in lignes) / 1e6, 100 * C / P, (P - C) / 1e6))
        for s in ("premiere", "suite", "rupture"):
            L = [r for r in lignes if r["sorte"] == s]
            if L:
                pp, cc = sum(r["p"] for r in L), sum(r["c"] for r in L)
                print("  %-9s %5d req (%4.1f %%) invite moy %6.0f, cache %5.1f %%, recalcule %6.2f M" % (s, len(L), 100 * len(L) / n, pp / len(L), 100 * cc / max(1, pp), (pp - cc) / 1e6))
        S = [r for r in lignes if r["sorte"] == "suite"]
        if S:
            rien = [r for r in S if r["c"] < 0.1 * r["p"]]
            bon = [r for r in S if r["manque"] <= r["attendu"] + 2048]
            mil = [r for r in S if r["c"] >= 0.1 * r["p"] and r["manque"] > r["attendu"] + 2048]
            print("  suites : bonnes %d (%.1f %%), manque total %d (%.1f %%, %.2f M), manque partiel %d (%.1f %%, %.2f M) ; neuf attendu median %.0f, manque median %.0f" % (
                len(bon), 100 * len(bon) / len(S), len(rien), 100 * len(rien) / len(S), sum(r["manque"] for r in rien) / 1e6, len(mil), 100 * len(mil) / len(S), sum(r["manque"] for r in mil) / 1e6,
                statistics.median(r["attendu"] for r in S), statistics.median(r["manque"] for r in S)))
            if mil:
                print("  manque partiel : part en cache mediane %.2f, manque median %.0f" % (statistics.median(r["c"] / r["p"] for r in mil), statistics.median(r["manque"] for r in mil)))


if __name__ == "__main__":
    main()
