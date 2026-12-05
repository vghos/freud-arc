# -*- coding: utf-8 -*-
"""OU VA LE SCORE DE FRANZEN : niveaux non franchis ou niveaux franchis trop lentement ? (29/10/2026)

Le score d'un niveau est (actions humaines / actions de l'agent)^2, plafonne a 1,15 : un niveau franchi en 2x plus d'actions
qu'un humain ne vaut que 0,25. On decompose, sur nos passes locales du harnais de Franzen (benchmark.json : base_actions_per_level
= reference humaine, actions_per_level = l'agent), le score obtenu contre deux plafonds :
  - EFFICACITE : les memes niveaux franchis, mais au rythme humain (score 1 par niveau franchi) ;
  - COUVERTURE : chaque jeu termine au rythme observe sur ses niveaux franchis.
Plus le ratio agent/humain par rang de niveau, et la part d'actions en exces.

    python analyse/efficacite_franzen.py
"""
import json
import os
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from freud_arc.banc import score_jeu                                                  # noqa: E402

PASSES = {"franzen2h": os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          "sortie_franzen": os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          "franzen_meta": os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")}


def main():
    lignes = []
    for passe, d in PASSES.items():
        f = os.path.join(d, "benchmark.json")
        if not os.path.exists(f):
            print("absent :", f)
            continue
        for g in json.load(open(f, encoding="utf-8"))["game_runs"]:
            base, act, n = g["base_actions_per_level"], g["actions_per_level"], g["levels_completed"]
            faits = [a if i < n else 0 for i, a in enumerate(act)]
            lignes.append(dict(passe=passe, jeu=g["game_id"].split("-")[0], base=base, act=act, n=n, faits=faits,
                               officiel=g["final_score"]))
    print("parties : %d" % len(lignes))
    ecart = [abs(100 * score_jeu(l["faits"], l["base"], 1.15) - l["officiel"]) for l in lignes]
    print("controle de la formule : ecart max au score du banc %.3f point" % max(ecart))

    reel = statistics.mean(100 * score_jeu(l["faits"], l["base"], 1.15) for l in lignes)
    # efficacite : niveaux franchis au rythme humain exact
    effic = statistics.mean(100 * score_jeu([b if i < l["n"] else 0 for i, b in enumerate(l["base"])], l["base"], 1.15)
                            for l in lignes)
    print("\nscore moyen observe            : %5.2f" % reel)
    print("memes niveaux, rythme humain   : %5.2f  (x%.2f)" % (effic, effic / reel))
    # couverture : chaque jeu finit tous ses niveaux, au ratio moyen observe sur ses niveaux franchis
    couv = []
    for l in lignes:
        r = [l["base"][i] / l["act"][i] for i in range(l["n"]) if l["act"][i] > 0]
        rm = statistics.mean(r) if r else 0.5
        couv.append(100 * score_jeu([l["base"][i] / rm for i in range(len(l["base"]))], l["base"], 1.15))
    print("tous les niveaux, rythme observe: %5.2f  (x%.2f)" % (statistics.mean(couv), statistics.mean(couv) / reel))

    print("\nratio agent/humain sur les niveaux franchis, par rang de niveau :")
    print("%-6s %6s %8s %8s %8s %10s" % ("rang", "n", "mediane", "moyen", "score", "exces act."))
    tous = []
    for k in range(10):
        r = [l["act"][k] / l["base"][k] for l in lignes if k < l["n"] and l["act"][k] > 0]
        if not r:
            continue
        s = statistics.mean(min(1.15, (1 / x) ** 2) for x in r)
        ex = sum(l["act"][k] - l["base"][k] for l in lignes if k < l["n"] and l["act"][k] > 0)
        tous += r
        print("%-6d %6d %8.2f %8.2f %8.2f %10d" % (k + 1, len(r), statistics.median(r), statistics.mean(r), s, ex))
    print("tous   %6d %8.2f %8.2f" % (len(tous), statistics.median(tous), statistics.mean(tous)))
    seuils = [1.0, 1.5, 2.0, 3.0, 5.0]
    print("part des niveaux franchis a moins de x fois l'humain :",
          ", ".join("%.1fx %d %%" % (s, 100 * sum(x <= s for x in tous) / len(tous)) for s in seuils))

    # actions : franchis (dont exces) contre niveau en cours (non franchi) a la fin
    a_fr = sum(sum(l["act"][:l["n"]]) for l in lignes)
    a_ex = sum(sum(max(0, l["act"][i] - l["base"][i]) for i in range(l["n"])) for l in lignes)
    a_nf = sum(sum(l["act"][l["n"]:]) for l in lignes)
    print("\nactions : niveaux franchis %d (dont exces sur l'humain %d = %d %%), niveaux non franchis %d"
          % (a_fr, a_ex, 100 * a_ex / max(1, a_fr), a_nf))
    # le prix d'agir plus : memes niveaux franchis, k fois plus d'actions chacun (le plafond de 1,15 absorbe une partie)
    print("cout d'agir plus (memes niveaux, k x actions) :", ", ".join(
        "x%.1f -> %.2f" % (k, statistics.mean(100 * score_jeu([a * k for a in l["faits"]], l["base"], 1.15) for l in lignes))
        for k in (1.2, 1.4, 1.6, 2.0)))
    jet = sum(x.get("generated_tokens", 0) for d in PASSES.values() if os.path.exists(os.path.join(d, "benchmark.json"))
              for g in json.load(open(os.path.join(d, "benchmark.json"), encoding="utf-8"))["game_runs"] for x in g["history"])
    print("jetons generes par action : %.0f ; actions humaines par jeu (somme des niveaux) : mediane %d"
          % (jet / max(1, a_fr + a_nf), statistics.median(sum(l["base"]) for l in lignes)))

    print("\npar jeu (moyenne des passes) : score, niveaux, ratio median agent/humain sur les franchis")
    jeux = sorted({l["jeu"] for l in lignes})
    for j in jeux:
        ls = [l for l in lignes if l["jeu"] == j]
        r = [l["act"][i] / l["base"][i] for l in ls for i in range(l["n"]) if l["act"][i] > 0]
        print("  %-5s %6.1f  %4.1f/%-2d  %s" % (j, statistics.mean(100 * score_jeu(l["faits"], l["base"], 1.15) for l in ls),
                                            statistics.mean(l["n"] for l in ls), len(ls[0]["base"]),
                                            ("%.2f" % statistics.median(r)) if r else "-"))


if __name__ == "__main__":
    main()
