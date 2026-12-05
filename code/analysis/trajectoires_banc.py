# -*- coding: utf-8 -*-
"""Trajectoires d'un banc : par jeu, par niveau, les appels, les actions, le temps d'appel, et si le niveau est franchi.
Sert a l'ordonnanceur (Argon L5, GPT L9) et aux previsions. Rend une liste de dicts ; imprime un resume."""
import json, os, sys, glob
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def trajectoires(bras, dossier=None):
    d = dossier or os.path.join(RACINE, "resultats_kaggle", "vague_samedi", bras, "journal")
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        niveaux, cur, gestes_niv, bilan = {}, None, {}, None
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if "jetons_sortie" in x:
                n = int(x.get("niveau") or 0)
                e = niveaux.setdefault(n, dict(niveau=n, appels=0, secondes=0.0, jetons=0, actions=0, franchi=False))
                e["appels"] += 1
                e["secondes"] += float(x.get("duree_s") or 0)
                e["jetons"] += int(x.get("jetons_sortie") or 0)
                cur = n
            elif "sortie" in x and cur is not None:
                niveaux[cur]["actions"] += len(x.get("gestes") or [])
                if "LEVEL COMPLETED" in (x.get("sortie") or "") or "GAME WON" in (x.get("sortie") or ""):
                    niveaux[cur]["franchi"] = True
            elif "bilan" in x:
                bilan = x["bilan"]
        liste = [niveaux[k] for k in sorted(niveaux)]
        for e in liste[:-1]:
            e["franchi"] = True               # un niveau suivant existe : celui-ci a ete franchi (meme par `play`)
        out[jeu] = dict(niveaux=liste, bilan=bilan)
    return out


if __name__ == "__main__":
    t = trajectoires(sys.argv[1] if len(sys.argv) > 1 else "l74")
    tot_app = sum(e["appels"] for j in t.values() for e in j["niveaux"])
    perdus = sum(e["appels"] for j in t.values() for e in j["niveaux"] if not e["franchi"])
    print("%d jeux, %d appels, %d sur des niveaux non franchis (%.0f %%)" % (len(t), tot_app, perdus, 100.0 * perdus / tot_app))
    for jeu, j in t.items():
        print("%-5s %s | fin : %s" % (jeu, " ".join("n%d:%d%s" % (e["niveau"] + 1, e["appels"], "+" if e["franchi"] else "x")
                                                for e in j["niveaux"]), (j["bilan"] or {}).get("raison_fin")))
