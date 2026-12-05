# -*- coding: utf-8 -*-
"""VERIFICATION DES AFFIRMATIONS DE LA RELECTURE N° 8 (Argon, Sonnet) SUR LES JOURNAUX D'UN BRAS (18/10).
Sur chaque appel : jetons ecrits, fin (outil ou longueur), boucle de repetition dans la reflexion, refus de
l'anti-paralysie, NameError, gestes joues (dont les RESET automatiques apres une mort), compactions.

    python analyse/verifie_relecture_n8.py resultats_kaggle/vague_samedi/l74
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter


def boucle(txt, n=200, k=3):
    """Vrai si une sous-chaine de n caracteres revient au moins k fois (detecteur propose par Sonnet)."""
    if not txt or len(txt) < n * k:
        return False
    vus = Counter(txt[i:i + n] for i in range(0, len(txt) - n, 50))
    return max(vus.values()) >= k


def appels(f):
    L = [json.loads(l) for l in open(f, encoding="utf-8")]
    out, cur = [], None
    for x in L:
        if "compaction" in x:
            out.append(dict(compaction=True))
            continue
        if "jetons_sortie" in x:
            cur = dict(x)
            out.append(cur)
        elif "sortie" in x and cur is not None and "sortie_txt" not in cur:
            cur["sortie_txt"] = x.get("sortie") or ""
            cur["gestes_l"] = x.get("gestes") or []
    return out


def main(d):
    tous = []
    for f in sorted(glob.glob(os.path.join(d, "journal", "*.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        A = appels(f)
        C = [a for a in A if not a.get("compaction")]
        for i, a in enumerate(A):
            if a.get("compaction"):
                continue
            a["jeu"] = jeu
            a["compaction_suit"] = (i + 1 < len(A) and A[i + 1].get("compaction"))
        # l'appel qui franchit un niveau : le niveau de l'appel suivant est plus grand
        for i, a in enumerate(C):
            a["franchit"] = (i + 1 < len(C) and C[i + 1]["niveau"] > a["niveau"])
            a["mort"] = sum(1 for g in a.get("gestes_l", []) if g and g[0] == "RESET")
        tous += C
    n = len(tous)
    js = [int(a.get("jetons_sortie") or 0) for a in tous]
    fr = [a for a in tous if a["franchit"]]
    jf = sorted(int(a.get("jetons_sortie") or 0) for a in fr)
    print("appels %d ; niveaux franchis (appels gagnants) %d" % (n, len(fr)))
    for s in (3500, 4096, 6000, 8000, 12000, 16000):
        k = sum(1 for j in js if j >= s)
        kf = sum(1 for j in jf if j >= s)
        print("  >= %5d jetons : %4d appels (%.1f %%) ; dont gagnants %d sur %d" % (s, k, 100.0 * k / n, kf, len(fr)))
    print("  gagnants : mediane %d, 90e centile %d, max %d" % (statistics.median(jf), jf[int(0.9 * len(jf))], jf[-1]))
    lg = [a for a in tous if a.get("fin") == "length"]
    print("  appels coupes par la longueur (fin = length) : %d ; suivis d'une compaction : %d" % (
        len(lg), sum(1 for a in lg if a["compaction_suit"])))
    bl = [a for a in tous if boucle(a.get("raisonnement") or "")]
    print("  reflexions en boucle (200 car. x3) : %d appels ; jetons medians %d ; coupes par la longueur %d ; gagnants %d"
          % (len(bl), statistics.median([int(a["jetons_sortie"]) for a in bl]) if bl else 0,
             sum(1 for a in bl if a.get("fin") == "length"), sum(1 for a in bl if a["franchit"])))
    # part du temps : la duree d'un appel suit les jetons ecrits
    du = sum(float(a.get("duree_s") or 0) for a in tous)
    dl = sum(float(a.get("duree_s") or 0) for a in tous if int(a.get("jetons_sortie") or 0) >= 6000)
    print("  temps d'appel total %.0f s ; dont appels >= 6000 jetons : %.0f s (%.0f %%)" % (du, dl, 100 * dl / max(du, 1)))
    ref = [a for a in tous if "REFUSED" in (a.get("sortie_txt") or "")]
    ne = [a for a in tous if "NameError" in (a.get("sortie_txt") or "")]
    tb = [a for a in tous if "Traceback" in (a.get("sortie_txt") or "") or "Error" in (a.get("sortie_txt") or "")[:400]]
    print("refus %d (%.1f %%) ; NameError %d ; sorties en erreur %d" % (len(ref), 100.0 * len(ref) / n, len(ne), len(tb)))
    # un refus precede d'au moins un appel en erreur parmi les 3 precedents du meme jeu
    idx = {id(a): i for i, a in enumerate(tous)}
    prec_err = 0
    for a in ref:
        i = idx[id(a)]
        prev = [b for b in tous[max(0, i - 3):i] if b["jeu"] == a["jeu"]]
        if any(("Error" in (b.get("sortie_txt") or "")) for b in prev):
            prec_err += 1
    print("  refus dont un des 3 appels precedents etait en erreur : %d" % prec_err)
    morts = Counter()
    for a in tous:
        if a["mort"]:
            morts[a["jeu"]] += a["mort"]
    print("RESET automatiques apres une mort : %d, par jeu : %s" % (sum(morts.values()), dict(morts.most_common())))
    comp = sum(1 for a in tous if a["compaction_suit"])
    comp_long = sum(1 for a in tous if a["compaction_suit"] and int(a.get("jetons_sortie") or 0) >= 10000)
    print("compactions %d ; juste apres un appel de 10 000 jetons ou plus : %d" % (comp, comp_long))


if __name__ == "__main__":
    main(sys.argv[1])
