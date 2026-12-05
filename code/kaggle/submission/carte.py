"""La feuille de score finale d'une repetition (cadre.log du cadre officiel), jeu par jeu.

    python kaggle/soumission_v5/carte.py kaggle/soumission_v5/sortie_repetition [...]
"""
import json
import os
import sys


def carte(d):
    t = open(os.path.join(d, "cadre.log"), encoding="utf-8", errors="replace").read()
    k = t.rfind('"competition_mode"')
    prof, i = 0, k
    while i > 0:                                   # remonte jusqu'a l'accolade ouvrante qui equilibre
        c = t[i]
        if c == "}":
            prof += 1
        elif c == "{":
            if prof == 0:
                break
            prof -= 1
        i -= 1
    return json.loads(t[i:t.find("\n}", k) + 2])


for d in sys.argv[1:]:
    sc = carte(d)
    joues = [e for e in sc.get("environments", []) if e.get("actions")]
    score_joues = sum(e.get("score") or 0 for e in joues) / max(1, len(joues))
    print("%s : %d niveaux, %d actions ; score %.2f sur %d environnements, soit %.2f %% sur les %d joues" % (
        d, sc["total_levels_completed"], sc["total_actions"], sc.get("score") or 0, sc["total_environments"],
        score_joues, len(joues)))
    for e in sorted(joues, key=lambda e: -(e.get("score") or 0)):
        print("   %-14s score %6.2f  niveaux %2s  actions %4s" % (
            str(e.get("id"))[:14], e.get("score") or 0, e.get("levels_completed"), e.get("actions")))
