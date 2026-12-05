# -*- coding: utf-8 -*-
"""FREQUENCE DES DEFAUTS DE LA RELECTURE N° 10 (19/10) SUR LES 2 346 APPELS DE S4d (l74), avec la regle des relecteurs :
un defaut est GENERAL s'il touche au moins 2 % des appels ou au moins 3 jeux. Les sorties d'outil sont journalisees a
3 000 caracteres : les comptes sont des bornes basses.

    python analyse/frequences_n10.py [bras]
"""
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
GESTES = ("UP:", "DOWN:", "LEFT:", "RIGHT:", "SPACE:", "CLICK(", "UNDO:")
ZONE_HUD = re.compile(r"at rows (0-0|6[0-3]-6[0-3]) cols|at \((0|6[0-3]),\d+\)|cols (0-0|63-63)\b|1x6[0-4]|6[0-4]x1\b")


def appels(f):
    out, cur = [], None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = dict(code="\n".join(x.get("appels") or []), sortie="", gestes=0, niveau=int(x.get("niveau") or 0),
                       jetons=int(x.get("jetons_sortie") or 0))
            out.append(cur)
        elif "sortie" in x and cur is not None:
            cur["sortie"] = x.get("sortie") or ""
            cur["gestes"] = len([g for g in (x.get("gestes") or []) if g and g[0] != "RESET"])
    return out


def main():
    bras = sys.argv[1] if len(sys.argv) > 1 else "l74"
    dossier = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", bras, "journal")
    detect = defaultdict(lambda: [0, set()])
    n, avec_rapports, n_play, play_puis_inspection = 0, 0, 0, 0
    for f in sorted(glob.glob(os.path.join(dossier, "*.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        A = appels(f)
        for i, a in enumerate(A):
            n += 1
            s, code = a["sortie"], a["code"]
            lignes = [l for l in s.splitlines() if l.startswith(GESTES)]

            def touche(cle):
                detect[cle][0] += 1
                detect[cle][1].add(jeu)
            if lignes:
                avec_rapports += 1
                if any(len(l) >= 168 and l.endswith("...") for l in lignes):
                    touche("ligne de rapport coupee (~170 car.)")
                if any(ZONE_HUD.search(l) and ("shrank" in l or "grew" in l) for l in lignes):
                    touche("HUD decrit comme un objet (shrank/grew au bord)")
            if "which went where is ambiguous" in s:
                touche("identiques ambigus")
            if "compared with the final image" in s:
                touche("animation decrite par rapport a l'image finale")
            if "REFUSED (not executed)" in s:
                touche("REFUSED (code jete)")
            if re.search(r"join\([^)]*str\([^)]*g\w*\[", code) or re.search(r"%\s*10\b", code):
                touche("impression de G() en chiffres (str(g[..]) colle, %10)")
            if "GAME OVER" in s:
                touche("mort (GAME OVER) dans la sortie")
            if re.search(r"\"actions\"\s*:", code) and "\"code\"" not in code:
                n_play += 1
                if i + 1 < len(A) and A[i + 1]["gestes"] == 0:
                    play_puis_inspection += 1
            if "nothing changed" in s and "CLICK(" in s:
                touche("clic sans aucun effet")
            if "Traceback" in s or "Error:" in s[:3000]:
                touche("appel en erreur Python")
    print("%d appels (S4d, %s), %d avec des rapports d'action" % (n, bras, avec_rapports))
    print("%-58s %8s %8s %7s  %s" % ("defaut", "appels", "% appels", "jeux", "general (>= 2 % ou >= 3 jeux)"))
    for cle, (k, jeux) in sorted(detect.items(), key=lambda kv: -kv[1][0]):
        print("%-58s %8d %7.1f %% %7d  %s" % (cle, k, 100.0 * k / n, len(jeux),
                                             "OUI" if (k >= 0.02 * n or len(jeux) >= 3) else "non"))
    print("appels `play` : %d ; suivis d'un appel SANS action : %d (%.0f %%)" % (
        n_play, play_puis_inspection, 100.0 * play_puis_inspection / max(1, n_play)))


if __name__ == "__main__":
    main()
