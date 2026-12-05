# -*- coding: utf-8 -*-
"""SIGNAUX POUR UNE METACOGNITION LEGERE (20/10, dossier n° 11). Ce qu'un script pourrait observer a chaque appel, sans
second modele, et ce que chaque signal predit : la chance de franchir le niveau dans les 10 appels suivants, et celle
de le franchir un jour (dans l'essai). Sur les journaux des bras de 2 h (l74 = S4d par defaut ; l71 a l73 en controle).

Signaux, calcules sur le passe seulement (ce que le script saurait au moment de l'appel) :
  - appels deja passes sur le niveau ;
  - appels depuis le dernier EFFET VISIBLE (un geste dont le rapport n'est ni « nothing changed » ni « only the
    INTERFACE ») ;
  - serie d'appels sans action ;
  - refus (anti-paralysie) ou erreur Python dans les 3 derniers appels ;
  - REPETITION : les gestes de l'appel precedent deja joues tels quels plus tot sur le niveau ;
  - jetons ecrits par l'appel precedent ;
  - HESITATION : « Wait / Hmm / Actually / Hold on » dans la reflexion visible de l'appel precedent (5 ou plus).

    python analyse/signaux_metacognition.py [bras ...]          (l74 par defaut)
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(RACINE, "resultats_kaggle", "vague_samedi")
GESTE = re.compile(r"^(UP|DOWN|LEFT|RIGHT|SPACE|CLICK|UNDO)\b")
HESITE = re.compile(r"\b(Wait|Hmm|Actually|Hold on)\b")


def appels(f):
    out, cur = [], None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = dict(niveau=int(x.get("niveau") or 0), jetons=int(x.get("jetons_sortie") or 0),
                       raison=(x.get("raisonnement") or ""), sortie="", gestes=[])
            out.append(cur)
        elif "sortie" in x and cur is not None:
            cur["sortie"] += (x.get("sortie") or "") + "\n"
            cur["gestes"] += [tuple(g) for g in (x.get("gestes") or []) if g and g[0] != "RESET"]
    return out


def effet_visible(sortie):
    for l in sortie.splitlines():
        if GESTE.match(l):
            corps = l.split(": ", 1)[1] if ": " in l else ""
            if corps and not corps.startswith("nothing changed") and not corps.startswith("only the INTERFACE"):
                return True
    return False


def seau(v, bornes):
    for b in bornes:
        if v <= b:
            return "<= %d" % b
    return "> %d" % bornes[-1]


def main():
    bras = sys.argv[1:] or ["l74"]
    stats = defaultdict(lambda: [0, 0, 0])            # (signal, seau) -> [appels, franchi en 10, franchi un jour]
    for b in bras:
        for f in sorted(glob.glob(os.path.join(R, b, "journal", "*.jsonl"))):
            A = appels(f)
            for i, a in enumerate(A):
                niv = a["niveau"]
                futur = [x["niveau"] for x in A[i + 1:]]
                en10 = any(n > niv for n in futur[:10])
                unjour = any(n > niv for n in futur)
                passe = [x for x in A[:i] if x["niveau"] == niv]
                n_niv = len(passe)
                depuis_effet = next((k for k, x in enumerate(reversed(passe)) if effet_visible(x["sortie"])), n_niv)
                sans_action = next((k for k, x in enumerate(reversed(passe)) if x["gestes"]), n_niv)
                prec = passe[-1] if passe else None
                trois = passe[-3:]
                refus = any("REFUSED (not executed)" in x["sortie"] for x in trois)
                erreur = any("Traceback" in x["sortie"] for x in trois)
                repet = bool(prec and prec["gestes"] and any(x["gestes"] == prec["gestes"] for x in passe[:-1]))
                jetons = prec["jetons"] if prec else 0
                hesite = len(HESITE.findall(prec["raison"])) >= 5 if prec else False
                signaux = {
                    "appels deja passes sur le niveau": seau(n_niv, [5, 10, 20, 30, 50]),
                    "appels depuis le dernier effet visible": seau(depuis_effet, [0, 2, 5, 10, 20]),
                    "serie d'appels sans action": seau(sans_action, [0, 1, 2, 4]),
                    "refus dans les 3 derniers appels": "oui" if refus else "non",
                    "erreur Python dans les 3 derniers appels": "oui" if erreur else "non",
                    "gestes de l'appel precedent deja joues": "oui" if repet else "non",
                    "jetons ecrits par l'appel precedent": seau(jetons, [1000, 2000, 4000, 6000]),
                    "hesitation (>= 5 Wait/Hmm/Actually)": "oui" if hesite else "non",
                    "ENLISEMENT : >= 20 appels ET >= 5 sans effet visible":
                        "oui" if (n_niv >= 20 and depuis_effet >= 5) else "non",
                    "tous les appels": "-",
                }
                for k, v in signaux.items():
                    s = stats[(k, v)]
                    s[0] += 1
                    s[1] += en10
                    s[2] += unjour
    print("bras : %s ; %d appels" % (", ".join(bras), stats[("tous les appels", "-")][0]))
    print()
    print("| signal | valeur | appels | franchit le niveau dans les 10 appels suivants | le franchit un jour |")
    print("|---|---|---|---|---|")
    ordre = ["tous les appels", "appels deja passes sur le niveau", "appels depuis le dernier effet visible",
             "serie d'appels sans action", "refus dans les 3 derniers appels", "erreur Python dans les 3 derniers appels",
             "gestes de l'appel precedent deja joues", "jetons ecrits par l'appel precedent",
             "hesitation (>= 5 Wait/Hmm/Actually)", "ENLISEMENT : >= 20 appels ET >= 5 sans effet visible"]
    def cle_seau(v):
        m = re.match(r"(<=|>) (\d+)", v)
        return (int(m.group(2)) + (0.5 if m.group(1) == ">" else 0)) if m else (0 if v in ("-", "non") else 1)
    for k in ordre:
        for (kk, v), (n, a10, a1) in sorted(((kv, s) for kv, s in stats.items() if kv[0] == k),
                                            key=lambda t: cle_seau(t[0][1])):
            print("| %s | %s | %d | %.0f %% | %.0f %% |" % (k, v, n, 100.0 * a10 / max(1, n), 100.0 * a1 / max(1, n)))


if __name__ == "__main__":
    main()
