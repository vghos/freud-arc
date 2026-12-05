# -*- coding: utf-8 -*-
"""POURQUOI 60 % DE NOS APPELS NE JOUENT-ILS AUCUNE ACTION ? (14/10/2026)

Mesure du 14/10 : la solution publique joue 3,78 actions par appel et 14 % de ses appels ne jouent rien ; nous, 1,20
action par appel et 60 % d'appels sans action. Avant de changer la consigne, on classe ces appels par CAUSE, d'apres
le journal de chaque partie (une ligne par appel : compteur d'actions AVANT l'appel, code, duree ; puis sa sortie) :

  erreur       le code a leve une exception (Traceback / Error dans la sortie)
  geste nul    le code appelait act() mais aucune action n'a compte (refus du garde-fou, geste sans effet)
  definition   le code definit une fonction, sans jouer
  notes        le code ecrit des notes / le carnet, sans jouer ni definir
  inspection   le code lit le plateau (G, show, segmentation, print...), sans jouer
  conclusion   pas de code : le modele conclut l'etape en texte

et on mesure ce que chaque classe coute en temps (duree des appels) et en jetons de sortie.

    python analyse/appels_sans_action.py kaggle/soumission_v5/sortie_v55/journal [autre dossier...]
"""
import collections
import glob
import json
import os
import re
import sys


def appels_de(chemin):
    """Les appels d'une partie, chacun avec sa sortie et le nombre d'actions qu'il a jouees."""
    L = [json.loads(l) for l in open(chemin, encoding="utf-8")]
    appels = []
    for e in L:
        if "raisonnement" in e and "duree_s" in e:
            appels.append(dict(e, sortie_outil=""))
        elif "sortie" in e and appels:
            appels[-1]["sortie_outil"] += str(e["sortie"])
    for i, a in enumerate(appels):
        nxt = appels[i + 1] if i + 1 < len(appels) else None
        a["joue"] = (int(nxt["actions"]) - int(a["actions"])) if nxt is not None else None
    return appels


def code_de(a):
    """Le code des appels d'outil : une liste de chaines JSON {"code": ...} (ou deja des dictionnaires)."""
    brut = a.get("appels") or []
    if isinstance(brut, str):
        import ast
        try:
            brut = ast.literal_eval(brut)
        except Exception:
            brut = [brut]
    codes = []
    for c in brut:
        if isinstance(c, str):
            try:
                c = json.loads(c)
            except Exception:
                codes.append(c)
                continue
        if isinstance(c, dict):
            codes.append(str(c.get("code", "")))
    return "\n".join(codes)


def classe(a):
    code = code_de(a)
    s = a["sortie_outil"]
    if a["joue"]:
        return "joue"
    if not code.strip():
        return "conclusion"
    if "Traceback" in s or re.search(r"\b\w*Error\b", s):
        return "erreur"
    if re.search(r"\bact\s*\(|\bgoto\s*\(", code):
        return "geste nul"
    if re.search(r"^\s*def \w+\(", code, re.M):
        return "definition"
    if re.search(r"notes\s*\[|carnet\.", code) and not re.search(r"\bG\(\)|show\(|segmentation\(", code):
        return "notes"
    return "inspection"


def main(dossiers):
    for d in dossiers:
        par = collections.Counter()
        temps = collections.Counter()
        jetons = collections.Counter()
        outils = collections.Counter()
        n_appels = 0
        series, serie = [], 0
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            appels = appels_de(f)
            for a in appels:
                if a["joue"] is None:
                    continue
                n_appels += 1
                c = classe(a)
                par[c] += 1
                temps[c] += float(a.get("duree_s") or 0)
                jetons[c] += int(a.get("jetons_sortie") or 0)
                if c == "inspection":
                    code = code_de(a)
                    for o in ("G()", "show(", "segmentation(", "diff(", "H[", "avatar(", "available(", "print("):
                        if o in code:
                            outils[o] += 1
                if c == "joue":
                    if serie:
                        series.append(serie)
                    serie = 0
                else:
                    serie += 1
            if serie:
                series.append(serie)
                serie = 0
        tt = sum(temps.values()) or 1.0
        print("=== %s : %d appels" % (d, n_appels))
        print("  %-12s %6s %6s %8s %7s %9s" % ("classe", "appels", "part", "temps", "part", "jet./app."))
        for c in ("joue", "inspection", "geste nul", "erreur", "definition", "notes", "conclusion"):
            if par[c]:
                print("  %-12s %6d %5.0f%% %7.0fs %6.0f%% %9.0f" % (
                    c, par[c], 100.0 * par[c] / n_appels, temps[c], 100.0 * temps[c] / tt, jetons[c] / par[c]))
        sans = n_appels - par["joue"]
        print("  sans action : %d appels (%.0f %%), %.0f %% du temps des appels" % (
            sans, 100.0 * sans / max(n_appels, 1), 100.0 * (tt - temps["joue"]) / tt))
        if series:
            s = sorted(series)
            print("  series d'appels sans action : %d, mediane %d, moyenne %.1f, max %d" % (
                len(s), s[len(s) // 2], sum(s) / len(s), s[-1]))
        print("  outils des appels d'inspection : %s" % dict(outils.most_common()))


if __name__ == "__main__":
    main(sys.argv[1:] or ["kaggle/soumission_v5/sortie_v55/journal"])
