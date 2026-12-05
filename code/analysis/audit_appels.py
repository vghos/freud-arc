# -*- coding: utf-8 -*-
"""OU VONT NOS APPELS ? (18/10, apres S4d = 14,47 ; question de l'utilisateur : « des choses qu'on n'explore pas assez »)

Sur les journaux d'un bras de 2 h (defaut l74) :
  1. appels sur des niveaux FRANCHIS ou JAMAIS franchis ;
  2. appels par niveau franchi, niveau 1 contre niveaux suivants (le transfert d'un niveau a l'autre) ;
  3. appels avant la premiere action sur un niveau neuf ;
  4. outils reellement utilises par le modele (dans le code de ses appels) ;
  5. actions par appel, appels qui jouent plusieurs actions (sondes groupees, sequences).

    python analyse/audit_appels.py [bras]
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, ICI)
from compare_endurance import feuille, par_jeu                      # noqa: E402

OUTILS = ["segmentation(", "coarse(", "show(", "G()", "H[", "changes(", "diff(", "frames(", "timeline(", "explore(",
          "check(", "plan(", "goto(", "notes[", "def ", "for ", "act(", "click(", "interface(", "undo(", "available("]


def main():
    bras = sys.argv[1] if len(sys.argv) > 1 else "l74"
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", bras)
    final = par_jeu(feuille(d))
    tot = Counter()
    par_niv = []                                  # (jeu, niveau, appels, franchi)
    avant_action = []
    outils = Counter()
    n_code = 0
    actions_par_appel = Counter()
    for f in sorted(glob.glob(os.path.join(d, "journal", "*.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        appels, cur = [], None
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if "jetons_sortie" in x:
                cur = dict(niveau=int(x.get("niveau") or 0), codes=x.get("appels") or [], gestes=0,
                           jetons=int(x.get("jetons_sortie") or 0), duree=float(x.get("duree_s") or 0))
                appels.append(cur)
            elif "sortie" in x and cur is not None:
                cur["gestes"] += len([g for g in (x.get("gestes") or []) if g and g[0] != "RESET"])
        par = defaultdict(list)
        for a in appels:
            par[a["niveau"]].append(a)
        for niv, L in sorted(par.items()):
            franchi = final.get(jeu, 0) > niv
            par_niv.append((jeu, niv, len(L), franchi, sum(a["duree"] for a in L)))
            k = next((i for i, a in enumerate(L) if a["gestes"] > 0), len(L))
            avant_action.append((niv, k))
        for a in appels:
            actions_par_appel[min(a["gestes"], 10)] += 1
            for brut in a["codes"]:
                try:
                    code = json.loads(brut).get("code", "")
                except ValueError:
                    code = brut
                n_code += 1
                for o in OUTILS:
                    if o in code:
                        outils[o] += 1
                if len(re.findall(r"\bact\(|\bclick\(", code)) >= 2 and "for " in code:
                    outils["boucle d'actions (for + act)"] += 1
    n_app = sum(p[2] for p in par_niv)
    t_tot = sum(p[4] for p in par_niv)
    ok = [p for p in par_niv if p[3]]
    ko = [p for p in par_niv if not p[3]]
    print("1. appels : %d ; sur des niveaux FRANCHIS %d (%.0f %%, %.0f %% du temps) ; JAMAIS franchis %d (%.0f %%, %.0f %% du temps)" % (
        n_app, sum(p[2] for p in ok), 100.0 * sum(p[2] for p in ok) / n_app, 100.0 * sum(p[4] for p in ok) / t_tot,
        sum(p[2] for p in ko), 100.0 * sum(p[2] for p in ko) / n_app, 100.0 * sum(p[4] for p in ko) / t_tot))
    print("   niveaux jamais franchis : %d (appels medians %d, max %d) : %s" % (
        len(ko), statistics.median([p[2] for p in ko]), max(p[2] for p in ko),
        ", ".join("%s n%d:%d" % (p[0], p[1] + 1, p[2]) for p in ko)))
    n1 = [p[2] for p in ok if p[1] == 0]
    nk = [p[2] for p in ok if p[1] > 0]
    print("2. appels par niveau franchi : niveau 1 mediane %s (n=%d) ; niveaux suivants mediane %s (n=%d) ; p90 %s" % (
        statistics.median(n1) if n1 else "-", len(n1), statistics.median(nk) if nk else "-", len(nk),
        sorted(p[2] for p in ok)[int(0.9 * len(ok))]))
    hist = Counter(min(p[2] // 10 * 10, 60) for p in ok)
    print("   repartition des niveaux franchis par appels : %s" % ", ".join("%d-%s: %d" % (
        b, b + 9 if b < 60 else "+", hist[b]) for b in sorted(hist)))
    print("3. appels avant la premiere action d'un niveau : niveau 1 mediane %s ; suivants mediane %s" % (
        statistics.median([k for n, k in avant_action if n == 0]),
        statistics.median([k for n, k in avant_action if n > 0])))
    print("4. outils dans le code des appels (%d programmes) :" % n_code)
    for o, n in outils.most_common():
        print("   %-32s %5d (%.0f %%)" % (o, n, 100.0 * n / n_code))
    print("5. actions jouees par appel :", ", ".join("%s: %d" % ("10+" if k == 10 else k, v) for k, v in sorted(actions_par_appel.items())))


if __name__ == "__main__":
    main()
