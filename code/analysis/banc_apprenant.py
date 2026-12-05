# -*- coding: utf-8 -*-
"""BANC DE L'APPRENANT DE REGLES (17/10) : freud_arc/apprenant.py, SANS modele de langage, sur les donnees exactes du
banc de synthese (resultats/banc_synthese/<jeu>_n1.npz : 60 transitions du vrai moteur au niveau 1, dont 20 RETENUES).
On apprend sur les 40, on juge a l'image exacte sur les 20. Reperes : « rien ne change » 21/500, memoire 13/500 ;
Qwen (bancs A/B, avec reflexion et REPL) : 3-4 jeux synthetises sur 22 ; Sonnet et Argon 19-20/20 sur 4 jeux.
Critere de Sonnet pour poursuivre (go/no-go) : >= 18/20 sur >= 10 jeux (40 %).

    python analyse/banc_apprenant.py [jeux...] [--frais]
"""
import glob
import os
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from freud_arc.apprenant import Apprenant                         # noqa: E402


def compteurs(d):
    """t : actions jouees depuis le debut du niveau ou depuis le dernier GAME OVER (le jeu repart de zero)."""
    t, out = 0, []
    for s in d["statut"]:
        out.append(t)
        t = 0 if s in ("game_over", "niveau_franchi") else t + 1
    return out


def transitions(d, idx):
    ts = compteurs(d)
    return [dict(t=int(ts[i]), g0=d["g0"][i].astype(np.int16), a=int(d["action"][i][0]), x=int(d["action"][i][1]),
                 y=int(d["action"][i][2]), g1=d["g1"][i].astype(np.int16)) for i in idx]


def evalue(f, detail=False):
    d = np.load(f)
    ret = d["retenue"]
    A = Apprenant().ajuste(transitions(d, np.where(~ret)[0]))
    test = transitions(d, np.where(ret)[0])
    exacts, faux = 0, []
    for t in test:
        p = A.predit(t["g0"], t["a"], t["x"], t["y"], t["t"])
        if np.array_equal(p, t["g1"]):
            exacts += 1
        else:
            faux.append((t["a"], int((p != t["g1"]).sum()), int((t["g0"] != t["g1"]).sum())))
    hist = sum(np.array_equal(A.predit(t["g0"], t["a"], t["x"], t["y"], t["t"]), t["g1"])
               for t in transitions(d, np.where(~ret)[0]))
    return exacts, len(test), hist, int((~ret).sum()), A, faux


def main():
    frais = "--frais" in sys.argv          # le jeu de validation jamais regarde (analyse/banc_apprenant_frais.py)
    jeux = [a for a in sys.argv[1:] if not a.startswith("--")]
    fichiers = sorted(glob.glob(os.path.join(RACINE, "resultats", "banc_apprenant_frais" if frais else "banc_synthese",
                                             "*_n1.npz")))
    if jeux:
        fichiers = [f for f in fichiers if os.path.basename(f)[:4] in jeux]
    tot, n_ok = 0, 0
    for f in fichiers:
        e, n, h, nh, A, faux = evalue(f)
        tot += e
        n_ok += e >= 18
        print("%-5s retenues %2d/%d | historique %2d/%d | %s" % (os.path.basename(f)[:4], e, n, h, nh,
                                                               " ; ".join(A.notes)[:150]))
        if jeux and faux:
            print("      erreurs (action, cases fausses, cases changees) : %s" % faux[:10])
    print("TOTAL %d/%d ; jeux a >= 18/20 : %d sur %d (critere : >= 40 %%)" % (tot, 20 * len(fichiers), n_ok,
                                                                          len(fichiers)))


if __name__ == "__main__":
    main()
