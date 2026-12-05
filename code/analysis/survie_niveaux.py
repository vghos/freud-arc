# -*- coding: utf-8 -*-
"""COMBIEN D'APPELS POUR FRANCHIR UN NIVEAU, ET QUAND INSISTER NE RAPPORTE PLUS ? (14/10/2026)

L'ordonnanceur « gain40 » garantit 40 appels a chaque jeu, puis sert d'abord le gain attendu. En soumission, ~110
jeux se partagent 20 places pendant ~8 h : chaque appel donne a un jeu bloque est pris a un jeu qui avance. Ici, sur
les journaux des vagues v52 a v56 (~190 parties), chaque NIVEAU TENTE est une observation : le nombre d'appels passes
dessus, et s'il a ete franchi (sinon la partie s'est arretee avant : observation censuree). On en tire, comme une
courbe de survie, la chance de franchir le niveau dans les 20 appels qui suivent, selon les appels deja passes.

    python analyse/survie_niveaux.py [dossiers de journaux...]
"""
import glob
import json
import os
import sys

DEFAUT = ["kaggle/soumission_v5/sortie_v52a/journal", "kaggle/soumission_v5/sortie_v52b/journal",
          "kaggle/soumission_v5/sortie_v55/journal", "kaggle/soumission_v5/sortie_v56/journal",
          "kaggle/jeu_v5/sortie50c/journal", "kaggle/jeu_v5/sortie51/journal",
          "kaggle/jeu_v5/sortie_v53a/journal", "kaggle/jeu_v5/sortie_v53b/journal",
          "kaggle/jeu_v5/sortie_v54a/journal", "kaggle/jeu_v5/sortie_v54b/journal"]


def niveaux_tentes(chemin):
    """[(niveau, appels passes dessus, franchi)] pour une partie."""
    niv = []
    for l in open(chemin, encoding="utf-8"):
        e = json.loads(l)
        if "duree_s" in e and "niveau" in e:
            niv.append(int(e["niveau"]))
    obs = []
    for L in sorted(set(niv)):
        n = sum(1 for x in niv if x == L)
        franchi = any(x > L for x in niv)
        obs.append((L, n, franchi))
    return obs


def main(dossiers):
    obs = []
    parties = 0
    for d in dossiers:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            o = niveaux_tentes(f)
            if o:
                parties += 1
                obs += [(os.path.basename(f)[:4],) + x for x in o]
    franchis = sorted(n for _, L, n, ok in obs if ok)
    censures = sorted(n for _, L, n, ok in obs if not ok)
    print("%d parties, %d niveaux tentes : %d franchis, %d non franchis (partie arretee avant)" % (
        parties, len(obs), len(franchis), len(censures)))

    def q(v, p):
        return v[min(len(v) - 1, int(p * len(v)))] if v else 0
    print("appels pour franchir : mediane %d, 75e centile %d, 90e %d, max %d" % (
        q(franchis, 0.5), q(franchis, 0.75), q(franchis, 0.9), q(franchis, 1.0)))
    print("appels passes sur un niveau NON franchi : mediane %d, 75e %d, max %d" % (
        q(censures, 0.5), q(censures, 0.75), q(censures, 1.0)))
    print()
    print("chance de franchir dans les 20 appels suivants, selon les appels deja passes sur le niveau")
    print("  deja passes   encore en jeu   franchis dans +20   chance")
    for k in (0, 10, 20, 30, 40, 50, 60, 80, 100, 130, 160):
        en_jeu = [(n, ok) for _, L, n, ok in obs if n > k]
        if not en_jeu:
            break
        # franchi dans (k, k+20] ; une observation censuree avant k+20 n'apporte pas l'information : on l'ecarte
        utiles = [(n, ok) for n, ok in en_jeu if ok or n > k + 20]
        gagnes = sum(1 for n, ok in utiles if ok and n <= k + 20)
        print("  %10d   %13d   %17d   %5.1f %%  (sur %d observations completes)" % (
            k, len(en_jeu), gagnes, 100.0 * gagnes / max(1, len(utiles)), len(utiles)))
    print()
    print("par rang de niveau (premier niveau d'un jeu = 0)")
    for L in range(0, 5):
        f = sorted(n for _, LL, n, ok in obs if ok and LL == L)
        c = [n for _, LL, n, ok in obs if not ok and LL == L]
        if f or c:
            print("  niveau %d : %3d franchis (mediane %d appels, 90e %d) ; %3d non franchis (mediane %d appels)" % (
                L, len(f), q(f, 0.5), q(f, 0.9), len(c), q(sorted(c), 0.5)))


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAUT)
