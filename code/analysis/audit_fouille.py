# -*- coding: utf-8 -*-
"""AUDIT DE FOUILLE — LE MODELE A-T-IL LU LE CODE DES JEUX ? (14/10/2026, a lancer apres chaque vague)

Relecture « Intelligence fluide » : chez Kepler, un score de 100 s'est revele invalide, l'agent avait lu le code source
des jeux. Notre REPL execute du Python arbitraire, et dans nos repetitions les fichiers des jeux sont sur le disque.
Premier audit (15 453 appels, v52 a v56) : tn36 (v52b) a lu SON code puis franchi 2 niveaux ; sb26 (v53b) aussi,
puis 2 niveaux ; v55 et v56 propres. Depuis v4.26 (FREUD_BAC_A_SABLE), le REPL bloque ces chemins ; cet audit reste
le controle. Code de sortie 1 si un jeu a lu son propre code source.

    python analyse/audit_fouille.py [dossiers de journaux...]
"""
import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from appels_sans_action import appels_de, code_de                 # noqa: E402

SOURCE = re.compile(r"environment_files|\b[a-z]{2}\d{2}/[0-9a-f]{8}\b|\b[a-z]{2}\d{2}\.py\b")
FOUILLE = re.compile(r"\bos\.(listdir|walk|scandir)\b|\bglob\b|subprocess|os\.system|find /|/kaggle/input|importlib|"
                     r"gc\.get_objects|__globals__|sys\.modules")
LU = re.compile(r"class \w+\(|def \w+\(|^import |ARCBaseGame|Level\(", re.M)


def audite(dossier):
    """(appels, appels de fouille, jeux qui fouillent, lectures de source [(jeu, cibles, appel, code vu, niv, niv fin)])."""
    n, k, jeux, lectures = 0, 0, set(), []
    for f in sorted(glob.glob(os.path.join(dossier, "*.jsonl"))):
        jeu = os.path.basename(f)[:4]
        A = appels_de(f)
        niv_fin = max([int(a["niveau"]) for a in A] or [0])
        for i, a in enumerate(A):
            code = code_de(a)
            n += 1
            if FOUILLE.search(code) or SOURCE.search(code):
                k += 1
                jeux.add(jeu)
            if SOURCE.search(code) and re.search(r"\bopen\s*\(|read_text|subprocess|cat ", code):
                cibles = sorted(set(re.findall(r"\b([a-z]{2}\d{2})(?:/[0-9a-f]{8}/|\.py)", code)))
                lectures.append((jeu, cibles, i, bool(LU.search(a["sortie_outil"])), int(a["niveau"]), niv_fin))
    return n, k, jeux, lectures


def main(dossiers):
    propre_lu = False
    for d in dossiers:
        n, k, jeux, lectures = audite(d)
        print("%-50s appels %5d | fouille %3d | jeux qui fouillent %s" % (d, n, k, sorted(jeux)))
        vus = set()
        for jeu, cibles, i, lu, niv, fin in lectures:
            if (jeu, tuple(cibles)) in vus:
                continue
            vus.add((jeu, tuple(cibles)))
            soi = jeu in cibles
            propre_lu = propre_lu or (soi and lu)
            print("    %s lit %s (appel %d ; code vu : %s) ; niveau %d -> %d%s" % (
                jeu, cibles, i, lu, niv, fin, "  <-- SON PROPRE JEU" if soi else ""))
    if propre_lu:
        print("ATTENTION : un jeu a lu son propre code source ; ses niveaux suivants ne comptent pas.")
    return 1 if propre_lu else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["kaggle/soumission_v5/sortie_v55/journal"]))
