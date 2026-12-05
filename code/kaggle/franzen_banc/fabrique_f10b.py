# -*- coding: utf-8 -*-
"""fabrique_f10b.py (1/11, relecture n23, E142) : fabrique le notebook de SOUMISSION de F10 en configuration B (places, flux, etats Mamba, fraction memoire et fenetre en parametres) a partir de
`kaggle/franzen_f7/notebook_f10` (= F9 : 24 places / 26 flux / 124 etats / 0,97, T 0,3 et BLANKFIX allumes, DIFF et TOUR eteints). Ne pousse rien.

    python kaggle/franzen_banc/fabrique_f10b.py                       # configuration B de E142 : 26 places, 28 flux, 134 etats, fraction 0,985, fenetre (108+12)*1024
    python kaggle/franzen_banc/fabrique_f10b.py --places 25 --flux 27 --fenetre 116 --nom f10c      # autre configuration (etats = 5 x places + 4 par defaut)
    python kaggle/franzen_banc/fabrique_f10b.py --sortie C:\\tmp\\essai                               # ecrit ailleurs (essai)

Ecrit <sortie>/notebook_<nom>/freud-arc-franzen-f7-<nom>.ipynb, <sortie>/notebook_<nom>/kernel-metadata.json (id cakpovital/freud-arc-franzen-f7-<nom>) et <sortie>/attendus_<nom>.json (controles de
la sauvegarde : liste de capture jusqu'a <places>, capacite minimale ~3 % sous la valeur calculee, memoire libre minimale 2,5 Go = condition 1 d'E142). La sortie par defaut est `kaggle/franzen_f7`.
Le notebook source n'est pas modifie. Quatre lignes changent, chacune verifiee une fois exactement :
  1. FREUD_REAP_K, FREUD_REAP_PLACES, FREUD_REAP_JETONS, FREUD_REAP_MAMBA, FREUD_REAP_ACTIVES = 416, <places>, 3000000, <etats>, <flux>
  2. CFG.update(KVDTYPE="nvfp4", ..., MEMFRAC=<fraction>)   (la fraction de memoire statique du moteur)
  3. 'LOCAL_ANALYZER_CONTEXT_WINDOW': (<fenetre>+12)*1024    (budget d'invite 118 272 -> 110 080 pour 108 ; la vidange est bornee a 5/8 du budget par la cellule 6)
  4. l'en-tete de la cellule 0 (provenance).
"""
import argparse
import copy
import json
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
F7 = os.path.join(RACINE, "kaggle", "franzen_f7")

L_REAP = "FREUD_REAP_K, FREUD_REAP_PLACES, FREUD_REAP_JETONS, FREUD_REAP_MAMBA, FREUD_REAP_ACTIVES = 416, 24, 3000000, 124, 26\n"
L_FRAC = "MAMBA_CACHE=72, MAMBA_RADIX=\"extra_buffer\", MEMFRAC=0.97)\n"
L_FEN = "'LOCAL_ANALYZER_CONTEXT_WINDOW': (116+12)*1024,\n"


def capacite_attendue(places, fraction):
    """Capacite de KV calculee le 1/11 (relectures/n23/BANC_DEBIT.md) : mesure de 2 488 320 jetons a 24 places / 0,97, cout de dimensionnement 8,76 Go par million, etat Mamba 0,05524 Go."""
    return 2488320 + ((fraction - 0.97) * 94.19 - (5 * places + 4 - 124) * 0.05524) / 8.76e-6


def remplace_unique(cells, vieux, neuf):
    n = 0
    for c in cells:
        s = c["source"]
        for i, ligne in enumerate(s):
            if vieux in ligne:
                s[i] = ligne.replace(vieux, neuf)
                n += 1
    if n != 1:
        raise SystemExit("ECHEC : %r trouve %d fois au lieu de 1 dans le notebook source" % (vieux[:80], n))


def fabrique(source, nom, places, flux, mamba, fraction, fenetre, sortie):
    dossier_src = os.path.join(F7, "notebook_" + source)
    fichier = "freud-arc-franzen-f7-%s.ipynb"
    nb = json.load(open(os.path.join(dossier_src, fichier % source), encoding="utf-8"))
    meta = json.load(open(os.path.join(dossier_src, "kernel-metadata.json"), encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    avant = ["".join(c["source"]) for c in cells]
    remplace_unique(cells, L_REAP, "FREUD_REAP_K, FREUD_REAP_PLACES, FREUD_REAP_JETONS, FREUD_REAP_MAMBA, FREUD_REAP_ACTIVES = 416, %d, 3000000, %d, %d\n" % (places, mamba, flux))
    remplace_unique(cells, L_FRAC, "MAMBA_CACHE=72, MAMBA_RADIX=\"extra_buffer\", MEMFRAC=%s)\n" % fraction)
    remplace_unique(cells, L_FEN, "'LOCAL_ANALYZER_CONTEXT_WINDOW': (%d+12)*1024,%s\n" % (fenetre, "" if fenetre == 116 else "   # FREUD n23 (E142) : 116 pour F9"))
    en_tete = "# VARIANTE n23 (E142) : %s = %s avec %d places, %d flux, %d etats Mamba, fraction memoire %s, fenetre (%d+12)*1024 (relectures/n23/BANC_DEBIT.md)\n\n" % (nom, source, places, flux, mamba, fraction, fenetre)
    cells[0]["source"] = (en_tete + "".join(cells[0]["source"])).splitlines(True)
    # verification : seules les cellules attendues ont change
    apres = ["".join(c["source"]) for c in cells]
    changees = [i for i, (a, b) in enumerate(zip(avant, apres)) if a != b]
    slug = fichier % nom
    slug = slug[:-len(".ipynb")]
    meta.update(id="cakpovital/" + slug, title="FREUD-ARC Franzen F7 %s" % nom, code_file=slug + ".ipynb")
    out = os.path.join(sortie, "notebook_" + nom)
    os.makedirs(out, exist_ok=True)
    nb2 = dict(nb)
    nb2["cells"] = cells
    with open(os.path.join(out, slug + ".ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb2, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    cap = capacite_attendue(places, fraction)
    attendus = dict(bs=places, capacite=int(round(cap * 0.967, -4)), memoire=2.5)
    with open(os.path.join(sortie, "attendus_%s.json" % nom), "w", encoding="utf-8") as f:
        json.dump(attendus, f)
    return dict(dossier=out, slug=slug, cellules_changees=changees, attendus=attendus, capacite_calculee=int(cap))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="f10", help="notebook source : kaggle/franzen_f7/notebook_<source>")
    ap.add_argument("--nom", default="f10b")
    ap.add_argument("--places", type=int, default=26)
    ap.add_argument("--flux", type=int, default=None, help="defaut : places + 2")
    ap.add_argument("--mamba", type=int, default=None, help="defaut : 5 x places + 4")
    ap.add_argument("--fraction", type=float, default=0.985)
    ap.add_argument("--fenetre", type=int, default=108, help="budget d'invite en Kio : fenetre du harnais = (fenetre + 12) x 1024 ; 116 pour F9")
    ap.add_argument("--sortie", default=F7)
    a = ap.parse_args()
    flux = a.flux or a.places + 2
    mamba = a.mamba or 5 * a.places + 4
    r = fabrique(a.source, a.nom, a.places, flux, mamba, a.fraction, a.fenetre, a.sortie)
    print("ecrit %s (id cakpovital/%s)" % (r["dossier"], r["slug"]))
    print("  %d places, %d flux, %d etats, fraction %s, fenetre (%d+12)*1024 ; cellules changees %s" % (a.places, flux, mamba, a.fraction, a.fenetre, r["cellules_changees"]))
    print("  capacite calculee %d jetons ; controles de la sauvegarde (attendus_%s.json) : %s" % (r["capacite_calculee"], a.nom, r["attendus"]))
    print("  rien n'est pousse.")


if __name__ == "__main__":
    main()
