#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_telechargement.py (28/10) : telecharge_jeu() de la cellule de telechargements des notebooks Colab (genere.py),
executee en local avec le VRAI CLI Kaggle (.venv) : un jeu dont l'archive manque chez Kaggle (freud-arc-donnees-lora :
DownloadDataset en 404 le 27/10) doit arriver fichier par fichier, avec tous ses fichiers et leurs tailles ; un jeu
normal (freud-arc-d1-v2) par l'archive. Chaque jeu va dans un dossier neuf (donnees non executees).

    python kaggle/colab/test_telechargement.py
"""
import csv
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))


def main():
    spec = importlib.util.spec_from_file_location("g", os.path.join(ICI, "genere.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    src = g.TELECHARGEMENTS
    debut, fin = src.index("def kg("), src.index("t0 = time.time()")
    os.environ["PATH"] = os.path.join(RACINE, ".venv", "Scripts") + os.pathsep + os.environ["PATH"]
    ns = {"subprocess": subprocess, "os": os, "csv": csv, "zipfile": zipfile}
    exec(src[debut:fin], ns)
    tmp = tempfile.mkdtemp(prefix="test_telech_")
    for jeu, attendu in (("cakpovital/freud-arc-donnees-lora", "fichier par fichier"), ("cakpovital/freud-arc-d1-v2", "archive")):
        dest = os.path.join(tmp, jeu.replace("/", "__"))
        os.makedirs(dest)
        ns["telecharge_jeu"](jeu, dest)
        lignes = ns["kg"]("datasets", "files", jeu, "--csv", "--page-size", "200").splitlines()
        k = next(i for i, l in enumerate(lignes) if l.startswith("name,"))
        liste = {x["name"]: int(x["size"]) for x in csv.DictReader(lignes[k:]) if (x.get("size") or "").isdigit()}
        recus = {n: os.path.getsize(os.path.join(dest, n)) for n in liste if os.path.exists(os.path.join(dest, n))}
        assert recus == liste, (jeu, sorted(set(liste) - set(recus)), [n for n in recus if recus[n] != liste[n]])
        print("%s : %d fichiers, tailles exactes (%s attendu)" % (jeu, len(liste), attendu))
    shutil.rmtree(tmp, ignore_errors=True)
    print("TEST TELECHARGEMENT : TOUT PASSE")


if __name__ == "__main__":
    main()
