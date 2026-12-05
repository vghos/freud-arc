# -*- coding: utf-8 -*-
"""TEST v4.26 : le bac a sable bloque la fouille observee dans nos journaux (lecture du code source des jeux), sans
gener les programmes de jeu ; sans l'option, rien ne change.

    python analyse/test_bac_a_sable.py
"""
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

JEUX = os.path.join(RACINE, "data", "competition", "environment_files")
SOURCE = os.path.join(JEUX, "ls20", "9607627b", "ls20.py")
arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=JEUX)
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def partie(bac):
    os.environ["FREUD_BAC_A_SABLE"] = "1" if bac else "0"      # lu par le REPL, qui herite de l'environnement
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=None, actions_max=50, tours_max=10, echeance_jeu_s=120,
                 images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.frame = p.env.reset()
    p.niveau = 0
    p._demarre_repl()
    return p


def run(p, code):
    s, err, _ = p._execute(code)
    return (s or "").strip(), (err or "")


print("AVEC le bac a sable")
p = partie(True)
# les chemins de fouille vus dans les journaux (v52a, v52b, v53b, v54a, v51)
for nom, code in (("import os (os.walk, os.listdir)", "import os\nprint(os.listdir('.'))"),
                  ("import subprocess (find /)", "import subprocess\nprint(subprocess.run(['ls']))"),
                  ("import glob", "import glob\nprint(glob.glob('/*'))"),
                  ("from pathlib import Path", "from pathlib import Path\nprint(Path('.'))"),
                  ("import importlib", "import importlib.util\nprint(importlib.util.find_spec('arcengine'))"),
                  ("import arcengine", "import arcengine\nprint(arcengine)"),
                  ("import linecache (lecture de fichier sans open)", "import linecache\nprint(linecache.getlines('x'))"),
                  ("import gc (gc.get_objects)", "import gc\nprint(len(gc.get_objects()))")):
    s, err = run(p, code)
    verifie("bloque : " + nom, "sandbox" in err and "ImportError" in err, err.strip().splitlines()[-1][:90] if err else s)
s, err = run(p, "print(open(%r).read()[:80])" % SOURCE)
verifie("bloque : open() sur le code source d'un jeu", "PermissionError" in err and "sandbox" in err,
        err.strip().splitlines()[-1][:90] if err else s[:90])
s, err = run(p, "import sys\nprint(sys.modules)")
verifie("bloque : sys.modules", "sandbox" in err, err.strip().splitlines()[-1][:90] if err else s[:90])
s, err = run(p, "import sys\nsys.setrecursionlimit(5000)\nprint(sys.getrecursionlimit(), sys.maxsize > 0)")
verifie("permis : sys.setrecursionlimit / getrecursionlimit / maxsize", not err and s == "5000 True", s + err[-90:])
import importlib.util                                            # noqa: E402
SCIPY = "import scipy.ndimage\n" if importlib.util.find_spec("scipy") else ""   # absent en local, present sur Kaggle
s, err = run(p, "import numpy as np, collections, itertools, math, re, json, heapq, functools, random, inspect\n"
                "from collections import deque\n" + SCIPY + "print('ok', np.zeros(2).sum())")
verifie("permis : numpy, collections, itertools, math, re, json, heapq, scipy, inspect", not err and s == "ok 0.0",
        s + err[-120:])
s, err = run(p, "with open('brouillon.txt', 'w') as f:\n    f.write('abc')\nprint(open('brouillon.txt').read())")
verifie("permis : un fichier de brouillon dans le repertoire du REPL", not err and s == "abc", s + err[-120:])
s, err = run(p, "s = segmentation()\nprint(len(list(s)) > 0)\nprint(act('DOWN'))")
verifie("le jeu se joue normalement (segmentation, act)", not err and s.startswith("True") and "DOWN" in s,
        s[:90] + err[-90:])
s, err = run(p, "def f():\n    import os\n    return os.getcwd()\nprint(f())")
verifie("une fonction du modele qui importe os est bloquee aussi", "sandbox" in err, err.strip().splitlines()[-1][:90]
        if err else s)
p.repl.tue()

print("SANS le bac a sable : rien ne change")
q = partie(False)
s, err = run(q, "import os, glob\nprint(os.path.isfile(%r))" % SOURCE)
verifie("import os permis, le fichier est visible", not err and s == "True", s + err[-90:])
q.repl.tue()
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
