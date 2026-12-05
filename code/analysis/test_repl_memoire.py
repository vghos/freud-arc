# -*- coding: utf-8 -*-
"""TEST v4.38, FREUD_REPL_MEMOIRE_GO (relecture n° 9, Sonnet C8) : SOUS LINUX SEULEMENT (Kaggle, CPU, sans quota GPU).

Un REPL plafonne a 2 Go recoit un programme qui alloue 4 Go : il doit rendre une MemoryError (le programme echoue,
le REPL et la machine survivent), puis executer normalement le programme suivant.

    FREUD_REPL_MEMOIRE_GO=2 python analyse/test_repl_memoire.py
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
if not sys.platform.startswith("linux"):
    print("test a lancer sous Linux (le plafond n'existe pas ailleurs)")
    sys.exit(0)
os.environ.setdefault("FREUD_REPL_MEMOIRE_GO", "2")
from freud_arc.repl.harnais import Travailleur                   # noqa: E402

t = Travailleur()
t.envoie(dict(type="etat", grille=[[0] * 64 for _ in range(64)], niveau=0, disponibles=["ACTION1"], H=[], notes="{}",
              fonctions_src={}))
print("pret :", t.recoit(30))
echecs = []
t.envoie(dict(type="code", code="import numpy as np\nx = np.ones(4 * 1024 ** 3 // 8)\nprint('alloue', x.nbytes)"))
r = t.recoit(60)
ok = isinstance(r, dict) and "MemoryError" in (r.get("erreur") or "")
print("4 Go sous un plafond de 2 Go -> MemoryError :", "OK" if ok else "ECHEC", (r or {}).get("erreur", "")[-200:])
echecs += [] if ok else ["MemoryError"]
t.envoie(dict(type="code", code="print('encore vivant', 6 * 7)"))
r = t.recoit(30)
ok = isinstance(r, dict) and "encore vivant 42" in (r.get("sortie") or "")
print("le REPL survit et execute la suite :", "OK" if ok else "ECHEC", r)
echecs += [] if ok else ["survie"]
t.tue()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
