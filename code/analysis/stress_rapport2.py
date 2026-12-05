# -*- coding: utf-8 -*-
"""S6 : les rapports v4.40 (FREUD_RAPPORT2) sur des plateaux PATHOLOGIQUES (bruit, damier, milliers de petits objets,
tout qui change) : temps et pic de memoire de changes(), segmentation() et du rapport d'action complet."""
import os, sys, time, tracemalloc
os.environ.update(FREUD_RAPPORT2="1", FREUD_NOMS_PARLANTS="1", FREUD_TOLERANT="1", FREUD_SEG2="1", FREUD_ROTATIONS="1",
                  FREUD_VUE_LETTRES="1", FREUD_ASCII="1", FREUD_ANIM_LONGUE="1", FREUD_CLIGNOTE="1", FREUD_COUP_GAGNANT="1",
                  FREUD_H_MORT="1", FREUD_NOUVEAU="1", FREUD_OUTILS9="1", FREUD_EFFACE="2", FREUD_RELATIONS="1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from freud_arc.repl import travailleur as T
rng = np.random.default_rng(0)
def cas():
    yield "bruit 16 couleurs -> autre bruit", rng.integers(0, 16, (64, 64)), rng.integers(0, 16, (64, 64))
    yield "bruit 2 couleurs -> autre bruit", rng.integers(0, 2, (64, 64)), rng.integers(0, 2, (64, 64))
    d = (np.indices((64, 64)).sum(0) % 2) * 5
    yield "damier -> damier inverse", d, 5 - d
    a = np.zeros((64, 64), int); a[::2, ::2] = rng.integers(1, 16, (32, 32))
    b = np.zeros((64, 64), int); b[1::2, 1::2] = a[::2, ::2]
    yield "1024 points isoles, tous deplaces de (1,1)", a, b
    b2 = np.zeros((64, 64), int); b2[::2, ::2] = rng.permutation(a[::2, ::2].ravel()).reshape(32, 32)
    yield "1024 points isoles, couleurs permutees", a, b2
    a3 = rng.integers(0, 3, (64, 64)); b3 = np.roll(a3, 1, axis=1)
    yield "bruit 3 couleurs decale d'une colonne", a3, b3
    a4 = np.zeros((64, 64), int); b4 = rng.integers(0, 16, (64, 64))
    yield "vide -> bruit 16 couleurs", a4, b4
for nom, a, b in cas():
    a = np.asarray(a, dtype=np.int16); b = np.asarray(b, dtype=np.int16)
    T.M.grille = a; T.M.H = []
    tracemalloc.start(); t = time.time()
    try:
        ph = T.changes(a, b, limit=6)
        err = ""
    except Exception as e:
        ph, err = [], repr(e)[:120]
    dt = time.time() - t; pic = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    tracemalloc.start(); t2 = time.time()
    try:
        s = T.segmentation(b); nn = len(s["nodes"])
    except Exception as e:
        nn = repr(e)[:80]
    dt2 = time.time() - t2; pic2 = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    print("%-45s changes %5.2f s %7.1f Mo (%d lignes, %d car.) %s | segmentation %5.2f s %6.1f Mo, %s objets" % (
        nom, dt, pic, len(ph), sum(len(x) for x in ph), err, dt2, pic2, nn), flush=True)
