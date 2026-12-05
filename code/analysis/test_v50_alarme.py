# -*- coding: utf-8 -*-
"""v5.0, chemin LINUX du chef d'orchestre (_sous_cloche : SIGALRM + setitimer) : verification et recherche bornees,
minuterie desarmee, handler rendu, act interdit, espace rendu."""
import os, signal, sys, time
os.environ.update(FREUD_ORCHESTRE="1", FREUD_ORCHESTRE_S="1", FREUD_NOMS_PARLANTS="1", FREUD_TOLERANT="1")
sys.path.insert(0, "/repo")
from freud_arc.repl import travailleur as T
import numpy as np
ok = []
def verifie(nom, c, d=""):
    print("  %-70s %s %s" % (nom, "OK" if c else "ECHEC", d)); ok.append(bool(c))
T.M.disponibles = ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]
T.M.grille = np.zeros((64, 64), dtype=np.int16)
T.ESPACE["H"] = T.M.H
exec("def abstract(g):\n    while True:\n        pass\ndef step(s, a, r=None, c=None):\n    return s", T.ESPACE)
T.M.H.append(dict(g0=T.M.grille, g1=T.M.grille, action="UP", code="ACTION1", x=None, y=None, row=None, col=None, changed=False))
t = time.time(); r = T._verifie_modele(T.ESPACE["abstract"], T.ESPACE["step"]); d = time.time() - t
verifie("verification d'un abstract sans fin : arretee en ~1 s", r[3] and "more than 1 s" in r[3] and d < 2.5, "%.2f s %s" % (d, r[3]))
verifie("minuterie desarmee", signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0))
verifie("handler rendu", signal.getsignal(signal.SIGALRM) in (signal.SIG_DFL, None))
exec("def abstract(g):\n    return (0,)\ndef step(s, a, r=None, c=None):\n    return (s[0] + 1,)\ndef goal(s):\n    return False", T.ESPACE)
t = time.time(); res, err = T._cherche_plan(T.ESPACE["abstract"], T.ESPACE["step"], T.ESPACE["goal"], None); d = time.time() - t
verifie("recherche sans fin (etats infinis) : bornee", (err and "more than" in err) or (res and res.get("plan") is None), "%.2f s %s %s" % (d, err, res and res.get("explores")))
exec("def abstract(g):\n    act('UP')\n    return (0,)", T.ESPACE)
v, err = T._sous_cloche(lambda: T.ESPACE["abstract"](T.G()), 1)
verifie("act interdit dans le modele", err and "tried to play" in err, err)
verifie("act rendu apres", T.ESPACE["act"] is T.act)
time.sleep(1.3)
verifie("pas de SIGALRM tardif", True)
print("ECHECS :", ok.count(False)); sys.exit(0 if all(ok) else 1)
