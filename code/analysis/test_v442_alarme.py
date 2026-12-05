# -*- coding: utf-8 -*-
"""v4.42, chemin LINUX de l'essai a blanc (SIGALRM + setitimer) : delai tenu, minuterie desarmee, handler rendu,
un `except` nu ne bloque pas une boucle finie, l'espace est rendu. A lancer dans un conteneur Linux (Kaggle l'est)."""
import os, signal, sys, time
os.environ.update(FREUD_PORTAGE="1", FREUD_PORTAGE_S="1", FREUD_NOMS_PARLANTS="1", FREUD_TOLERANT="1")
sys.path.insert(0, "/repo")
from freud_arc.repl import travailleur as T
import numpy as np
ok = []
def verifie(nom, c, d=""):
    print("  %-70s %s %s" % (nom, "OK" if c else "ECHEC", d)); ok.append(bool(c))
T.M.disponibles = ["ACTION1", "ACTION6"]
T.M.grille = np.zeros((64, 64), dtype=np.int16)
T.ESPACE["H"] = T.M.H
verifie("chemin Linux (setitimer present)", hasattr(signal, "setitimer"))
exec("def solve_level():\n    while True:\n        pass", T.ESPACE)
t = time.time(); plan, err = T._essai_a_blanc(T.ESPACE["solve_level"]); d = time.time() - t
verifie("boucle sans fin arretee en ~1 s", err and "did not finish" in err and d < 2.5, "%.2f s %s" % (d, err))
verifie("minuterie desarmee", signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), signal.getitimer(signal.ITIMER_REAL))
verifie("handler SIGALRM rendu (defaut)", signal.getsignal(signal.SIGALRM) in (signal.SIG_DFL, None), signal.getsignal(signal.SIGALRM))
exec("def solve_level():\n    out = []\n    for i in range(30):\n        try:\n            while True:\n                pass\n"
     "        except:\n            out.append('UP')\n    return out", T.ESPACE)
t = time.time(); plan, err = T._essai_a_blanc(T.ESPACE["solve_level"]); d = time.time() - t
verifie("except nu dans une boucle finie : l'essai se termine (rafales de 50 ms)", d < 4.0, "%.2f s, plan %d, err %s" % (d, len(plan), err))
verifie("minuterie desarmee apres", signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0))
exec("def solve_level():\n    return ['UP', ('CLICK', 3, 4)]", T.ESPACE)
plan, err = T._essai_a_blanc(T.ESPACE["solve_level"])
verifie("plan normal", plan == [("ACTION1", None, None), ("ACTION6", 4, 3)] and err is None, plan)
verifie("act/click rendus", T.ESPACE["act"] is T.act and T.ESPACE["click"] is T.click)
time.sleep(1.3)
verifie("pas de SIGALRM tardif (le processus est vivant)", True)
print("ECHECS :", ok.count(False))
sys.exit(0 if all(ok) else 1)
