#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_entrainement.py (28/10) : le notebook Colab d'entrainement (genere_entrainement.py), controles sans GPU :
  * le garde-fou est la premiere cellule de code ; il rend la machine sur une erreur, pas sur une interruption a la main ;
  * le telechargement des jeux passe par telecharge_jeu() (archive absente chez Kaggle : fichier par fichier) ;
  * le budget et le nom de session demandes sont ceux du notebook ; le repere de version est dans l'entete.

    python kaggle/colab/test_entrainement.py [--nom tour2_2810] [--budget 330]
"""
import argparse
import json
import os
import sys
import types

ICI = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", default="tour2_2810")
    ap.add_argument("--budget", type=int, default=330)
    a = ap.parse_args()
    nb = json.load(open(os.path.join(ICI, "freud-arc-colab-entrainement.ipynb"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    codes = [s for c, s in zip(nb["cells"], src) if c["cell_type"] == "code"]
    assert codes[0].startswith("# 0. GARDE-FOU"), codes[0][:80]
    rappels, rendus = [], []
    ip = types.SimpleNamespace(events=types.SimpleNamespace(register=lambda nom, f: rappels.append((nom, f))))
    google, colab, runtime = (types.ModuleType(n) for n in ("google", "google.colab", "google.colab.runtime"))
    runtime.unassign = lambda: rendus.append(1)
    colab.runtime, google.colab = runtime, colab
    sys.modules.update({"google": google, "google.colab": colab, "google.colab.runtime": runtime})
    exec(codes[0], {"get_ipython": lambda: ip})
    assert rappels and rappels[0][0] == "post_run_cell"
    garde = rappels[0][1]
    garde(types.SimpleNamespace(error_in_exec=None))
    garde(types.SimpleNamespace(error_in_exec=KeyboardInterrupt()))
    assert not rendus, "rien sans erreur ni sur interruption"
    garde(types.SimpleNamespace(error_in_exec=RuntimeError("G1 rouge")))
    assert rendus == [1], rendus
    print("garde-fou : ok (machine rendue sur erreur ; rien sur interruption)")
    tout = "\n".join(codes)
    assert "telecharge_jeu(jeu_de_donnees, dest)" in tout and "def telecharge_jeu(" in tout
    assert "BUDGET_MIN = %d" % a.budget in tout and repr(a.nom) in tout, "budget ou nom de session"
    assert "kaggle>=2.2.4" in tout and "Version du" in src[0]
    print("telechargements, budget %d min, session %s, version : ok" % (a.budget, a.nom))
    print("TEST ENTRAINEMENT COLAB : TOUT PASSE")


if __name__ == "__main__":
    main()
