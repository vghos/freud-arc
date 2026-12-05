#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_banc_reap.py (31/10, E125) : notebook GOOGLE COLAB (G4) de l'elagage REAP, autonome, apres le plantage du 30/10.

Le banc du 30/10 a charge le modele a 448 et 384 experts, puis le drafter a 512 experts a plante sur la table globale taillee pour K.
La session a ete rendue : ce notebook repart de zero. A (F7, le temoin de la seance, charge de toute facon), puis H448, H448 a 28 places,
H384, H384 a 40 places, H320. Une NLL au-dela de +2 % arrete ce K et les plus bas, et la machine est rendue a la fin.

    python kaggle/colab/genere_banc_reap.py  ->  kaggle/colab/freud-arc-colab-banc_reap.ipynb
"""
import importlib.util
import os

ICI = os.path.dirname(os.path.abspath(__file__))
HEURES = 3.2


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    M = _module("banc_moteur", os.path.join(ICI, "genere_banc_moteur.py"))
    P = _module("plan3", os.path.join(ICI, "genere_plan3.py"))
    P.main()
    vieux = M.PLAN[M.PLAN.index("PLAN = [dict(cfg='A'"):M.PLAN.index("LIMITE_S = ")]
    plan = M.PLAN.replace(vieux, "PLAN = [dict(cfg='A', relance=False, mesures=[T07], nll=True)]\n")
    M.main(nom="banc_reap", titre="elagage REAP (E125)", heures=HEURES, plan=plan, suite=open(os.path.join(ICI, "cellule_plan3.py"), encoding="utf-8").read(),
           resume=("Genere par `kaggle/colab/genere_banc_reap.py`. Serveur exact de F7. Configurations : A (F7), H448 (448 experts, 16 places), "
                   "H448N28 (28 places), H384, H384N40 (40 places), H320. Debit client et serveur, NLL, calibrage contre A. Regles ecrites avant : E125. "
                   "Une NLL au-dela de +2 % arrete ce K et les plus bas ; la machine est rendue a la fin."))


if __name__ == "__main__":
    main()
