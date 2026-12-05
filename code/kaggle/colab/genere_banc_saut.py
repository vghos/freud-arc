#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_banc_saut.py (31/10, E133) : notebook GOOGLE COLAB (G4) qui tue au plus bas prix les pistes moteur, avant tout bras Kaggle.

Colab pour le moteur, Kaggle pour les vraies parties : le quota Kaggle restant ne paie que les survivantes. Serveur de la base du banc
(`r448n22ebv` : extra_buffer, SANS saut de verrou, 22 places, 116 etats), sans conversations : debit, acceptation, capacite, memoire, NLL.
A (F7, le temoin de la seance, charge de toute facon), puis :
  B448      la base, reference de la seance, avec T = 0,3 ;
  B416      416 experts : NLL (regle d'E131), capacite, debit ;
  B416M152  416 experts, 152 etats (piste 1 de Sonnet) : la memoire tient-elle, que reste-t-il au KV ;
  B448S2    profondeur MTP 2 (P2 de Kimi, T1 de Sonnet) ;
  B416N26   416 experts, 26 places, 140 etats : capacite par flux, debit.
Une NLL au-dela de +2 % a K = 416 saute les configurations a 416 ; B448S2 part quand meme. La machine est rendue a la fin.

    python kaggle/colab/genere_banc_saut.py  ->  kaggle/colab/freud-arc-colab-banc_saut.ipynb
"""
import importlib.util
import os

ICI = os.path.dirname(os.path.abspath(__file__))
HEURES = 3.4
PLAN_SAUT = ("PLAN3 = [dict(cfg='B448', k=448, n=22, jetons=2600000, mamba=116, t03=True),\n"
             "         dict(cfg='B416', k=416, n=22, jetons=3000000, mamba=116, nll=True),\n"
             "         dict(cfg='B416M152', k=416, n=22, jetons=3000000, mamba=152),\n"
             "         dict(cfg='B448S2', k=448, n=22, jetons=2600000, mamba=116, valeurs={'--speculative-num-steps': '2', '--speculative-num-draft-tokens': '3'}),\n"
             "         dict(cfg='B416N26', k=416, n=26, jetons=3000000, mamba=140)]\n")
REMPLACEMENTS = [
    ("# PLAN 3 DU BANC MOTEUR (E125) : l'elagage REAP.", "# BANC DU SAUT (E133) : les pistes moteur sur la base du banc, sur le socle du plan 3 (E125)."),
    ("env['FREUD_REAP_MANIFESTE'] = REAP_CHEMIN\n",
     "env['FREUD_REAP_MANIFESTE'] = REAP_CHEMIN\nenv.pop('SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK', None)   # E130 : la base tourne sans saut de verrou\n"),
    ("def lance_reap(cfg, k, n, jetons=None, mamba=None):\n", "def lance_reap(cfg, k, n, jetons=None, mamba=None, valeurs=None):\n"),
    ("    v = {'--max-running-requests': str(n), '--cuda-graph-max-bs-decode': str(n)}\n",
     "    v = {'--max-running-requests': str(n), '--cuda-graph-max-bs-decode': str(n), '--mamba-radix-cache-strategy': 'extra_buffer'}\n    v.update(valeurs or {})\n"),
    ("        lance_reap(cfg, p['k'], p['n'], p.get('jetons'), p.get('mamba'))\n",
     "        lance_reap(cfg, p['k'], p['n'], p.get('jetons'), p.get('mamba'), p.get('valeurs'))\n"),
    ("        mesure(cfg, 't07', fils=p['n'], repetitions=2 if p['n'] <= 16 else 3, ids=True)\n",
     "        mesure(cfg, 't07', fils=p['n'], repetitions=2 if p['n'] <= 16 else 3, ids=True)\n"
     "        if p.get('t03'):\n            mesure(cfg, 't03', temperature='0.3', fils=p['n'], repetitions=1)\n"),
    ("        print(cfg, 'saute :', RESULTATS[cfg]['saute'], flush=True)\n        continue\n",
     "        print(cfg, 'saute :', RESULTATS[cfg]['saute'], flush=True)\n        publie_banc(cfg)\n        continue\n"),
]


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cellule():
    suite = open(os.path.join(ICI, "cellule_plan3.py"), encoding="utf-8").read()
    vieux = suite[suite.index("PLAN3 = [dict("):suite.index("REFERENCE = dict(")]
    suite = suite.replace(vieux, PLAN_SAUT)
    for a, b in REMPLACEMENTS:
        if suite.count(a) != 1:
            raise SystemExit("ECHEC : %r trouve %d fois dans cellule_plan3.py" % (a[:50], suite.count(a)))
        suite = suite.replace(a, b)
    return suite


def main():
    M = _module("banc_moteur", os.path.join(ICI, "genere_banc_moteur.py"))
    P = _module("plan3", os.path.join(ICI, "genere_plan3.py"))
    P.main()
    vieux = M.PLAN[M.PLAN.index("PLAN = [dict(cfg='A'"):M.PLAN.index("LIMITE_S = ")]
    plan = M.PLAN.replace(vieux, "PLAN = [dict(cfg='A', relance=False, mesures=[T07], nll=True)]\n")
    M.main(nom="banc_saut", titre="pistes moteur sur la base du banc (E133)", heures=HEURES, plan=plan, suite=cellule(),
           resume=("Genere par `kaggle/colab/genere_banc_saut.py`. Serveur de la base `r448n22ebv` : extra_buffer, sans saut de verrou, 22 places. "
                   "Configurations : A (temoin F7), B448 (avec T = 0,3), B416 (NLL), B416M152 (152 etats), B448S2 (profondeur MTP 2), B416N26 (26 places). "
                   "Regles ecrites avant : E133. La machine est rendue a la fin."))


if __name__ == "__main__":
    main()
