#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_plan2.py (30/10, E124) : ecrit kaggle/colab/cellule_plan2.py, a coller dans la session du banc moteur.

POURQUOI UNE CELLULE ET PAS UN NOTEBOOK. La session tourne deja : moteur installe, poids sur le disque local, outils en memoire. Un
nouveau notebook referait ~1 h de preparation. Le bouton d'arret de Colab n'envoie qu'un KeyboardInterrupt, que le garde-fou ignore.

    python kaggle/colab/genere_plan2.py
"""
import importlib.util
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))

CELLULE = r'''# PLAN 2 DU BANC MOTEUR (E124). Arreter d'abord la cellule du plan (carre d'arret), puis executer cette cellule dans une NOUVELLE cellule.
PLE_VIEUX = @VIEUX@
PLE_NEUF = @NEUF@
_ple = sorted(Path(VENV).glob('lib/python*/site-packages/sglang/srt/models/qwen4_exp.py'))[0]
_t = _ple.read_text()
assert _t.count(PLE_VIEUX) == 1, 'bloc PLE introuvable'
_ple.write_text(_t.replace(PLE_VIEUX, PLE_NEUF))
print('copie parallele de la table PLE appliquee', flush=True)
BASE_ARGS = list(args)


def graphes(a, n):
    """La liste de capture jusqu'a n (--cuda-graph-bs-decode prend plusieurs valeurs)."""
    i = a.index('--cuda-graph-bs-decode') + 1
    j = i
    while j < len(a) and a[j].isdigit():
        j += 1
    return a[:i] + [str(t) for t in sorted({1, 2, 4, 8, n} | set(range(2, n + 1, 2)))] + a[j:]


def lance_plan2(cfg, n, valeurs):
    global args, PLEINE_CHARGE
    PLEINE_CHARGE = n - 2
    v = {'--max-running-requests': str(n), '--cuda-graph-max-bs-decode': str(n)}
    v.update(valeurs or {})
    args = graphes(BASE_ARGS, n)
    relance_serveur(cfg, valeurs=v)
    args = list(BASE_ARGS)


PLAN2 = [dict(cfg='P', n=16, nll=True),
         dict(cfg='S20', n=20, valeurs={'--mem-fraction-static': '0.975', '--max-total-tokens': '1700000'}),
         dict(cfg='S24', n=24, valeurs={'--mem-fraction-static': '0.98', '--max-total-tokens': '1800000'}),
         dict(cfg='G', n=16, valeurs={'--gdn-mtp-cache-mode': 'full'}),
         dict(cfg='S2', n=16, valeurs={'--speculative-num-steps': '2', '--speculative-num-draft-tokens': '3'})]
for p in PLAN2:
    cfg = p['cfg']
    CONFIG[0] = cfg
    RESULTATS[cfg] = dict(mesures={}, plan={k: v for k, v in p.items() if k != 'cfg'})
    t0 = time.time()
    try:
        lance_plan2(cfg, p['n'], p.get('valeurs'))
        if not attend_serveur(3300):
            RESULTATS[cfg]['panne'] = 'serveur non demarre'
            print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-5000:], flush=True)
            continue
        RESULTATS[cfg]['demarrage'] = demarrage()
        print(cfg, 'demarrage', json.dumps(RESULTATS[cfg]['demarrage']), flush=True)
        mesure(cfg, 't07', fils=p['n'], ids=True)
        if p.get('nll'):
            nll(cfg)
    except Exception as e:
        RESULTATS[cfg]['panne'] = repr(e)[:500]
        print(cfg, 'PANNE', repr(e)[:500], flush=True)
    finally:
        RESULTATS[cfg]['secondes'] = round(time.time() - t0)
        if os.path.exists(JOURNAL):
            RESULTATS[cfg]['fin'] = demarrage()
        publie_banc(cfg)
arrete_serveur()
print('fin du plan 2 a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
from google.colab import runtime
runtime.unassign()
'''


def main():
    spec = importlib.util.spec_from_file_location("gf7", os.path.join(RACINE, "kaggle", "franzen_f7", "genere.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    texte = CELLULE.replace("@VIEUX@", repr(g.PLE_VIEUX)).replace("@NEUF@", repr(g.PLE_NEUF))
    with open(os.path.join(ICI, "cellule_plan2.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(texte)
    print("cellule_plan2.py ecrite (%d lignes)" % texte.count("\n"))


if __name__ == "__main__":
    main()
