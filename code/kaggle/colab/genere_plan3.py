#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_plan3.py (30/10, E125) : ecrit kaggle/colab/cellule_plan3.py, l'elagage REAP dans la session du banc moteur.

Autonome : elle marche que le plan 2 ait tourne ou non, applique la copie parallele PLE si elle manque, puis le filtre REAP.

    python kaggle/colab/genere_plan3.py
"""
import hashlib
import importlib.util
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
URL_SALIENCE = "https://huggingface.co/sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit/resolve/main/manifests/qwen38-flash-next-512e_saliency_pinned.json"

CELLULE = r'''# PLAN 3 DU BANC MOTEUR (E125) : l'elagage REAP. Arreter la cellule en cours (carre d'arret), puis executer ceci dans une NOUVELLE cellule.
import hashlib, urllib.request as _ur
REAP_URL = @URL@
_b = _ur.urlopen(REAP_URL, timeout=120).read()
assert hashlib.sha256(_b).hexdigest() == @SHA@, 'manifeste REAP inattendu'
REAP_CHEMIN = BANC + '/reap_saillance.json'
open(REAP_CHEMIN, 'wb').write(_b)
env['FREUD_REAP_MANIFESTE'] = REAP_CHEMIN
PLE_VIEUX = @PLE_VIEUX@
PLE_NEUF = @PLE_NEUF@
BOUCLE_VIEUX = @BOUCLE_VIEUX@
BOUCLE_NEUF = @BOUCLE_NEUF@
FONCTION_REAP = @FONCTION@
COUCHE_VIEUX = @COUCHE_VIEUX@
COUCHE_NEUF = @COUCHE_NEUF@
_moteur = sorted(Path(VENV).glob('lib/python*/site-packages/sglang/srt/models/qwen4_exp.py'))[0]
_t = _moteur.read_text()
if _t.count(PLE_VIEUX) == 1:
    _t = _t.replace(PLE_VIEUX, PLE_NEUF)
    print('copie parallele de la table PLE appliquee', flush=True)
if '_freud_reap_filtre' not in _t:
    assert _t.count(BOUCLE_VIEUX) == 1, 'boucle de chargement introuvable'
    _t = _t.replace(BOUCLE_VIEUX, BOUCLE_NEUF) + FONCTION_REAP
    print('filtre REAP applique', flush=True)
_moteur.write_text(_t)
_couche = sorted(Path(VENV).glob('lib/python*/site-packages/sglang/srt/layers/moe/fused_moe_triton/layer.py'))[0]
_c = _couche.read_text()
if 'FREUD-ARC E125' not in _c:
    assert _c.count(COUCHE_VIEUX) == 1, 'chargeur de couche introuvable'
    _couche.write_text(_c.replace(COUCHE_VIEUX, COUCHE_NEUF))
    print('drafter a 512 experts : chargeur de couche corrige', flush=True)
BASE_ARGS = list(globals().get('BASE_ARGS') or args)


def graphes(a, n):
    """La liste de capture jusqu'a n (--cuda-graph-bs-decode prend plusieurs valeurs)."""
    i = a.index('--cuda-graph-bs-decode') + 1
    j = i
    while j < len(a) and a[j].isdigit():
        j += 1
    return a[:i] + [str(t) for t in sorted({1, 2, 4, 8, n} | set(range(2, n + 1, 2)))] + a[j:]


def lance_reap(cfg, k, n, jetons=None, mamba=None):
    global args, PLEINE_CHARGE
    PLEINE_CHARGE = n - 2
    v = {'--max-running-requests': str(n), '--cuda-graph-max-bs-decode': str(n)}
    if jetons:
        v['--max-total-tokens'] = str(jetons)
    if mamba:
        v['--max-mamba-cache-size'] = str(mamba)
    args = graphes(BASE_ARGS, n)
    relance_serveur(cfg, ajoute=['--json-model-override-args', json.dumps({'text_config': {'num_experts': k}}),
                                 '--speculative-draft-model-override-args', '{}'], valeurs=v)
    args = list(BASE_ARGS)


PLAN3 = [dict(cfg='H448', k=448, n=16, nll=True),
         dict(cfg='H448N28', k=448, n=28, jetons=2600000, mamba=96),
         dict(cfg='H384', k=384, n=16, nll=True),
         dict(cfg='H384N40', k=384, n=40, jetons=3600000, mamba=132),
         dict(cfg='H320', k=320, n=16, nll=True)]
REFERENCE = dict(nll=0.6293, nll_appels=0.3114)   # moyenne de A et A2 (E125)
PLANCHER = [0]                                    # K dont la NLL echoue : ni lui ni plus bas ne partent


def nll_passe(cfg):
    b = RESULTATS[cfg]['nll']
    return all((b[c][m] or 9) <= REFERENCE[m] * 1.02 for c in ('base_1', 'base_2') for m in REFERENCE)


for p in PLAN3:
    cfg = p['cfg']
    CONFIG[0] = cfg
    if p['k'] <= PLANCHER[0]:
        RESULTATS[cfg] = dict(mesures={}, saute='NLL echouee a K = %d (E125)' % PLANCHER[0])
        print(cfg, 'saute :', RESULTATS[cfg]['saute'], flush=True)
        continue
    RESULTATS[cfg] = dict(mesures={}, plan={c: v for c, v in p.items() if c != 'cfg'})
    t0 = time.time()
    try:
        lance_reap(cfg, p['k'], p['n'], p.get('jetons'), p.get('mamba'))
        if not attend_serveur(3300):
            RESULTATS[cfg]['panne'] = 'serveur non demarre'
            print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:], flush=True)
            continue
        RESULTATS[cfg]['demarrage'] = demarrage()
        RESULTATS[cfg]['reap'] = re.findall(r'FREUD-ARC REAP[^\n]*', open(JOURNAL, encoding='utf-8', errors='replace').read())
        print(cfg, 'demarrage', json.dumps(RESULTATS[cfg]['demarrage']), RESULTATS[cfg]['reap'], flush=True)
        mesure(cfg, 't07', fils=p['n'], repetitions=2 if p['n'] <= 16 else 3, ids=True)
        if os.path.exists(BANC + '/sorties_A.jsonl'):
            calibre(cfg, 'A')
        if p.get('nll'):
            nll(cfg)
            if not nll_passe(cfg):
                PLANCHER[0] = p['k']
                print(cfg, 'NLL au-dela de +2 % : K =', p['k'], 'et moins ne partent pas', flush=True)
    except Exception as e:
        RESULTATS[cfg]['panne'] = repr(e)[:500]
        print(cfg, 'PANNE', repr(e)[:500], flush=True)
    finally:
        RESULTATS[cfg]['secondes'] = round(time.time() - t0)
        if os.path.exists(JOURNAL):
            RESULTATS[cfg]['fin'] = demarrage()
        publie_banc(cfg)
arrete_serveur()
print('fin du plan 3 a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
from google.colab import runtime
runtime.unassign()
'''


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    g = _module("gf7", os.path.join(RACINE, "kaggle", "franzen_f7", "genere.py"))
    r = _module("reap", os.path.join(RACINE, "kaggle", "franzen_f7", "reap.py"))
    sha = hashlib.sha256(open(r.SALIENCE, "rb").read()).hexdigest()
    texte = CELLULE
    for cle, valeur in (("@URL@", URL_SALIENCE), ("@SHA@", sha), ("@PLE_VIEUX@", g.PLE_VIEUX), ("@PLE_NEUF@", g.PLE_NEUF),
                        ("@BOUCLE_VIEUX@", r.BOUCLE_VIEUX), ("@BOUCLE_NEUF@", r.BOUCLE_NEUF), ("@FONCTION@", r.FONCTION),
                        ("@COUCHE_VIEUX@", r.COUCHE_VIEUX), ("@COUCHE_NEUF@", r.COUCHE_NEUF)):
        texte = texte.replace(cle, repr(valeur))
    with open(os.path.join(ICI, "cellule_plan3.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(texte)
    print("cellule_plan3.py ecrite (%d lignes)" % texte.count("\n"))


if __name__ == "__main__":
    main()
