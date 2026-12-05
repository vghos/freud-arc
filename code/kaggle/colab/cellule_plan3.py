# PLAN 3 DU BANC MOTEUR (E125) : l'elagage REAP. Arreter la cellule en cours (carre d'arret), puis executer ceci dans une NOUVELLE cellule.
import hashlib, urllib.request as _ur
REAP_URL = 'https://huggingface.co/sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit/resolve/main/manifests/qwen38-flash-next-512e_saliency_pinned.json'
_b = _ur.urlopen(REAP_URL, timeout=120).read()
assert hashlib.sha256(_b).hexdigest() == '85e00d6218867dbb86ea04604c28a8ded2d6e2ffc2465e4ba1b9357d270af9fc', 'manifeste REAP inattendu'
REAP_CHEMIN = BANC + '/reap_saillance.json'
open(REAP_CHEMIN, 'wb').write(_b)
env['FREUD_REAP_MANIFESTE'] = REAP_CHEMIN
PLE_VIEUX = '                emb.weight.data[local_start : local_start + n_rows].copy_(\n                    loaded_weight[src_start : src_start + n_rows].to(\n                        device=emb.weight.device, dtype=emb.weight.dtype\n                    )\n                )\n'
PLE_NEUF = '                _dst = emb.weight.data[local_start : local_start + n_rows]\n                _src = loaded_weight[src_start : src_start + n_rows]\n                if (\n                    n_rows >= 65536\n                    and _dst.device.type == "cpu"\n                    and _src.device.type == "cpu"\n                    and _src.dtype == _dst.dtype\n                ):\n                    # FREUD-ARC E124 : memcpy sur des pages mmap, sans conversion : les defauts de page se recouvrent\n                    from concurrent.futures import ThreadPoolExecutor\n\n                    _pas = (n_rows + 15) // 16\n                    _morceaux = [(i, min(i + _pas, n_rows)) for i in range(0, n_rows, _pas)]\n\n                    def _copie(m):\n                        _dst[m[0] : m[1]].copy_(_src[m[0] : m[1]])\n\n                    with ThreadPoolExecutor(max_workers=len(_morceaux)) as _ex:\n                        list(_ex.map(_copie, _morceaux))\n                else:\n                    _dst.copy_(_src.to(device=emb.weight.device, dtype=emb.weight.dtype))\n'
BOUCLE_VIEUX = '        for name, loaded_weight in weights:\n            if "rotary_emb.inv_freq" in name:\n                continue\n            if "mtp" in name:\n                continue\n'
BOUCLE_NEUF = '        for name, loaded_weight in _freud_reap_filtre(weights, num_experts):\n            if "rotary_emb.inv_freq" in name:\n                continue\n            if "mtp" in name:\n                continue\n'
FONCTION_REAP = '\n\ndef _freud_reap_filtre(weights, num_experts):\n    """FREUD-ARC E125 : elagage REAP au chargement. Sans manifeste, ou a 512 experts, les poids passent sans changement."""\n    import json as _json\n    import os as _os\n    import re as _re\n\n    chemin = _os.environ.get("FREUD_REAP_MANIFESTE", "")\n    if num_experts is None or num_experts >= 512:\n        yield from weights\n        return\n    if not chemin:   # un modele a 512 experts sous une configuration a K serait faux en silence (Sonnet, relecture 19)\n        raise ValueError("num_experts = %r sans manifeste REAP" % (num_experts,))\n    ordre = _json.load(open(chemin, encoding="utf-8"))\n    garde = {int(c): sorted(ids[:num_experts]) for c, ids in ordre.items()}\n    if len(garde) != 48 or any(len(set(v)) != num_experts or v[0] < 0 or v[-1] > 511 for v in garde.values()):\n        raise ValueError("manifeste REAP invalide pour %r experts" % (num_experts,))\n    rang = {c: {ancien: neuf for neuf, ancien in enumerate(v)} for c, v in garde.items()}\n    expert = _re.compile(r"(language_model\\.layers\\.(\\d+)\\.mlp\\.experts\\.)(\\d+)(\\.)")\n    routeur = _re.compile(r"language_model\\.layers\\.(\\d+)\\.mlp\\.gate\\.weight$")\n    gardes = retires = lignes = 0\n    for nom, poids in weights:\n        m = expert.search(nom)\n        if m:\n            neuf = rang[int(m.group(2))].get(int(m.group(3)))\n            if neuf is None:\n                retires += 1\n                continue\n            gardes += 1\n            nom = nom[: m.start()] + m.group(1) + str(neuf) + m.group(4) + nom[m.end():]\n        else:\n            r = routeur.search(nom)\n            if r:\n                if poids.shape[0] != 512:\n                    raise ValueError("routeur inattendu %s : %r" % (nom, tuple(poids.shape)))\n                poids = poids[garde[int(r.group(1))]]\n                lignes += 1\n        yield nom, poids\n    print("FREUD-ARC REAP : %d tenseurs d\'experts gardes, %d retires, %d routeurs reduits a %d lignes"\n          % (gardes, retires, lignes, num_experts), flush=True)\n    if (gardes, retires, lignes) != (48 * num_experts * 9, 48 * (512 - num_experts) * 9, 48):   # 3 projections, 3 tenseurs chacune\n        raise ValueError("decomptes REAP inattendus")\n'
COUCHE_VIEUX = '        global_expert_location_metadata = get_global_expert_location_metadata()\n        if global_expert_location_metadata is None:\n            if not getattr(param, "_sglang_require_global_experts", False):\n'
COUCHE_NEUF = '        global_expert_location_metadata = get_global_expert_location_metadata()\n        if (\n            global_expert_location_metadata is not None\n            and self._num_global_routed != global_expert_location_metadata.num_logical_experts\n        ):\n            global_expert_location_metadata = None  # FREUD-ARC E125 : drafter a 512 experts, table a K\n        if global_expert_location_metadata is None:\n            if not getattr(param, "_sglang_require_global_experts", False):\n'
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
