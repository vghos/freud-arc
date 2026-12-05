#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_banc_jeux.py (1/11, relecture n22, phase 3) : notebook GOOGLE COLAB (G4) du BANC FACTORIEL EN CONCURRENCE, avec de vraies parties.

    python kaggle/colab/genere_banc_jeux.py  ->  kaggle/colab/freud-arc-colab-banc_jeux.ipynb

CE QUE JOUE LE BANC (E140 amende) : base `r416n22mem-d72` (F8 + vidange 72 k), serveur K = 416 a 24 places / 124 etats (repli automatique : 22 places / 116 etats), harnais de Franzen avec les crochets de
`kaggle/franzen_banc/fabrique_facteurs.py` (DIFF, T 0,3, TOUR randomises par tentative de niveau, assignation antithetique ; BLANKFIX allume partout ; LIT eteint), `bm.n_passes = 2`,
`bm.solver.concurrency = 50`, 26 flux actifs : 50 copies en concurrence pour 24 places, le regime du concours. Duree de jeu : 2 h 30.

DEROULEMENT (chaque etape est protegee : en cas d'echec, ce qui existe est publie et la machine est rendue) :
  0-9   socle du banc du saut (garde-fou, machine, identifiants, telechargements, poids, arc-agi, moteur, outils) ; le premier serveur (reglages F7) N'EST PAS lance ;
  10    telechargement du paquet du harnais et des 25 jeux perturbes ; installation des dependances ;
  11-12 le correctif du harnais (cellule 2 de Kaggle) et le script `run_jeux.py` (cellules 4, 6, 12, 18, 20, 24, 28, 30 de Kaggle, chemins /kaggle -> /content/kaggle) ;
  13    VERIFICATION A SEC (1-2 min, sans serveur) : le harnais s'installe, s'importe, les crochets sont poses, 25 jeux sont listes ; sinon arret AVANT de charger le modele ;
  14    serveur K = 416, 24 places (repli 22) ; capacite reelle de KV et de Mamba lue dans son journal ;
  15    FUMEE (<= 10 min) : 3 jeux x 2 passes, tous les facteurs en `random` dont BLANKFIX (passe 0 allume / passe 1 eteint : paires appariees) ; arret net si le correctif ne donne pas >= 90 % de paires
        pleines hors vidange, si un facteur n'agit pas, si les passes ne sont pas concurrentes ;
  16    BANC : 25 jeux x 2 passes, 50 copies, 2 h 30, publication toutes les 45 min, puis compaction des journaux, publication finale ;
  17    la machine est rendue.
Les journaux de requetes sont COMPACTES (usage, tirages, fin) pour la publication : regle E140 = `analyse/regle_e140.py`.
"""
import copy
import json
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, os.path.join(RACINE, "kaggle", "franzen_banc"))
import fabrique_facteurs as FAB  # noqa: E402

SAUT = os.path.join(ICI, "freud-arc-colab-banc_saut.ipynb")
KAGGLE_SRC = os.path.join(RACINE, "kaggle", "franzen_banc", "r416n22mem-d72", "freud-arc-banc-r416n22mem-d72.ipynb")
SORTIE = os.path.join(ICI, "freud-arc-colab-banc_jeux.ipynb")
JEUX_FUMEE = ("ar25", "ft09", "lp85")


def source(c):
    s = c["source"]
    return "".join(s) if isinstance(s, list) else s


def code(texte):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": texte.splitlines(True)}


def md(texte):
    return {"cell_type": "markdown", "metadata": {}, "source": texte.splitlines(True)}


def remplace(t, vieux, neuf, n=1):
    if t.count(vieux) != n:
        raise SystemExit("ECHEC : %r trouve %d fois au lieu de %d" % (vieux[:70], t.count(vieux), n))
    return t.replace(vieux, neuf)


def redirige(t):
    """/kaggle/... -> /content/kaggle/... (sans toucher a ce qui est deja redirige)."""
    return re.sub(r"(?<!/content)/kaggle/", "/content/kaggle/", t)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# LE SCRIPT DU HARNAIS (cellules 4, 6, 12, 18, 20, 24, 28, 30 du banc Kaggle, dans un processus a part)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
ENTETE_RUNNER = r'''# run_jeux.py : genere par kaggle/colab/genere_banc_jeux.py (relecture n22). Joue le harnais de Franzen (cellules 4, 6, 12, 18, 20, 24, 28, 30 du banc Kaggle r416n22mem-d72)
# contre le serveur local du notebook Colab, dans un processus a part. FREUD_MODE : sec (verification sans parties) | fumee | banc.
import asyncio, glob, importlib, json, os, pickle, shutil, subprocess, sys, sysconfig, time, traceback
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen
MODE = os.environ.get('FREUD_MODE', 'sec')
print('run_jeux.py : mode', MODE, '| python', sys.version.split()[0], flush=True)


def _pip_auto(f):
    """Exécute f ; si une dependance manque, l'installe (pip) et recommence (8 fois au plus)."""
    for _ in range(8):
        try:
            return f()
        except ModuleNotFoundError as e:
            nom = (e.name or '').split('.')[0]
            alias = {'yaml': 'pyyaml', 'PIL': 'pillow', 'dotenv': 'python-dotenv', 'cv2': 'opencv-python-headless', 'sklearn': 'scikit-learn'}
            if not nom:
                raise
            print('dependance manquante :', nom, '-> pip install', flush=True)
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', alias.get(nom, nom)], check=False)
            importlib.invalidate_caches()
    return f()
'''

CONFIG_BM = r'''
# --- FREUD-ARC n22 : configuration du banc (le reste vient de la cellule 20 de Kaggle, ci-dessus)
_N_PASSES = int(os.environ.get('FREUD_PASSES', '2'))
bm.n_passes = _N_PASSES
if MODE == 'fumee':
    bm.solver.concurrency = 6
    bm.solver.max_runtime_s_per_game = int(os.environ.get('FREUD_DUREE_S', '480'))
else:
    bm.solver.concurrency = int(os.environ.get('FREUD_CONCURRENCE', '50'))
    bm.solver.max_runtime_s_per_game = int(os.environ.get('FREUD_DUREE_S', '9000'))
print('FREUD config bm : n_passes', bm.n_passes, '| concurrency', bm.solver.concurrency, '| max_runtime_s_per_game', bm.solver.max_runtime_s_per_game,
      '| flux', os.environ.get('ARC3_MAX_ACTIVE_STREAMS'), '| facteurs', os.environ.get('FREUD_FACTEURS'), flush=True)
'''

SELECTION_JEUX = r'''
# --- FREUD-ARC n22 : sélection des jeux de la fumee ; diagnostic en mode sec
def _nom_jeu(g):
    for a in ('env_name', 'game_id', 'name', 'id'):
        v = getattr(g, a, None)
        if isinstance(v, str):
            return v
    return repr(g)
if MODE == 'fumee':
    bm.games = [g for g in bm.games if _nom_jeu(g)[:4] in %(jeux_fumee)r]
    print('FREUD fumee : jeux', [_nom_jeu(g) for g in bm.games], flush=True)
if MODE == 'sec':
    print('FREUD sec : %%d jeux, premier : %%s, attributs %%s' %% (len(bm.games), _nom_jeu(bm.games[0]), [a for a in dir(bm.games[0]) if not a.startswith('_')][:12]), flush=True)
    import inference.agent.tool_agent as _ta
    import inference.agent.freud_facteurs as _ff
    assert hasattr(_ta, '_freud'), 'crochets absents de tool_agent'
    print('FREUD sec : crochets presents, modes', _ff.modes(), '| n_passes', bm.n_passes, '| concurrency', bm.solver.concurrency, flush=True)
    print('FREUD SEC OK', flush=True)
    sys.exit(0)
'''


def construit_runner(cells):
    c4 = redirige(source(cells[4]))
    c4 = remplace(c4, "!rm -Rf $BUNDLE_DIR", "shutil.rmtree(BUNDLE_DIR, ignore_errors=True)")
    c4 = remplace(c4, "!cp -a $ORIG_BUNDLE_DIR $BUNDLE_DIR", "subprocess.run(['cp', '-a', str(ORIG_BUNDLE_DIR), str(BUNDLE_DIR)], check=True)")
    c4 = remplace(c4, "SERVED_MODEL_PORT = 8001", "SERVED_MODEL_PORT = 8000")
    c4 = remplace(c4, "SERVED_MODEL_NAME = 'flashnext'", "SERVED_MODEL_NAME = 'freud'")
    c4 = remplace(c4, "WORKING_DIR = Path(\"/content/kaggle/working\")", "WORKING_DIR = Path(os.environ.get('FREUD_WORKING', '/content/kaggle/working_jeux'))")
    c4 = remplace(c4, "'ARC3_MAX_ACTIVE_STREAMS': 10,", "'ARC3_MAX_ACTIVE_STREAMS': int(os.environ.get('FREUD_FLUX', '26')),")
    m = re.search(r"'FREUD_FACTEURS': '([^']*)',", c4)
    if not m:
        raise SystemExit("ECHEC : FREUD_FACTEURS absent de la cellule 4 (fabrique_facteurs.ajoute n'a pas ete appelee ?)")
    c4 = c4.replace(m.group(0), "'FREUD_FACTEURS': os.environ.get('FREUD_FACTEURS_RUN', %r)," % m.group(1))
    c4 = remplace(c4, "NOTEBOOK_START_TIME = time.time()", "NOTEBOOK_START_TIME = time.time()\nWORKING_DIR_PRE = None")
    c6 = redirige(source(cells[6]))
    c12 = redirige(source(cells[12]))
    c18 = redirige(source(cells[18]))
    c20 = redirige(source(cells[20]))
    c24 = redirige(source(cells[24]))
    c28 = redirige(source(cells[28]))
    c30 = redirige(source(cells[30]))
    c30 = remplace(c30, "await bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=TRUE_SUBMISSION)",
                   "asyncio.run(bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=TRUE_SUBMISSION))")
    # la selection des jeux et le mode sec s'insèrent juste apres la liste des jeux, avant le calcul de soft_end
    ancre = "# Outside a real submission, stop ~10 min before the wall-clock budget for a graceful exit.\n"
    c30 = remplace(c30, ancre, (SELECTION_JEUX % dict(jeux_fumee=JEUX_FUMEE)) + "\n" + ancre)
    morceaux = [ENTETE_RUNNER,
                "# --- cellule 4 : environnement, copie du paquet, git apply\n" + c4 + "\n",
                "# --- cellule 6 : correctifs sur le disque, facteurs et BLANKFIX\n" + c6 + "\n",
                "# --- cellule 12 : sources du paquet\n" + c12 + "\n",
                "# --- cellule 18 : cible et benchmark\n" + "_pip_auto(lambda: exec(compile(%r, 'cellule18', 'exec'), globals()))\n" % c18,
                "# --- cellule 20 : reglages du banc\n" + c20 + "\n" + CONFIG_BM + "\n",
                "# --- cellule 24 : priorite des places D'\n" + "_pip_auto(lambda: exec(compile(%r, 'cellule24', 'exec'), globals()))\n" % c24,
                "# --- cellule 28 : corrections de texte et memoire des niveaux\n" + "_pip_auto(lambda: exec(compile(%r, 'cellule28', 'exec'), globals()))\n" % c28,
                "# --- cellule 30 : jeux et partie\n" + "_pip_auto(lambda: exec(compile(%r, 'cellule30', 'exec'), globals()))\n" % c30,
                "print('run_jeux.py : fin du mode', MODE, flush=True)\n"]
    return "\n".join(morceaux)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# CELLULES DU NOTEBOOK
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
CELLULE_PAQUET = r'''# 3 ter. HARNAIS ET JEUX : le paquet source de Franzen (celui des bancs Kaggle) et les 25 jeux perturbes, aux memes chemins que sur Kaggle (via /content/kaggle)
import glob
for jeu_de_donnees in ('dfranzen/taaf-kaggle-source-bundle-copy', 'cakpovital/freud-arc-jeux-meta'):
    dest = '/content/kaggle/input/datasets/' + jeu_de_donnees
    os.makedirs(dest, exist_ok=True)
    telecharge_jeu(jeu_de_donnees, dest)
    print(jeu_de_donnees, ':', sum(len(f) for _, _, f in os.walk(dest)), 'fichiers', flush=True)
assert os.path.isdir('/content/kaggle/input/datasets/dfranzen/taaf-kaggle-source-bundle-copy/src'), 'paquet du harnais introuvable'
JEUX_DIR = sorted(glob.glob('/content/kaggle/input/**/ar25m/*/metadata.json', recursive=True))
assert JEUX_DIR, 'jeux perturbes introuvables (freud-arc-jeux-meta)'
print('jeux perturbes :', os.path.dirname(os.path.dirname(os.path.dirname(JEUX_DIR[0]))), flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pandas', 'pyarrow', 'aiohttp', 'httpx', 'pydantic', 'pyyaml', 'tqdm', 'tenacity', 'pillow', 'requests', 'python-dotenv'],
                   capture_output=True, text=True)
print('dependances du harnais :', r.returncode, r.stderr[-200:], flush=True)
'''

CELLULE_NEUTRALISE = (
    "# NOTE : dans la cellule du moteur ci-dessus, le premier serveur (reglages F7, 16 places) est remplace par un processus factice : le seul serveur de ce banc est celui de la cellule 14.\n")

CELLULE_OUTILS_JEUX = r'''# 5 ter. OUTILS DU BANC DE JEUX : lancement du harnais, compaction des journaux, analyse de la fumee, publication
import gzip, signal
BANC_JEUX = '/content/kaggle/working/banc_jeux'
os.makedirs(BANC_JEUX, exist_ok=True)
FLUX = 26
HEURES_CREDIT = 3.3      # heures de G4 payees (~30 credits = ~3,4 h) : le banc raccourcit son jeu pour que tout (fumee, jeu, compaction, publication) tienne dedans


def serveur_vivant():
    try:
        urllib.request.urlopen(URL + '/health', timeout=10).read()
        return True
    except Exception:
        return False


def etat_serveur():
    try:
        with open(JOURNAL, 'rb') as f:
            f.seek(max(0, os.path.getsize(JOURNAL) - 40000))
            t = f.read().decode('utf-8', 'replace')
        L = MOTIF_DECODE.findall(t)
        if L:
            a, b, c, d = L[-1]
            return 'serveur : %s requetes en cours, acceptation %s, %s jetons/s, file %s' % (a, b, c, d)
    except Exception as e:
        return 'serveur : ? (%r)' % e
    return 'serveur : (pas de ligne de decodage)'


def lance_harnais(mode, delai_s, env_sup=None, travail=None, periodique=None):
    travail = travail or '/content/kaggle/working_%s' % mode
    shutil.rmtree(travail, ignore_errors=True)
    os.makedirs(travail)
    e = dict(os.environ)
    e.update({'FREUD_MODE': mode, 'FREUD_WORKING': travail, 'FREUD_FLUX': str(FLUX), 'PYTHONUNBUFFERED': '1'})
    e.update(env_sup or {})
    journal = '/content/kaggle/working/harnais_%s.log' % mode
    p = subprocess.Popen([sys.executable, '/content/kaggle/run_jeux.py'], env=e, stdout=open(journal, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    t0, dernier, derniere_pub = time.time(), 0, time.time()
    while p.poll() is None:
        time.sleep(20)
        if time.time() - t0 > delai_s:
            print('delai depasse (%d s) : le harnais est arrete' % delai_s, flush=True)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except Exception:
                    pass
                time.sleep(5)
            break
        if time.time() - dernier > 300:
            dernier = time.time()
            gros = sum(os.path.getsize(f) for f in glob.glob(travail + '/*_requests.jsonl')) / 1e9
            print('[%s] %.0f min | journaux de requetes %.2f Go | %s' % (mode, (time.time() - t0) / 60, gros, etat_serveur()), flush=True)
        if periodique and time.time() - derniere_pub > periodique[0]:
            derniere_pub = time.time()
            try:
                periodique[1]()
            except Exception as ex:
                print('publication periodique impossible :', repr(ex)[:200], flush=True)
    return p.returncode, journal, travail


def queue_reponse(l):
    """Evenement `response` d'une ligne de journal, lu par sa QUEUE (usage, freud, event, fin...) sans analyser les messages."""
    i = l.rfind(', "usage"')
    if i < 0:
        return None
    try:
        return json.loads('{"_": 0' + l[i:])
    except Exception:
        return None


def compacte(travail, sortie):
    """Journaux de requetes -> une ligne par reponse : usage, tirages, fin. Retourne {fichier: nombre de reponses}."""
    os.makedirs(sortie, exist_ok=True)
    n = {}
    for f in sorted(glob.glob(travail + '/*_requests.jsonl')):
        k = 0
        with gzip.open(os.path.join(sortie, os.path.basename(f)[:-6] + '.compact.jsonl.gz'), 'wt', encoding='utf-8') as out:
            for l in open(f, encoding='utf-8', errors='replace'):
                d = queue_reponse(l)
                if not d or d.get('event') != 'response':
                    continue
                u = d.get('usage') or {}
                out.write(json.dumps(dict(p=u.get('prompt_tokens'), g=u.get('completion_tokens'), c=(u.get('prompt_tokens_details') or {}).get('cached_tokens'),
                                          r=(u.get('completion_tokens_details') or {}).get('reasoning_tokens'), fin=d.get('finish_reason'), pas=d.get('analysis_step'),
                                          act=d.get('action'), ri=d.get('request_index_within_turn'), freud=d.get('freud'), ctk=d.get('chat_template_kwargs')), separators=(',', ':')) + '\n')
                k += 1
        n[os.path.basename(f)] = k
    return n


def paires_cache(travail):
    """Paires de reponses consecutives d'une meme tentative de niveau, hors vidange : part de paires PLEINES (le cache retrouve prompt + reponse precedents)."""
    res = {}
    for f in sorted(glob.glob(travail + '/*_requests.jsonl')):
        prec = None
        for l in open(f, encoding='utf-8', errors='replace'):
            d = queue_reponse(l)
            if not d or d.get('event') != 'response':
                continue
            u = d.get('usage') or {}
            cur = dict(p=u.get('prompt_tokens') or 0, g=u.get('completion_tokens') or 0, c=(u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0, fr=d.get('freud') or {})
            if prec is not None and cur['p'] >= prec['p'] - 10000 and cur['fr'].get('niveau') == prec['fr'].get('niveau') and cur['fr'].get('cle') == prec['fr'].get('cle'):
                bf = (prec['fr'].get('tirages') or {}).get('BLANKFIX')
                cle = 'na' if bf is None else ('allume' if bf else 'eteint')
                pleine = cur['c'] >= prec['p'] + prec['g'] - 128
                a = res.setdefault(cle, [0, 0])
                a[0] += 1
                a[1] += 1 if pleine else 0
            prec = cur
    return res


def analyse_fumee(travail, rc, journal):
    """Controles de la fumee (arret net si l'un des controles durs echoue)."""
    echecs, avert, info = [], [], {}
    fich = sorted(glob.glob(travail + '/*_requests.jsonl'))
    info['journaux'] = [os.path.basename(f) for f in fich]
    passes = {os.path.basename(f).split('_p')[-1][:1] for f in fich}
    info['passes_concurrentes'] = (passes == {'0', '1'})
    if not passes:
        echecs.append('aucun journal de requetes : le harnais n\'a joue aucune partie')
    elif passes != {'0', '1'}:
        avert.append('une seule passe vue (%s) : les passes ne sont pas concurrentes, le banc repliera sur n_passes = 1 / 25 copies' % sorted(passes))
    txt = open(journal, encoding='utf-8', errors='replace').read()
    info['tirages_journalises'] = txt.count('FREUD_TIRAGE')
    if info['tirages_journalises'] < 6:
        echecs.append('FREUD_TIRAGE vu %d fois seulement (tirages absents : crochets non actifs ?)' % info['tirages_journalises'])
    if re.search(r'Traceback[^\n]*\n(?:[^\n]*\n){0,25}[^\n]*freud', txt):
        echecs.append('une trace d\'erreur passe par freud_facteurs : ' + txt[txt.rfind('Traceback'):][:600])
    info['tracebacks'] = txt.count('Traceback')
    if rc not in (0, None):
        avert.append('le harnais a rendu le code %s' % rc)
    pc = paires_cache(travail)
    info['paires'] = {k: v for k, v in pc.items()}
    on, off = pc.get('allume', [0, 0]), pc.get('eteint', [0, 0])
    info['pleines_allume'] = round(on[1] / on[0], 3) if on[0] else None
    info['pleines_eteint'] = round(off[1] / off[0], 3) if off[0] else None
    if on[0] >= 20:
        if on[1] / on[0] < 0.90:
            echecs.append('BLANKFIX allume : %.0f %% de paires pleines (%d paires) < 90 %% : une autre divergence subsiste' % (100 * on[1] / on[0], on[0]))
    else:
        avert.append('BLANKFIX allume : seulement %d paires, non concluant' % on[0])
    # facteurs reels dans les messages (journaux de la fumee, petits) : DIFF -> cle changes ; TOUR -> phrase du format d'appel retiree
    nb_diff = nb_tour_on = nb_tour_off = nb_tour_on_phrase = nb_tour_off_phrase = 0
    temps = set()
    for f in fich:
        for l in open(f, encoding='utf-8', errors='replace'):
            if '"event": "response"' not in l[-1500:]:
                continue
            try:
                d = json.loads(l)
            except Exception:
                continue
            fr = d.get('freud') or {}
            tr = fr.get('tirages') or {}
            if fr.get('temperature') is not None:
                temps.add(fr['temperature'])
            ms = d.get('messages') or []
            outils = [m for m in ms if m.get('role') == 'tool']
            if tr.get('DIFF') and outils and '"changes"' in (outils[-1].get('content') if isinstance(outils[-1].get('content'), str) else json.dumps(outils[-1].get('content'))):
                nb_diff += 1
            users = [m for m in ms if m.get('role') == 'user']
            if users:
                t = users[-1].get('content')
                t = t if isinstance(t, str) else ' '.join(p.get('text', '') for p in t if isinstance(p, dict))
                if t.startswith('The code executed'):
                    ph = 'emit exactly the tool-call format' in t
                    if tr.get('TOUR'):
                        nb_tour_on += 1
                        nb_tour_on_phrase += ph
                    elif 'TOUR' in tr:
                        nb_tour_off += 1
                        nb_tour_off_phrase += ph
    info.update(temperatures=sorted(temps), lignes_changes=nb_diff, ouvertures_tour=[nb_tour_on, nb_tour_on_phrase, nb_tour_off, nb_tour_off_phrase])
    if nb_diff == 0:
        avert.append('aucune cle `changes` vue dans les resultats d\'outil des tentatives DIFF allumees')
    if nb_tour_on >= 5 and nb_tour_on_phrase > 0.2 * nb_tour_on:
        echecs.append('TOUR allume mais la phrase du format d\'appel reste dans %d / %d ouvertures' % (nb_tour_on_phrase, nb_tour_on))
    if nb_tour_off >= 5 and nb_tour_off_phrase < 0.8 * nb_tour_off:
        avert.append('TOUR eteint : la phrase est absente de %d / %d ouvertures (ouverture changee ?)' % (nb_tour_off - nb_tour_off_phrase, nb_tour_off))
    if not ({0.3, 0.7} <= temps):
        avert.append('temperatures vues %s : les deux valeurs 0,3 et 0,7 sont attendues' % sorted(temps))
    # passes concurrentes : benchmark.json de la fumee
    try:
        bj = json.load(open(travail + '/benchmark.json', encoding='utf-8'))
        dates = sorted(g.get('started_at') for g in bj['game_runs'] if g.get('started_at'))
        info['departs'] = dates[:2] + dates[-1:]
        if len(bj['game_runs']) < 6:
            avert.append('benchmark.json ne liste que %d parties' % len(bj['game_runs']))
    except Exception as e:
        avert.append('benchmark.json illisible : %r' % e)
    info['echecs'], info['avertissements'], info['ok'] = echecs, avert, not echecs
    return info


def publie_jeux(message, travail=None, complet=False):
    dest = os.path.join(RES, 'banc_jeux')
    os.makedirs(dest, exist_ok=True)
    for n in os.listdir('/content/kaggle/working'):
        if n.startswith(('serveur', 'harnais_')) and n.endswith('.log'):
            shutil.copy(os.path.join('/content/kaggle/working', n), os.path.join(dest, n))
    for n in os.listdir(BANC_JEUX):
        p = os.path.join(BANC_JEUX, n)
        if os.path.isfile(p):
            shutil.copy(p, os.path.join(dest, n))
    if travail and os.path.isdir(travail):
        for n in ('summary.txt', 'benchmark.json', 'git_status.txt'):
            if os.path.exists(os.path.join(travail, n)):
                shutil.copy(os.path.join(travail, n), os.path.join(dest, os.path.basename(travail) + '_' + n))
        compacte(travail, os.path.join(dest, os.path.basename(travail)))
        if complet:
            for f in sorted(glob.glob(travail + '/*_requests.jsonl')):
                with open(f, 'rb') as a, gzip.open(os.path.join(dest, os.path.basename(travail) + '_' + os.path.basename(f) + '.gz'), 'wb') as b:
                    shutil.copyfileobj(a, b)
    json.dump(dict(RESULTATS), open(os.path.join(dest, 'resultats.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    publie('banc_jeux, %s' % message)
'''

CELLULE_DRYCHECK = r'''# 13. VERIFICATION A SEC (sans serveur, 1-2 min) : le harnais s'installe, s'importe, les crochets sont poses, les 25 jeux sont listes. Sinon arret AVANT de charger le modele.
RESULTATS['sec'] = {}
t0 = time.time()
rc, journal, travail = lance_harnais('sec', 600)
txt = open(journal, encoding='utf-8', errors='replace').read()
print(txt[-3500:], flush=True)
RESULTATS['sec'] = dict(code=rc, secondes=round(time.time() - t0), ok=('FREUD SEC OK' in txt))
if 'FREUD SEC OK' not in txt:
    publie_jeux('echec de la verification a sec')
    raise SystemExit('VERIFICATION A SEC ECHOUEE : le harnais ne demarre pas sur cette machine (voir ci-dessus et harnais_sec.log publie). Rien n\'a ete charge.')
print('verification a sec : ok en %.0f s' % (time.time() - t0), flush=True)
'''

CELLULE_SERVEUR = r'''# 14. SERVEUR DU BANC : K = 416, 24 places / 26 flux / 124 etats ; repli 22 places / 24 flux / 116 etats si le serveur ne demarre pas ou si la capacite lue est trop petite.
CONFIGS = [dict(places=24, flux=26, mamba=124), dict(places=22, flux=24, mamba=116)]
CAPACITE_MIN = 2300000
OK = None
for cf in CONFIGS:
    cfg = 'JEUX_N%d' % cf['places']
    CONFIG[0] = cfg
    RESULTATS[cfg] = dict(plan=cf)
    try:
        lance_reap(cfg, 416, cf['places'], 3000000, cf['mamba'])
        if not attend_serveur(3300):
            raise RuntimeError('serveur non demarre : ' + open(JOURNAL, encoding='utf-8', errors='replace').read()[-1500:])
        d = demarrage()
        RESULTATS[cfg]['demarrage'] = d
        print(cfg, 'demarrage', json.dumps(d), flush=True)
        cap = (d.get('capacite') or [0])[0]
        if cap < CAPACITE_MIN or d.get('traces'):
            raise RuntimeError('capacite de KV lue %d jetons (minimum %d), traces %s' % (cap, CAPACITE_MIN, d.get('traces')))
        OK = cf
        break
    except Exception as e:
        RESULTATS[cfg]['panne'] = repr(e)[:800]
        print(cfg, 'REFUSEE :', repr(e)[:800], flush=True)
        publie_jeux('configuration %s refusee' % cfg)
if OK is None:
    raise SystemExit('aucune configuration de serveur ne tient (voir RESULTATS) : rien n\'a ete joue')
FLUX = OK['flux']
print('serveur retenu :', OK, '| capacite de KV', RESULTATS[cfg]['demarrage'].get('capacite'), flush=True)
'''

CELLULE_FUMEE = r'''# 15. FUMEE (<= 10 min de jeu) : 3 jeux x 2 passes, tous les facteurs en `random`, dont BLANKFIX : la passe 0 est allumee, la passe 1 eteinte (assignation antithetique) -> paires appariees.
t0 = time.time()
rc, journal, travail = lance_harnais('fumee', 25 * 60, {'FREUD_FACTEURS_RUN': 'DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=random', 'FREUD_DUREE_S': '480', 'FREUD_PASSES': '2'})
res = analyse_fumee(travail, rc, journal)
RESULTATS['fumee'] = res
print(json.dumps(res, indent=1, ensure_ascii=False, default=str), flush=True)
print(etat_serveur(), flush=True)
publie_jeux('fumee (%s)' % ('ok' if res['ok'] else 'ECHEC'), travail, complet=True)
print('fumee terminee en %.0f s' % (time.time() - t0), flush=True)
if not res['ok']:
    raise SystemExit('FUMEE ECHOUEE, arret net : ' + ' ; '.join(res['echecs']))
'''

CELLULE_BANC = r'''# 16. LE BANC : 25 jeux x 2 passes = 50 copies en concurrence pour les places du serveur, 2 h 30 de jeu. Publication toutes les 45 min, puis compaction et publication finale.
DEBUT_JEUX = time.time()
TRAVAIL_BANC = '/content/kaggle/working_banc'
# le serveur est-il encore la ? (un harnais peut, a sa fin, arreter ce qu'il a lance ; la fumee ne doit pas tuer le banc)
if not serveur_vivant():
    print('le serveur ne repond plus apres la fumee : relance', flush=True)
    lance_reap(cfg, 416, OK['places'], 3000000, OK['mamba'])
    if not attend_serveur(3300):
        raise SystemExit('le serveur ne redemarre pas apres la fumee')
# duree de jeu : 2 h 30 au plus, et jamais plus que ce que les credits permettent (HEURES_CREDIT depuis le debut de la seance, moins la compaction, la publication et la fin des requetes en vol)
duree = int(min(9000, HEURES_CREDIT * 3600 - 900 - (time.time() - DEBUT_SEANCE) - 1200))
print('duree de jeu retenue : %d s (credits : %.1f h depuis le debut, %.0f min deja ecoulees)' % (duree, HEURES_CREDIT, (time.time() - DEBUT_SEANCE) / 60), flush=True)
if duree < 1800:
    raise SystemExit('credits insuffisants pour un banc utile (%d s de jeu possibles) : rien n\'est joue' % duree)
CONCURRENTES = RESULTATS['fumee'].get('passes_concurrentes', True)
PASSES, COPIES = (2, 50) if CONCURRENTES else (1, 25)
RESULTATS['banc_config'] = dict(duree_s=duree, passes=PASSES, copies=COPIES, flux=FLUX, places=OK['places'], mamba=OK['mamba'])
def pub_periodique():
    publie_jeux('banc en cours, %.0f min' % ((time.time() - DEBUT_JEUX) / 60), TRAVAIL_BANC)
rc, journal, travail = lance_harnais('banc', duree + 20 * 60, {'FREUD_FACTEURS_RUN': 'DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=on', 'FREUD_DUREE_S': str(duree), 'FREUD_PASSES': str(PASSES), 'FREUD_CONCURRENCE': str(COPIES)},
                                     travail=TRAVAIL_BANC, periodique=(45 * 60, pub_periodique))
RESULTATS['banc'] = dict(code=rc, secondes=round(time.time() - DEBUT_JEUX), paires=paires_cache(travail), serveur=etat_serveur())
print(json.dumps(RESULTATS['banc'], indent=1, default=str), flush=True)
publie_jeux('banc termine', travail, complet=False)
'''

CELLULE_FIN = r'''# FIN : on libere la machine (sinon un runtime inactif consomme les unites jusqu'a son delai)
try:
    arrete_serveur()
except Exception:
    pass
from google.colab import runtime
runtime.unassign()
'''

MARKDOWN = '''# FREUD-ARC sur Colab : banc factoriel en concurrence (relecture n22, E140 amende)

**Lancement en 3 gestes** : (1) Execution > Modifier le type d'execution > **G4**, secrets Colab `KAGGLE_USERNAME`/`KAGGLE_KEY` (ou `KAGGLE_API_TOKEN`) avec acces du notebook active ; (2) **Execution > Tout executer** ;
(3) ne plus toucher : le notebook verifie le harnais **a sec** (1-2 min), charge le modele, fait une **fumee de 8-10 min** (arret net et machine rendue si un controle echoue), joue **2 h 30**, publie dans le jeu
Kaggle prive `<utilisateur>/freud-arc-resultats-colab` (dossier `banc_jeux`) et rend la machine. Le notebook reste PRIVE (il contient BLANKFIX).

Base `r416n22mem-d72` : serveur K = 416, 24 places / 26 flux / 124 etats (repli automatique 22 / 24 / 116), harnais de Franzen + crochets `freud_facteurs` ; DIFF, T 0,3 et TOUR randomises par tentative de niveau (assignation
antithetique entre les deux passes), BLANKFIX allume partout, LIT eteint ; `bm.n_passes = 2`, `bm.solver.concurrency = 50`. Regle de decision : `analyse/regle_e140.py` (E140 amende).
'''


def assemble():
    saut = json.load(open(SAUT, encoding="utf-8"))
    kag = json.load(open(KAGGLE_SRC, encoding="utf-8"))
    kcells = copy.deepcopy(kag["cells"])
    FAB.ajoute(kcells, FAB.FACTEURS_BANC)
    runner = construit_runner(kcells)
    compile(runner, "run_jeux.py", "exec")
    sc = saut["cells"]
    nouveau = []
    nouveau.append(md(MARKDOWN))
    g = source(sc[1])
    nouveau.append(code(remplace(g, "NOM_SEANCE = 'banc_saut'", "NOM_SEANCE = 'banc_jeux'")))
    for i in (2, 3, 4, 5, 6, 7):
        nouveau.append(code(source(sc[i])))
    nouveau.append(code(CELLULE_PAQUET))
    # cellule du moteur : le premier serveur (F7) est remplace par un processus factice
    c8 = source(sc[8])
    lancement = "serveur = subprocess.Popen([str(a) for a in args], env=env, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT,\n                               start_new_session=True)"
    c8 = remplace(c8, lancement, "serveur = subprocess.Popen(['sleep', '2'], env=env, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT, start_new_session=True)   # FREUD n22 : pas de serveur A")
    nouveau.append(code(CELLULE_NEUTRALISE + c8))
    nouveau.append(code(source(sc[9])))
    nouveau.append(code(CELLULE_OUTILS_JEUX))
    patch_cell = source(kcells[2])
    assert patch_cell.startswith("%%writefile /kaggle/harness-changes.patch\n"), patch_cell[:60]
    nouveau.append(code(redirige(patch_cell)))
    nouveau.append(code("%%writefile /content/kaggle/run_jeux.py\n" + runner))
    nouveau.append(code(CELLULE_DRYCHECK))
    # moteur + REAP + lance_reap (sans le plan), tel que genere_banc_saut le produit
    c11 = source(sc[11])
    avant = c11[:c11.index("PLAN3 = [dict(")]
    nouveau.append(code("# 13 bis. MOTEUR (REAP, copie parallele de la table PLE, drafter) et fonction lance_reap du banc du saut, sans son plan\n" + avant))
    nouveau.append(code(CELLULE_SERVEUR))
    nouveau.append(code(CELLULE_FUMEE))
    nouveau.append(code(CELLULE_BANC))
    nouveau.append(code(CELLULE_FIN))
    saut["cells"] = nouveau
    return saut, runner


def main():
    nb, runner = assemble()
    with open(SORTIE, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ICI, "run_jeux.py"), "w", encoding="utf-8") as f:
        f.write(runner)
    print("ecrit", SORTIE, "|", len(nb["cells"]), "cellules |", os.path.getsize(SORTIE) // 1024, "Ko ; script du harnais :", len(runner) // 1024, "Ko")


if __name__ == "__main__":
    main()
