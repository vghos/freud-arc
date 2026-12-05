# -*- coding: utf-8 -*-
"""Genere le notebook GOOGLE COLAB (runtime G4 = RTX PRO 6000 Blackwell 96 Go) qui rejoue nos essais hors quota Kaggle.

POURQUOI (14/10/2026) : le quota GPU Kaggle est epuise jusqu'au samedi 17/10 00:00 UTC ; l'utilisateur a pris 100
unites Colab. G4 est notre carte (sm_120, 96 Go) : on reconstruit sur Colab l'arborescence /kaggle/input de nos
notebooks, et on execute LEUR code (installation du moteur, serveur, passerelle fidele, repetition) a l'identique.
Differences voulues : le modele est charge UNE fois, puis les essais s'enchainent (cache du serveur vide entre deux
bras, pour qu'ils restent comparables) ; les resultats remontent dans un jeu de donnees Kaggle PRIVE
(<utilisateur>/freud-arc-resultats-colab), que l'on recupere en local.

Ordre : sonde et garde-fous (s'arrete AVANT de consommer si la machine ne convient pas) -> identifiants Kaggle (secrets
Colab, jamais affiches) -> telechargements (~190 Go) -> code -> serveur -> banc de synthese -> v57a, v57b, v58b, v58a.

    python kaggle/colab/genere.py      ->  kaggle/colab/freud-arc-colab.ipynb (a ouvrir dans Colab)
"""
import ast
import importlib.util
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_v5 = _module("jeu_v5", os.path.join(RACINE, "kaggle", "jeu_v5", "genere.py"))
_soum = _module("soumission_v5", os.path.join(RACINE, "kaggle", "soumission_v5", "genere.py"))
_banc = _module("banc_synthese", os.path.join(RACINE, "kaggle", "banc_synthese", "genere.py"))

MODELES = ["dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1",
           "dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1"]

SONDE = r'''
# 1. LA MACHINE CONVIENT-ELLE ? (on s'arrete ici, avant de consommer, si ce n'est pas le cas)
import subprocess, sys, os, shutil, json, time, glob
NL = chr(10)
q = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                   capture_output=True, text=True).stdout.strip()
cuda = [l for l in subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout.splitlines() if 'CUDA Version' in l]
t, u, libre = shutil.disk_usage('/')
ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
print('python', sys.version.split()[0], '| coeurs', os.cpu_count(), '| RAM %.0f Go | disque libre %.0f Go' % (ram, libre / 1e9))
print('GPU :', q)
print(cuda[0].strip() if cuda else 'CUDA ?')
nom, mem, pilote = [x.strip() for x in q.split(',')] if q.count(',') == 2 else ('?', '0', '0')
pb = []
if float(mem) < 90000:
    pb.append('il faut la carte G4 (RTX PRO 6000, 96 Go) : Execution > Modifier le type d execution > G4')
if int(pilote.split('.')[0]) < 580:
    pb.append('pilote %s : notre moteur (CUDA 13) demande un pilote >= 580' % pilote)
if libre / 1e9 < 30:
    pb.append('disque libre %.0f Go : il en faut ~30 (moteur, roues, resultats ; les poids sont montes ou sur le Drive)'
              % (libre / 1e9))
if ram < 150:
    pb.append('RAM %.0f Go : les embeddings par couche (102 Go) restent en memoire centrale' % ram)
if pb:
    raise SystemExit('MACHINE INADAPTEE, rien n a ete lance :' + NL + NL.join('  - ' + x for x in pb))
# /kaggle/input est, sur Colab, le point de montage (LECTURE SEULE) des modeles Kaggle : notre arborescence va dans
# /content/kaggle (le code de nos notebooks y est redirige a la generation)
os.makedirs('/content/kaggle/input', exist_ok=True)
os.makedirs('/content/kaggle/working', exist_ok=True)
print('MACHINE OK')
'''

IDENTIFIANTS = r'''
# 2. IDENTIFIANTS KAGGLE, depuis les SECRETS Colab (icone de cle, a gauche ; acces du notebook active). Jamais affiches.
#    Au choix : KAGGLE_API_TOKEN (jeton de kaggle.com > Settings > API > Generate New Token), ou l'ancien couple
#    KAGGLE_USERNAME + KAGGLE_KEY. KAGGLE_USERNAME (non secret) nomme le jeu de donnees des resultats.
from google.colab import userdata
def secret(nom):
    try:
        return userdata.get(nom)
    except Exception:
        return None
os.makedirs('/root/.kaggle', exist_ok=True)
jeton = secret('KAGGLE_API_TOKEN')
if jeton:
    os.environ['KAGGLE_API_TOKEN'] = jeton.strip()
    with open('/root/.kaggle/access_token', 'w') as f:
        f.write(jeton.strip())
    os.chmod('/root/.kaggle/access_token', 0o600)
elif secret('KAGGLE_USERNAME') and secret('KAGGLE_KEY'):
    os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = secret('KAGGLE_USERNAME'), secret('KAGGLE_KEY')
    with open('/root/.kaggle/kaggle.json', 'w') as f:
        json.dump({'username': os.environ['KAGGLE_USERNAME'], 'key': os.environ['KAGGLE_KEY']}, f)
    os.chmod('/root/.kaggle/kaggle.json', 0o600)
else:
    raise SystemExit('Secret Colab manquant : KAGGLE_API_TOKEN (ou KAGGLE_USERNAME + KAGGLE_KEY), acces du notebook active')
UTILISATEUR = secret('KAGGLE_USERNAME') or 'cakpovital'
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle>=2.2.4', 'kagglehub>=1', 'requests'],
                   capture_output=True, text=True)
v = subprocess.run(['kaggle', 'datasets', 'files', 'cakpovital/freud-arc-code-dev'], capture_output=True, text=True)
if v.returncode:
    raise SystemExit('connexion Kaggle refusee : verifier le secret (le message ne montre pas le jeton) :' + NL
                     + (v.stdout + v.stderr)[-300:])
print('connexion Kaggle : ok (identifiants non affiches) ; resultats publies sous', UTILISATEUR)
'''

TELECHARGEMENTS = r'''
# 3. TELECHARGEMENTS, dans l'arborescence de nos notebooks Kaggle (leur code s'y retrouve sans changement)
from concurrent.futures import ThreadPoolExecutor
import zipfile, csv, io
def kg(*a, verifie=True):
    r = subprocess.run(['kaggle'] + list(a), capture_output=True, text=True)
    if r.returncode and verifie:
        raise RuntimeError('kaggle %s : %s' % (' '.join(a[:3]), (r.stdout + r.stderr)[-600:]))
    return r.stdout
def telecharge_jeu(jeu, dest):
    """28/10 : l'archive d'un jeu peut manquer cote Kaggle (freud-arc-donnees-lora : taille 0, DownloadDataset en 404,
    alors que chaque fichier se telecharge) ; on reprend alors fichier par fichier."""
    r = subprocess.run(['kaggle', 'datasets', 'download', jeu, '-p', dest, '--unzip', '-q'], capture_output=True, text=True)
    if r.returncode == 0:
        return
    if '404' not in r.stdout + r.stderr:
        raise RuntimeError('kaggle datasets download %s : %s' % (jeu, (r.stdout + r.stderr)[-600:]))
    r = subprocess.run(['kaggle', 'datasets', 'files', jeu, '--csv', '--page-size', '200'], capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run(['kaggle', 'datasets', 'files', jeu, '--csv'], capture_output=True, text=True)
    lignes = r.stdout.splitlines()
    k = next((i for i, l in enumerate(lignes) if l.startswith('name,')), None)
    if k is None:
        raise RuntimeError('kaggle datasets files %s : %s' % (jeu, (r.stdout + r.stderr)[-600:]))
    noms = [x['name'] for x in csv.DictReader(lignes[k:]) if (x.get('size') or '').isdigit()]
    for nom in noms:
        sous = os.path.join(dest, os.path.dirname(nom))
        os.makedirs(sous, exist_ok=True)
        kg('datasets', 'download', jeu, '-f', nom, '-p', sous, '-q')
        z, f = os.path.join(sous, os.path.basename(nom) + '.zip'), os.path.join(sous, os.path.basename(nom))
        if os.path.exists(z) and not os.path.exists(f):
            zipfile.ZipFile(z).extractall(sous)
            os.remove(z)
        if not os.path.exists(f):
            raise RuntimeError('%s : %s absent apres le telechargement fichier par fichier' % (jeu, nom))
    print('  %s : archive absente chez Kaggle, %d fichiers telecharges un a un' % (jeu, len(noms)))
t0 = time.time()
COMP = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3'
os.makedirs(COMP, exist_ok=True)
kg('competitions', 'download', 'arc-prize-2026-arc-agi-3', '-p', '/tmp/comp', '-q')
for z in glob.glob('/tmp/comp/*.zip'):
    zipfile.ZipFile(z).extractall(COMP)
print('donnees du concours :', sorted(os.listdir(COMP)))
for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):
    dest = '/kaggle/input/datasets/' + jeu_de_donnees
    os.makedirs(dest, exist_ok=True)
    telecharge_jeu(jeu_de_donnees, dest)
    print(jeu_de_donnees, ':', len(os.listdir(dest)), 'entrees')
# le modele (181 Go) et le drafter (4 Go) : le disque local n'a que ~70 Go. Deux voies, dans l'ordre :
#  1. le MONTAGE Colab (kagglehub : le modele apparait dans /kaggle/input, lu par le reseau, comme sur Kaggle) ;
#  2. sinon, le DRIVE de l'utilisateur : chaque fichier y est copie UNE fois (via le disque local, 3 a la fois), puis
#     relu depuis le Drive aux sessions suivantes ; la prechauffe du cache est coupee (elle relirait 185 Go).
# pas de barres de progression : 3 telechargements de 5 Go en ecrivent des milliers, et l'affichage de Colab plante
os.environ['TQDM_DISABLE'] = '1'
import logging, contextlib
logging.getLogger('kagglehub').setLevel(logging.WARNING)
import kagglehub
from kagglehub.colab_cache_resolver import ModelColabCacheResolver
from kagglehub.handle import parse_model_handle
def lie(h, dossier_source):
    """Les fichiers du modele, lies un a un dans l'arborescence de nos notebooks Kaggle."""
    proprio, modele, cadre, variante, version = h.split('/')
    dst = os.path.join('/kaggle/input/models', proprio, modele, cadre, variante, version)
    os.makedirs(dst, exist_ok=True)
    for nom in os.listdir(dossier_source):
        if not os.path.exists(os.path.join(dst, nom)):
            os.symlink(os.path.join(dossier_source, nom), os.path.join(dst, nom))
    return dst
try:
    montes = all(ModelColabCacheResolver().is_supported(parse_model_handle(h)) for h in @MODELES@)
except Exception as e:
    print('montage Colab indisponible :', repr(e)[:200])
    montes = False
print('montage Colab des modeles :', montes)
if montes:
    for h in @MODELES@:
        p = kagglehub.model_download(h)
        print('  monte :', p, '->', lie(h, p), '(%d fichiers)' % len(os.listdir(p)))
    os.environ['FREUD_PRECHAUFFE'] = '1'
else:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/freud-arc-modeles'
    os.environ['DISABLE_COLAB_CACHE'] = '1'
    os.environ['KAGGLEHUB_CACHE'] = '/content/kh'
    # la liste exacte des fichiers (versions figees ; relevee le 14/10 : le format du CLI change selon sa version)
    fichiers = [tuple(x) for x in @FICHIERS@]
    fichiers.sort(key=lambda x: -x[2])
    total = sum(f[2] for f in fichiers)
    fait = [0]
    def dossier_drive(h):
        d = os.path.join(BASE, h.replace('/', '__'))
        os.makedirs(d, exist_ok=True)
        return d
    ESSENTIELS = {'config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
                  'chat_template.jinja', 'quantization_config.json', 'preprocessor_config.json', 'processor_config.json',
                  'generation_config.json', 'ple_reshard_manifest.json'}
    sortie_ecran = sys.stdout
    def un(f):
        h, nom, taille = f
        cible = os.path.join(dossier_drive(h), nom)
        if os.path.exists(cible) and (os.path.getsize(cible) == taille or (taille < 50 * 1024 * 1024
                                                                       and os.path.getsize(cible) > 0)):
            fait[0] += taille
            return 'deja sur le Drive'
        petit = taille < 50 * 1024 * 1024
        for essai in range(4):
            try:
                p = kagglehub.model_download(h, path=nom)
                # un petit fichier texte peut etre servi avec une taille differente de celle de la liste
                if os.path.getsize(p) == taille or (petit and os.path.getsize(p) > 0):
                    shutil.copyfile(p, cible + '.part')
                    os.replace(cible + '.part', cible)
                    os.remove(p)
                    fait[0] += taille
                    return 'copie'
            except Exception as e:
                sys.stderr.write('reprise de %s %s' % (nom, repr(e)[:200]) + NL)
            time.sleep(5 * (essai + 1))
        # seuls les poids et les fichiers de configuration sont indispensables (le tokeniseur vient du modele principal)
        if nom.endswith('.safetensors') or nom in ESSENTIELS:
            raise RuntimeError('echec de %s' % nom)
        sortie_ecran.write('  (fichier non essentiel ignore : %s)' % nom + NL)
        return 'ignore'
    journal_dl = open('/kaggle/working/telechargement.log', 'a')
    with contextlib.redirect_stderr(journal_dl), ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(un, f) for f in fichiers]
        while not all(x.done() for x in futs):
            time.sleep(60)
            sortie_ecran.write('  %.0f / %.0f Go sur le Drive (%.0f Mo/s)' % (fait[0] / 1e9, total / 1e9,
                               fait[0] / 1e6 / max(1, time.time() - t0)) + NL)
            sortie_ecran.flush()
        [x.result() for x in futs]
    journal_dl.close()
    for h in @MODELES@:
        print('  Drive :', lie(h, dossier_drive(h)))
    os.environ['FREUD_PRECHAUFFE'] = '0'
print('modeles prets en %.0f s' % (time.time() - t0))
'''

OUTILS_BRAS = r'''
# 5. UN BRAS D'ESSAI = une repetition de nos notebooks Kaggle : passerelle locale FIDELE (fermeture apres STALE minutes
#    sans action), cadre officiel, notre agent avec les reglages du bras ; verdict = ce que la passerelle a enregistre.
import requests
REGISTRE = @REGISTRE@
PASSERELLE = @PASSERELLE@
JEUX = @JEUX@
BRAS = @BRAS@
RES = '/kaggle/working/resultats'
os.makedirs(RES, exist_ok=True)

def publie(message):
    """Les resultats remontent dans un jeu de donnees Kaggle PRIVE, recupere en local par Claude."""
    meta = {'title': 'freud-arc-resultats-colab', 'id': UTILISATEUR + '/freud-arc-resultats-colab',
            'licenses': [{'name': 'CC0-1.0'}]}
    json.dump(meta, open(os.path.join(RES, 'dataset-metadata.json'), 'w'))
    # un fichier a la racine : avec un seul dossier de bras, Kaggle remontait son contenu a la racine (15/10, v60)
    open(os.path.join(RES, 'LISEZMOI.txt'), 'w').write('resultats FREUD-ARC, un dossier par bras' + NL)
    r = subprocess.run(['kaggle', 'datasets', 'version', '-p', RES, '-m', message, '--dir-mode', 'zip', '-q'],
                       capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run(['kaggle', 'datasets', 'create', '-p', RES, '--dir-mode', 'zip', '-q'], capture_output=True,
                           text=True)
    print('publication des resultats :', 'ok' if r.returncode == 0 else (r.stdout + r.stderr)[-300:])

def lance_bras(nom, duree=3000, stale=8, jeux_dir=None, tous=False):
    """jeux_dir : le dossier des jeux de la passerelle (defaut : les 25 publics) ; tous : le cadre joue TOUT ce que la
    passerelle propose, sans --game, comme en soumission (15/10 : essai a l'echelle de la competition, 110 jeux)."""
    d = os.path.join(RES, nom)
    os.makedirs(d + '/journal', exist_ok=True)
    try:
        requests.post('http://127.0.0.1:8000/flush_cache', timeout=60)      # bras comparables : cache vide
    except Exception:
        pass
    requests.get('http://127.0.0.1:8000/health', timeout=30).raise_for_status()
    open('/kaggle/working/passerelle.py', 'w').write(PASSERELLE)
    feuilles = d + '/feuilles.jsonl'
    gw = subprocess.Popen([sys.executable, '/kaggle/working/passerelle.py', jeux_dir or (COMP + '/environment_files'),
                           '8001', feuilles],
                          env=dict(os.environ, STALE_MINUTES=str(stale)), stdout=subprocess.DEVNULL,
                          stderr=open(d + '/passerelle.log', 'w'))
    for _ in range(60):
        try:
            requests.get('http://127.0.0.1:8001/api/games', timeout=2).raise_for_status(); break
        except Exception:
            time.sleep(1)
    cadre = '/kaggle/working/cadre_' + nom
    shutil.copytree(COMP + '/ARC-AGI-3-Agents', cadre, dirs_exist_ok=True)
    racine_code = os.path.dirname([os.path.dirname(p) for p in glob.glob('/kaggle/input/**/freud_arc/__init__.py', recursive=True)][0])
    shutil.copy(os.path.join(racine_code, 'my_agent.py'), cadre + '/agents/templates/my_agent.py')
    open(cadre + '/agents/__init__.py', 'w').write(NL.join(REGISTRE) + NL)
    open(cadre + '/.env', 'w').write(NL.join(['SCHEME=http', 'HOST=127.0.0.1', 'PORT=8001', 'ARC_API_KEY=test-key-123',
                                              'ARC_BASE_URL=http://127.0.0.1:8001/', 'OPERATION_MODE=online',
                                              'ENVIRONMENTS_DIR=', 'RECORDINGS_DIR=' + d + '/enregistrements']) + NL)
    env = dict(os.environ)
    env.update(BRAS[nom])
    env.update({'FREUD_ECHEANCE': str(time.time() + 2700 + duree), 'FREUD_DUREE_APRES_SERVEUR': str(duree),
                'FREUD_CHEMINS': '/kaggle/working', 'MPLBACKEND': 'agg', 'FREUD_JOURNAL': d + '/journal',
                'FREUD_JOURNAL_SERVEUR': '/kaggle/working/serveur.log'})
    t0 = time.time()
    n_jeux = len(glob.glob((jeux_dir or (COMP + '/environment_files')) + '/*/*/metadata.json')) if tous else len(JEUX)
    print('%s : depart (%d jeux, %d s de jeu)' % (nom, n_jeux, duree), flush=True)
    r = subprocess.run([sys.executable, 'main.py', '--agent', 'myagent'] + ([] if tous else ['--game', ','.join(JEUX)]),
                       cwd=cadre, env=env,
                       stdout=open(d + '/cadre.log', 'w'), stderr=subprocess.STDOUT)
    time.sleep(3)
    gw.terminate()
    niveaux, inactivite = {}, False
    for l in (open(feuilles).read().splitlines() if os.path.exists(feuilles) else []):
        c = json.loads(l)
        inactivite = inactivite or bool(c.get('_inactivite'))
        for e in c.get('environments') or []:
            niveaux[e.get('id')] = max([x.get('levels_completed') or 0 for x in e.get('runs') or []] or [0])
    bilan = dict(bras=nom, duree_s=round(time.time() - t0), code=r.returncode, niveaux=sum(niveaux.values()),
                 par_jeu=niveaux, ferme_pour_inactivite=inactivite)
    json.dump(bilan, open(d + '/bilan.json', 'w'), indent=1)
    print('%s : %d niveaux en %.0f min %s' % (nom, bilan['niveaux'], bilan['duree_s'] / 60,
                                             '(FEUILLE FERMEE POUR INACTIVITE)' if inactivite else ''), flush=True)
    publie(nom)
    return bilan
print('bras prets :', list(BRAS))
'''

SYNTHESE_FIN = r'''
os.makedirs(RES + '/synthese', exist_ok=True)
for f in ('/kaggle/working/resultats_synthese.json', '/kaggle/working/journal_synthese.jsonl'):
    if os.path.exists(f):
        shutil.copy(f, RES + '/synthese/')
publie('banc de synthese')
'''

BRAS_LANCE = r'''
# 7. LES QUATRE BRAS, les plus importants d'abord (le 2e temoin v58a en dernier : si les unites manquent, on le saute)
bilans = []
for nom in ('v57a', 'v57b', 'v58b', 'v58a'):
    bilans.append(lance_bras(nom))
for b in bilans:
    print('%-5s %3d niveaux %s' % (b['bras'], b['niveaux'], '(inactivite !)' if b['ferme_pour_inactivite'] else ''))
'''

# banc A (14/10) : 21 jeux sur 25 n'ont jamais vu de predict, les 8 appels passaient a explorer. Le banc B (protocole
# ecrit avant l'essai, CONCEPTION.md) ne change que deux choses : le budget est DIT, et un rappel arrive avant le 4e
# appel tant qu'aucun predict n'est ecrit. Memes donnees, meme juge, meme regle de decision.
BANC_B = r'''
# 8. BANC B, pre-enregistre le 14/10 avant tout calcul (CONCEPTION.md) : memes donnees, meme budget de 8 appels, meme
#    juge et meme regle que le banc A ; seules differences : le budget est DIT au modele, et un rappel arrive avant le
#    4e appel s'il n'a encore ecrit aucun predict (banc A : 21 jeux sur 25 sans predict, sessions finies en exploration)
urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=30).read()
BUDGET_B = (' You have at most 8 calls in total: write a first predict by your third call at the latest, then run'
            ' check(predict) and fix the first mismatch.')
RAPPEL_B = ('%d calls left and no predict yet: write predict(grid, action, row, col) now, as your best general rule,'
            ' and run check(predict).')
class RaisonneurB(Raisonneur):
    ecrit, rappel = False, False
    def message(self, messages, outils=None, max_jetons=None, **k):
        n = sum(1 for m in messages if m.get('role') == 'assistant')
        if n == 0 and BUDGET_B not in messages[0]['content']:
            messages[0]['content'] += BUDGET_B
        if n == 3 and not self.ecrit and messages[-1].get('role') == 'tool':
            messages.append({'role': 'user', 'content': RAPPEL_B % (8 - n)})
            self.rappel = True
        r = super().message(messages, outils=outils, max_jetons=max_jetons, **k)
        if r and any('def predict' in ((a.get('function') or {}).get('arguments') or '') for a in r.get('appels') or []):
            self.ecrit = True
        return r
def un_b(f):
    r = RaisonneurB(url='http://127.0.0.1:8000/v1', max_jetons=8192, temperature=0.6, echeance_s=1500,
                    extra={'top_p': 0.95, 'top_k': 20,
                           'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}})
    try:
        b = banc_jeu(f, r, appels_max=8, sortie_max=8192, journal='/kaggle/working/journal_synthese_b.jsonl')
    except Exception as e:
        b = dict(jeu=os.path.basename(f)[:4], erreur=repr(e)[:300])
    b.update(modele=r.bilan(), predict_ecrit=r.ecrit, rappel=r.rappel)
    print(json.dumps(b)[:300], flush=True)
    return b
t1 = time.time()
with ThreadPoolExecutor(max_workers=12) as ex:
    res_b = list(ex.map(un_b, fichiers))
print('banc B en %.0f s' % (time.time() - t1))
json.dump(dict(plancher=plancher, resultats=res_b), open('/kaggle/working/resultats_synthese_b.json', 'w'), indent=1)
ecrits = sum(1 for b in res_b if b.get('predict_ecrit'))
synth_b = sorted(b['jeu'] for b in res_b if b['jeu'] in evaluables and b.get('retenues_exactes', 0) >= 18)
valides_b = [b for b in res_b if b['jeu'] in evaluables and 'erreur' not in b and b['modele'].get('appels', 0) > 0]
if len(valides_b) < len(evaluables) / 2:
    verdict_b = 'BANC INVALIDE (%d/%d jeux avec un appel reussi) : ne rien conclure' % (len(valides_b), len(evaluables))
elif ecrits < 18:
    verdict_b = 'FORCAGE INOPERANT (predict ecrit dans %d jeux sur 25, il en faut 18) : ne rien conclure' % ecrits
else:
    verdict_b = 'FEU VERT' if len(synth_b) >= 7 else ('ABANDON' if len(synth_b) <= 3 else 'CIBLEE')
moyenne_b = sum(b.get('retenues_exactes', 0) for b in res_b if b['jeu'] in evaluables) / max(1, 20 * len(evaluables))
print('BANC B | predict ecrit : %d/25 | SYNTHETISES : %d/%d %s | moyenne retenues %.0f %% | DECISION : %s' % (
    ecrits, len(synth_b), len(evaluables), synth_b, 100 * moyenne_b, verdict_b))
os.makedirs(RES + '/synthese_b', exist_ok=True)
for f in ('/kaggle/working/resultats_synthese_b.json', '/kaggle/working/journal_synthese_b.jsonl'):
    if os.path.exists(f):
        shutil.copy(f, RES + '/synthese_b/')
publie('banc de synthese B')
'''


def env_bras(nom):
    nb = json.load(open(os.path.join(RACINE, "kaggle", "soumission_v5", "rep-" + nom, "freud-arc-rep-" + nom + ".ipynb"),
                        encoding="utf-8"))
    s = nb["cells"][3]["source"]
    return ast.literal_eval(re.search(r"env\.update\((\{'FREUD_AGENT'.*?\})\)", s, re.S).group(1))


def main():
    partage = json.load(open(os.path.join(RACINE, "jeux_partage.json"), encoding="utf-8"))
    jeux = sorted(partage["developpement"] + partage["controle"])
    bras = {n: env_bras(n) for n in ("v57a", "v57b", "v58a", "v58b")}
    # v59 = H1 (v4.28, etape sans etat) sur les reglages de v58b ; les fonctions du modele, annoncees a chaque etape,
    # font partie de sa memoire (protocole ecrit avant l'essai : CONCEPTION.md)
    bras["v59"] = dict(bras["v58b"], FREUD_SANS_ETAT="1", FREUD_FONCTIONS="1")
    for nom, _code, reglages, _note in ESSAIS_UNIQUES:
        bras[nom] = dict(bras["v58b"], **reglages)
    passerelle = open(os.path.join(RACINE, "kaggle", "soumission", "passerelle_locale.py"), encoding="utf-8").read()
    serveur = _v5.CELLULE_SERVEUR % dict(spec=1, maxreq=20, ctx=139264, gdn="none", mamba=110, lecteurs=4)
    # Colab : si Python n'est pas 3.12 (nos roues du moteur sont cp312), uv telecharge un Python 3.12 pour le venv
    vieux = "lance([uv, 'venv', '--python', sys.executable, VENV], env=env_inst)"
    assert serveur.count(vieux) == 1
    serveur = serveur.replace(vieux, "lance([uv, 'venv', '--python', sys.executable if sys.version_info[:2] == (3, 12) else "
                                     "'3.12', VENV], env=(env_inst if sys.version_info[:2] == (3, 12) else "
                                     "dict(env_inst, UV_OFFLINE='0', UV_PYTHON_DOWNLOADS='automatic')))")
    # la prechauffe du cache : utile sur un montage reseau (Kaggle, montage Colab), nuisible sur le Drive (elle relirait
    # 185 Go a travers lui) -> conditionnee a FREUD_PRECHAUFFE, posee par la cellule des telechargements
    pre = "_th.Thread(target=_prechauffe, args=([MODELE] + ([vue] if vue is not None else []),), daemon=True).start()"
    assert serveur.count(pre) == 1
    serveur = serveur.replace(pre, "if os.environ.get('FREUD_PRECHAUFFE', '1') == '1':" + NL + "    " + pre)
    # le chargement depuis le Drive peut depasser 40 min : 80 min d'attente, et une ligne par minute (disque, RAM) --
    # le cache local du Drive peut remplir le disque (~70 Go) en lisant 185 Go
    attente = "while time.time() - t0 < 2400 and serveur.poll() is None:"
    assert serveur.count(attente) == 1
    serveur = serveur.replace(attente, NL.join([
        "_PRET = [False]",
        "def _surveille(t1=time.time()):",
        "    while not _PRET[0] and serveur.poll() is None:",
        "        time.sleep(60)",
        "        _l = shutil.disk_usage('/')[2] / 1e9",
        "        _m = [l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]",
        "        print('  chargement : %.0f s | disque libre %.0f Go | RAM libre %.0f Go' % (time.time() - t1, _l,"
        " int(_m) / 1e6), flush=True)",
        "import threading as _thsurv",
        "_thsurv.Thread(target=_surveille, daemon=True).start()",
        "while time.time() - t0 < 4800 and serveur.poll() is None:"]))
    fin_attente = "print('serveur pret :', pret,"
    assert serveur.count(fin_attente) == 1
    serveur = serveur.replace(fin_attente, "_PRET[0] = True" + NL + fin_attente)
    # serveur non pret : on s'arrete la (avant : le notebook continuait, et le banc aurait conclu sur zero appel)
    journal = "    print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])"
    assert serveur.count(journal) == 1
    serveur = serveur.replace(journal, journal + NL + "    raise SystemExit('SERVEUR NON PRET (journal ci-dessus) :"
                                                     " arret avant le banc et les bras')")
    # Colab : Python 3.13 ; les roues binaires du concours sont cp312 et l'installation hors ligne echouait EN SILENCE
    # (14/10 : « No module named 'arcengine' » au banc). Repli : arc-agi et arcengine aux MEMES versions (roues pures du
    # concours), leurs dependances binaires depuis PyPI ; un echec arrete le notebook.
    code = _v5.CELLULE_CODE
    inst = "print('arc-agi :', r.returncode)"
    assert code.count(inst) == 1
    code = code.replace(inst, NL.join([
        "if r.returncode:",
        "    # Colab : Python 3.13 ; roues binaires du concours en cp312 -> memes versions d'arc-agi et d'arcengine,",
        "    # leurs dependances binaires depuis PyPI",
        "    epingles = sorted(os.path.basename(w).split('-')[0].replace('_', '-') + '==' + os.path.basename(w).split('-')[1]",
        "                      for w in glob.glob(comp + '/arc*.whl'))",
        "    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--find-links', comp] + epingles",
        "                       + ['--quiet', '--disable-pip-version-check'], capture_output=True, text=True)",
        "    print('arc-agi pour Python %d.%d, depuis PyPI :' % sys.version_info[:2], epingles)",
        "v = subprocess.run([sys.executable, '-c', 'import arc_agi, arcengine, flask, dotenv, numpy'], capture_output=True,",
        "                   text=True)",
        "if r.returncode or v.returncode:",
        "    raise SystemExit('installation d arc-agi en echec :' + NL + (r.stdout + r.stderr + v.stderr)[-1500:])",
        "print('arc-agi : ok')"]))
    liste = json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8"))
    telech = (TELECHARGEMENTS.replace("@FICHIERS@", repr(liste)).replace("@CODE@", "cakpovital/freud-arc-code-dev")
              .replace("@MODELES@", repr(MODELES)))
    outils = (OUTILS_BRAS.replace("@REGISTRE@", repr(_soum.REGISTRE)).replace("@PASSERELLE@", repr(passerelle))
              .replace("@JEUX@", repr(jeux)).replace("@BRAS@", repr(bras)))
    banc = _banc.CELLULE_BANC.replace("@APPELS@", "8").replace("@PARALLELES@", "12")
    cellules = [
        ("markdown", ["# FREUD-ARC sur Colab (G4 = RTX PRO 6000 96 Go)", "",
                      "1. *Execution > Modifier le type d'execution* : **G4**.",
                      "2. Secrets (icone de cle) : `KAGGLE_USERNAME`, `KAGGLE_KEY`, acces du notebook active.",
                      "3. *Execution > Tout executer*, et **laisser l'onglet ouvert** (~4 h 30).",
                      "La premiere cellule s'arrete d'elle-meme si la machine ne convient pas."]),
        ("code", SONDE.strip(NL).split(NL)),
        ("code", IDENTIFIANTS.strip(NL).split(NL)),
        ("code", telech.strip(NL).split(NL)),
        ("code", ["# 4. NOTRE CODE ET LES ROUES DU CONCOURS"] + _v5._lignes(code)),
        ("code", ["# 5. LE SERVEUR DU MODELE (meme lanceur que nos notebooks Kaggle)"] + _v5._lignes(serveur)),
        ("code", OUTILS_BRAS and outils.strip(NL).split(NL)),
        ("code", ["# 6. BANC DE SYNTHESE DE REGLES (levier 4) : regle de decision ecrite AVANT l'essai"]
         + _v5._lignes(banc) + SYNTHESE_FIN.strip(NL).split(NL)),
        ("code", BRAS_LANCE.strip(NL).split(NL)),
        ("code", BANC_B.strip(NL).split(NL)),
    ]
    ecrit(cellules, "freud-arc-colab.ipynb")
    print("  bras %s ; %d jeux" % (list(bras), len(jeux)))
    # REPRISE (14/10 soir : la connexion de l'utilisateur a coupe la session pendant v58a ; v57a, v57b, v58b et le banc A
    # sont publies) : machine, serveur, donnees du banc et plancher SANS le modele, banc B, puis le second temoin v58a
    donnees = banc[:banc.index("# 2. le modele")]
    # le code de la reprise : freud-arc-code-h1 (H1 compris, coupe par defaut) ; freud-arc-code-dev reste fige tant que
    # la relance de S2 (qui l'utilise) n'est pas finie
    telech_h1 = (TELECHARGEMENTS.replace("@FICHIERS@", repr(liste)).replace("@CODE@", "cakpovital/freud-arc-code-h1")
                 .replace("@MODELES@", repr(MODELES)))
    reprise = [("markdown", ["# FREUD-ARC sur Colab : REPRISE (banc B, H1 = bras v59, puis le temoin v58a)", "",
                             "1. *Execution > Modifier le type d'execution* : **G4**.",
                             "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
                             "3. *Execution > Tout executer* ; accepter l'acces au Drive quand il est demande ; "
                             "**laisser l'onglet ouvert** (~2 h 30 ; le PC ne doit pas se mettre en veille).",
                             "Le modele est relu depuis le Drive : rien n'est retelecharge."])]
    reprise += cellules[1:3] + [("code", telech_h1.strip(NL).split(NL))] + cellules[4:7] + [
        ("code", ["# 6. DONNEES DU BANC ET PLANCHER IDENTITE (sans le modele : le banc A est deja publie)"]
         + _v5._lignes(donnees)),
        ("code", BANC_B.strip(NL).split(NL)),
        ("code", ["# 9. H1 : LE BRAS v59 (etape sans etat, sur les reglages de v58b ; protocole ecrit avant l'essai)",
                  "print(lance_bras('v59'))"]),
        ("code", ["# 10. LE SECOND TEMOIN v58a (coupe le 14/10 par une perte de connexion ; a sauter si les unites manquent)",
                  "print(lance_bras('v58a'))"]),
    ]
    ecrit(reprise, "freud-arc-colab-reprise.ipynb")
    # UN ESSAI = UN NOTEBOOK, au nom sans ambiguite (15/10 : l'utilisateur avait importe une version perimee de la
    # reprise, et j'avais annonce H1 en cours sans le verifier) : machine, serveur, le bras, puis la machine liberee
    for nom, code, reglages, note in ESSAIS_UNIQUES:
        telech_n = (TELECHARGEMENTS.replace("@FICHIERS@", repr(liste)).replace("@CODE@", code)
                    .replace("@MODELES@", repr(MODELES)))
        un = [("markdown", ["# ESSAI %s : %s" % (nom, note), "",
                            "1. *Execution > Modifier le type d'execution* : **G4**.",
                            "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
                            "3. *Execution > Tout executer* ; accepter l'acces au Drive quand il est demande ; "
                            "**laisser l'onglet ouvert** (~1 h 30 ; le PC ne doit pas se mettre en veille).",
                            "La derniere cellule libere la machine : les unites ne coulent plus apres l'essai."])]
        un += cellules[1:3] + [("code", telech_n.strip(NL).split(NL))] + cellules[4:7] + [
            ("code", ["# 6. LE BRAS %s (%s ; protocole ecrit avant l'essai, CONCEPTION.md)" % (nom, note),
                      "print('reglages ajoutes a v58b :', %r)" % reglages,
                      "print(lance_bras(%r))" % nom])]
        ecrit(un, "freud-arc-colab-%s.ipynb" % nom)
    # L'ESSAI A L'ECHELLE (15/10, apres S1 = 7,88) : S1 a l'identique (code 82dd904 de freud-arc-code, dont la relance
    # est finie) sur 110 jeux a la fois
    telech_s1 = (TELECHARGEMENTS.replace("@FICHIERS@", repr(liste)).replace("@CODE@", "cakpovital/freud-arc-code")
                 .replace("@MODELES@", repr(MODELES)))
    echelle = [("markdown", ["# ESSAI e110 : S1 a l'identique sur 110 jeux a la fois (l'echelle de la competition)", "",
                             "1. *Execution > Modifier le type d'execution* : **G4**.",
                             "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
                             "3. *Execution > Tout executer* ; accepter l'acces au Drive quand il est demande ; "
                             "**laisser l'onglet ouvert** (~2 h ; le PC ne doit pas se mettre en veille).",
                             "La derniere cellule libere la machine : les unites ne coulent plus apres l'essai."])]
    echelle += cellules[1:3] + [("code", telech_s1.strip(NL).split(NL))] + cellules[4:7] + [
        ("code", ECHELLE.replace("@REGLAGES_S1@", repr(reglages_s1())).strip(NL).split(NL))]
    ecrit(echelle, "freud-arc-colab-e110.ipynb")


ECHELLE = r'''
# 6. L'ESSAI A L'ECHELLE DE LA COMPETITION (protocole ecrit avant l'essai, CONCEPTION.md) : S1 a l'identique sur
#    110 jeux a la fois (les 25 publics + 85 copies renommees), le cadre joue tout ce que la passerelle propose
JEUX_110 = '/kaggle/working/jeux_110'
shutil.rmtree(JEUX_110, ignore_errors=True)
shutil.copytree(COMP + '/environment_files', JEUX_110)
originaux = sorted(glob.glob(COMP + '/environment_files/*/*/metadata.json'))
k = 0
while len(originaux) + k < 110:
    m_src = originaux[k % len(originaux)]
    meta = json.load(open(m_src))
    nom_jeu, version = meta['game_id'].split('-', 1)
    copie = '%sc%d' % (nom_jeu, k // len(originaux) + 1)
    dst = os.path.join(JEUX_110, copie, version)
    shutil.copytree(os.path.dirname(m_src), dst, dirs_exist_ok=True)
    meta['game_id'] = copie + '-' + version
    meta['class_name'] = meta.get('class_name') or (nom_jeu[0].upper() + nom_jeu[1:])
    json.dump(meta, open(os.path.join(dst, 'metadata.json'), 'w'))
    k += 1
print('jeux :', len(glob.glob(JEUX_110 + '/*/*/metadata.json')))
BRAS['e110'] = @REGLAGES_S1@
print(lance_bras('e110', duree=5400, jeux_dir=JEUX_110, tous=True))
'''


def reglages_s1():
    """Les reglages de l'agent du notebook de soumission version 4 (S1), tels quels."""
    nb = json.load(open(os.path.join(RACINE, "kaggle", "soumission_v5", "soumission", "freud-arc-soumission.ipynb"),
                        encoding="utf-8"))
    s = nb["cells"][3]["source"]
    s = "".join(s) if isinstance(s, list) else s
    return ast.literal_eval(re.search(r"env\.update\((\{'FREUD_AGENT'.*?\})\)", s, re.S).group(1))


# les essais d'un seul bras, chacun dans son notebook : (nom, jeu de code, reglages ajoutes a v58b, description)
ESSAIS_UNIQUES = [
    ("v60", "cakpovital/freud-arc-code-h3", {"FREUD_NOUVEAU": "1", "FREUD_SURPRISE": "1"},
     "H3 (nouveautes du niveau) + H4 (surprise du modele du monde), base v58b"),
]

FIN_MACHINE = ["# FIN : on libere la machine (sinon un runtime inactif consomme les unites jusqu'a son delai)",
               "from google.colab import runtime", "runtime.unassign()"]


def ecrit(cellules, nom):
    cellules = list(cellules) + [("code", FIN_MACHINE)]
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}, "accelerator": "GPU",
                                    "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, lignes) in enumerate(cellules):
        src = NL.join(lignes)
        if t == "code":
            # Colab : /kaggle/input est un montage en LECTURE SEULE (celui des modeles) -> /content/kaggle/...
            src = re.sub(r"(?<!/content)/kaggle/(input|working)", r"/content/kaggle/\1", src)
        if t == "code":
            compile(src, "cellule %d" % i, "exec")
        c = {"cell_type": t, "metadata": {}, "source": src, "id": "c%02d" % i}
        if t == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    sortie = os.path.join(ICI, nom)
    json.dump(nb, open(sortie, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("notebook Colab ecrit : %s (%d cellules)" % (sortie, len(cellules)))


if __name__ == "__main__":
    main()
