#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_bancs.py (27/10) : notebook GOOGLE COLAB (runtime G4 = RTX PRO 6000 Blackwell, 96 Go : la carte de Kaggle) qui
enchaine des BANCS PARALLELES de Kaggle dans UNE session. Seance 1 : rep-par4o puis rep-par4m (image x4 contre x10, jeux
originaux puis perturbes, LoRA v6 ; regle E95 ecrite avant). L'utilisateur prend des unites Colab pour mesurer avant
d'envoyer (27/10 : « avancer bcp plus niveau des mesures avant de lancer des soumissions »).

Le code des bancs tourne TEL QUEL (cellules 1 a 3 des notebooks Kaggle) ; seuls changent :
  * les chemins (/kaggle -> /content/kaggle, comme genere.py) ;
  * Python : si ce n'est pas 3.12, arc-agi depuis PyPI aux memes versions (cellule 1) et un Python 3.12 pour le venv du
    moteur (cellule 2) -- les deux reprises de genere.py (14/10) ;
  * la prechauffe du cache de pages n'a lieu que sur un montage reseau (FREUD_PRECHAUFFE, pose par les telechargements) ;
  * le serveur du modele et la LoRA restent en place d'un banc a l'autre (le modele n'est charge qu'une fois).
Ce qui s'ajoute pour Colab (chaque minute de G4 se paie) :
  * un GARDE-FOU : si une cellule echoue, ce qui existe est publie et la machine est rendue ;
  * la LoRA v6 (sortie du noyau freud-arc-entrainement-lora), verifiee a l'empreinte : celle de S9, rien d'autre ;
  * l'ATTENTE du serveur et de la LoRA avant le banc, avec arret si la LoRA n'est pas appliquee ou si rien ne vient ;
  * entre deux bancs : arret des serveurs de jeux du banc precedent (sinon le banc suivant parlerait a l'ancien, qui sert
    les jeux originaux), ports verifies libres, cache vide ;
  * apres chaque banc : resultats ranges dans resultats/<banc> et publies dans le jeu Kaggle PRIVE
    <utilisateur>/freud-arc-resultats-colab ; a la fin, la machine est rendue.

    python kaggle/colab/genere_bancs.py [--bancs par4o,par4m] [--nom seance1]
        -> kaggle/colab/freud-arc-colab-<nom>.ipynb (a ouvrir dans Colab, runtime G4)
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import time

ICI =os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)
TAUX_G4 = 8.71          # unites par heure (releve du 10/03/2026, mccormickml.com) ; le panneau Ressources de Colab fait foi
# la LoRA v6 (E92 : NLL servie -8,45 %), celle de S9 : empreinte de resultats_kaggle/entrainement_lora_v6/run/
LORA_V6 = os.path.join(RACINE, "resultats_kaggle", "entrainement_lora_v6", "run", "lora_retenue.safetensors")


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GARDE_FOU = r'''
# 0. GARDE-FOU : si une cellule echoue (machine inadaptee, serveur ou LoRA qui ne viennent pas, banc en erreur), ce qui
#    existe est publie et la MACHINE EST RENDUE : un G4 qui attend consomme des unites. Une interruption a la main (bouton
#    d'arret) ne declenche rien : vous etes la.
def _garde_fou(resultat):
    e = getattr(resultat, 'error_in_exec', None)
    if e is None or isinstance(e, KeyboardInterrupt):
        return
    print('ECHEC (%s) : publication de ce qui existe, puis la machine est rendue' % repr(e)[:300], flush=True)
    try:
        if 'publie' in globals():
            publie('echec ' + NOM_SEANCE + ' : ' + repr(e)[:80])
    except Exception as e2:
        print('publication impossible :', repr(e2)[:200], flush=True)
    from google.colab import runtime
    runtime.unassign()
get_ipython().events.register('post_run_cell', _garde_fou)
NOM_SEANCE = @NOM@
print('garde-fou en place ; seance', NOM_SEANCE)
'''

PUBLICATION = r'''
# 2 bis. PUBLICATION DES RESULTATS : jeu Kaggle PRIVE <utilisateur>/freud-arc-resultats-colab (recupere en local). Ne leve
#        jamais : un echec de publication ne doit pas arreter les bancs.
RES = '/kaggle/working/resultats'
os.makedirs(RES, exist_ok=True)
def publie(message):
    try:
        meta = {'title': 'freud-arc-resultats-colab', 'id': UTILISATEUR + '/freud-arc-resultats-colab',
                'licenses': [{'name': 'CC0-1.0'}]}
        json.dump(meta, open(os.path.join(RES, 'dataset-metadata.json'), 'w'))
        # un fichier a la racine : avec un seul dossier, Kaggle remontait son contenu a la racine (15/10, v60)
        open(os.path.join(RES, 'LISEZMOI.txt'), 'w').write('resultats FREUD-ARC sur Colab, seance %s, un dossier par banc'
                                                         % NOM_SEANCE + NL)
        r = subprocess.run(['kaggle', 'datasets', 'version', '-p', RES, '-m', message, '--dir-mode', 'zip', '-q'],
                           capture_output=True, text=True, timeout=1800)
        if r.returncode:
            r = subprocess.run(['kaggle', 'datasets', 'create', '-p', RES, '--dir-mode', 'zip', '-q'],
                               capture_output=True, text=True, timeout=1800)
        print('publication (%s) :' % message, 'ok' if r.returncode == 0 else (r.stdout + r.stderr)[-300:], flush=True)
    except Exception as e:
        print('publication (%s) impossible : %r' % (message, e), flush=True)
print('publication prete :', UTILISATEUR + '/freud-arc-resultats-colab')
'''

NOYAUX = r'''
# les sorties de noyaux que nos notebooks attachent (kernel_sources), au chemin de Kaggle ; seul le fichier utile, et
# verifie a l'empreinte (une autre LoRA fausserait le banc : arret ici, avant le serveur)
import hashlib
for noyau, motif, nom, empreinte in @NOYAUX@:
    dest = '/kaggle/input/notebooks/' + noyau
    os.makedirs(dest, exist_ok=True)
    kg('kernels', 'output', noyau, '-p', dest, '--file-pattern', motif, '-q')
    trouves = sorted(glob.glob(dest + '/**/' + nom, recursive=True))
    if not trouves:
        raise SystemExit('sortie du noyau %s : %s introuvable' % (noyau, nom))
    h = hashlib.sha256(open(trouves[0], 'rb').read()).hexdigest()
    print(noyau, ':', trouves[0][len(dest):], '(%.1f Mo, sha256 %s...)' % (os.path.getsize(trouves[0]) / 1e6, h[:12]))
    if empreinte and h != empreinte:
        raise SystemExit('%s : ce n est pas le fichier attendu (sha256 %s..., attendu %s...) : arret avant le serveur'
                         % (noyau, h[:16], empreinte[:16]))
'''

ATTENTE = r'''
# 6. ATTENTE DU SERVEUR ET DE LA LORA, AVANT LE BANC (sur Kaggle, le cadre demarre pendant le chargement ; ici on attend,
#    pour s'arreter tot si rien ne vient : le garde-fou rend alors la machine). La regle E95 demande la LoRA v6 appliquee.
t_att = time.time()
STATUT = '/kaggle/working/lora_statut.json'
etat, mort_depuis, derniere = None, None, 0
while True:
    try:
        etat = json.load(open(STATUT))
    except Exception:
        etat = None
    sup = (etat or {}).get('superviseur') or {}
    if sup.get('abandon'):
        raise SystemExit('LoRA : abandon du superviseur (%s) : arret avant le banc' % sup.get('erreur'))
    if sup.get('porte_ouverte'):
        break
    srv = globals().get('serveur')
    if srv is not None and srv.poll() is not None:
        mort_depuis = mort_depuis or time.time()
        if time.time() - mort_depuis > 900:
            print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])
            raise SystemExit('le serveur du modele est arrete depuis 15 min (journal ci-dessus) : arret avant le banc')
    else:
        mort_depuis = None
    if time.time() - t_att > 7200:
        raise SystemExit('serveur ou LoRA pas prets apres 2 h d attente : arret avant le banc')
    if time.time() - derniere > 300:
        derniere = time.time()
        _m = [l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]
        _d = open(JOURNAL, encoding='utf-8', errors='replace').read().strip().splitlines()[-1:] if os.path.exists(JOURNAL) else []
        print('  attente : %.0f s | disque libre %.0f Go | RAM libre %.0f Go | serveur : %s'
              % (time.time() - t_att, shutil.disk_usage('/')[2] / 1e9, int(_m) / 1e6, (_d[0][:120] if _d else '-')),
              flush=True)
    time.sleep(30)
if not (etat or {}).get('lora_appliquee'):
    raise SystemExit('LoRA NON appliquee (%s) : le banc E95 la demande ; arret' % (etat or {}).get('motif'))
urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=30).read()
print('serveur et LoRA prets apres %.0f s d attente (%.0f s depuis le debut) : %s'
      % (time.time() - t_att, time.time() - DEBUT, etat.get('motif')), flush=True)
'''

AVANT = r'''
# 7. BANC @BANC@ : ce qui existe avant lui (ce qu'il cree sera range dans resultats/@BANC@)
AVANT_BANC = set(os.listdir('/kaggle/working'))
print('banc @BANC@ : depart a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
'''

RANGEMENT = r'''
# 8. RESULTATS DU BANC @BANC@ : ranges dans resultats/@BANC@ (journaux des bras, feuilles, journaux du cadre), plus des
#    copies des journaux du serveur et de la LoRA ; puis publies
dest = os.path.join(RES, '@BANC@')
os.makedirs(dest, exist_ok=True)
for _nom in sorted(set(os.listdir('/kaggle/working')) - AVANT_BANC - {'resultats'}):
    shutil.move(os.path.join('/kaggle/working', _nom), os.path.join(dest, _nom))
for _f in ('serveur.log', 'lora_statut.json', 'lora_service.log', 'lora_porte.log', 'lora_rapport_fusion.json',
           'telechargement.log'):
    if os.path.exists('/kaggle/working/' + _f):
        shutil.copy('/kaggle/working/' + _f, os.path.join(dest, _f))
print('banc @BANC@ range :', sorted(os.listdir(dest))[:40])
print('fin du banc @BANC@ a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
publie('@BANC@ (' + NOM_SEANCE + ')')
'''

ENTRE_DEUX = r'''
# 9. ENTRE DEUX BANCS : le serveur du modele et la LoRA restent ; les serveurs de jeux du banc precedent s'arretent (sinon
#    le banc suivant parlerait a l'ancien, qui sert d'autres jeux), les ports sont verifies libres, le cache est vide
import socket
subprocess.run(['pkill', '-f', 'serveur_jeux.py'])
time.sleep(10)
for _port in range(8001, 8011):
    _s = socket.socket()
    try:
        _s.bind(('127.0.0.1', _port))
    except OSError:
        raise SystemExit('port %d encore pris apres l arret des serveurs de jeux : arret' % _port)
    finally:
        _s.close()
try:
    urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8000/flush_cache', method='POST'), timeout=120).read()
    print('cache du serveur vide')
except Exception as e:
    print('vidange du cache :', repr(e)[:200])
urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=30).read()
DEBUT = time.time()
print('serveur toujours pret ; banc suivant')
'''


D1_CELLULE = r'''
# 10. D1 v2 : LE MODELE DU MONDE ECRIT PAR LE MODELE, VERIFIE PAR LE CODE (analyse/d1_v2.py ; regle E97 ecrite avant).
#     Le serveur (LoRA v6) est deja charge. D'abord les niveaux des 5 jeux reserves (la MESURE), puis ceux de
#     l'entrainement (les DONNEES) ; premier jet pendant @BUDGET@ min au plus, puis deux tours de correction (@CORR@ min
#     chacun au plus) : chaque niveau encore sans modele valide recoit ses erreurs sur les transitions MONTREES (jamais
#     les 2 cachees) et se corrige. La verification execute le code du modele ICI, sur cette machine jetable (jamais sur
#     le PC).
D1 = sorted(glob.glob('/kaggle/input/**/d1_v2.py', recursive=True))[0]
D1_DIR = os.path.dirname(D1)
SORTIE_D1 = os.path.join(RES, 'd1_v2')
os.makedirs(SORTIE_D1, exist_ok=True)
_T, _V = SORTIE_D1 + '/tirages.jsonl', SORTIE_D1 + '/verif.jsonl'
_SERV = ['--serveur', 'http://127.0.0.1:8000/v1', '--invites', D1_DIR + '/invites.json']
# 28/10 : Kaggle a decompresse niveaux.json.gz a la publication ; on prend celui qui existe
_NIV = ['--niveaux', next(p for p in (D1_DIR + '/niveaux.json.gz', D1_DIR + '/niveaux.json') if os.path.exists(p))]
_VERIF = ['verifie', '--tirages', _T, '--verif', _V, '--fils', '16'] + _NIV
for _i, _etape in enumerate((['tire'] + _SERV + ['--sortie', _T, '--n', '4', '--n-train', '2', '--fils', '3',
                                                  '--budget-min', '@BUDGET@'],
                             _VERIF,
                             ['corrige'] + _SERV + _NIV + ['--tirages', _T, '--verif', _V, '--tour', '1', '--parents',
                                                           '2', '--n', '2', '--fils', '4', '--budget-min', '@CORR@'],
                             _VERIF,
                             ['corrige'] + _SERV + _NIV + ['--tirages', _T, '--verif', _V, '--tour', '2', '--parents',
                                                           '1', '--n', '2', '--fils', '4', '--budget-min', '@CORR@'],
                             _VERIF)):
    _r = subprocess.run([sys.executable, D1] + _etape, capture_output=True, text=True)
    open(SORTIE_D1 + '/%d_%s.log' % (_i, _etape[0]), 'w').write(_r.stdout + NL + _r.stderr)
    print(_r.stdout[-3000:], _r.stderr[-1500:], flush=True)
for _f in ('serveur.log', 'lora_statut.json'):
    if os.path.exists('/kaggle/working/' + _f):
        shutil.copy('/kaggle/working/' + _f, os.path.join(SORTIE_D1, _f))
try:
    os.killpg(serveur.pid, signal.SIGTERM)
except Exception:
    pass
print('D1 v2 fini a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
publie('d1_v2 (' + NOM_SEANCE + ')')
'''


def _cellules(nom):
    dossier = os.path.join(RACINE, "kaggle", "soumission_v5", "rep-" + nom)
    nb = json.load(open(os.path.join(dossier, "freud-arc-rep-" + nom + ".ipynb"), encoding="utf-8"))
    meta = json.load(open(os.path.join(dossier, "kernel-metadata.json"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert len(src) == 5 and src[1].startswith("import os") and src[2].startswith("if SOUMISSION or REPETITION:")
    return src, meta


def adapte(src, dernier):
    """Les cellules 1 a 3 d'un banc, adaptees a Colab (chaque remplacement est verifie : une seule occurrence)."""
    c1, c2, c3 = src[1], src[2], src[3]
    # cellule 1 : Python de Colab != 3.12 -> roues binaires du concours (cp312) inutilisables ; memes versions depuis PyPI
    vi = "print('arc-agi :', r.returncode, r.stderr[-300:])"
    assert c1.count(vi) == 1
    c1 = c1.replace(vi, NL.join([
        vi,
        "if r.returncode:",
        "    # Colab : Python autre que 3.12 ; les roues binaires du concours sont cp312 -> memes versions d'arc-agi et",
        "    # d'arcengine, leurs dependances depuis PyPI (reprise de genere.py, 14/10)",
        "    epingles = sorted(os.path.basename(w).split('-')[0].replace('_', '-') + '==' + os.path.basename(w).split('-')[1]",
        "                      for w in glob.glob(comp + '/arc*.whl'))",
        "    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--find-links', comp] + epingles",
        "                       + ['python-dotenv', '--quiet', '--disable-pip-version-check'], capture_output=True, text=True)",
        "    print('arc-agi pour Python %d.%d, depuis PyPI :' % sys.version_info[:2], epingles, r.returncode)",
        "v = subprocess.run([sys.executable, '-c', 'import arc_agi, arcengine, flask, dotenv, numpy'], capture_output=True,",
        "                   text=True)",
        "if r.returncode or v.returncode:",
        "    raise SystemExit('installation d arc-agi en echec :' + NL + (r.stdout + r.stderr + v.stderr)[-1500:])",
        "print('arc-agi : ok')"]))
    # cellule 2 : venv du moteur en Python 3.12 (nos roues sont cp312), telecharge par uv si besoin
    vv = "lance([uv, 'venv', '--python', sys.executable, VENV], env=env_inst)"
    assert c2.count(vv) == 1
    c2 = c2.replace(vv, "lance([uv, 'venv', '--python', sys.executable if sys.version_info[:2] == (3, 12) else "
                        "'3.12', VENV], env=(env_inst if sys.version_info[:2] == (3, 12) else "
                        "dict(env_inst, UV_OFFLINE='0', UV_PYTHON_DOWNLOADS='automatic')))")
    # la prechauffe relirait 185 Go a travers le Drive : seulement sur un montage reseau (les deux appels passent par elle)
    vp = "    def _prechauffe(racines, fils=3, morceau=32 * 1024 * 1024):"
    assert c2.count(vp) == 1 and c2.count("target=_prechauffe") == 2
    c2 = c2.replace(vp, vp + NL + "        if os.environ.get('FREUD_PRECHAUFFE', '1') != '1':" + NL
                    + "            print('prechauffe coupee (modele sur le Drive)', flush=True)" + NL + "            return")
    # cellule 3 : le serveur du modele reste pour le banc suivant (le dernier banc l'arrete, comme sur Kaggle)
    vk = "        os.killpg(serveur.pid, signal.SIGTERM)"
    assert c3.count(vk) == 1 and c3.rstrip().endswith("pass")
    if not dernier:
        c3 = c3.replace(vk, "        pass  # Colab : le serveur du modele et la LoRA restent en place pour le banc suivant")
    return c1, c2, c3


def serveur_d1(c2):
    """28/10 : le serveur d'une seance D1 seule. Les reglages du banc parallele (20 requetes, 110 etats Mamba, memoire
    statique 0,96, preremplissage par 8 192) ne laissaient que ~4 Go aux calculs : D1 (3 longues invites a 4 tirages d'un
    coup) a fait mourir le serveur (910 Mo demandes, 701 libres). Ici : 16 requetes, 48 etats Mamba (D1 en tient au plus
    ~20 en vol), memoire statique 0,92 (+~4 Go aux calculs), preremplissage par 4 096 (pics divises par deux)."""
    rem = [(re.compile(r"MAXREQ, CTX, GDN, MAMBA, LECTEURS = 20, (\d+), ('[a-z]+'), 110, (\d+)"),
            r"MAXREQ, CTX, GDN, MAMBA, LECTEURS = 16, \1, \2, 48, \3"),
           (re.compile(r"'--mem-fraction-static', '0\.96'"), "'--mem-fraction-static', '0.92'"),
           (re.compile(r"'--chunked-prefill-size', '8192', '--max-prefill-tokens', '16384'"),
            "'--chunked-prefill-size', '4096', '--max-prefill-tokens', '8192'")]
    for motif, nouveau in rem:
        assert len(motif.findall(c2)) == 1, motif.pattern
        c2 = motif.sub(nouveau, c2)
    return c2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancs", default="par4o,par4m")
    ap.add_argument("--nom", default="seance1")
    ap.add_argument("--d1", action="store_true", help="apres les bancs, D1 v2 sur le meme serveur (modeles du monde)")
    ap.add_argument("--d1-seul", action="store_true", help="D1 v2 seul : serveur et LoRA du premier banc, aucun banc")
    ap.add_argument("--budget-d1", type=int, default=70, help="minutes de tirages D1 v2 (premier jet)")
    ap.add_argument("--budget-corr", type=int, default=25, help="minutes de chacun des deux tours de correction D1 v2")
    a = ap.parse_args()
    bancs = [b.strip() for b in a.bancs.split(",") if b.strip()]
    avec_d1 = a.d1 or a.d1_seul
    G = _module("colab_genere", os.path.join(ICI, "genere.py"))
    lus = {b: _cellules(b) for b in bancs}
    # cellules 2 identiques d'un banc a l'autre : le serveur et la LoRA du premier servent a tous
    assert len({s[2] for s, _m in lus.values()}) == 1, "les bancs n'ont pas le meme serveur (cellule 2)"
    jeux = []
    for _s, m in lus.values():
        for d in m["dataset_sources"]:
            if d not in jeux:
                jeux.append(d)
    if avec_d1:
        jeux.append("cakpovital/freud-arc-d1-v2")
    noyaux = sorted({k for _s, m in lus.values() for k in m.get("kernel_sources", [])})
    assert noyaux == ["cakpovital/freud-arc-entrainement-lora"], noyaux
    modeles = sorted({x.replace("/Transformers/", "/transformers/") for _s, m in lus.values() for x in m["model_sources"]})
    assert modeles == sorted(G.MODELES), modeles
    empreinte = hashlib.sha256(open(LORA_V6, "rb").read()).hexdigest()
    liste = json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8"))
    vieux = "for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):"
    ancre = "# le modele (181 Go) et le drafter (4 Go) : le disque local n'a que ~70 Go. Deux voies, dans l'ordre :"
    assert G.TELECHARGEMENTS.count(vieux) == 1 and G.TELECHARGEMENTS.count(ancre) == 1
    noy = NOYAUX.replace("@NOYAUX@", repr([(noyaux[0], r".*lora_retenue\.safetensors$", "lora_retenue.safetensors",
                                            empreinte)]))
    telech = (G.TELECHARGEMENTS.replace(vieux, "for jeu_de_donnees in %r:" % (tuple(jeux),))
              .replace(ancre, noy.strip(NL) + NL + ancre)
              .replace("@FICHIERS@", repr(liste)).replace("@MODELES@", repr(G.MODELES)))
    # duree de jeu de chaque banc, lue dans sa cellule 3 ; + 10 min par banc (fin des bras, rangement, publication) et
    # ~55 min une fois (telechargements, installation, chargement du modele depuis le Drive, LoRA : 14/10 et S9)
    jeu_s = [int(re.search(r"echeance = time\.time\(\) \+ 2700 \+ (\d+)", lus[b][0][3]).group(1)) for b in bancs]
    # D1 : premier jet, deux tours de correction, ~25 min en tout de verifications et de fins de requetes
    heures = 0.9 + (0 if a.d1_seul else sum(j + 600 for j in jeu_s) / 3600.0) + (
        (a.budget_d1 + 2 * a.budget_corr + 25) / 60.0 if avec_d1 else 0)
    quoi = {"par4o": "jeux originaux (par4o)", "par4m": "jeux perturbes (par4m)"}
    d1_txt = ("D1 v2 : notre modele (LoRA v6) ecrit des modeles du monde en code pour 311 niveaux de nos journaux, le code "
              "garde les exacts, puis deux tours ou le modele recoit ses erreurs et se corrige (regle E97 ecrite avant)")
    if a.d1_seul:
        titre, quoi_txt = "D1 v2 seul (serveur de S9)", d1_txt + "."
    else:
        titre = "bancs %s%s (un seul chargement du modele)" % (" puis ".join(bancs), " puis D1 v2" if a.d1 else "")
        quoi_txt = ("Image du plateau x4 contre x10 (bras l78 et l78x10), %s, LoRA v6 ; regle d'adoption E95 ecrite avant "
                    "(JOURNAL_ESSAIS.md)." % " puis ".join(quoi.get(b, b) for b in bancs)) + (
                        " Puis, sur le meme serveur, " + d1_txt + "." if a.d1 else "")
    entete = ["# FREUD-ARC sur Colab : %s = %s" % (a.nom, titre), "",
              "Genere par `kaggle/colab/genere_bancs.py`. " + quoi_txt,
              "",
              "**Version du %s UTC** (a verifier : c'est la derniere publiee)." % time.strftime("%d/%m %H:%M", time.gmtime()),
              "",
              "1. *Execution > Modifier le type d'execution* : **G4**.",
              "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
              "3. *Execution > Tout executer* ; accepter l'acces au Drive s'il est demande (modele lu depuis le Drive).",
              "4. **Laisser l'onglet ouvert et le PC eveille** (mise en veille : Jamais) pendant ~%.0f h %02.0f "
              "(environ %.0f unites a %.2f unites/h)." % (int(heures), (heures % 1) * 60, heures * TAUX_G4, TAUX_G4),
              "",
              "Les resultats de chaque banc sont publies des sa fin (jeu Kaggle prive `freud-arc-resultats-colab`). "
              "Si une cellule echoue, le garde-fou publie ce qui existe et rend la machine ; la derniere cellule la rend "
              "aussi : les unites ne coulent plus apres la seance."]
    cellules = [("markdown", entete),
                ("code", GARDE_FOU.replace("@NOM@", repr(a.nom)).strip(NL).split(NL)),
                ("code", G.SONDE.strip(NL).split(NL) + ["DEBUT_SEANCE = time.time()"]),
                ("code", G.IDENTIFIANTS.strip(NL).split(NL)),
                ("code", PUBLICATION.strip(NL).split(NL)),
                ("code", telech.strip(NL).split(NL))]
    for i, b in enumerate(bancs):
        src, _m = lus[b]
        # avec D1, le dernier banc laisse le serveur a D1 (qui l'arrete)
        c1, c2, c3 = adapte(src, dernier=(i == len(bancs) - 1 and not avec_d1))
        if a.d1_seul:
            c2 = serveur_d1(c2)
        if i == 0:
            cellules += [("code", ["# 4. BANC %s, CELLULE 1 : reglages de la session, arc-agi" % b] + c1.split(NL)),
                         ("code", ["# 5. BANC %s, CELLULE 2 : moteur, serveur du modele, LoRA (servent a tous les bancs)" % b]
                          + c2.split(NL)),
                         ("code", ATTENTE.strip(NL).split(NL))]
        else:
            cellules.append(("code", ENTRE_DEUX.strip(NL).split(NL)))
        if a.d1_seul:
            break
        cellules += [("code", AVANT.replace("@BANC@", b).strip(NL).split(NL)),
                     ("code", ["# BANC %s, CELLULE 3 : les deux bras sur le meme serveur (code du notebook Kaggle rep-%s)"
                               % (b, b)] + c3.split(NL)),
                     ("code", RANGEMENT.replace("@BANC@", b).strip(NL).split(NL))]
    if avec_d1:
        cellules.append(("code", D1_CELLULE.replace("@BUDGET@", str(a.budget_d1)).replace("@CORR@", str(a.budget_corr))
                         .strip(NL).split(NL)))
    G.ecrit(cellules, "freud-arc-colab-%s.ipynb" % a.nom)
    print("  bancs %s ; jeux de donnees %s ; noyau %s (LoRA v6, sha256 %s...) ; ~%.1f h, ~%.0f unites"
          % (bancs, jeux, noyaux[0], empreinte[:12], heures, heures * TAUX_G4))


if __name__ == "__main__":
    main()
