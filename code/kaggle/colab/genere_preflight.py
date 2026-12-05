#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_preflight.py (29-30/10) : notebook GOOGLE COLAB (G4) du PRE-VOL de F8 (E115, Sonnet n° 17 et 17.b).

Trois leviers independants des notes de F5 et F6, mesures sur le serveur de S8 avec le cache NVFP4 de F7 :
  1. LANCEMENT 1 (reference : MXFP8 en ligne coupe, acceptation sans perte) :
     - l'effort de reflexion xhigh / medium / low sur 100 vraies requetes reservees (kaggle/lora/sonde_effort.py :
       jetons par appel, reponses coupees, appels d'outil, accord de la premiere action avec celle jouee, acceptation
       MTP par requete) ;
     - la sonde NLL courte (base x2, debit MTP ; sans LoRA, sans objet ici) : la NLL de reference.
  2. LANCEMENT 2 : SGLANG_SM120_ONLINE_MXFP8=1 (FP8 en ligne des projections denses : memoire liberee) et
     --speculative-accept-threshold-acc 0.9 (acceptation avec perte : jetons par pas). Memes mesures (effort xhigh seul).
     Si le serveur ne demarre pas (MXFP8 refuse : lm_head, noyau...), LANCEMENT 3 : l'acceptation 0.9 seule.
Releve final : messages MXFP8, memoire libre apres les graphes, accept len, capacite ; publie dans freud-arc-resultats-colab.

LE MODELE (30/10) : le montage Colab des modeles Kaggle n'a jamais marche (la sonde NVFP4 du 29/10 lisait deja la copie
d'Intel sur le Drive de l'utilisateur ; Drive : 328 Go sur 400). Deux variantes :
  - --thinkingcap (RETENUE) : le modele de F6 / F7 (gabarit identique a celui d'Intel, octet pour octet ; 69,85 Go sur la
    carte comme Intel ; 181,25 Go de fichiers). Chaque fichier va sur le DISQUE LOCAL de la G4 (207 Go libres) tant qu'il
    y reste 30 Go pour le moteur et les resultats, le reste sur le DRIVE (~72 Go libres) ; le drafter, deja sur le Drive,
    y est relu. Rien a supprimer ; la place est controlee avant tout telechargement ;
  - par defaut, INTEL (deja sur le Drive, rien a copier), en reserve.

Regles (E115, ecrites avant) : effort « medium » retenu pour le banc si ses jetons par appel baissent d'au moins 20 % sans
hausse des reponses coupees ni baisse de plus de 10 points de la part d'appels d'outil ; MXFP8 retenu pour F8 si le serveur
demarre, avec >= +2,5 Gio libres apres les graphes et une NLL de base a +0,01 au plus ; acceptation 0.9 retenue si
`accept len` monte d'au moins 3 % sans hausse des reponses coupees.

30/10 : F6 (ThinkingCap) = 16,62 contre 24,09 pour F5 -> ThinkingCap abandonne (E110). Les effets du moteur mesures sur
ThinkingCap (FP8 en ligne, acceptation 0,9) ne dependent pas des poids ; l'effort, si : --effort-seul ne garde que le
lancement 1 (effort xhigh / medium / low, NLL), sur Intel lu depuis le Drive (E117).

E117 : medium ne gagne rien sur Intel non plus. --temperature (E118) : a effort xhigh, la temperature 0,7 a 0,3 sur les 100
memes requetes (acceptation MTP, jetons par appel, reponses coupees, appels d'outil), Intel lu depuis le Drive, sans NLL :
c'est le seul levier de debit encore jamais mesure, et il ne demande aucune memoire.

    python kaggle/colab/genere_preflight.py --temperature  ->  kaggle/colab/freud-arc-colab-preflight_temp.ipynb
    python kaggle/colab/genere_preflight.py --effort-seul  ->  kaggle/colab/freud-arc-colab-preflight_effort.ipynb
    python kaggle/colab/genere_preflight.py --thinkingcap  ->  kaggle/colab/freud-arc-colab-preflight_tc.ipynb
    python kaggle/colab/genere_preflight.py                ->  kaggle/colab/freud-arc-colab-preflight.ipynb
"""
import argparse
import importlib.util
import json
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)
THINKINGCAP = "lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround/transformers/default/1"
# variante Intel : la place sur le Drive est controlee AVANT toute copie (une copie qui remplit le Drive brule des unites)
PLACE_DRIVE = r'''
    _manque = sum(t for h, n, t in fichiers if not (os.path.exists(os.path.join(dossier_drive(h), n))
                                                   and os.path.getsize(os.path.join(dossier_drive(h), n)) == t))
    _libre = shutil.disk_usage('/content/drive/MyDrive').free
    print('Drive : %.1f Go a copier, %.1f Go libres' % (_manque / 1e9, _libre / 1e9), flush=True)
    if _manque > 1e9 and _manque > _libre - 5e9:
        raise SystemExit('Drive : pas assez de place (%.1f Go a copier, %.1f Go libres) ; arret avant toute copie'
                         % (_manque / 1e9, _libre / 1e9))
'''
# --thinkingcap : la section « modele » de la cellule des telechargements, remplacee
MODELE_TC = r'''
# le modele (ThinkingCap, 181 Go) et le drafter (4 Go). Le montage Colab des modeles n'a jamais marche sur ce compte :
# chaque fichier va sur le DISQUE LOCAL de la G4 tant qu'il y reste RESERVE_LOCALE pour le moteur (roues installees ~15 Go)
# et les resultats, le reste sur le DRIVE (copie UNE fois, relue ensuite). Un fichier deja present (disque ou Drive) n'est
# pas retelecharge (le drafter est deja sur le Drive). La place est controlee AVANT tout telechargement.
# pas de barres de progression : 3 telechargements de 5 Go en ecrivent des milliers, et l'affichage de Colab plante
os.environ['TQDM_DISABLE'] = '1'
import logging, contextlib
from concurrent.futures import ThreadPoolExecutor
logging.getLogger('kagglehub').setLevel(logging.WARNING)
os.environ['DISABLE_COLAB_CACHE'] = '1'
os.environ['KAGGLEHUB_CACHE'] = '/content/kh'
import kagglehub
from google.colab import drive
MODELES_PV = @MODELES@
FICHIERS_PV = sorted([tuple(x) for x in @FICHIERS@], key=lambda x: -x[2])
RESERVE_LOCALE = 30e9
drive.mount('/content/drive')
BASES = {'local': '/content/modeles', 'drive': '/content/drive/MyDrive/freud-arc-modeles'}
for _b in BASES.values():
    os.makedirs(_b, exist_ok=True)
def chemin(ou, f):
    return os.path.join(BASES[ou], f[0].replace('/', '__'), f[1])
def present(ou, f):
    c = chemin(ou, f)
    # un petit fichier texte peut etre servi avec une taille differente de celle de la liste
    return os.path.exists(c) and (os.path.getsize(c) == f[2] or (f[2] < 50 * 1024 * 1024 and os.path.getsize(c) > 0))
place = {}
for f in FICHIERS_PV:
    for ou in ('local', 'drive'):
        if present(ou, f):
            place[f] = ou
            break
a_ecrire = [f for f in FICHIERS_PV if f not in place]
libre = {ou: shutil.disk_usage(b).free for ou, b in BASES.items()}
budget = {'local': libre['local'] - RESERVE_LOCALE, 'drive': libre['drive'] - 5e9}
for f in a_ecrire:                                  # du plus gros au plus petit : le disque local d'abord
    ou = 'local' if f[2] <= budget['local'] else 'drive'
    if f[2] > budget[ou]:
        raise SystemExit('pas assez de place pour le modele : %.1f Go a ecrire, %.1f Go libres sur le disque (dont %.0f '
                         'gardes pour le moteur) et %.1f sur le Drive ; arret avant tout telechargement'
                         % (sum(x[2] for x in a_ecrire) / 1e9, libre['local'] / 1e9, RESERVE_LOCALE / 1e9,
                            libre['drive'] / 1e9))
    budget[ou] -= f[2]
    place[f] = ou
def _go(ou, fs):
    return sum(f[2] for f in fs if place.get(f) == ou) / 1e9
print('libre : disque %.0f Go, Drive %.0f Go | a ecrire : %.1f Go sur le disque, %.1f Go sur le Drive | deja la : %.1f Go'
      % (libre['local'] / 1e9, libre['drive'] / 1e9, _go('local', a_ecrire), _go('drive', a_ecrire),
         sum(f[2] for f in FICHIERS_PV if f not in a_ecrire) / 1e9), flush=True)
ESSENTIELS = {'config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
              'chat_template.jinja', 'quantization_config.json', 'preprocessor_config.json', 'processor_config.json',
              'generation_config.json', 'ple_reshard_manifest.json'}
fait = [0]
sortie_ecran = sys.stdout
def un(f):
    h, nom, taille = f
    cible = chemin(place[f], f)
    os.makedirs(os.path.dirname(cible), exist_ok=True)
    petit = taille < 50 * 1024 * 1024
    for essai in range(4):
        try:
            p = kagglehub.model_download(h, path=nom)
            if os.path.getsize(p) == taille or (petit and os.path.getsize(p) > 0):
                if place[f] == 'local':
                    os.replace(p, cible)                 # meme disque : deplacement sans copie
                else:
                    shutil.copyfile(p, cible + '.part')
                    os.replace(cible + '.part', cible)
                    os.remove(p)
                fait[0] += taille
                return 'ecrit'
        except Exception as e:
            sys.stderr.write('reprise de %s %s' % (nom, repr(e)[:200]) + NL)
        time.sleep(5 * (essai + 1))
    # seuls les poids et les fichiers de configuration sont indispensables
    if nom.endswith('.safetensors') or nom in ESSENTIELS:
        raise RuntimeError('echec de %s' % nom)
    place.pop(f, None)
    sortie_ecran.write('  (fichier non essentiel ignore : %s)' % nom + NL)
    return 'ignore'
journal_dl = open('/kaggle/working/telechargement.log', 'a')
t1 = time.time()
total = sum(f[2] for f in a_ecrire)
# les copies vers le Drive d'abord : leur passage par le disque local se fait quand il est encore vide
ordre = [f for f in a_ecrire if place[f] == 'drive'] + [f for f in a_ecrire if place[f] == 'local']
with contextlib.redirect_stderr(journal_dl), ThreadPoolExecutor(3) as ex:
    futs = [ex.submit(un, f) for f in ordre]
    while not all(x.done() for x in futs):
        time.sleep(60)
        sortie_ecran.write('  %.0f / %.0f Go (%.0f Mo/s)' % (fait[0] / 1e9, total / 1e9,
                           fait[0] / 1e6 / max(1, time.time() - t1)) + NL)
        sortie_ecran.flush()
    [x.result() for x in futs]
journal_dl.close()
# l'arborescence de nos notebooks Kaggle : un lien par fichier, vers le disque ou le Drive
for f, ou in sorted(place.items()):
    proprio, modele, cadre, variante, version = f[0].split('/')
    dst = os.path.join('/kaggle/input/models', proprio, modele, cadre, variante, version)
    os.makedirs(dst, exist_ok=True)
    if not os.path.exists(os.path.join(dst, f[1])):
        os.symlink(chemin(ou, f), os.path.join(dst, f[1]))
print('  modele : %.1f Go sur le disque, %.1f Go sur le Drive' % (_go('local', FICHIERS_PV), _go('drive', FICHIERS_PV)))
os.environ['FREUD_PRECHAUFFE'] = '0'
print('modeles prets en %.0f s' % (time.time() - t0))
'''


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ATTENTE = r'''
def freud_attend_serveur(limite_s):
    """Attend /health du serveur courant ; rend True s'il repond, False s'il meurt ou n'arrive pas a temps."""
    t0 = time.time()
    while time.time() - t0 < limite_s:
        if serveur.poll() is not None:
            print('serveur arrete (code %s)' % serveur.returncode, flush=True)
            return False
        try:
            urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read()
            print('serveur pret en %.0f s' % (time.time() - t0), flush=True)
            return True
        except Exception:
            time.sleep(10)
    print('serveur pas pret apres %.0f s' % limite_s, flush=True)
    return False


def freud_effort(efforts, etiquette, temperatures=''):
    """Lance la sonde d'effort sur le serveur courant (exemples reserves, version texte)."""
    os.makedirs(PREFLIGHT, exist_ok=True)
    open(PREFLIGHT + '/sonde_effort.py', 'w', encoding='utf-8').write(SONDE_EFFORT)
    ev = sorted(glob.glob('/kaggle/input/**/eval_texte.jsonl', recursive=True))[0]
    r = subprocess.run([str(PY), PREFLIGHT + '/sonde_effort.py', '--url', 'http://127.0.0.1:8000', '--eval', ev,
                        '--tokenizer', str(MODELE), '--out', PREFLIGHT, '--efforts', efforts, '--etiquette', etiquette,
                        '--temperatures', temperatures], capture_output=True, text=True, timeout=5400)
    open(PREFLIGHT + '/effort_%s.log' % etiquette, 'w', encoding='utf-8').write(r.stdout + NL + r.stderr)
    print(r.stdout[-6000:], r.stderr[-2000:], flush=True)


def freud_relance(nom_journal, mxfp8, seuil_acc):
    """Arrete le serveur courant et le relance avec FP8 en ligne et seuil d'acceptation donnes (memes poids, meme moteur)."""
    global serveur, JOURNAL
    # tout le groupe du serveur (ordonnanceur et detokeniseur compris, meme si le parent est deja mort)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(serveur.pid, sig)
        except Exception:
            pass
        try:
            serveur.wait(timeout=60)
        except Exception:
            pass
        time.sleep(5)
    # la carte doit etre rendue avant la relance
    t, u = time.time(), -1
    while time.time() - t < 180:
        try:
            u = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True).stdout.split()[0])
        except Exception:
            u = -1
        if 0 <= u < 2000:
            break
        time.sleep(5)
    print('memoire de la carte avant relance : %d Mio' % u, flush=True)
    args2 = [str(a) for a in args]
    i = args2.index('--speculative-accept-threshold-acc')
    args2[i + 1] = seuil_acc
    env2 = dict(env, SGLANG_SM120_ONLINE_MXFP8=mxfp8)
    JOURNAL = '/kaggle/working/' + nom_journal
    serveur = subprocess.Popen(args2, env=env2, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    print('relance : SGLANG_SM120_ONLINE_MXFP8=%s, accept-threshold-acc=%s -> %s' % (mxfp8, seuil_acc, JOURNAL), flush=True)
'''

LANCEMENT1 = r'''
# 6. LANCEMENT 1 (reference) : l'effort xhigh / medium / low sur 100 vraies requetes
PREFLIGHT = '/kaggle/working/preflight'
if freud_attend_serveur(3300):
    freud_effort('xhigh,medium,low', 'lancement1')
else:
    print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])
'''

LANCEMENT_TEMP = r'''
# 6. LA TEMPERATURE (E118) : a effort xhigh, 0,7 (reference) a 0,3 sur les 100 memes requetes, memes graines
PREFLIGHT = '/kaggle/working/preflight'
if freud_attend_serveur(3300):
    freud_effort('xhigh', 'temperature', '0.7,0.6,0.5,0.4,0.3')
else:
    print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])
'''

LANCEMENT2 = r'''
# 8. LANCEMENT 2 : FP8 en ligne + acceptation 0.9 ; s'il ne demarre pas, LANCEMENT 3 : acceptation 0.9 seule
freud_relance('serveur2.log', '1', '0.9')
FREUD_L2 = freud_attend_serveur(3300)
if FREUD_L2:
    freud_effort('xhigh', 'lancement2')
else:
    print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])
    freud_relance('serveur3.log', '0', '0.9')
    if freud_attend_serveur(3300):
        freud_effort('xhigh', 'lancement3')
'''

RANGEMENT = r'''
# 10. RESULTATS DU PRE-VOL : effort, NLL des lancements, journaux des serveurs et releve des lignes cles ; publies
import re as _re
dest = os.path.join(RES, @DOSSIER@)
os.makedirs(dest, exist_ok=True)
for _d in ('preflight', 'sonde_nll', 'sonde_nll_2'):
    if os.path.isdir('/kaggle/working/' + _d):
        shutil.copytree('/kaggle/working/' + _d, os.path.join(dest, _d), dirs_exist_ok=True)
_releve = ['modele : ' + str(MODELE)]
for _f in ('serveur.log', 'serveur2.log', 'serveur3.log'):
    _p = '/kaggle/working/' + _f
    if not os.path.exists(_p):
        continue
    shutil.copy(_p, os.path.join(dest, _f))
    _j = open(_p, encoding='utf-8', errors='replace').read()
    _releve.append('==== ' + _f)
    for _motif in (r'online FP8[^\n]*', r'MXFP8[^\n]{0,200}', r'rowwise FP8 weights ready[^\n]*', r'tied input/lm_head[^\n]*',
                   r'requires a 2-D Parameter weight[^\n]*', r'Load weight end[^\n]*', r'Memory pool end[^\n]*',
                   r'max_total_num_tokens=\d+[^\n]*', r'Capture[^\n]*end[^\n]*', r'KV4:[^\n]*',
                   r'Traceback[^\n]*', r'Error[^\n]{0,200}', r'Retract requests[^\n]*'):
        for _m in _re.findall(_motif, _j)[:4]:
            _releve.append(_m[:300])
    _acc = [float(x) for x in _re.findall(r'accept len: ([\d.]+)', _j)]
    if _acc:
        _releve.append('accept len : moyenne %.3f sur %d lignes' % (sum(_acc) / len(_acc), len(_acc)))
    _deb = [float(x) for x in _re.findall(r'gen throughput \(token/s\): ([\d.]+)', _j)]
    if _deb:
        _releve.append('gen throughput : moyenne %.0f, max %.0f jetons/s sur %d lignes' % (sum(_deb) / len(_deb), max(_deb), len(_deb)))
open(os.path.join(dest, 'releve.txt'), 'w', encoding='utf-8').write(NL.join(_releve) + NL)
print(NL.join(_releve))
print('fin du pre-vol a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
publie(@DOSSIER@ + ' (' + NOM_SEANCE + ')')
'''


def sans_lora(c3):
    """La sonde NLL sans LoRA (sans objet ici) : ni fusion (5,35 Go de disque, du processeur), ni poussee ; elle s'arrete
    proprement apres base_1, base_2 et le debit MTP (StopIteration, prevue par la sonde)."""
    debut = c3.index("fusion = subprocess.Popen(")
    fin_marque = "_th_s.Thread(target=_guette_fusion, daemon=True).start()"
    fin = c3.index(fin_marque) + len(fin_marque)
    c3 = c3[:debut] + "# pre-vol : pas de fusion de LoRA (sans objet ici ; 5,35 Go de disque et du processeur gagnes)" + c3[fin:]
    vieux = 'spec("spec_base")\\n        log("attente de la fusion ...")'
    assert c3.count(vieux) == 1, "sonde NLL : etape spec_base introuvable"
    return c3.replace(vieux, 'spec("spec_base")\\n        raise StopIteration("pre-vol : sans LoRA (sans objet ici)")'
                             '\\n        log("attente de la fusion ...")')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinkingcap", action="store_true", help="ThinkingCap (disque local de la G4, reste sur le Drive)")
    ap.add_argument("--effort-seul", action="store_true", help="lancement 1 seul (effort et NLL), sans FP8 en ligne ni seuil 0,9")
    ap.add_argument("--temperature", action="store_true", help="temperature 0,7 a 0,3 a effort xhigh, sans NLL (E118)")
    a = ap.parse_args()
    B = _module("colab_bancs", os.path.join(ICI, "genere_bancs.py"))
    G = _module("colab_genere", os.path.join(ICI, "genere.py"))
    K = _module("colab_kv4", os.path.join(ICI, "genere_kv4.py"))
    nb = json.load(open(os.path.join(K.SONDE, "freud-arc-sonde-nll.ipynb"), encoding="utf-8"))
    meta = json.load(open(os.path.join(K.SONDE, "kernel-metadata.json"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert len(src) == 4 and "SGLANG_QSA_NVFP4_KV" in src[2]
    assert src[2].count("'SGLANG_SM120_ONLINE_MXFP8': '0'") == 1 and src[2].count("'--speculative-accept-threshold-acc', '1.0'") == 1
    factice = NL + "# target=_prechauffe (ligne factice pour adapte)"
    c1, c2, _ = B.adapte([None, src[1], src[2] + factice, K.FAUX_C3], dernier=True)
    c2 = c2.replace(factice, "")
    c3 = sans_lora(src[3])
    # la sonde NLL du lancement 2 ecrit ailleurs (sinon elle ecraserait celle du lancement 1)
    assert c3.count("SONDE_W = '/kaggle/working/sonde_nll'") == 1
    c3b = c3.replace("SONDE_W = '/kaggle/working/sonde_nll'", "SONDE_W = '/kaggle/working/sonde_nll_2'")
    sonde_effort = open(os.path.join(RACINE, "kaggle", "lora", "sonde_effort.py"), encoding="utf-8").read()
    jeux = list(meta["dataset_sources"])
    noyaux = list(meta.get("kernel_sources", []))
    import hashlib
    empreinte = hashlib.sha256(open(B.LORA_V6, "rb").read()).hexdigest()
    liste = json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8"))
    assert len(G.MODELES) == 2 and "drafter" in G.MODELES[1] and "intel" in G.MODELES[0]
    if a.thinkingcap:
        nom, nom_modele, heures = "preflight_tc", "ThinkingCap", 1.5
        modeles = [THINKINGCAP, G.MODELES[1]]
        # fichiers releves le 30/10 (CLI kaggle models instances versions files) ; drafter inchange
        liste = (json.load(open(os.path.join(ICI, "fichiers_thinkingcap.json"), encoding="utf-8"))
                 + [x for x in liste if x[0] == G.MODELES[1]])
        assert {x[0] for x in liste} == set(modeles) and round(sum(x[2] for x in liste) / 1e9) == 185
    else:
        nom, nom_modele, heures = "preflight", "Intel", 1.5
        modeles = list(G.MODELES)
    if a.effort_seul:
        nom, heures = nom + "_effort", 1.0
    if a.temperature:
        nom, heures = nom + "_temp", 0.9
    vieux = "for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):"
    ancre = "# le modele (181 Go) et le drafter (4 Go) : le disque local n'a que ~70 Go. Deux voies, dans l'ordre :"
    noy = B.NOYAUX.replace("@NOYAUX@", repr([(noyaux[0], r".*lora_retenue\.safetensors$", "lora_retenue.safetensors",
                                              empreinte)]))
    avant_copie = "    ESSENTIELS = {"
    telech = (G.TELECHARGEMENTS.replace(vieux, "for jeu_de_donnees in %r:" % (tuple(jeux),))
              .replace(ancre, noy.strip(NL) + NL + ancre))
    if a.thinkingcap:
        # la section « modele » (du commentaire d'en-tete a la ligne « modeles prets ») est remplacee
        fin = telech.index(NL, telech.index("print('modeles prets en")) + 1
        assert telech[fin:].strip() == ""
        telech = (telech[:telech.index(ancre)]
                  + MODELE_TC.replace("@MODELES@", repr(modeles)).replace("@FICHIERS@", repr(liste)).strip(NL) + NL)
        assert telech.count("RESERVE_LOCALE = 30e9") == 1
    else:
        telech = (telech.replace(avant_copie, PLACE_DRIVE.strip(NL) + NL + avant_copie)
                  .replace("@FICHIERS@", repr(liste)).replace("@MODELES@", repr(modeles)))
        assert telech.count("_manque = sum(") == 1
    assert "drive.mount" in telech and not any(p in telech for p in ("@MODELES@", "@FICHIERS@", "@CODE@", "@NOYAUX@"))
    assert (THINKINGCAP in telech) == a.thinkingcap and ("intel-qwen" in telech) != a.thinkingcap
    rangement = RANGEMENT.replace("@DOSSIER@", repr(nom))
    voie = ("Chaque fichier du modele va sur le disque local de la G4 tant qu'il y reste 30 Go pour le moteur, le reste sur "
            "le Drive (rien a supprimer ; place controlee avant tout telechargement). " if a.thinkingcap
            else "Modele lu depuis le Drive (deja copie). ")
    suite = ("Effort seul (E117) : pas de lancement 2, le FP8 en ligne et le seuil 0,9 sont deja tranches (E115). "
             if a.effort_seul else
             "Lancement 2 : FP8 en ligne + acceptation 0.9 (lancement 3 : acceptation seule si le 2 ne demarre pas). ")
    if a.temperature:
        suite = "Temperature 0,7 a 0,3 a effort xhigh, sans NLL (E118). "
    entete = ["# FREUD-ARC sur Colab : pre-vol de F8 sur %s (%s)"
              % (nom_modele, "temperature" if a.temperature else
                 "effort de reflexion" if a.effort_seul else "effort, FP8 en ligne, acceptation 0.9"), "",
              "Genere par `kaggle/colab/genere_preflight.py`%s%s. Serveur de S8 avec le cache NVFP4 de F7 (surcouche de "
              "Lesilva), modele %s. %s%s%sRegles ecrites avant."
              % (" --thinkingcap" if a.thinkingcap else "",
                 " --temperature" if a.temperature else " --effort-seul" if a.effort_seul else "", nom_modele, voie,
                 "" if a.temperature else "Lancement 1 : effort xhigh / medium / low sur 100 vraies requetes, NLL de "
                 "reference, acceptation MTP. ", suite),
              "",
              "1. *Execution > Modifier le type d'execution* : **G4**.",
              "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
              "3. *Execution > Tout executer* ; **accepter l'acces au Drive**.",
              "4. **Laisser l'onglet ouvert et le PC eveille** pendant ~%.0f h %02.0f (environ %.0f unites a %.2f unites/h)."
              % (int(heures), (heures % 1) * 60, heures * B.TAUX_G4, B.TAUX_G4),
              "",
              "Resultats publies a la fin (jeu prive `freud-arc-resultats-colab`, dossier `%s`). Le garde-fou rend la "
              "machine si une cellule echoue ; la derniere cellule la rend aussi." % nom]
    cellules = [("markdown", entete),
                ("code", B.GARDE_FOU.replace("@NOM@", repr(nom)).strip(NL).split(NL)),
                ("code", G.SONDE.strip(NL).split(NL) + ["DEBUT_SEANCE = time.time()"]),
                ("code", G.IDENTIFIANTS.strip(NL).split(NL)),
                ("code", B.PUBLICATION.strip(NL).split(NL)),
                ("code", telech.strip(NL).split(NL)),
                ("code", ["# 4. CELLULE 1 DE S8 : reglages de la session, arc-agi"] + c1.split(NL)),
                ("code", ["# 5. CELLULE 2 DE S8 : moteur, surcouche NVFP4 de Lesilva, serveur du modele (lancement 1)"]
                 + c2.split(NL)),
                ("code", ["# 5 bis. OUTILS DU PRE-VOL", "SONDE_EFFORT = %r" % sonde_effort] + ATTENTE.strip(NL).split(NL)),
                ("code", (LANCEMENT_TEMP if a.temperature else LANCEMENT1).strip(NL).split(NL))]
    if not a.temperature:
        cellules += [("code", ["# 7. SONDE NLL DU LANCEMENT 1 (base x2, debit MTP ; sans LoRA)"] + c3.split(NL))]
    if not (a.effort_seul or a.temperature):
        cellules += [("code", LANCEMENT2.strip(NL).split(NL)),
                     ("code", ["# 9. SONDE NLL DU LANCEMENT 2 OU 3 (memes mesures, autre dossier)",
                               "if not FREUD_L2:", "    print('lancement 2 non demarre : NLL du lancement 3 (acceptation seule)')"]
                      + c3b.split(NL))]
    cellules += [("code", rangement.strip(NL).split(NL))]
    G.ecrit(cellules, "freud-arc-colab-%s.ipynb" % nom)
    print("  %s : ~%.1f h, ~%.0f unites" % (nom_modele, heures, heures * B.TAUX_G4))


if __name__ == "__main__":
    main()
