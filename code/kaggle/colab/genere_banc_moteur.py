#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_banc_moteur.py (30/10, E123) : notebook GOOGLE COLAB (G4) du BANC MOTEUR, sans jeu, avec un double controle.

POURQUOI. F7 part le 31/10 et doit porter le meilleur moteur possible. ThinkingCap a montre le prix d'une extrapolation : on mesure
donc chaque levier sur le serveur EXACT de F7 (NVFP4, 16 places, Mamba 72 extra_buffer_lazy, fraction 0,97), a 16 requetes de front.

CONFIGURATIONS, dans l'ordre (un temoin encadre le levier principal) :
  A    F7 tel quel ;
  R    A sans carte de jetons + echantillonnage par rejet (acceptation 1 - TV(p, q) au lieu de p(argmax q), distribution exacte) ;
  A2   A a nouveau : la derive de la seance. Sans lui, R ne se juge pas ;
  K8   A + 8 experts par jeton, NLL comprise ;
  K6   A + 6 experts par jeton, NLL comprise ;
  M    A sans carte de jetons : separe l'effet de la carte de celui du rejet ;
  S2   A avec 2 jetons de brouillon au lieu de 3 ;
  G    A avec --gdn-mtp-cache-mode full : le cout reel de la reconstruction des etats GDN.

LE DOUBLE CONTROLE.
  1. Temoin repete : A avant, A2 apres. La derive entre les deux borne ce qu'on peut conclure.
  2. Deux mesures independantes de chaque chiffre : debit et acceptation cote client (jetons, verifications, horloge) et cote
     serveur (lignes « Decode batch » a 14 requetes en cours ou plus).
  3. Meme invites, memes graines, 2 tirages par invite (200 generations) : regime stable, comparaison appariee.
  4. Calibrage : sur le meme serveur, la NLL des sorties de deux configurations. Elle doit etre egale si la distribution n'a pas
     bouge. A contre A2 donne le niveau du bruit, A contre R juge le rejet.
  5. La carte elle-meme : nvidia-smi toutes les 30 s (frequences, puissance, temperature), pour voir une carte bridee.
  6. Rien ne s'arrete sur une panne : une configuration qui ne demarre pas est notee, la suivante part. Publication apres chaque
     configuration : on lit les resultats pendant la seance et on peut arreter des qu'on en sait assez.

    python kaggle/colab/genere_banc_moteur.py  ->  kaggle/colab/freud-arc-colab-banc_moteur.ipynb
"""
import hashlib
import importlib.util
import json
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)
NOM = "banc_moteur"
HEURES = 3.4

# les reglages de F7 (kaggle/franzen_f7/genere.py), appliques au serveur de la sonde
REGLAGES_F7 = [("MAXREQ, CTX, GDN, MAMBA, LECTEURS = 10, 139264, 'none', 60, 4", "MAXREQ, CTX, GDN, MAMBA, LECTEURS = 16, 139264, 'none', 72, 4"),
               ("'--mem-fraction-static', '0.96'", "'--mem-fraction-static', '0.97'"),
               ("'extra_buffer', '--mamba-track-interval'", "'extra_buffer_lazy', '--mamba-track-interval'")]

COPIE_LOCALE = r'''
# 3 bis. POIDS SUR LE DISQUE LOCAL : une relance du serveur coute ~25 min depuis le Drive, ~12 min depuis le disque, et ce banc
# relance le serveur a chaque configuration. Le plus gros d'abord, tant qu'il reste 35 Go pour le moteur et les resultats.
from concurrent.futures import ThreadPoolExecutor
LOCAL = '/content/modeles_banc'
os.makedirs(LOCAL, exist_ok=True)
liens = []
for racine, _, noms in os.walk('/content/kaggle/input/models'):
    for n in noms:
        p = os.path.join(racine, n)
        if os.path.islink(p) and n.endswith('.safetensors'):
            liens.append(p)
liens.sort(key=lambda p: -os.path.getsize(p))
budget = shutil.disk_usage('/content').free - 35e9
choisis = []
for p in liens:
    if os.path.getsize(p) <= budget:
        budget -= os.path.getsize(p)
        choisis.append(p)
t0 = time.time()
def copie(p):
    cible = os.path.join(LOCAL, os.path.relpath(p, '/content/kaggle/input/models').replace('/', '__'))
    shutil.copyfile(os.path.realpath(p), cible + '.part')
    os.replace(cible + '.part', cible)
    os.remove(p)
    os.symlink(cible, p)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(copie, choisis))
print('poids copies sur le disque : %d fichiers sur %d, %.1f Go en %.0f s, %.0f Go libres'
      % (len(choisis), len(liens), sum(os.path.getsize(p) for p in choisis) / 1e9, time.time() - t0, shutil.disk_usage('/content').free / 1e9), flush=True)
'''

OUTILS = r'''
import re, threading
BANC = '/kaggle/working/banc_moteur'
os.makedirs(BANC, exist_ok=True)
open(BANC + '/sonde_effort.py', 'w', encoding='utf-8').write(SONDE_EFFORT)
open(BANC + '/sonde_calibrage.py', 'w', encoding='utf-8').write(SONDE_CALIBRAGE)
EVAL_TEXTE = sorted(glob.glob('/kaggle/input/**/eval_texte.jsonl', recursive=True))[0]
URL = 'http://127.0.0.1:8000'
PLEINE_CHARGE = 14
MOTIF_DECODE = re.compile(r'Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), .*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')
RESULTATS = {}
CONFIG = ['demarrage']
# le rechargement est le poste le plus cher du banc : le cache de pages n'a pas a etre vide entre deux configurations
args = [str(a) for a in args if str(a) != '--weight-loader-drop-cache-after-load']


def veille_gpu():
    while True:
        try:
            s = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw,clocks.gr,clocks.mem,temperature.gpu',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.strip()
            with open(BANC + '/gpu.csv', 'a') as f:
                f.write('%d, %s, %s' % (time.time(), CONFIG[0], s) + NL)
        except Exception:
            pass
        time.sleep(30)


threading.Thread(target=veille_gpu, daemon=True).start()


def attend_serveur(limite_s):
    t0 = time.time()
    while time.time() - t0 < limite_s:
        if serveur.poll() is not None:
            print('serveur arrete (code %s)' % serveur.returncode, flush=True)
            return False
        try:
            urllib.request.urlopen(URL + '/health', timeout=5).read()
            print('serveur pret en %.0f s' % (time.time() - t0), flush=True)
            return True
        except Exception:
            time.sleep(10)
    print('serveur pas pret apres %.0f s' % limite_s, flush=True)
    return False


def arrete_serveur():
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


def relance_serveur(cfg, retire=(), ajoute=(), valeurs=None):
    """Meme moteur, memes poids : un drapeau a valeur est retire avec sa valeur."""
    global serveur, JOURNAL
    arrete_serveur()
    a = list(args)
    for drapeau in retire:
        i = a.index(drapeau)
        del a[i:i + 2]
    for drapeau, valeur in (valeurs or {}).items():
        a[a.index(drapeau) + 1] = valeur
    a += list(ajoute)
    JOURNAL = '/kaggle/working/serveur_%s.log' % cfg
    serveur = subprocess.Popen(a, env=env, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    print('%s : relance, retire %r, ajoute %r, valeurs %r' % (cfg, list(retire), list(ajoute), valeurs), flush=True)


def demarrage():
    """Ce que le serveur dit de lui-meme : les controles que la configuration a bien pris."""
    t = open(JOURNAL, encoding='utf-8', errors='replace').read()
    r = dict(capacite=[int(x) for x in re.findall(r'max_total_num_tokens=(\d+)', t)][:1], libre=re.findall(r'avail mem=([\d.]+) GB', t)[-1:],
             rejet='Rejection sampling is enabled' in t, carte_jetons='hot_tokens_64k' in t,
             experts=re.findall(r'num_experts_per_tok\D{1,6}(\d+)', t)[:2], traces=t.count('Traceback'), nan=len(re.findall(r'\bNaN\b|\bnan\b logits', t)),
             retraits=t.count('Retract requests'))
    return r


def fenetre(debut):
    """Mesure du serveur depuis l'octet debut de son journal, a pleine charge seulement."""
    with open(JOURNAL, 'rb') as f:
        f.seek(debut)
        t = f.read().decode('utf-8', 'replace')
    L = [(int(a), float(b), float(c), int(d)) for a, b, c, d in MOTIF_DECODE.findall(t)]
    p = [x for x in L if x[0] >= PLEINE_CHARGE]
    if not p:
        return dict(serveur_lignes=len(L), serveur_pleines=0)
    return dict(serveur_lignes=len(L), serveur_pleines=len(p), serveur_accept=round(sum(x[1] for x in p) / len(p), 3),
                serveur_debit=round(sum(x[2] for x in p) / len(p), 1), serveur_requetes=round(sum(x[0] for x in p) / len(p), 2))


def mesure(cfg, nom, temperature='0.7', fils=16, n=100, repetitions=2, max_new=8192, ids=False):
    etiquette = cfg + '_' + nom
    debut = os.path.getsize(JOURNAL)
    commande = [str(PY), BANC + '/sonde_effort.py', '--url', URL, '--eval', EVAL_TEXTE, '--tokenizer', str(MODELE), '--out', BANC,
                '--temperatures', temperature, '--etiquette', etiquette, '--fils', str(fils), '--n', str(n), '--repetitions', str(repetitions),
                '--max_new', str(max_new)]
    if ids:
        commande += ['--sortie_ids', BANC + '/sorties_%s.jsonl' % cfg]
    r = subprocess.run(commande, capture_output=True, text=True, timeout=3600)
    open(BANC + '/effort_%s.log' % etiquette, 'w', encoding='utf-8').write(r.stdout + NL + r.stderr)
    d = json.load(open(BANC + '/effort_%s.json' % etiquette, encoding='utf-8'))
    s = next(iter(d['synthese'].values()))
    s.update(debit_client=d['debit_client'], secondes=d['secondes'], **fenetre(debut))
    RESULTATS[cfg]['mesures'][nom] = s
    print(etiquette, json.dumps(s, ensure_ascii=False), flush=True)


def nll(cfg):
    out = BANC + '/nll_' + cfg
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([str(PY), SONDE_W + '/sonde_nll_serveur.py', '--url', URL, '--fusion_push', FP, '--model', str(MODELE),
                        '--overlay', OVERLAY, '--fusion_terminee', FIN_FUSION, '--eval', EVAL, '--out', out, '--court'],
                       env=env_cli, capture_output=True, text=True, timeout=1800)
    open(out + '/sonde.log', 'w', encoding='utf-8').write(r.stdout + NL + r.stderr)
    e = json.load(open(out + '/resultats.json', encoding='utf-8'))['etapes']
    RESULTATS[cfg]['nll'] = {k: {c: e[k].get(c) for c in ('nll', 'nll_reflexion', 'nll_appels', 'n_cibles')} for k in ('base_1', 'base_2')}
    RESULTATS[cfg]['spec'] = e.get('spec_base')
    print(cfg, 'NLL', json.dumps(RESULTATS[cfg]['nll']), flush=True)


def calibre(cfg, reference):
    """Sur le serveur courant : NLL des sorties de la reference et de cfg, memes invites."""
    a, b = BANC + '/sorties_%s.jsonl' % reference, BANC + '/sorties_%s.jsonl' % cfg
    out = BANC + '/calibrage_%s_%s.json' % (reference, cfg)
    r = subprocess.run([str(PY), BANC + '/sonde_calibrage.py', '--url', URL, '--a', a, '--b', b, '--out', out, '--n', '60'],
                       capture_output=True, text=True, timeout=1800)
    open(out + '.log', 'w', encoding='utf-8').write(r.stdout + NL + r.stderr)
    RESULTATS[cfg]['calibrage_' + reference] = json.load(open(out, encoding='utf-8'))
    print(cfg, 'calibrage', json.dumps(RESULTATS[cfg]['calibrage_' + reference]), flush=True)


def publie_banc(etape):
    json.dump(RESULTATS, open(BANC + '/banc_moteur.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    dest = os.path.join(RES, 'banc_moteur')
    os.makedirs(dest, exist_ok=True)
    for n in os.listdir(BANC):
        if n.endswith(('.json', '.log', '.csv')):
            shutil.copy(os.path.join(BANC, n), os.path.join(dest, n))
    for n in os.listdir(BANC):
        if n.startswith('nll_'):
            shutil.copytree(os.path.join(BANC, n), os.path.join(dest, n), dirs_exist_ok=True)
    for n in os.listdir('/kaggle/working'):
        if n.startswith('serveur') and n.endswith('.log'):
            shutil.copy(os.path.join('/kaggle/working', n), os.path.join(dest, n))
    publie('banc_moteur, %s (%s)' % (etape, NOM_SEANCE))
'''

PLAN = r'''
# 6. LE PLAN. Chaque configuration est protegee : une panne est notee, la suivante part, et tout est publie apres chacune.
SANS_CARTE = ['--speculative-token-map']
REJET = ['--speculative-use-rejection-sampling']
def experts(k):
    return ['--json-model-override-args', json.dumps({'text_config': {'num_experts_per_tok': k}}), '--speculative-draft-model-override-args', '{}']
T07 = ('t07', dict(ids=True))
T05 = ('t05', dict(temperature='0.5', repetitions=1))
T03 = ('t03', dict(temperature='0.3', repetitions=1))
SEUL = ('seul', dict(fils=1, n=6, repetitions=1, max_new=400))
PLAN = [dict(cfg='A', relance=False, mesures=[T07, T03, SEUL], nll=True),
        dict(cfg='R', retire=SANS_CARTE, ajoute=REJET, mesures=[T07, T05, T03, SEUL], calibre='A'),
        dict(cfg='A2', mesures=[T07, T03], nll=True, calibre='A'),
        dict(cfg='K8', ajoute=experts(8), mesures=[T07], nll=True),
        dict(cfg='K6', ajoute=experts(6), mesures=[T07], nll=True),
        dict(cfg='M', retire=SANS_CARTE, mesures=[T07]),
        dict(cfg='S2', valeurs={'--speculative-num-steps': '2', '--speculative-num-draft-tokens': '3'}, mesures=[T07]),
        dict(cfg='G', valeurs={'--gdn-mtp-cache-mode': 'full'}, mesures=[T07])]
LIMITE_S = 4.2 * 3600
for p in PLAN:
    cfg = p['cfg']
    CONFIG[0] = cfg
    if time.time() - DEBUT_SEANCE > LIMITE_S:
        print('limite de seance atteinte : %s et la suite ne partent pas' % cfg, flush=True)
        break
    RESULTATS[cfg] = dict(mesures={}, plan={k: v for k, v in p.items() if k in ('retire', 'ajoute', 'valeurs')})
    t0 = time.time()
    try:
        if p.get('relance', True):
            relance_serveur(cfg, p.get('retire', ()), p.get('ajoute', ()), p.get('valeurs'))
        if not attend_serveur(3300):
            RESULTATS[cfg]['panne'] = 'serveur non demarre'
            print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-5000:], flush=True)
            continue
        RESULTATS[cfg]['demarrage'] = demarrage()
        print(cfg, 'demarrage', json.dumps(RESULTATS[cfg]['demarrage']), flush=True)
        for nom, reglages in p['mesures']:
            mesure(cfg, nom, **reglages)
        if p.get('nll'):
            nll(cfg)
        if p.get('calibre'):
            calibre(cfg, p['calibre'])
    except Exception as e:
        RESULTATS[cfg]['panne'] = repr(e)[:500]
        print(cfg, 'PANNE', repr(e)[:500], flush=True)
    finally:
        RESULTATS[cfg]['secondes'] = round(time.time() - t0)
        if os.path.exists(JOURNAL):
            RESULTATS[cfg]['fin'] = demarrage()
        publie_banc(cfg)
arrete_serveur()
print('fin du banc a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
'''


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(nom=NOM, titre="banc moteur de F7 (E123)", resume=None, plan=PLAN, suite=None, heures=HEURES):
    B = _module("colab_bancs", os.path.join(ICI, "genere_bancs.py"))
    G = _module("colab_genere", os.path.join(ICI, "genere.py"))
    K = _module("colab_kv4", os.path.join(ICI, "genere_kv4.py"))
    P = _module("colab_preflight", os.path.join(ICI, "genere_preflight.py"))
    nb = json.load(open(os.path.join(K.SONDE, "freud-arc-sonde-nll.ipynb"), encoding="utf-8"))
    meta = json.load(open(os.path.join(K.SONDE, "kernel-metadata.json"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert len(src) == 4 and "SGLANG_QSA_NVFP4_KV" in src[2]
    factice = NL + "# target=_prechauffe (ligne factice pour adapte)"
    c1, c2, _ = B.adapte([None, src[1], src[2] + factice, K.FAUX_C3], dernier=True)
    c2 = c2.replace(factice, "")
    for vieux, neuf in REGLAGES_F7:
        assert c2.count(vieux) == 1, vieux
        c2 = c2.replace(vieux, neuf)
    assert c2.count("'--max-total-tokens', '1600000'") == 1 and c2.count("SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK") >= 1
    c3 = P.sans_lora(src[3])
    coupe = "t0 = time.time(); pret = False"
    assert c3.count(coupe) == 1
    preparation_nll = c3[:c3.index(coupe)]            # la sonde NLL ecrite sur le disque et ses chemins ; on la lance par configuration
    sonde_effort = open(os.path.join(RACINE, "kaggle", "lora", "sonde_effort.py"), encoding="utf-8").read()
    sonde_calibrage = open(os.path.join(RACINE, "kaggle", "lora", "sonde_calibrage.py"), encoding="utf-8").read()
    jeux = list(meta["dataset_sources"])
    noyaux = list(meta.get("kernel_sources", []))
    empreinte = hashlib.sha256(open(B.LORA_V6, "rb").read()).hexdigest()
    liste = json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8"))
    modeles = list(G.MODELES)
    vieux = "for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):"
    ancre = "# le modele (181 Go) et le drafter (4 Go) : le disque local n'a que ~70 Go. Deux voies, dans l'ordre :"
    noy = B.NOYAUX.replace("@NOYAUX@", repr([(noyaux[0], r".*lora_retenue\.safetensors$", "lora_retenue.safetensors", empreinte)]))
    telech = (G.TELECHARGEMENTS.replace(vieux, "for jeu_de_donnees in %r:" % (tuple(jeux),)).replace(ancre, noy.strip(NL) + NL + ancre)
              .replace("    ESSENTIELS = {", P.PLACE_DRIVE.strip(NL) + NL + "    ESSENTIELS = {")
              .replace("@FICHIERS@", repr(liste)).replace("@MODELES@", repr(modeles)))
    assert telech.count("_manque = sum(") == 1 and "drive.mount" in telech
    assert not any(p in telech for p in ("@MODELES@", "@FICHIERS@", "@CODE@", "@NOYAUX@"))
    entete = ["# FREUD-ARC sur Colab : " + titre, "",
              resume or ("Genere par `kaggle/colab/genere_banc_moteur.py`. Serveur exact de F7, 16 requetes de front, sans jeu. Configurations : A (F7), "
              "R (echantillonnage par rejet), A2 (temoin repete), K8, K6, M, S2, G. Double controle : temoin avant et apres, mesures client et "
              "serveur, memes invites et memes graines, calibrage de la distribution, relevé de la carte. Regles ecrites avant : E123."), "",
              "1. *Execution > Modifier le type d'execution* : **G4**.",
              "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
              "3. *Execution > Tout executer* ; **accepter l'acces au Drive**.",
              "4. **Laisser l'onglet ouvert et le PC eveille** pendant ~%.0f h %02.0f (environ %.0f unites a %.2f unites/h)."
              % (int(heures), (heures % 1) * 60, heures * B.TAUX_G4, B.TAUX_G4), "",
              "Resultats publies APRES CHAQUE configuration (jeu prive `freud-arc-resultats-colab`, dossier `%s`) : on peut arreter " % nom +
              "des qu'on en sait assez. Une configuration en panne est notee et la suivante part."]
    cellules = [("markdown", entete),
                ("code", B.GARDE_FOU.replace("@NOM@", repr(nom)).strip(NL).split(NL)),
                ("code", G.SONDE.strip(NL).split(NL) + ["DEBUT_SEANCE = time.time()"]),
                ("code", G.IDENTIFIANTS.strip(NL).split(NL)),
                ("code", B.PUBLICATION.strip(NL).split(NL)),
                ("code", telech.strip(NL).split(NL)),
                ("code", COPIE_LOCALE.strip(NL).split(NL)),
                ("code", ["# 4. CELLULE 1 DE S8 : reglages de la session, arc-agi"] + c1.split(NL)),
                ("code", ["# 5. CELLULE 2 DE S8 : moteur, surcouche NVFP4 de Lesilva, serveur aux reglages de F7 (configuration A)"] + c2.split(NL)),
                ("code", ["# 5 bis. OUTILS DU BANC", "SONDE_EFFORT = %r" % sonde_effort, "SONDE_CALIBRAGE = %r" % sonde_calibrage]
                 + preparation_nll.split(NL) + OUTILS.replace(NOM, nom).strip(NL).split(NL)),
                ("code", plan.strip(NL).split(NL))]
    if suite:
        cellules.append(("code", suite.strip(NL).split(NL)))
    G.ecrit(cellules, "freud-arc-colab-%s.ipynb" % nom)
    print("  %s : ~%.1f h, ~%.0f unites" % (nom, heures, heures * B.TAUX_G4))


if __name__ == "__main__":
    main()
