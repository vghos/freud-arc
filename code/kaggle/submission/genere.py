# -*- coding: utf-8 -*-
"""Genere le notebook de SOUMISSION v5 : notre harnais (freud_arc) sur Qwen3.8-Flash-Next et le moteur SGLang public,
joue par le CADRE OFFICIEL (une feuille de score, un fil par jeu, la passerelle ecrit submission.parquet).

POURQUOI (13/10/2026) : le banc v5.0 fait 22,03 % en local (28 niveaux, contre 5,61 % sur Qwen3.8-27B). La
soumission reprend exactement ce socle, plus l'ordonnanceur (v4.8/v4.11) : ~110 jeux se partagent quelques places
de calcul, tenues le temps d'une etape (contexte chaud dans le cache), par priorite.

TROIS MODES DU MEME NOTEBOOK
  - soumission reelle (KAGGLE_IS_COMPETITION_RERUN) : moteur lance en arriere-plan, cadre officiel demarre DES que la
    passerelle repond (aucun long silence ; nos agents attendent le serveur, et se replient sur l'explorateur s'il ne
    vient pas) ;
  - commit (« Save & Run All ») : rien ne joue, un submission.parquet factice ;
  - REPETITION (--repetition, autre nom de notebook) : le vrai moteur, le cadre officiel, et un serveur de jeux LOCAL
    en mode competition sur nos jeux de developpement, pendant une duree courte : toute la chaine validee sur la
    vraie machine avant de depenser une soumission. v4.23 (soumission n° 3 a 0,00) : la MEME chronologie que la
    soumission (le cadre demarre pendant que le modele charge) et une passerelle locale FIDELE (elle ferme une
    feuille restee 15 min sans action) ; le verdict est ce que cette passerelle a enregistre.

    python kaggle/soumission_v5/genere.py [--repetition] [--places 12] [--maxreq 12] [--contexte 98304] [...]

OPTION LoRA (25/10) : --slug freud-arc-soumission-lora --lora cakpovital/freud-arc-lora-v1 [--lora-gain 1.0] [...] sert le modele
avec une LoRA fusionnee et poussee dans le serveur avant tout jeu (retour aux poids de base au moindre doute) ; voir lora_option.py.
Sans --lora, le notebook est identique a l'octet pres.
"""
import argparse
import importlib.util
import json
import os

ICI = os.path.dirname(os.path.abspath(__file__))
NL = chr(10)
_spec = importlib.util.spec_from_file_location("jeu_v5", os.path.join(os.path.dirname(ICI), "jeu_v5", "genere.py"))
_v5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v5)
# 25/10 : option --lora (LoRA fusionnee et poussee dans le serveur avant tout jeu) ; sans elle, rien ne change dans le notebook
_spec_lora = importlib.util.spec_from_file_location("lora_option", os.path.join(ICI, "lora_option.py"))
_lora = importlib.util.module_from_spec(_spec_lora)
_spec_lora.loader.exec_module(_lora)

REGISTRE = [
    "from typing import Type",
    "from dotenv import load_dotenv",
    "from .agent import Agent, Playback",
    "from .swarm import Swarm",
    "from .templates.random_agent import Random",
    "from .templates.my_agent import MyAgent",
    "",
    "load_dotenv()",
    "",
    "AVAILABLE_AGENTS: dict[str, Type[Agent]] = {",
    "    'random': Random,",
    "    'myagent': MyAgent,",
    "}",
]

# v4.23 : la PASSERELLE LOCALE FIDELE (meme code que kaggle/soumission/passerelle_locale.py). L'ancien serveur
# (create_app puis app.run) n'avait pas la boucle qui ferme une feuille restee STALE_MINUTES (15) sans action : elle
# ne demarre que dans listen_and_serve avec un crochet on_scorecard_close, celui par lequel la passerelle Kaggle
# enregistre les resultats. C'est elle qui a mis la soumission n° 3 a 0,00 ; nos repetitions ne pouvaient pas la voir.
SERVEUR_JEUX = NL.join([
    "import json, logging, sys, threading, time",
    "from arc_agi import Arcade, OperationMode",
    "logging.getLogger('werkzeug').setLevel(logging.WARNING)",
    "def fermee(carte):",
    "    try:",
    "        d = json.loads(carte.model_dump_json())",
    "    except Exception:",
    "        d = {'brut': repr(carte)[:4000]}",
    "    d['_fermee_a'] = time.time()",
    "    d['_inactivite'] = threading.current_thread().name.startswith('scorecard-close-')",
    "    with open(sys.argv[3], 'a', encoding='utf-8') as f:",
    "        f.write(json.dumps(d) + chr(10))",
    "arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=sys.argv[1])",
    "arc.listen_and_serve(host='127.0.0.1', port=int(sys.argv[2]), competition_mode=True, on_scorecard_close=fermee,",
    "                     threaded=True)",
])

CELLULE_DEBUT = '''
import os, sys, glob, json, time, signal, shutil, subprocess, urllib.request
NL = chr(10)
DEBUT = time.time()
ECHEANCE = DEBUT + %(echeance_h)s * 3600
SOUMISSION = os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in ('1', 'true')
REPETITION = %(repetition)s
print('soumission reelle :', SOUMISSION, '| repetition :', REPETITION)
COMP = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3'
comp = COMP + '/arc_agi_3_wheels'
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', comp, 'arc-agi', 'python-dotenv',
                    '--quiet', '--disable-pip-version-check'], capture_output=True, text=True)
print('arc-agi :', r.returncode, r.stderr[-300:])
'''

CELLULE_JEU = '''
if SOUMISSION or REPETITION:
    code = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/freud_arc/__init__.py', recursive=True)][0]
    racine_code = os.path.dirname(code)
    shutil.copytree(code, '/kaggle/working/freud_arc', dirs_exist_ok=True)
    ver = glob.glob(racine_code + '/VERSION.txt')
    print('code', open(ver[0]).read().strip() if ver else '?')
    cadre = '/kaggle/working/ARC-AGI-3-Agents'
    shutil.copytree(COMP + '/ARC-AGI-3-Agents', cadre, dirs_exist_ok=True)
    shutil.copy(os.path.join(racine_code, 'my_agent.py'), cadre + '/agents/templates/my_agent.py')
    open(cadre + '/agents/__init__.py', 'w').write(NL.join(%(registre)r) + NL)
    if SOUMISSION:
        hote, port = 'gateway', 8001
        for _ in range(120):
            try:
                urllib.request.urlopen('http://gateway:8001/api/games', timeout=10).read(); break
            except Exception:
                time.sleep(5)
        jeux = []
        echeance = ECHEANCE
    else:
        # repetition (v4.23) : EXACTEMENT la chronologie de la soumission -- le cadre demarre tout de suite, pendant
        # que le modele charge -- face a une passerelle locale FIDELE (elle ferme une feuille restee 15 min sans
        # action, comme celle de Kaggle). Avant v4.23, on attendait ici le modele avant de lancer le cadre, et notre
        # serveur de jeux n'avait pas cette boucle : la repetition v55 passait, la soumission n° 3 a fait 0,00.
        # La duree de jeu court a partir du moment ou le modele repond (FREUD_DUREE_APRES_SERVEUR, dans l'agent).
        open('/kaggle/working/serveur_jeux.py', 'w').write(%(serveur_jeux)r)
        # STALE_MINUTES : 15 comme la passerelle Kaggle ; plus bas (--stale-repetition), la repetition devient PLUS
        # SEVERE que la realite : le modele mettant ~10 min a repondre, elle ne passe que si la veille marche
        sj = subprocess.Popen([sys.executable, '/kaggle/working/serveur_jeux.py', COMP + '/environment_files', '8001',
                               '/kaggle/working/feuilles.jsonl'], env=dict(os.environ, STALE_MINUTES='%(stale)d'),
                              stdout=subprocess.DEVNULL, stderr=open('/kaggle/working/serveur_jeux.log', 'w'))
        for _ in range(60):
            try:
                urllib.request.urlopen('http://127.0.0.1:8001/api/games', timeout=2).read(); break
            except Exception:
                time.sleep(1)
        hote, port = '127.0.0.1', 8001
        jeux = %(jeux_repetition)r
        echeance = time.time() + 2700 + %(duree_repetition)d
    # le chargement du modele, mesure a part (meme ligne qu'avant v4.23 : nos outils d'analyse la lisent)
    import threading as _thg
    def _guette_modele(t1):
        while True:
            try:
                urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read()
                print('serveur du modele pret apres %%.0f s' %% (time.time() - t1), flush=True)
                return
            except Exception:
                time.sleep(10)
    _thg.Thread(target=_guette_modele, args=(time.time(),), daemon=True).start()
    url_jeux = 'http://%%s:%%d/' %% (hote, port)
    open(cadre + '/.env', 'w').write(NL.join(['SCHEME=http', 'HOST=' + hote, 'PORT=%%d' %% port, 'ARC_API_KEY=test-key-123',
                                              'ARC_BASE_URL=' + url_jeux, 'OPERATION_MODE=online', 'ENVIRONMENTS_DIR=',
                                              'RECORDINGS_DIR=/kaggle/working/server_recording']) + NL)
    env = dict(os.environ)
    env.update(%(env_agent)r)
    env.update({'FREUD_ECHEANCE': str(echeance), 'FREUD_CHEMINS': '/kaggle/working', 'MPLBACKEND': 'agg'})
    if REPETITION:
        os.makedirs('/kaggle/working/journal', exist_ok=True)
        env['FREUD_JOURNAL'] = '/kaggle/working/journal'
        env['FREUD_DUREE_APRES_SERVEUR'] = str(%(duree_repetition)d)
    cmd = [sys.executable, 'main.py', '--agent', 'myagent'] + (['--game', ','.join(jeux)] if jeux else [])
    r = subprocess.run(cmd, cwd=cadre, env=env, capture_output=REPETITION, text=True)
    print('cadre officiel termine, code', r.returncode, 'apres %%.0f s' %% (time.time() - DEBUT))
    if REPETITION:
        sortie = (r.stdout or '') + (r.stderr or '')
        open('/kaggle/working/cadre.log', 'w').write(sortie)
        for l in sortie.splitlines():
            if 'FREUD v4' in l or 'score' in l.lower() or 'Traceback' in l or 'levels_completed' in l:
                print(l[-300:])
        # v4.23 : LE VERDICT, c'est ce que la passerelle a enregistre (pas ce que le cadre affiche)
        time.sleep(3)
        f_feuilles = '/kaggle/working/feuilles.jsonl'
        for l in (open(f_feuilles).read().splitlines() if os.path.exists(f_feuilles) else []):
            d = json.loads(l)
            niv = sum(max([r.get('levels_completed') or 0 for r in e.get('runs') or []] or [0])
                      for e in d.get('environments') or [])
            print('FEUILLE ENREGISTREE PAR LA PASSERELLE : %%s, %%d niveaux, score %%s'
                  %% ('FERMEE POUR INACTIVITE' if d.get('_inactivite') else 'fermee par le cadre', niv, d.get('score')))
        if not os.path.exists(f_feuilles):
            print('FEUILLE ENREGISTREE PAR LA PASSERELLE : aucune')
    try:
        os.killpg(serveur.pid, signal.SIGTERM)
    except Exception:
        pass
'''

CELLULE_FIN = '''
if not SOUMISSION:
    import pandas as pd
    pd.DataFrame([['1_0', '1', True, 1]], columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(
        '/kaggle/working/submission.parquet', index=False)
    print('submission.parquet factice ecrit')
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetition", action="store_true")
    ap.add_argument("--duree-repetition", type=int, default=2400, help="secondes de jeu en repetition")
    ap.add_argument("--echeance-h", type=float, default=8.4, help="echeance commune, en heures apres le debut")
    ap.add_argument("--places", type=int, default=12)
    ap.add_argument("--maxreq", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=139264)
    ap.add_argument("--contexte", type=int, default=98304)
    ap.add_argument("--epoques", type=int, default=1)
    ap.add_argument("--monde", type=int, default=1)
    ap.add_argument("--inertes", type=int, default=3)
    ap.add_argument("--agrandi", type=int, default=4)
    ap.add_argument("--image-diff", type=int, default=0)
    ap.add_argument("--propositions", type=int, default=0)
    ap.add_argument("--ranger", default="0.62")
    ap.add_argument("--couper", default="0.80")
    ap.add_argument("--spec", type=int, default=1)
    ap.add_argument("--gdn", default="", help="cache MTP des couches GDN : '' (defaut du moteur), none, full")
    ap.add_argument("--jetons-reels", type=int, default=0, help="v4.12 : fenetre en jetons du serveur (1/0)")
    ap.add_argument("--mamba", type=int, default=60, help="etats Mamba du serveur (5 par requete de front)")
    ap.add_argument("--lecteurs", type=int, default=4, help="fils de lecture des poids au demarrage")
    ap.add_argument("--ordo", default="classes", help="v4.13 : politique de l'ordonnanceur (classes, gain)")
    ap.add_argument("--kv-budget", default="0", help="v4.13 : 0, auto ou un nombre de jetons")
    ap.add_argument("--bibliotheque", type=int, default=0, help="v4.14 : lecons partagees entre les jeux")
    ap.add_argument("--temperature", default="0.6")
    ap.add_argument("--relations", type=int, default=0, help="v4.15 : relations de forme dans segmentation()")
    ap.add_argument("--animations", type=int, default=0, help="v4.17 : ce que montrent les animations")
    ap.add_argument("--theorie", type=int, default=0, help="v4.19 : carnet de theorie + revision forcee")
    ap.add_argument("--stagnation", type=int, default=12)
    ap.add_argument("--fonctions", type=int, default=0, help="v4.21 : fonctions du modele conservees et annoncees")
    ap.add_argument("--reset-niveau", type=int, default=0, help="v4.22 : manuel puis epoque neuve a chaque niveau")
    ap.add_argument("--sortie-max", type=int, default=16384, help="jetons de sortie au plus par appel")
    ap.add_argument("--tolerant", type=int, default=0, help="v4.24 : interface tolerante")
    ap.add_argument("--stale-repetition", type=int, default=15,
                    help="minutes sans action avant que la passerelle de REPETITION ferme la feuille (Kaggle : 15)")
    ap.add_argument("--code-dataset", default="cakpovital/freud-arc-code",
                    help="jeu de code attache (repetitions : cakpovital/freud-arc-code-dev)")
    ap.add_argument("--un-appel", type=int, default=0, help="v4.25 : un appel = observer + decider + agir")
    ap.add_argument("--bac-a-sable", type=int, default=0, help="v4.26 : REPL sans fichiers ni processus")
    ap.add_argument("--image-mort", type=int, default=0, help="v4.27 : image d'avant le geste fatal")
    ap.add_argument("--veille", type=int, default=180,
                    help="v4.23 : geste de veille toutes les N s pendant le chargement du modele (0 : coupe)")
    ap.add_argument("--slug", default="", help="nom du notebook (defaut : repetition-v5 ou soumission)")
    ap.add_argument("--jeux-repetition", default="developpement", choices=["developpement", "controle", "tous"],
                    help="jeux joues en repetition (controle : jamais utilises pour decider)")
    _lora.ajoute_arguments(ap)
    a = ap.parse_args()
    cfg_lora = _lora.config(a)
    if cfg_lora and not a.slug:
        # sans --slug le notebook s'appellerait freud-arc-soumission et ecraserait le notebook de reference (S1)
        ap.error("--lora exige --slug (ex. --slug freud-arc-soumission-lora) : pour ne pas ecraser le notebook de reference")
    partage = json.load(open(os.path.join(os.path.dirname(os.path.dirname(ICI)), "jeux_partage.json"),
                             encoding="utf-8"))
    jeux_dev = (partage["developpement"] + partage["controle"]) if a.jeux_repetition == "tous" \
        else partage[a.jeux_repetition]
    env_agent = {
        "FREUD_AGENT": "v4", "FREUD_LLM_URL": "http://127.0.0.1:8000/v1", "FREUD_ACTIONS_MAX": "3000",
        "FREUD_LLM_APPELS": "100000", "FREUD_LLM_JETONS": "8192", "FREUD_NOMS_PARLANTS": "1", "FREUD_QUOTA_EXEC": "40",
        "FREUD_PENSEE": "1", "FREUD_CONTEXTE": str(a.contexte), "FREUD_SORTIE_MAX": str(a.sortie_max), "FREUD_IMAGES": "1",
        "FREUD_PLAFOND": "0", "FREUD_PRIORITE": "0", "FREUD_GARDES": "1", "FREUD_REGISTRE": "1",
        "FREUD_CONVENTIONS": "1", "FREUD_COARSE": "0", "FREUD_MONDE": str(a.monde), "FREUD_EPOQUES": str(a.epoques),
        "FREUD_PLACES": str(a.places), "FREUD_INERTES": str(a.inertes), "FREUD_AGRANDI": str(a.agrandi),
        "FREUD_IMAGE_DIFF": str(a.image_diff), "FREUD_PROPOSITIONS": str(a.propositions), "FREUD_RANGER": a.ranger,
        "FREUD_COUPER": a.couper, "FREUD_ATTENTE_SERVEUR": "30000", "FREUD_VEILLE_S": str(a.veille),
        "FREUD_JETONS_REELS": str(a.jetons_reels),
        "FREUD_ORDO": a.ordo, "FREUD_KV_BUDGET": a.kv_budget, "FREUD_BIBLIOTHEQUE": str(a.bibliotheque),
        "FREUD_TEMPERATURE": a.temperature, "FREUD_RELATIONS": str(a.relations),
        "FREUD_ANIMATIONS": str(a.animations), "FREUD_THEORIE": str(a.theorie),
        "FREUD_STAGNATION": str(a.stagnation), "FREUD_FONCTIONS": str(a.fonctions),
        "FREUD_RESET_NIVEAU": str(a.reset_niveau), "FREUD_TOLERANT": str(a.tolerant),
        "FREUD_UN_APPEL": str(a.un_appel), "FREUD_BAC_A_SABLE": str(a.bac_a_sable),
        "FREUD_IMAGE_MORT": str(a.image_mort)}
    serveur = _v5.CELLULE_SERVEUR % dict(spec=a.spec, maxreq=a.maxreq, ctx=a.ctx, gdn=a.gdn, mamba=a.mamba,
                                         lecteurs=a.lecteurs)
    # en soumission, on n'attend PAS le serveur ici : le cadre demarre des que la passerelle repond
    serveur = serveur.split("t0 = time.time(); pret = False")[0]
    serveur = "if SOUMISSION or REPETITION:" + NL + NL.join("    " + l for l in serveur.strip(NL).split(NL))
    entete = ["# FREUD-ARC — soumission v5 : notre harnais sur Qwen3.8-Flash-Next (moteur SGLang public, sm120)",
              "", "Mode : %s ; places %d ; contexte %d." % ("REPETITION" if a.repetition else "soumission",
                                                             a.places, a.contexte)]
    if cfg_lora:
        serveur = _lora.injecte_serveur(serveur, cfg_lora)
        entete += ["", _lora.note(cfg_lora)]
    cellules = [
        ("markdown", entete),
        ("code", _v5._lignes(CELLULE_DEBUT % dict(echeance_h=a.echeance_h, repetition=bool(a.repetition)))),
        ("code", serveur.split(NL)),
        ("code", _v5._lignes(CELLULE_JEU % dict(registre=REGISTRE, serveur_jeux=SERVEUR_JEUX,
                                                  jeux_repetition=sorted(jeux_dev), duree_repetition=a.duree_repetition,
                                                  env_agent=env_agent, stale=a.stale_repetition))),
        ("code", _v5._lignes(CELLULE_FIN)),
    ]
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, lignes) in enumerate(cellules):
        src = NL.join(lignes)
        if t == "code":
            compile(src, "cellule %d" % i, "exec")
        c = {"cell_type": t, "metadata": {}, "source": src, "id": "c%02d" % i}
        if t == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    slug = a.slug or ("freud-arc-repetition-v5" if a.repetition else "freud-arc-soumission")
    dossier = os.path.join(ICI, slug.replace("freud-arc-", "") if a.slug else ("repetition" if a.repetition
                                                                                 else "soumission"))
    os.makedirs(dossier, exist_ok=True)
    nom = slug + ".ipynb"
    json.dump(nb, open(os.path.join(dossier, nom), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    titre = "FREUD-ARC " + slug[len("freud-arc-"):].replace("-", " ")
    meta = {"id": "cakpovital/" + slug, "title": titre,
            "code_file": nom, "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": False, "dataset_sources": [a.code_dataset, _v5.ROUES],
            "kernel_sources": [], "competition_sources": ["arc-prize-2026-arc-agi-3"],
            "model_sources": [_v5.MODELE, _v5.DRAFTER], "machine_shape": "NvidiaRtxPro6000", "docker_image": _v5.IMAGE}
    if cfg_lora:
        _lora.ajoute_sources(meta, cfg_lora)
    json.dump(meta, open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("notebook %s ecrit dans %s (places %d, maxreq %d, contexte %d, epoques %d, monde %d)"
          % (slug, dossier, a.places, a.maxreq, a.contexte, a.epoques, a.monde))
    if cfg_lora:
        print("LoRA %s (gain %g) : jeux attaches %s ; noyaux %s ; SGLang sur le port %d, porte sur %d"
              % (cfg_lora["lora"], cfg_lora["gain"], meta["dataset_sources"], meta["kernel_sources"], cfg_lora["port_interne"],
                 cfg_lora["port_public"]))


if __name__ == "__main__":
    main()
