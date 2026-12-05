# -*- coding: utf-8 -*-
"""BANC PARALLELE (23/10, idee de l'utilisateur : « faire les tests ensemble dans un meme programme pour economiser les
heures de calcul »). Un notebook = UNE session GPU qui charge le modele une fois et fait jouer K bras EN MEME TEMPS :
  - le serveur du modele passe a 20 requetes et 110 etats Mamba (configuration deja passee sur cette carte : l70) ;
    mesure : 808 jetons/s a 10 requetes, ~1 030 a 20 (+27 %) ;
  - chaque bras a son serveur de jeux (port 8001 + k), sa copie du cadre officiel, ses reglages, son journal et sa feuille ;
  - FREUD_PLACES = 20 // K par bras ; duree de jeu = celle qui donne a chaque bras le debit d'un banc de 2 h a 10 places ;
  - FREUD_FLUX = 0 partout (une panne du serveur tuerait les K bras) ;
  - 24/10 : FREUD_KV_BUDGET = 85 % du cache / K par bras. Chaque bras est un processus avec SON ordonnanceur : en
    « auto », chacun se croyait seul (85 % du cache chacun, 340 % pour 4 bras). l74 occupe 0,49 de 1 011 264 jetons en
    mediane (0,63 au 90e centile) a 10 parties, ~50k par partie : 20 parties demandent ~1,0 M (1,27 M au 90e centile) a
    un cache de 803 264 -> evictions et recalculs de contextes entiers (la pathologie du 13/10, v4.13).
Le code est un seul jeu de donnees (h20 : toutes les options, eteintes par defaut). Chaque bras = les reglages complets de
son notebook de repetition (rep-xxx), appliques par-dessus ceux de la base.

    python kaggle/soumission_v5/banc_parallele.py --nom par1 --bras rep-l83o,rep-l74r,rep-l81p,rep-l80
    ->  kaggle/soumission_v5/rep-par1/

OPTION LoRA (25/10) : --lora cakpovital/freud-arc-lora-v1 [--lora-gain 1.0] [...] (voir lora_option.py) sert la session AVEC une LoRA
fusionnee et poussee dans le serveur avant tout jeu, retour aux poids de base au moindre doute. UN serveur = UN jeu de poids : la
LoRA vaut pour tous les bras de la session. Sans --lora, le notebook est identique a l'octet pres.
"""
import argparse
import ast
import glob
import importlib.util
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
MOTIF = r"env\.update\((\{'FREUD_AGENT'.*?\})\)"
# 25/10 : option --lora (voir lora_option.py). UN SEUL serveur par session : la LoRA vaut pour TOUS les bras de la session (on ne
# peut pas servir deux jeux de poids a la fois) ; pour comparer avec / sans LoRA, deux notebooks (avec et sans --lora).
_spec_lora = importlib.util.spec_from_file_location("lora_option", os.path.join(ICI, "lora_option.py"))
_lora = importlib.util.module_from_spec(_spec_lora)
_spec_lora.loader.exec_module(_lora)
CODE = "cakpovital/freud-arc-code-h20"
DEBIT_SEUL, DEBIT_20 = 808.0, 1030.0          # jetons/s mesures (l73-l74 a 10 requetes ; l69-l70 a 20)
KV_20 = 803264                                # max_total_num_tokens a 20 requetes / 110 Mamba (serveur.log de l69, l70)


def source(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def reglages(dossier):
    nb = json.load(open(glob.glob(os.path.join(ICI, dossier, "*.ipynb"))[0], encoding="utf-8"))
    for c in nb["cells"]:
        m = re.search(MOTIF, source(c), re.S)
        if m:
            return ast.literal_eval(m.group(1))
    raise ValueError("reglages introuvables dans " + dossier)


BLOC = '''    # BANC PARALLELE (23/10) : K bras dans la meme session ; un serveur de jeux, une copie du cadre, un journal par bras
    BRAS_PAR = %(bras)r
    DUREE_PAR = %(duree)d
    PLACES_PAR = %(places)d
    KV_PAR = %(kv)d                     # la part du cache KV de chaque bras (85 %% du cache / K)
    procs, feuilles_par = [], {}
    for k, (nom_b, regl_b) in enumerate(BRAS_PAR):
        port_b = 8001 + k
        f_b = '/kaggle/working/feuilles.jsonl' if k == 0 else '/kaggle/working/feuilles_%%s.jsonl' %% nom_b
        feuilles_par[nom_b] = f_b
        if k > 0:
            subprocess.Popen([sys.executable, '/kaggle/working/serveur_jeux.py', COMP + '/environment_files', str(port_b),
                              f_b], env=dict(os.environ, STALE_MINUTES='8'), stdout=subprocess.DEVNULL,
                             stderr=open('/kaggle/working/serveur_jeux_%%s.log' %% nom_b, 'w'))
            for _ in range(60):
                try:
                    urllib.request.urlopen('http://127.0.0.1:%%d/api/games' %% port_b, timeout=2).read(); break
                except Exception:
                    time.sleep(1)
        cadre_b = cadre + '_' + nom_b
        shutil.copytree(cadre, cadre_b, dirs_exist_ok=True)
        url_b = 'http://127.0.0.1:%%d/' %% port_b
        open(cadre_b + '/.env', 'w').write(NL.join(['SCHEME=http', 'HOST=127.0.0.1', 'PORT=%%d' %% port_b,
                                                    'ARC_API_KEY=test-key-123', 'ARC_BASE_URL=' + url_b,
                                                    'OPERATION_MODE=online', 'ENVIRONMENTS_DIR=',
                                                    'RECORDINGS_DIR=/kaggle/working/server_recording_' + nom_b]) + NL)
        env_b = dict(env)
        env_b.update(regl_b)
        env_b.update({'FREUD_FLUX': '0', 'FREUD_PLACES': str(PLACES_PAR), 'FREUD_KV_BUDGET': str(KV_PAR),
                      'FREUD_DUREE_APRES_SERVEUR': str(DUREE_PAR),
                      'FREUD_ECHEANCE': str(DEBUT_PAR + 2700 + DUREE_PAR), 'FREUD_CHEMINS': '/kaggle/working'})
        os.makedirs('/kaggle/working/%%s/journal' %% nom_b, exist_ok=True)
        env_b['FREUD_JOURNAL'] = '/kaggle/working/%%s/journal' %% nom_b
        cmd_b = [sys.executable, 'main.py', '--agent', 'myagent', '--game', ','.join(jeux)]
        procs.append((nom_b, subprocess.Popen(cmd_b, cwd=cadre_b, env=env_b, stdout=open('/kaggle/working/cadre_%%s.log' %% nom_b, 'w'),
                                              stderr=subprocess.STDOUT, text=True)))
        print('bras %%s lance : port %%d, %%d places, %%d s de jeu' %% (nom_b, port_b, PLACES_PAR, DUREE_PAR), flush=True)
    for nom_b, p in procs:
        p.wait()
        print('cadre officiel du bras %%s termine, code %%s apres %%.0f s' %% (nom_b, p.returncode, time.time() - DEBUT), flush=True)
    time.sleep(3)
    for nom_b, f_b in feuilles_par.items():
        for l in (open(f_b).read().splitlines() if os.path.exists(f_b) else []):
            d = json.loads(l)
            niv = sum(max([r.get('levels_completed') or 0 for r in e.get('runs') or []] or [0])
                      for e in d.get('environments') or [])
            print('FEUILLE DU BRAS %%s : %%s, %%d niveaux, score %%s'
                  %% (nom_b, 'FERMEE POUR INACTIVITE' if d.get('_inactivite') else 'fermee par le cadre', niv, d.get('score')))
        if not os.path.exists(f_b):
            print('FEUILLE DU BRAS %%s : aucune' %% nom_b)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", required=True)
    ap.add_argument("--bras", required=True, help="dossiers des bras, separes par des virgules (rep-l83o,...)")
    ap.add_argument("--base", default="rep-l74")
    ap.add_argument("--meta", action="store_true",
                    help="27/10 : tous les bras jouent les copies PERTURBEES des 25 jeux (banc metamorphique, jeu de donnees "
                         "cakpovital/freud-arc-jeux-meta), comme rep_variante.py --meta")
    _lora.ajoute_arguments(ap)
    a = ap.parse_args()
    cfg_lora = _lora.config(a)
    dossiers = a.bras.split(",")
    k = len(dossiers)
    places = 20 // k
    # chaque bras recoit DEBIT_20 / k jetons/s ; pour egaler 2 h a DEBIT_SEUL : duree = 7200 * DEBIT_SEUL * k / DEBIT_20
    duree = int(7200 * DEBIT_SEUL * k / DEBIT_20)
    kv = int(0.85 * KV_20 / k)
    base = json.load(open(glob.glob(os.path.join(ICI, a.base, "*.ipynb"))[0], encoding="utf-8"))
    bras = [(d.replace("rep-", ""), reglages(d)) for d in dossiers]
    # la cellule du serveur : 20 requetes, 110 etats Mamba
    i_srv = next(j for j, c in enumerate(base["cells"]) if "MAXREQ, CTX, GDN, MAMBA, LECTEURS = " in source(c))
    s2 = source(base["cells"][i_srv])
    m = re.search(r"MAXREQ, CTX, GDN, MAMBA, LECTEURS = (\d+), (\d+), ('[a-z]+'), (\d+), (\d+)", s2)
    assert m and s2.count(m.group(0)) == 1
    s2 = s2.replace(m.group(0), "MAXREQ, CTX, GDN, MAMBA, LECTEURS = 20, %s, %s, 110, %s" % (m.group(2), m.group(3), m.group(5)))
    if cfg_lora:
        s2 = _lora.injecte_serveur(s2, cfg_lora)
    base["cells"][i_srv]["source"] = s2
    # la cellule du cadre : le lancement unique remplace par K lancements
    i = next(j for j, c in enumerate(base["cells"]) if re.search(MOTIF, source(c), re.S))
    s3 = source(base["cells"][i])
    debut = s3.index("    cmd = [sys.executable, 'main.py'")
    fin = s3.index("    try:\n        os.killpg(serveur.pid")
    s3 = s3[:debut] + (BLOC % dict(bras=bras, duree=duree, places=places, kv=kv)) + s3[fin:]
    # l'echeance de la session : chargement + duree de jeu
    vieux = re.search(r"echeance = time\.time\(\) \+ 2700 \+ (\d+)", s3)
    assert vieux and s3.count(vieux.group(0)) == 1
    s3 = s3.replace(vieux.group(0), "echeance = time.time() + 2700 + %d\n        DEBUT_PAR = time.time()" % duree)
    if a.meta:
        # 27/10 : les passerelles de TOUS les bras servent les copies perturbees (plateau tourne, couleurs permutees) ; le
        # cadre les joue par leur nom (suffixe « m »). Regle du 17/10 : un changement de perception doit garder son gain ici
        vieux_dossier = "COMP + '/environment_files'"
        assert s3.count(vieux_dossier) >= 2, "dossier des jeux introuvable (passerelle du bras 0 et des suivants)"
        s3 = s3.replace(vieux_dossier, "os.path.dirname(os.path.dirname(os.path.dirname(sorted(__import__('glob')"
                                       ".glob('/kaggle/input/**/ar25m/*/metadata.json', recursive=True))[0])))")
        mj = re.search(r"jeux = (\['[^\]]*\])", s3)
        noms = ast.literal_eval(mj.group(1))
        assert len(noms) == 25 and s3.count(mj.group(0)) == 1
        s3 = s3.replace(mj.group(0), "jeux = %r" % [n + "m" for n in noms])
    base["cells"][i]["source"] = s3
    compile(s3, "<cellule cadre>", "exec")
    compile(s2, "<cellule serveur>", "exec")
    md = source(base["cells"][0])
    base["cells"][0]["source"] = md + "\n\n%s : BANC PARALLELE de %d bras dans une session (%s) ; serveur 20 requetes, 110 Mamba ; " \
        "%d places par bras ; budget KV %d jetons par bras ; %d s de jeu ; code %s%s." % (
            a.nom, k, ", ".join(n for n, _ in bras), places, kv, duree, CODE,
            " ; JEUX PERTURBES (banc metamorphique)" if a.meta else "")
    if cfg_lora:
        base["cells"][0]["source"] += "\n\n" + _lora.note(cfg_lora) + " Valable pour les %d bras de la session." % k
    sortie = os.path.join(ICI, "rep-" + a.nom)
    os.makedirs(sortie, exist_ok=True)
    nom_nb = "freud-arc-rep-%s.ipynb" % a.nom
    json.dump(base, open(os.path.join(sortie, nom_nb), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(ICI, a.base, "kernel-metadata.json"), encoding="utf-8"))
    meta.update(id="cakpovital/freud-arc-rep-%s" % a.nom, title="FREUD-ARC rep %s" % a.nom, code_file=nom_nb)
    meta["dataset_sources"] = [CODE if "freud-arc-code" in d else d for d in meta["dataset_sources"]]
    if a.meta and "cakpovital/freud-arc-jeux-meta" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("cakpovital/freud-arc-jeux-meta")
    if cfg_lora:
        _lora.ajoute_sources(meta, cfg_lora)
    json.dump(meta, open(os.path.join(sortie, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("rep-%s ecrit : %d bras %s ; %d places chacun ; budget KV %d par bras ; %d s de jeu (%.1f h) ; session ~%.1f h" % (
        a.nom, k, [n for n, _ in bras], places, kv, duree, duree / 3600.0, (duree + 900) / 3600.0))
    if cfg_lora:
        print("LoRA %s (gain %g) pour les %d bras : jeux attaches %s ; noyaux %s ; SGLang sur le port %d, porte sur %d ; "
              "etat dans lora_statut.json" % (cfg_lora["lora"], cfg_lora["gain"], k, meta["dataset_sources"], meta["kernel_sources"],
                                              cfg_lora["port_interne"], cfg_lora["port_public"]))


if __name__ == "__main__":
    main()
