#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_banc_debit.py (1/11, relecture n23, E142) : notebook GOOGLE COLAB (G4) du BANC DE DEBIT de F10 (F9 avec plus de places).

    python kaggle/colab/genere_banc_debit.py  ->  kaggle/colab/freud-arc-colab-banc_debit.ipynb  (+ kaggle/colab/run_debit.py)

CE QUE JOUE LE BANC (E142 ; calcul : relectures/n23/BANC_DEBIT.md) : la base de F9 (`r416n22mem-d72`, K = 416, harnais de Franzen avec les crochets `freud_facteurs`), facteurs FIXES comme F10
(DIFF=off, T=on soit 0,3 partout, TOUR=off, LIT=off, BLANKFIX=on), `bm.n_passes = 2`, `bm.solver.concurrency = 50` : 50 copies en concurrence, le regime du concours.
Configuration B : 26 places / 28 flux / 134 etats Mamba / fraction memoire 0,985 / fenetre (108+12)*1024 (budget 110 080, vidange plafonnee a 5/8 = 68 800).
REPLI AUTOMATIQUE sur la configuration de F9 (24 places / 26 flux / 124 etats / 0,97 / fenetre (116+12)*1024) si le serveur B ne demarre pas, si une trace d'erreur apparait au demarrage, ou si la memoire libre
apres la capture des graphes est < 2,5 Go. Si le serveur meurt pendant le banc, le harnais est arrete, ce qui existe est publie et la machine est rendue.

DEROULEMENT (chaque etape est protegee : en cas d'echec, ce qui existe est publie et la machine est rendue) :
  0-9   socle du banc du saut (garde-fou, machine, identifiants, telechargements, poids, arc-agi, moteur, outils) ; le premier serveur (reglages F7) N'EST PAS lance ;
  10    telechargement du paquet du harnais et des 25 jeux perturbes ;
  11-12 le correctif du harnais et le script `run_debit.py` ;
  13    VERIFICATION A SEC (1-2 min, sans serveur) ;
  14    serveur B (repli F9) ; capacite de KV et memoire libre lues dans son journal ; echantillonnage de la memoire GPU toutes les 30 s (gpu_mem.csv) ;
  15    FUMEE (8 min) : 3 jeux x 2 passes ; demarrage, memoire libre, 0 erreur, facteurs fixes bien appliques ; pas de comparaison BLANKFIX ;
  16    BANC : 25 jeux x 2 passes, 50 copies, ~2 h (HEURES_CREDIT 3,3), publication toutes les 30 min, puis compaction et publication finale ;
  17    la machine est rendue.
Resultats : jeu Kaggle prive `freud-arc-resultats-colab`, dossier `banc_debit`. Regle : `analyse/regle_e142.py`.
"""
import copy
import json
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import genere_banc_jeux as G  # noqa: E402

FAB = G.FAB
RACINE = G.RACINE
SORTIE = os.path.join(ICI, "freud-arc-colab-banc_debit.ipynb")
FACTEURS_F10 = "DIFF=off,T=on,TOUR=off,LIT=off,BLANKFIX=on"
CONFIG_B = dict(nom="B", places=26, flux=28, mamba=134, fraction=0.985, fenetre=108)
CONFIG_F9 = dict(nom="F9", places=24, flux=26, mamba=124, fraction=0.97, fenetre=116)

source, code, md, remplace, redirige = G.source, G.code, G.md, G.remplace, G.redirige


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# OUTILS : ceux du banc de jeux, avec la fenetre, le garde-fou du serveur, le dossier banc_debit et l'analyse de la fumee propre a ce banc
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
LANCE_HARNAIS = r'''SERVEUR_MORT = [False]
FENETRE_KO = 108         # budget d'invite de la fenetre du harnais, en Kio : (108+12)*1024 pour la configuration B, 116 pour F9 (fixe par la cellule du serveur)


def lance_harnais(mode, delai_s, env_sup=None, travail=None, periodique=None):
    travail = travail or '/content/kaggle/working_%s' % mode
    shutil.rmtree(travail, ignore_errors=True)
    os.makedirs(travail)
    e = dict(os.environ)
    e.update({'FREUD_MODE': mode, 'FREUD_WORKING': travail, 'FREUD_FLUX': str(FLUX), 'FREUD_FENETRE_KO': str(FENETRE_KO), 'PYTHONUNBUFFERED': '1'})
    e.update(env_sup or {})
    journal = '/content/kaggle/working/harnais_%s.log' % mode
    p = subprocess.Popen([sys.executable, '/content/kaggle/run_jeux.py'], env=e, stdout=open(journal, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    t0, dernier, derniere_pub, morts = time.time(), 0, time.time(), 0

    def arrete(raison):
        print(raison, flush=True)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except Exception:
                pass
            time.sleep(5)

    while p.poll() is None:
        time.sleep(20)
        if mode != 'sec' and time.time() - t0 > 180:
            # garde-fou : le processus du serveur est-il encore la ? (sondage du processus, sans requete : pas de faux positif sous charge)
            morts = morts + 1 if serveur.poll() is not None else 0
            if morts >= 3:
                SERVEUR_MORT[0] = True
                arrete('LE SERVEUR EST MORT (code %s) : le harnais est arrete, ce qui existe sera publie' % serveur.poll())
                break
        if time.time() - t0 > delai_s:
            arrete('delai depasse (%d s) : le harnais est arrete' % delai_s)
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


'''

ANALYSE_FUMEE = r'''def analyse_fumee_debit(travail, rc, journal):
    """Controles de la fumee du banc de debit : le harnais joue, 0 erreur, les facteurs FIXES sont bien appliques (T 0,3 partout, BLANKFIX allume, DIFF et TOUR eteints). Pas de comparaison BLANKFIX."""
    echecs, avert, info = [], [], {}
    fich = sorted(glob.glob(travail + '/*_requests.jsonl'))
    info['journaux'] = [os.path.basename(f) for f in fich]
    passes = {os.path.basename(f).split('_p')[-1][:1] for f in fich}
    info['passes_concurrentes'] = (passes == {'0', '1'})
    if not passes:
        echecs.append('aucun journal de requetes : le harnais n\'a joue aucune partie')
    elif passes != {'0', '1'}:
        avert.append('une seule passe vue (%s) : les passes ne sont pas concurrentes, le banc repliera sur n_passes = 1 / 25 copies (saturation non garantie)' % sorted(passes))
    txt = open(journal, encoding='utf-8', errors='replace').read()
    info['tirages_journalises'] = txt.count('FREUD_TIRAGE')
    info['tracebacks'] = txt.count('Traceback')
    if info['tracebacks']:
        echecs.append('%d trace(s) d\'erreur dans le journal du harnais : %s' % (info['tracebacks'], txt[txt.rfind('Traceback'):][:500]))
    if info['tirages_journalises'] < 3:
        echecs.append('FREUD_TIRAGE vu %d fois seulement (crochets non actifs ?)' % info['tirages_journalises'])
    if rc not in (0, None):
        avert.append('le harnais a rendu le code %s' % rc)
    temps, tirages, n = set(), set(), 0
    for f in fich:
        for l in open(f, encoding='utf-8', errors='replace'):
            d = queue_reponse(l)
            if not d or d.get('event') != 'response':
                continue
            n += 1
            fr = d.get('freud') or {}
            if fr.get('temperature') is not None:
                temps.add(fr['temperature'])
            tirages.add(json.dumps(fr.get('tirages') or {}, sort_keys=True))
    info.update(requetes=n, temperatures=sorted(temps), tirages=sorted(tirages))
    if n < 20:
        echecs.append('%d reponses seulement dans les journaux de requetes' % n)
    if temps and temps != {0.3}:
        echecs.append('temperatures vues %s au lieu de {0.3} (T doit etre allume partout)' % sorted(temps))
    if tirages and tirages != {json.dumps({'BLANKFIX': 1, 'T': 1}, sort_keys=True)}:
        echecs.append('tirages vus %s au lieu de T=1 et BLANKFIX=1 seuls (DIFF et TOUR doivent etre eteints)' % sorted(tirages))
    pc = paires_cache(travail)
    on = pc.get('allume', [0, 0])
    info['paires'] = on
    info['pleines'] = round(on[1] / on[0], 3) if on[0] else None
    info['serveur'] = etat_serveur()
    info['echecs'], info['avertissements'], info['ok'] = echecs, avert, not echecs
    return info


'''


def outils():
    t = G.CELLULE_OUTILS_JEUX
    t = remplace(t, "# 5 ter. OUTILS DU BANC DE JEUX", "# 5 ter. OUTILS DU BANC DE DEBIT")
    t = remplace(t, "BANC_JEUX = '/content/kaggle/working/banc_jeux'", "BANC_JEUX = '/content/kaggle/working/banc_debit'")
    t = remplace(t, "FLUX = 26\n", "FLUX = 28\n")
    t = remplace(t, "dest = os.path.join(RES, 'banc_jeux')", "dest = os.path.join(RES, 'banc_debit')")
    t = remplace(t, "publie('banc_jeux, %s' % message)", "publie('banc_debit, %s' % message)")
    t = remplace(t, "if n.startswith(('serveur', 'harnais_')) and n.endswith('.log'):", "if (n.startswith(('serveur', 'harnais_')) and n.endswith('.log')) or n == 'gpu_mem.csv':")
    i, j = t.index("def lance_harnais("), t.index("def queue_reponse(")
    t = t[:i] + LANCE_HARNAIS + t[j:]
    k = t.index("def publie_jeux(")
    t = t[:k] + ANALYSE_FUMEE + t[k:]
    return t


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# CELLULES PROPRES AU BANC DE DEBIT
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
CELLULE_SERVEUR = r'''# 14. SERVEUR DU BANC DE DEBIT (E142) : configuration B = 26 places / 28 flux / 134 etats / fraction 0,985 / fenetre (108+12)*1024 ; repli automatique sur la configuration de F9
# (24 places / 26 flux / 124 etats / 0,97 / fenetre (116+12)*1024) si le serveur ne demarre pas, si une trace apparait au demarrage, ou si la memoire libre apres la capture des graphes est < 2,5 Go.
CONFIGS = %(configs)s
CAPACITE_MIN = 2300000
LIBRE_MIN = 2.5            # Go libres apres la capture (E142, condition 1)
CAPACITE_ATTENDUE = {'B': 2586536, 'F9': 2488320}      # calcul du 1/11 (BANC_DEBIT.md) et mesure du banc du 1/11 : un ecart se lira dans resultats.json
OK = None
for cf in CONFIGS:
    cfg = 'DEBIT_%%s_N%%d' %% (cf['nom'], cf['places'])
    CONFIG[0] = cfg
    RESULTATS[cfg] = dict(plan=cf)
    try:
        lance_reap(cfg, 416, cf['places'], 3000000, cf['mamba'], fraction=cf['fraction'])
        if not attend_serveur(3300):
            raise RuntimeError('serveur non demarre : ' + open(JOURNAL, encoding='utf-8', errors='replace').read()[-1500:])
        d = demarrage()
        RESULTATS[cfg]['demarrage'] = d
        print(cfg, 'demarrage', json.dumps(d), flush=True)
        cap = (d.get('capacite') or [0])[0]
        libre = min([float(x) for x in (d.get('libre') or ['0'])])
        RESULTATS[cfg]['capacite_attendue'] = CAPACITE_ATTENDUE.get(cf['nom'])
        if cap < CAPACITE_MIN or d.get('traces') or libre < LIBRE_MIN:
            raise RuntimeError('capacite de KV lue %%d jetons (minimum %%d), traces %%s, memoire libre apres capture %%.2f Go (minimum %%.1f)' %% (cap, CAPACITE_MIN, d.get('traces'), libre, LIBRE_MIN))
        OK = cf
        break
    except Exception as e:
        RESULTATS[cfg]['panne'] = repr(e)[:800]
        print(cfg, 'REFUSEE :', repr(e)[:800], flush=True)
        publie_jeux('configuration %%s refusee' %% cfg)
if OK is None:
    raise SystemExit('aucune configuration de serveur ne tient (voir RESULTATS) : rien n\'a ete joue')
FLUX = OK['flux']
FENETRE_KO = OK['fenetre']
RESULTATS['serveur_retenu'] = dict(OK, capacite=RESULTATS[cfg]['demarrage'].get('capacite'), libre=RESULTATS[cfg]['demarrage'].get('libre'))
print('serveur retenu :', RESULTATS['serveur_retenu'], flush=True)
# memoire GPU toutes les 30 s pendant fumee et banc (publiee avec les journaux : marge reelle, depassements)
subprocess.Popen('nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader -l 30 > /content/kaggle/working/gpu_mem.csv', shell=True, start_new_session=True)
'''

CELLULE_FUMEE = r'''# 15. FUMEE (8 min de jeu) : 3 jeux x 2 passes avec les facteurs de F10 (DIFF=off, T=on, TOUR=off, BLANKFIX=on) ; demarrage, memoire libre, 0 erreur, facteurs bien appliques. Pas de comparaison BLANKFIX.
t0 = time.time()
rc, journal, travail = lance_harnais('fumee', 25 * 60, {'FREUD_FACTEURS_RUN': '%(facteurs)s', 'FREUD_DUREE_S': '480', 'FREUD_PASSES': '2'})
res = analyse_fumee_debit(travail, rc, journal)
res['serveur_mort'] = SERVEUR_MORT[0]
RESULTATS['fumee'] = res
print(json.dumps(res, indent=1, ensure_ascii=False, default=str), flush=True)
print(etat_serveur(), flush=True)
publie_jeux('fumee (%%s)' %% ('ok' if res['ok'] else 'ECHEC'), travail, complet=True)
print('fumee terminee en %%.0f s' %% (time.time() - t0), flush=True)
if not res['ok'] or SERVEUR_MORT[0]:
    raise SystemExit('FUMEE ECHOUEE, arret net : ' + ' ; '.join(res['echecs'] + (['serveur mort'] if SERVEUR_MORT[0] else [])))
'''

CELLULE_BANC = r'''# 16. LE BANC DE DEBIT : 25 jeux x 2 passes = 50 copies en concurrence pour les places du serveur, ~2 h de jeu selon les credits. Publication toutes les 30 min, puis compaction et publication finale.
DEBUT_JEUX = time.time()
TRAVAIL_BANC = '/content/kaggle/working_banc'
# le serveur est-il encore la ? (un harnais peut, a sa fin, arreter ce qu'il a lance ; la fumee ne doit pas tuer le banc)
if not serveur_vivant():
    print('le serveur ne repond plus apres la fumee : relance', flush=True)
    lance_reap(cfg, 416, OK['places'], 3000000, OK['mamba'], fraction=OK['fraction'])
    if not attend_serveur(3300):
        raise SystemExit('le serveur ne redemarre pas apres la fumee')
# duree de jeu : 2 h 30 au plus, et jamais plus que ce que les credits permettent (HEURES_CREDIT depuis le debut de la seance, moins 10 min de compaction et de publication et 15 min pour les requetes en vol et la fin)
duree = int(min(9000, HEURES_CREDIT * 3600 - 600 - (time.time() - DEBUT_SEANCE) - 900))
print('duree de jeu retenue : %%d s (credits : %%.1f h depuis le debut, %%.0f min deja ecoulees)' %% (duree, HEURES_CREDIT, (time.time() - DEBUT_SEANCE) / 60), flush=True)
if duree < 1800:
    raise SystemExit('credits insuffisants pour un banc utile (%%d s de jeu possibles) : rien n\'est joue' %% duree)
CONCURRENTES = RESULTATS['fumee'].get('passes_concurrentes', True)
PASSES, COPIES = (2, 50) if CONCURRENTES else (1, 25)
RESULTATS['banc_config'] = dict(duree_s=duree, passes=PASSES, copies=COPIES, flux=FLUX, places=OK['places'], mamba=OK['mamba'], fraction=OK['fraction'], fenetre=OK['fenetre'], facteurs='%(facteurs)s')
def pub_periodique():
    publie_jeux('banc en cours, %%.0f min' %% ((time.time() - DEBUT_JEUX) / 60), TRAVAIL_BANC)
rc, journal, travail = lance_harnais('banc', duree + 20 * 60, {'FREUD_FACTEURS_RUN': '%(facteurs)s', 'FREUD_DUREE_S': str(duree), 'FREUD_PASSES': str(PASSES), 'FREUD_CONCURRENCE': str(COPIES)},
                                     travail=TRAVAIL_BANC, periodique=(30 * 60, pub_periodique))
RESULTATS['banc'] = dict(code=rc, secondes=round(time.time() - DEBUT_JEUX), paires=paires_cache(travail), serveur=etat_serveur(), serveur_mort=SERVEUR_MORT[0])
print(json.dumps(RESULTATS['banc'], indent=1, default=str), flush=True)
publie_jeux('banc termine' + (' (SERVEUR MORT)' if SERVEUR_MORT[0] else ''), travail, complet=False)
'''

MARKDOWN = '''# FREUD-ARC sur Colab : banc de debit de F10 (relecture n23, E142)

**Lancement en 3 gestes** : (1) Execution > Modifier le type d'execution > **G4**, secrets Colab `KAGGLE_USERNAME`/`KAGGLE_KEY` (ou `KAGGLE_API_TOKEN`) avec acces du notebook active ; (2) **Execution > Tout executer** ;
(3) ne plus toucher : le notebook verifie le harnais **a sec** (1-2 min), charge le modele, demarre le serveur de la **configuration B** (repli automatique sur celle de F9), fait une **fumee de 8 min**
(arret net et machine rendue si un controle echoue), joue **~2 h** (selon les credits), publie dans le jeu Kaggle prive `<utilisateur>/freud-arc-resultats-colab` (dossier `banc_debit`) et rend la machine.
Le notebook reste PRIVE (il contient BLANKFIX).

Configuration B (E142) : **26 places / 28 flux / 134 etats Mamba / fraction memoire 0,985 / fenetre (108+12)*1024** (budget 110 080, vidange 68 800) ; repli : 24 / 26 / 124 / 0,97 / (116+12)*1024 = F9.
Facteurs fixes comme F10 : `DIFF=off,T=on,TOUR=off,LIT=off,BLANKFIX=on` ; `bm.n_passes = 2`, `bm.solver.concurrency = 50`. Regle de decision : `analyse/regle_e142.py`.
'''


def assemble():
    saut = json.load(open(G.SAUT, encoding="utf-8"))
    kag = json.load(open(G.KAGGLE_SRC, encoding="utf-8"))
    kcells = copy.deepcopy(kag["cells"])
    FAB.ajoute(kcells, FACTEURS_F10)
    runner = G.construit_runner(kcells)
    runner = remplace(runner, "'LOCAL_ANALYZER_CONTEXT_WINDOW': (116+12)*1024,",
                      "'LOCAL_ANALYZER_CONTEXT_WINDOW': (int(os.environ.get('FREUD_FENETRE_KO', '116')) + 12) * 1024,   # FREUD n23 : 116 (F9) ou 108 (configuration B)")
    runner = remplace(runner, "print('run_jeux.py : fin du mode', MODE, flush=True)",
                      "print('FREUD fenetre du harnais : budget d\\'invite', os.environ.get('FREUD_FENETRE_KO', '116'), 'Kio + 12 Kio de sortie ; vidange', os.environ.get('ARC3_CONTEXT_DRAIN_TOKENS'), flush=True)\n"
                      "print('run_jeux.py : fin du mode', MODE, flush=True)")
    compile(runner, "run_debit.py", "exec")
    sc = saut["cells"]
    nouveau = [md(MARKDOWN)]
    g = source(sc[1])
    nouveau.append(code(remplace(g, "NOM_SEANCE = 'banc_saut'", "NOM_SEANCE = 'banc_debit'")))
    for i in (2, 3, 4, 5, 6, 7):
        nouveau.append(code(source(sc[i])))
    nouveau.append(code(G.CELLULE_PAQUET))
    c8 = source(sc[8])
    lancement = "serveur = subprocess.Popen([str(a) for a in args], env=env, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT,\n                               start_new_session=True)"
    c8 = remplace(c8, lancement, "serveur = subprocess.Popen(['sleep', '2'], env=env, stdout=open(JOURNAL, 'w'), stderr=subprocess.STDOUT, start_new_session=True)   # FREUD n23 : pas de serveur A")
    nouveau.append(code(G.CELLULE_NEUTRALISE + c8))
    nouveau.append(code(source(sc[9])))
    nouveau.append(code(outils()))
    patch_cell = source(kcells[2])
    assert patch_cell.startswith("%%writefile /kaggle/harness-changes.patch\n"), patch_cell[:60]
    nouveau.append(code(redirige(patch_cell)))
    nouveau.append(code("%%writefile /content/kaggle/run_jeux.py\n" + runner))
    nouveau.append(code(G.CELLULE_DRYCHECK))
    c11 = source(sc[11])
    avant = c11[:c11.index("PLAN3 = [dict(")]
    avant = remplace(avant, "def lance_reap(cfg, k, n, jetons=None, mamba=None, valeurs=None):", "def lance_reap(cfg, k, n, jetons=None, mamba=None, valeurs=None, fraction=None):")
    avant = remplace(avant, "    if mamba:\n        v['--max-mamba-cache-size'] = str(mamba)\n",
                     "    if mamba:\n        v['--max-mamba-cache-size'] = str(mamba)\n    if fraction:\n        v['--mem-fraction-static'] = str(fraction)    # FREUD n23 (E142) : fraction de memoire statique du moteur (0,97 -> 0,985)\n")
    nouveau.append(code("# 13 bis. MOTEUR (REAP, copie parallele de la table PLE, drafter) et fonction lance_reap (avec le parametre `fraction`) du banc du saut, sans son plan\n" + avant))
    nouveau.append(code(CELLULE_SERVEUR % dict(configs=repr([CONFIG_B, CONFIG_F9]))))
    nouveau.append(code(CELLULE_FUMEE % dict(facteurs=FACTEURS_F10)))
    nouveau.append(code(CELLULE_BANC % dict(facteurs=FACTEURS_F10)))
    nouveau.append(code(G.CELLULE_FIN))
    saut["cells"] = nouveau
    return saut, runner


def main():
    nb, runner = assemble()
    with open(SORTIE, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ICI, "run_debit.py"), "w", encoding="utf-8") as f:
        f.write(runner)
    print("ecrit", SORTIE, "|", len(nb["cells"]), "cellules |", os.path.getsize(SORTIE) // 1024, "Ko ; script du harnais :", len(runner) // 1024, "Ko")


if __name__ == "__main__":
    main()
