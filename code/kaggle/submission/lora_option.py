# -*- coding: utf-8 -*-
"""OPTION --lora DES NOTEBOOKS (25/10) : servir le modele AVEC une LoRA entrainee, fusionnee dans les poids BF16 d'attention et
poussee dans le serveur SGLang qui tourne, avant que le moindre jeu ne commence. Quand l'option est absente, rien ne change :
les generateurs (genere.py, banc_parallele.py) produisent les memes notebooks, a l'octet pres.

CE QUE L'OPTION AJOUTE AU NOTEBOOK (cellule du serveur uniquement ; la cellule du cadre et celles des agents ne bougent pas) :
  * SGLang ecoute sur un port INTERNE (8100 par defaut) au lieu de 8000 ;
  * la PORTE (kaggle/lora/porte_tcp.py) : un relais TCP qui n'ecoute sur 8000 -- le port que connaissent les agents -- qu'une fois
    l'etape LoRA terminee. Les agents du cadre jouent des que <FREUD_LLM_URL>/models repond : sans porte, ils partiraient pendant
    la poussee. Avant l'ouverture, 'connexion refusee' comme pendant le chargement du modele (leurs gestes de veille continuent) ;
  * le SERVICE (kaggle/lora/service_lora.py, lance avec le Python du moteur) : fusion sur le processeur PENDANT le chargement du
    serveur, puis, serveur pret et encore inactif : mesures de reference, poussee, mesures, verdict, retour aux poids de base au
    moindre doute (les poids de base sont relus du checkpoint). Il ecrit /kaggle/working/lora_statut.json (+ lora_service.log,
    lora_rapport_fusion.json) ;
  * un SUPERVISEUR (fil du noyau) : lance le service, lit son etat, RELANCE LE SERVEUR si l'etat des poids est inconnu ou si le
    serveur est mort (poids de base garantis), puis ouvre la porte -- quoi qu'il arrive : une LoRA ratee ne bloque jamais un run.

fusion_push.py (importe comme module, jamais copie) vient d'un jeu de donnees attache : par defaut cakpovital/freud-arc-roues-lora
(--lora-code-dataset) ou le jeu de la LoRA s'il en contient une copie. Les scripts du service et de la porte sont embarques dans le
notebook tels qu'ils sont dans le depot (source de verite : kaggle/lora/).

    python kaggle/soumission_v5/genere.py [...] --lora cakpovital/freud-arc-lora-v1 [--lora-gain 1.0]
    python kaggle/soumission_v5/banc_parallele.py --nom par3 --bras ... --lora cakpovital/freud-arc-lora-v1
    python kaggle/soumission_v5/lora_option.py --base rep-par1 --sortie rep-par1-lora --lora cakpovital/freud-arc-lora-v1
        (variante LoRA d'un notebook DEJA genere : rep-xxx, soumission_xxx...)

--lora accepte : un jeu de donnees Kaggle 'proprietaire/nom' (attache, et lora_retenue.safetensors cherche dedans), ou un
chemin / motif glob tel qu'il sera vu dans le notebook (/kaggle/input/**/lora_retenue.safetensors ; alors --lora-dataset et/ou
--lora-kernel disent quoi attacher). La sonde probe_hf.json est cherchee a cote du fichier LoRA ; sans elle, la LoRA est poussee
SANS preuve de prise (journal et etat le disent).

SI LA LORA N'EST PAS APPLIQUEE (verdict de prise mauvais, poussee refusee, serveur muet...) : retour aux poids de base, PROUVE par les
logprobs quand une sonde existe, et le run continue avec le modele de base (--lora-echec base, defaut, seul choix possible en soumission) ;
pour un banc, --lora-echec abort arrete le noyau a la place (pas d'heures de GPU sur un bras sans LoRA). Si l'etat des poids est
inconnu ou si le serveur est mort, le serveur est RELANCE avec ses poids de base (10 a 25 min de plus). Resultats : lora_statut.json.
UN serveur = UN jeu de poids : en banc parallele, la LoRA vaut pour tous les bras de la session.
"""
import argparse
import glob
import json
import os
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
LORA_DIR = os.path.join(os.path.dirname(ICI), "lora")
MARQUEUR = "# >>> LORA (option --lora)"
CODE_DATASET_DEFAUT = "cakpovital/freud-arc-roues-lora"


def ajoute_arguments(ap):
    g = ap.add_argument_group("LoRA (option --lora)")
    g.add_argument("--lora", default="",
                   help="LoRA a servir : jeu Kaggle 'proprietaire/nom', ou chemin / motif glob de lora_retenue.safetensors vu dans "
                        "le notebook. Vide : pas de LoRA, notebook inchange")
    g.add_argument("--lora-gain", type=float, default=1.0, help="multiplie la LoRA a la fusion (la sonde HF doit avoir le MEME gain)")
    g.add_argument("--lora-dataset", default="", help="jeux Kaggle a attacher en plus pour la LoRA, separes par des virgules")
    g.add_argument("--lora-kernel", default="",
                   help="noyaux Kaggle dont la SORTIE est attachee (ex. cakpovital/freud-arc-entrainement-lora), separes par des virgules")
    g.add_argument("--lora-code-dataset", default=CODE_DATASET_DEFAUT,
                   help="jeu qui contient fusion_push.py (vide : ne rien attacher, la LoRA doit alors l'embarquer)")
    g.add_argument("--lora-exclude", default="", help="regex de modules a ne pas fusionner (ex. shared_expert)")
    g.add_argument("--lora-arrondi", choices=["rn", "sr"], default="rn", help="arrondi bf16 de la fusion")
    g.add_argument("--lora-inconcluant", choices=["garde", "retire"], default="garde",
                   help="verdict INCONCLUANT (effet HF < 0,01 nat/jeton, invisible) : garder la LoRA si le serveur est sain, ou la retirer")
    g.add_argument("--lora-sans-controle", action="store_true", help="pousser la LoRA sans mesure ni preuve de prise (deconseille)")
    g.add_argument("--lora-port", type=int, default=8100, help="port INTERNE du serveur SGLang (8000 reste celui des agents)")
    g.add_argument("--lora-sonde-len", type=int, default=512,
                   help="jetons au plus par sequence de la sonde (les logits d'entree d'une sequence de 2 048 jetons pesent ~3 Go sur la "
                        "carte, serveur regle a --mem-fraction-static 0,96 : on tronque la FIN, ce qui est exact)")
    g.add_argument("--lora-decodage-n", type=int, default=2,
                   help="prompts du test de coherence decodage / preremplissage apres la poussee (0 : pas de test)")
    g.add_argument("--lora-spec-n", type=int, default=4,
                   help="prompts du banc d'acceptation du brouillon MTP avant / apres la poussee (information seule ; 0 : pas de mesure)")
    g.add_argument("--lora-echec", choices=["base", "abort"], default="base",
                   help="si la LoRA n'est PAS appliquee : base = le run continue avec le modele de base (obligatoire en soumission) ; "
                        "abort = le noyau s'arrete tout de suite (benchs : ne pas depenser des heures de GPU sur un bras sans LoRA)")
    g.add_argument("--lora-delai-total", type=int, default=5400,
                   help="secondes au plus pour tout le service LoRA (au-dela : arret, puis relance du serveur si l'etat est inconnu)")
    return ap


def est_jeu_kaggle(texte):
    # un identifiant Kaggle n'a ni point ni joker : 'dir/lora_retenue.safetensors' est un chemin, pas un jeu de donnees
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", texte))


def config(a):
    """Dictionnaire de configuration du bloc (litteral Python integre au notebook), ou None si l'option est absente."""
    if not getattr(a, "lora", ""):
        return None
    lora = a.lora.strip()
    jeux = [d.strip() for d in a.lora_dataset.split(",") if d.strip()]
    noyaux = [d.strip() for d in a.lora_kernel.split(",") if d.strip()]
    if est_jeu_kaggle(lora):
        motif = "/kaggle/input/**/%s/**/lora_retenue.safetensors" % lora.split("/")[1]
        if lora not in jeux:
            jeux.insert(0, lora)
    else:
        motif = lora
    if not (jeux or noyaux):
        print("ATTENTION --lora : ni jeu de donnees ni --lora-dataset / --lora-kernel : rien n'attache le fichier %s au notebook" % motif)
    code = a.lora_code_dataset.strip()
    if code and code not in jeux:
        jeux.append(code)
    return {"lora": lora, "motif": motif, "code_motif": "/kaggle/input/**/fusion_push.py", "gain": float(a.lora_gain),
            "arrondi": a.lora_arrondi, "exclude": a.lora_exclude, "inconcluant": a.lora_inconcluant,
            "sans_controle": bool(a.lora_sans_controle), "port_public": 8000, "port_interne": int(a.lora_port), "threads": 4,
            "probe_len": int(a.lora_sonde_len), "n_decode": int(a.lora_decodage_n), "n_spec": int(a.lora_spec_n), "echec": a.lora_echec, "attente_fin_s": 30,
            "delai_total": int(a.lora_delai_total), "delai_relance": 2700, "pause_relance": 10, "guet_porte_s": 5,
            "travail": "/tmp/sgl/overlay_lora",
            "datasets": jeux, "noyaux": noyaux}


def note(cfg):
    return "LoRA : %s (gain %g, arrondi %s) -- fusionnee et poussee dans le serveur avant tout jeu ; etat dans lora_statut.json." % (
        cfg["lora"], cfg["gain"], cfg["arrondi"])


def ajoute_sources(meta, cfg):
    """Ajoute au kernel-metadata les jeux et noyaux de la LoRA (sans doublon, ordre conserve)."""
    for cle, valeurs in (("dataset_sources", cfg["datasets"]), ("kernel_sources", cfg["noyaux"])):
        meta[cle] = list(meta.get(cle, [])) + [v for v in valeurs if v not in meta.get(cle, [])]
    return meta


# ====================================================================================================================
# LE BLOC DU NOTEBOOK
# ====================================================================================================================
BLOC = r"""# >>> LORA (option --lora) : voir kaggle/lora/service_lora.py et porte_tcp.py ; le serveur ecoute sur un port interne,
# la porte (port public) ne s'ouvre qu'apres l'etape LoRA, reussie ou non.
LORA = @@CFG@@
import socket as _lora_socket
import threading as _lora_th
LORA_W = @@DOSSIER@@
os.makedirs(LORA_W, exist_ok=True)
open(LORA_W + '/lora_service.py', 'w', encoding='utf-8').write(@@SERVICE@@)
open(LORA_W + '/lora_porte.py', 'w', encoding='utf-8').write(@@PORTE@@)
_lora_env_srv = dict(env)
_lora_env_cli = dict(env)
_lora_env_cli.pop('PYTORCH_CUDA_ALLOC_CONF', None)
_lora_env_cli.update({'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': str(LORA['threads']), 'MKL_NUM_THREADS': str(LORA['threads'])})
_lora_args = [str(c) for c in args]
_lora_etat = {'porte': None, 'proc': None}
_lora_arret = _lora_th.Event()
_lora_url = 'http://127.0.0.1:%d' % LORA['port_interne']

def _lora_dit(*t):
    print('[LORA]', *t, flush=True)

def _lora_tue(proc, delai=20):
    # arrete un processus lance en session propre (tout le groupe), poliment puis de force
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    t = time.time()
    while proc.poll() is None and time.time() - t < delai:
        time.sleep(0.5)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

def _lora_ouvre_porte():
    p = _lora_etat['porte']
    if p is not None and p.poll() is None:
        return True
    p = subprocess.Popen([sys.executable, LORA_W + '/lora_porte.py', '--ecoute', str(LORA['port_public']),
                          '--vers', str(LORA['port_interne'])], stdout=open(LORA_W + '/lora_porte.log', 'a'),
                         stderr=subprocess.STDOUT, start_new_session=True)
    _lora_etat['porte'] = p
    for _ in range(100):
        time.sleep(0.2)
        if p.poll() is not None:
            return False
        try:
            _lora_socket.create_connection(('127.0.0.1', LORA['port_public']), timeout=1).close()
            return True
        except OSError:
            pass
    return False

def _lora_attend_gpu_libre(max_s=90):
    # apres l'arret du serveur, la memoire de la carte met quelques secondes a revenir ; sans nvidia-smi on n'attend pas
    t = time.time()
    while time.time() - t < max_s:
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True,
                               text=True, timeout=15)
            if r.returncode != 0 or int(r.stdout.split()[0]) < 3000:
                return True
        except Exception:
            return True
        time.sleep(3)
    return False

def _lora_relance_serveur(raison):
    # poids de base garantis : on repart de zero avec la MEME commande, et la porte attend
    global serveur
    _lora_dit('RELANCE DU SERVEUR (poids de base) :', raison)
    _lora_tue(serveur, 30)
    time.sleep(LORA['pause_relance'])
    _lora_dit('memoire GPU libre avant la relance :', _lora_attend_gpu_libre())
    serveur = subprocess.Popen(_lora_args, env=_lora_env_srv, stdout=open(JOURNAL, 'a'), stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        _lora_th.Thread(target=_prechauffe, args=([MODELE] + ([vue] if vue is not None else []),), daemon=True).start()
    except Exception as e:
        _lora_dit('prechauffe non relancee :', e)
    t = time.time()
    while time.time() - t < LORA['delai_relance'] and serveur.poll() is None:
        try:
            urllib.request.urlopen(_lora_url + '/health', timeout=5).read()
            _lora_dit('serveur relance, pret apres %.0f s' % (time.time() - t))
            return True
        except Exception:
            time.sleep(10)
    _lora_dit('LE SERVEUR RELANCE N EST PAS PRET apres %.0f s' % (time.time() - t))
    return False

def _lora_abort(code):
    # --lora-echec abort : on arrete tout le noyau (les tests remplacent cette fonction par _LORA_TEST_ABORT)
    os._exit(code)

def _lora_lit_statut():
    try:
        return json.load(open(LORA_W + '/lora_statut.json', encoding='utf-8'))
    except Exception:
        return None

def _lora_superviseur():
    global serveur
    code, relance, erreur = None, None, None
    try:
        cmd = [str(PY), LORA_W + '/lora_service.py', 'run', '--model', str(MODELE), '--lora', LORA['motif'], '--url', _lora_url,
               '--statut', LORA_W + '/lora_statut.json', '--code-motif', LORA['code_motif'], '--gain', str(LORA['gain']),
               '--arrondi', LORA['arrondi'], '--travail', LORA['travail'], '--rapport-fusion', LORA_W + '/lora_rapport_fusion.json',
               '--pid-serveur', str(serveur.pid), '--inconcluant', LORA['inconcluant'], '--threads', str(LORA['threads']),
               '--probe-len', str(LORA['probe_len']), '--n-decode', str(LORA['n_decode']), '--n-spec', str(LORA['n_spec'])]
        if LORA['exclude']:
            cmd += ['--exclude', LORA['exclude']]
        if LORA['sans_controle']:
            cmd += ['--sans-controle']
        _lora_dit('service lance :', ' '.join(cmd[2:]))
        proc = subprocess.Popen(cmd, env=_lora_env_cli, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding='utf-8', errors='replace', bufsize=1, start_new_session=True)
        _lora_etat['proc'] = proc
        minuteur = _lora_th.Timer(LORA['delai_total'], lambda: (_lora_dit('DELAI TOTAL DEPASSE : service LoRA arrete'),
                                                                 _lora_tue(proc, 10)))
        minuteur.daemon = True
        minuteur.start()
        code_marque = None
        with open(LORA_W + '/lora_service.log', 'a', encoding='utf-8') as jf:
            for ligne in proc.stdout:
                jf.write(ligne)
                jf.flush()
                print('[LORA] ' + ligne.rstrip()[:300], flush=True)
                if 'LORA_FIN' in ligne:
                    # derniere ligne du service : s'il ne sort pas dans la foulee, on ne le laisse pas retenir la porte
                    try:
                        code_marque = int(ligne.split('LORA_FIN')[1].split()[0])
                    except Exception:
                        pass
                    break
        try:
            code = proc.wait(timeout=LORA['attente_fin_s'] if code_marque is not None else None)
        except subprocess.TimeoutExpired:
            _lora_dit('le service LoRA ne se termine pas apres son verdict : arret')
            _lora_tue(proc, 5)
            code = code_marque
        minuteur.cancel()
        st = _lora_lit_statut()
        # le service ecrit son etat AVANT tout envoi : pas de fichier = rien n'a pu etre pousse
        etat = st.get('etat_poids', 'inconnu') if st is not None else 'base'
        mort = serveur.poll() is not None
        if mort or etat == 'inconnu' or code == 20:
            relance = _lora_relance_serveur('serveur mort' if mort else 'etat des poids inconnu (code %s, etat %s)' % (code, etat))
        elif code == 0:
            _lora_dit('LORA APPLIQUEE : le run joue AVEC la LoRA')
        else:
            _lora_dit('LORA NON APPLIQUEE : le run joue avec le MODELE DE BASE (code %s)' % code)
    except BaseException as e:
        erreur = '%s: %s' % (type(e).__name__, e)
        _lora_dit('EXCEPTION DU SUPERVISEUR LORA :', erreur)
    finally:
        etat_final = 'lora' if (code == 0 and relance is None) else \
            ('base_apres_relance' if relance else ('relance_en_echec' if relance is False else 'base'))
        abandon = LORA['echec'] == 'abort' and etat_final != 'lora'
        ouverte = False
        if not abandon:
            try:
                ouverte = _lora_ouvre_porte()
            except BaseException as e:
                _lora_dit('OUVERTURE DE LA PORTE EN ECHEC :', e)
        try:
            st = _lora_lit_statut() or {}
            st['superviseur'] = {'code_service': code, 'serveur_relance': relance, 'erreur': erreur, 'porte_ouverte': ouverte,
                                 'etat_final': etat_final, 'abandon': abandon, 'a_s': round(time.time() - _LORA_T0, 1)}
            with open(LORA_W + '/lora_statut.json.tmp', 'w', encoding='utf-8') as f_st:
                json.dump(st, f_st, indent=1, ensure_ascii=False)
            os.replace(LORA_W + '/lora_statut.json.tmp', LORA_W + '/lora_statut.json')
            _lora_dit('PORTE OUVERTE' if ouverte else 'PORTE NON OUVERTE', '| lora_appliquee =', st.get('lora_appliquee'),
                      '| etat final =', etat_final, '| motif :', str(st.get('motif'))[:300])
            _lora_dit('STATUT', json.dumps(st, ensure_ascii=False)[:4000])
        except BaseException as e:
            _lora_dit('statut final illisible :', e)
        if abandon:
            _lora_dit('--lora-echec abort : LA LORA N EST PAS APPLIQUEE (etat final %s) : ARRET DU RUN pour ne pas depenser du GPU '
                      'sur un bras sans LoRA' % etat_final)
            time.sleep(2)
            (globals().get('_LORA_TEST_ABORT') or _lora_abort)(3)
    if abandon:
        return
    while not _lora_arret.wait(LORA['guet_porte_s']):
        p = _lora_etat['porte']
        if p is None or p.poll() is not None:
            _lora_dit('la porte est tombee : relance')
            try:
                _lora_ouvre_porte()
            except Exception as e:
                _lora_dit('relance de la porte en echec :', e)

_LORA_T0 = time.time()
_lora_th.Thread(target=_lora_superviseur, name='lora-superviseur', daemon=True).start()
_lora_dit('etape LoRA lancee en arriere-plan ; les agents attendent derriere la porte (port %d -> %d)' %
          (LORA['port_public'], LORA['port_interne']))
"""


def lit(chemin):
    with open(chemin, encoding="utf-8") as f:
        return f.read()


def rend_bloc(cfg, texte_service=None, texte_porte=None, dossier="/kaggle/working"):
    """Le bloc de code (non indente) a ajouter a la cellule du serveur. Les scripts embarques viennent du depot, sauf si un test
    fournit les siens."""
    service = texte_service if texte_service is not None else lit(os.path.join(LORA_DIR, "service_lora.py"))
    porte = texte_porte if texte_porte is not None else lit(os.path.join(LORA_DIR, "porte_tcp.py"))
    bloc = BLOC
    for marque, valeur in (("@@CFG@@", repr(cfg)), ("@@DOSSIER@@", repr(dossier)), ("@@SERVICE@@", repr(service)),
                           ("@@PORTE@@", repr(porte))):
        assert bloc.count(marque) == 1, marque
        bloc = bloc.replace(marque, valeur)
    return bloc.strip("\n")


def injecte_serveur(src, cfg, **kw):
    """Transforme le texte de la cellule du serveur (deja indentee sous 'if SOUMISSION or REPETITION:' ou non) : port interne +
    bloc LoRA en fin de cellule. Refuse tout ce qui ne ressemble pas exactement a la cellule attendue."""
    assert MARQUEUR not in src, "cette cellule a deja l'option LoRA"
    assert src.count("'--port', '8000'") == 1, "ligne --port 8000 introuvable ou multiple : cellule du serveur inattendue"
    assert "serveur = subprocess.Popen(" in src and "_prechauffe" in src, "ce n'est pas la cellule du serveur de soumission/repetition"
    assert "t0 = time.time(); pret = False" not in src, "cette cellule attend le serveur : ce n'est pas un notebook de soumission/repetition"
    src = src.replace("'--port', '8000'", "'--port', '%d'" % cfg["port_interne"])
    fin = src.rstrip("\n")
    derniere = [l for l in fin.split("\n") if l.strip()][-1]
    assert derniere.rstrip().endswith("daemon=True).start()") and "_prechauffe" in derniere, \
        "la cellule du serveur ne se termine pas par le lancement de la prechauffe : %r" % derniere[-80:]
    indent = derniere[:len(derniere) - len(derniere.lstrip())]
    bloc = rend_bloc(cfg, **kw)
    bloc = "\n".join((indent + l) if l.strip() else l for l in bloc.split("\n"))
    return fin + "\n" + bloc


def compile_cellules(cellules, titre="cellule"):
    for k, c in enumerate(cellules):
        if c.get("cell_type") == "code":
            s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            compile(s, "%s %d" % (titre, k), "exec")


def source_cellule(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def principal():
    ap = argparse.ArgumentParser(description="Variante LoRA d'un notebook de soumission/repetition DEJA genere (rep-xxx, soumission_xxx).")
    ap.add_argument("--base", required=True, help="dossier du notebook de base (sous kaggle/soumission_v5/)")
    ap.add_argument("--sortie", required=True, help="dossier du notebook avec LoRA a ecrire (sous kaggle/soumission_v5/)")
    ap.add_argument("--nom", default="", help="bras de repetition : nouveau nom (id cakpovital/freud-arc-rep-<nom>) ; sinon l'id est conserve")
    ajoute_arguments(ap)
    a = ap.parse_args()
    cfg = config(a)
    if cfg is None:
        ap.error("--lora est obligatoire")
    base = os.path.join(ICI, a.base)
    chemin_nb = glob.glob(os.path.join(base, "*.ipynb"))[0]
    nb = json.load(open(chemin_nb, encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "MAXREQ, CTX, GDN, MAMBA, LECTEURS = " in source_cellule(c))
    nb["cells"][i]["source"] = injecte_serveur(source_cellule(nb["cells"][i]), cfg)
    md = source_cellule(nb["cells"][0])
    nb["cells"][0]["source"] = md + "\n\n" + note(cfg)
    compile_cellules(nb["cells"])
    meta = json.load(open(os.path.join(base, "kernel-metadata.json"), encoding="utf-8"))
    nom_nb = os.path.basename(chemin_nb)
    if a.nom:
        nom_nb = "freud-arc-rep-%s.ipynb" % a.nom
        meta.update(id="cakpovital/freud-arc-rep-%s" % a.nom, title="FREUD-ARC rep %s" % a.nom, code_file=nom_nb)
    ajoute_sources(meta, cfg)
    sortie = os.path.join(ICI, a.sortie)
    os.makedirs(sortie, exist_ok=True)
    json.dump(nb, open(os.path.join(sortie, nom_nb), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(meta, open(os.path.join(sortie, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("%s ecrit : LoRA %s (gain %g) ; jeux %s ; noyaux %s" % (sortie, cfg["lora"], cfg["gain"], meta["dataset_sources"],
                                                                 meta["kernel_sources"]))


if __name__ == "__main__":
    principal()
