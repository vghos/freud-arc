#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_sonde.py : fabrique la SONDE GPU de l'elagage d'experts (README, controles 1 a 4) en UNE session Kaggle.

    python kaggle/elagage/genere_sonde.py [--limite-min 130] [--lecteurs 4] [--k-principal 384] [--k-secours 448] ...

Produit deux dossiers (rien n'est envoye : voir les commandes imprimees a la fin) :
  kaggle/elagage/jeu_kaggle/  le jeu de donnees cakpovital/freud-arc-elagage : sitecustomize.py, freud_elagage.py, verifie_elagage.py,
                              sonde_elagage.py (le patch et les outils), plan_elagage_K384.json, plan_elagage_K448.json (CALCULES ici,
                              par plan_elagage.py, a partir de --stats : par defaut celui de l'entrainement v6), probe_hf.json
                              (4 x 2 048 jetons, avec les logprobs HF), sequences_eval.json (contextes de jeu HORS calibration du
                              plan : voir selectionner_sequences), MANIFESTE.json (sha256, commit), dataset-metadata.json ;
  kaggle/elagage/sonde/       le noyau cakpovital/freud-arc-sonde-elagage : un notebook + kernel-metadata.json (memes model_sources,
                              dataset_sources, docker_image et machine RTX PRO 6000 que kaggle/soumission_v5/rep-par3l).

Le LANCEUR DU SERVEUR n'est pas reecrit : la cellule 2 du notebook est CELLULE_SERVEUR de kaggle/jeu_v5/genere.py (le modele dont sont
issus tous nos notebooks, rep-par3l compris), rempli avec les memes valeurs (20 requetes, 110 etats Mamba, contexte 139264, GDN 'none',
16 lecteurs) et quatre remplacements textuels verifies (chemin du journal, delai d'attente, mesure du temps de chargement, tranches
de calcul des logprobs d'entree : SGLANG_LOGPROB_CHUNK_SIZE=512, voir cellule_serveur). Un test
(test_sonde.py) compare cette cellule a celle de rep-par3l : toute derive du modele ou du notebook de reference fait echouer la
generation ou le test, jamais la session GPU.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)
sys.path.insert(0, ICI)
import freud_elagage as fe  # noqa: E402
import plan_elagage as pe  # noqa: E402

SLUG_NOYAU = "freud-arc-sonde-elagage"
ID_NOYAU = "cakpovital/" + SLUG_NOYAU
ID_JEU = "cakpovital/freud-arc-elagage"
FICHIERS_PATCH = ("sitecustomize.py", "freud_elagage.py", "verifie_elagage.py", "sonde_elagage.py")
# groupes de sequences (le serveur ne recoit que du TEXTE : on prend les versions *_texte.jsonl des contextes)
GROUPE_INEDITS_EVAL = "inedits_eval"    # jeux du jeu d'evaluation, jamais vus ni par l'entrainement ni par la calibration
GROUPE_INEDITS_TRAIN = "inedits_train"  # jeux d'entrainement dont AUCUN exemple n'est dans la calibration
GROUPE_VUS = "vus_autre_episode"        # jeux vus par la calibration, mais parties (episodes) que la calibration n'a pas lues
GROUPE_PROBE = "probe_hf"                # la sonde HF : informative (voir sonde_elagage.preparer_sequences), jamais dans le verdict
POIDS_GROUPES = ((GROUPE_INEDITS_EVAL, 0.35), (GROUPE_INEDITS_TRAIN, 0.45), (GROUPE_VUS, 0.20))
POIDS_MASQUE = (0.0, 0.5, 1.0, 1.0)     # poids d'une cible selon son masque : w_think 0,5 ; w_call 1,0 (reglages de train_lora.py train)
LONGUEUR_MAX_ENTRAINEMENT = 12288       # --max_len de l'entrainement (v4 et v6)
RECETTES_CALIBRATION = (("images", "train.jsonl", "eval_petit.jsonl"), ("texte", "train_texte.jsonl", "eval_petit_texte.jsonl"))


def _charger(nom, chemin):
    """Importe un module d'un autre dossier SANS rien y ecrire (pas de __pycache__ chez les autres)."""
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    avant, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = avant
    return mod


def modele_serveur():
    """Le module kaggle/jeu_v5/genere.py : CELLULE_SERVEUR, ROUES, MODELE, DRAFTER, IMAGE."""
    return _charger("jeu_v5_genere", os.path.join(RACINE, "kaggle", "jeu_v5", "genere.py"))


# ---------------------------------------------------------------------------------------------------------------------
# la cellule du serveur
# ---------------------------------------------------------------------------------------------------------------------
def remplacer_une_fois(texte, ancien, nouveau):
    assert texte.count(ancien) == 1, "motif attendu une fois dans CELLULE_SERVEUR, trouve %d fois : %r" % (texte.count(ancien), ancien)
    return texte.replace(ancien, nouveau)


# 26/10 (soir) : la sonde n° 1 a echoue (« serveur de base non pret », 2 100 s : le chargeur de SGLang seul tire ~72 Mo/s).
# Meme prechauffe que rep-par3l v2 (16 fils, blocs de 1 Go, hors table n-grammes, AVANT SGLang), au caractere pres.
PRECHAUFFE_POIDS = '''# 26/10 (soir) : prechauffe des poids hors table n-grammes sur 16 fils, blocs de 1 Go, AVANT SGLang (sessions
# d'entrainement : 79 Go en 124-260 s, 303-635 Mo/s ; chargeur de SGLang seul : ~72 Mo/s, ~42 min au total)
import threading as _th_p
def _prechauffe_poids(dossier, fils=16, bloc=2 ** 30):
    try:
        _wm = json.load(open(os.path.join(dossier, 'model.safetensors.index.json')))['weight_map']
    except Exception as _e:
        print('prechauffe : index illisible', _e, flush=True)
        return
    _tab = {}
    for _n, _f in _wm.items():
        _tab.setdefault(_f, [0, 0])[0 if 'ngram_embedding' in _n else 1] += 1
    _fich = [os.path.join(dossier, _f) for _f, (_ng, _au) in sorted(_tab.items()) if _au > 0]
    _taches = [(_f, _o) for _f in _fich for _o in range(0, os.path.getsize(_f), bloc)]
    _etat = {'i': 0, 'o': 0, 't0': time.time()}
    _v = _th_p.Lock()
    def _fil():
        while True:
            with _v:
                if _etat['i'] >= len(_taches):
                    return
                _f, _o = _taches[_etat['i']]
                _etat['i'] += 1
            try:
                with open(_f, 'rb', buffering=0) as _h:
                    _h.seek(_o)
                    _reste = bloc
                    while _reste > 0:
                        _b = _h.read(min(_reste, 64 * 2 ** 20))
                        if not _b:
                            break
                        _reste -= len(_b)
                        with _v:
                            _etat['o'] += len(_b)
            except Exception:
                pass
    _ths = [_th_p.Thread(target=_fil, daemon=True) for _ in range(fils)]
    for _t in _ths:
        _t.start()
    for _t in _ths:
        _t.join()
    _dt = time.time() - _etat['t0']
    print('prechauffe : %.1f Go en %.0f s (%.0f Mo/s, %d fichiers hors table)' % (_etat['o'] / 1e9, _dt, _etat['o'] / 1e6 / max(_dt, 1e-6), len(_fich)), flush=True)
_th_p.Thread(target=_prechauffe_poids, args=(str(MODELE),), daemon=True).start()
'''


def cellule_serveur(v5, maxreq=20, mamba=110, ctx=139264, gdn="none", lecteurs=4, spec=1, chunk_logprob=512):
    """CELLULE_SERVEUR de jeu_v5/genere.py, avec les valeurs de rep-par3l, puis les remplacements de la sonde, puis enveloppee.

    chunk_logprob : SGLANG_LOGPROB_CHUNK_SIZE (defaut de SGLang : 2048). Les logprobs d'ENTREE (logprob_start_len=0) passent par le
    lm_head par tranches de ce nombre de positions : a 248 320 mots de vocabulaire, une tranche de 2048 pese 1,0 Gio en bf16 et la copie
    par indexation en double autant, alors que la marge mesuree apres les graphes CUDA est de 3,85 Gio (journaux reels, memes
    drapeaux). 512 ramene le pic transitoire a ~0,5 Gio ; ne touche ni la generation ni les poids, et les DEUX serveurs (base et
    elague) le recoivent puisque la phase elaguee reprend l'environnement du notebook. 0 : ne rien changer."""
    t = v5.CELLULE_SERVEUR % dict(spec=spec, maxreq=maxreq, ctx=ctx, gdn=gdn, mamba=mamba, lecteurs=lecteurs)
    t = remplacer_une_fois(t, "# 4. le serveur" + NL + "MAXREQ, CTX, GDN, MAMBA, LECTEURS = ",
                           "# 4. le serveur" + NL + PRECHAUFFE_POIDS + "MAXREQ, CTX, GDN, MAMBA, LECTEURS = ")
    t = remplacer_une_fois(t, "JOURNAL = '/kaggle/working/serveur.log'", "JOURNAL = TRAVAIL + '/serveur_base.log'")
    t = remplacer_une_fois(t, "while time.time() - t0 < 2400 and serveur.poll() is None:",
                           "ATTENTE_MAX_1 = SONDE.attente_max_base()  # calcule apres l'installation : le temps qui reste compte\n"
                           "while time.time() - t0 < ATTENTE_MAX_1 and serveur.poll() is None and not SONDE.arret.is_set():")
    t = remplacer_une_fois(t, "print('serveur pret :', pret, '(%.0f s)' % (time.time() - t0))",
                           "T_CHARGE = time.time() - t0\nprint('serveur pret :', pret, '(%.0f s)' % T_CHARGE)")
    if chunk_logprob:
        t = remplacer_une_fois(t, "'NUMPY_MADVISE_HUGEPAGE': '0'})",
                               "'NUMPY_MADVISE_HUGEPAGE': '0', 'SGLANG_LOGPROB_CHUNK_SIZE': '%d'})" % chunk_logprob)
    indente = NL.join(("    " + l) if l.strip() else l for l in t.strip(NL).split(NL))
    return ("try:" + NL + indente + NL + "except BaseException:" + NL + "    import traceback as _tb" + NL +
            "    SONDE.echec_setup(_tb.format_exc())" + NL + "    pret = False" + NL)


CELLULE_DEBUT = '''
import os, sys, glob, json, time, signal, shutil, subprocess, urllib.request
import threading as _th
NL = chr(10)
DEBUT = time.time()
ENTREE = os.environ.get('SONDE_ENTREE', '/kaggle/input')
TRAVAIL = os.environ.get('SONDE_TRAVAIL', '/kaggle/working/elagage')
LIMITE_S = int(os.environ.get('SONDE_LIMITE_S', @LIMITE_S@))
os.makedirs(TRAVAIL, exist_ok=True)
_jeu = sorted(glob.glob(ENTREE + '/**/freud_elagage.py', recursive=True))
if not _jeu:
    raise FileNotFoundError('jeu de donnees freud-arc-elagage introuvable sous ' + ENTREE)
JEU = os.path.dirname(_jeu[0])
shutil.copytree(JEU, TRAVAIL + '/patch', dirs_exist_ok=True)
sys.path.insert(0, TRAVAIL + '/patch')
import sonde_elagage as se
SONDE = se.Sonde(TRAVAIL, TRAVAIL + '/patch', debut=DEBUT, limite_s=LIMITE_S, k_principal=@K1@, k_secours=@K2@)
SONDE.demarrer_garde()
SONDE.preparer()
print('sonde : jeu', JEU, '| limite', LIMITE_S, 's | K', @K1@, '/', @K2@)
def _lire(chemin):
    with open(chemin, encoding='utf-8', errors='replace') as f:
        return f.read()
_manifeste = TRAVAIL + '/patch/MANIFESTE.json'
print(_lire(_manifeste)[:2500] if os.path.exists(_manifeste) else 'pas de manifeste')
'''

CELLULE_MESURES = '''
_g = globals()
CTX = dict(args=_g.get('args'), env=_g.get('env'), serveur=_g.get('serveur'), pret=bool(_g.get('pret', False)),
           charge_s=_g.get('T_CHARGE'), journal=_g.get('JOURNAL'), roues=str(_g.get('ROUES', '')),
           prechauffe=((lambda: _th.Thread(target=_prechauffe, args=([MODELE] + ([vue] if vue is not None else []),),
                                           daemon=True).start()) if '_prechauffe' in _g else None))
try:
    SONDE.executer(CTX)
finally:
    SONDE.conclure()
'''

CELLULE_FIN = '''
_resume = TRAVAIL + '/RESUME.txt'
print(_lire(_resume) if os.path.exists(_resume) else 'pas de RESUME.txt')
SONDE.arreter_tout()
print('fichiers sous', TRAVAIL, ':', sorted(os.listdir(TRAVAIL)))
'''

NOTE = """# FREUD-ARC - sonde GPU de l'elagage d'experts (K%(k1)d, puis K%(k2)d si K%(k1)d est degrade)

Une seule session : (1) serveur SANS plan -> logprobs x2 + debit / acceptation MTP ; (2) meme serveur AVEC le plan K%(k1)d (patch
`freud_elagage` via PYTHONPATH, pour ce seul processus) -> memes mesures -> `compare` ; (3) K%(k2)d seulement si K%(k1)d est degrade.
Serveur : celui de nos notebooks de jeu (CELLULE_SERVEUR de kaggle/jeu_v5/genere.py ; %(maxreq)d requetes, %(mamba)d Mamba, contexte
%(ctx)d, %(lecteurs)d lecteurs ; seul ajout a l'environnement : SGLANG_LOGPROB_CHUNK_SIZE=%(chunk)d pour les logprobs d'entree).
Plans calcules par plan_elagage.py depuis %(stats)s (%(exemples)s exemples, %(jetons)s jetons). Sequences de mesure : %(sequences)s.
Duree dure : %(limite)d min ; chaque etape ecrit ce qu'elle a. Sorties : /kaggle/working/elagage/
(RESUME.txt, resume.json, serveur_*.log, base*.json, K*.json, compare_*.json, debit_*.json, sonde.log).

Genere par kaggle/elagage/genere_sonde.py le %(date)s (commit %(commit)s)."""


# ---------------------------------------------------------------------------------------------------------------------
# la calibration du plan : quels exemples ont servi a stats_experts.json ?
# ---------------------------------------------------------------------------------------------------------------------
def episode(id_exemple):
    """'l74r/tu93-0768757b/47' -> 'l74r/tu93-0768757b' : une partie (bras + jeu) ; les exemples d'une meme partie se recouvrent."""
    return id_exemple.rsplit("/", 1)[0]


def fiches_exemples(chemin, vocab=248320, id_image=None):
    """Fiches legeres [{id, game, n, npos, wsum, n_image}] d'un fichier d'exemples, dans l'ordre du fichier.

    Memes filtres et memes poids que charge_donnees() de kaggle/lora/train_lora.py (masque de la longueur des ids, 2 jetons au moins,
    ids dans le vocabulaire, au moins une cible ; une cible pese POIDS_MASQUE[masque] x le champ "w"), hors longueur maximale.
    Lecture ligne a ligne : train.jsonl pese 62 Mo (les images y sont en data URL)."""
    out = []
    with open(chemin, "r", encoding="utf-8") as f:
        for ligne in f:
            if not ligne.strip():
                continue
            d = json.loads(ligne)
            ids = d["ids"]
            n = len(ids)
            mask = d["mask"] if "mask" in d else [0] * d["n_ctx"] + [2] * (n - d["n_ctx"])
            if len(mask) != n or n < 2 or min(ids) < 0 or max(ids) >= vocab:
                continue
            pos = [p for p in range(1, n) if mask[p] > 0]
            if not pos:
                continue
            w = float(d.get("w", 1.0))
            out.append({"id": d.get("id", ""), "game": d.get("game"), "n": n, "npos": len(pos),
                        "wsum": sum(POIDS_MASQUE[mask[p]] * w for p in pos), "n_image": ids.count(id_image) if id_image is not None else 0})
    return out


def candidats_calibration(train, evals, n_exemples):
    """(description, fiches) des calibrations possibles, de la plus probable a la moins probable.

    stats_experts() de train_lora.py lit (train[::2] + evals)[:N] APRES les reductions de `train` : le chargement (n <= 12 288),
    puis (a) --ajuste_budget, qui ne garde que les n_max exemples les mieux ponderes (poids total / nombre de cibles) dans l'ordre
    du fichier, ou (b) la porte G1, qui retire les exemples de plus de L jetons. On les essaie toutes : seule une reconstruction qui
    retrouve EXACTEMENT le nombre d'exemples et de jetons de stats_experts.json est acceptee (voir reconstruire_calibration)."""
    base = [e for e in train if e["n"] <= LONGUEUR_MAX_ENTRAINEMENT]
    ordre = sorted(range(len(base)), key=lambda i: -base[i]["wsum"] / max(1, base[i]["npos"]))
    for n_max in range(len(base), 0, -1):
        garde = set(ordre[:n_max])
        gardes = [e for i, e in enumerate(base) if i in garde]
        yield "budget de %d exemples sur %d" % (n_max, len(base)), (gardes[::2] + evals)[:n_exemples]
    for longueur in sorted({e["n"] for e in train}, reverse=True):
        yield "exemples de %d jetons au plus" % longueur, ([e for e in train if e["n"] <= longueur][::2] + evals)[:n_exemples]


def reconstruire_calibration(donnees, n_exemples, n_jetons, vocab=248320, id_image=None):
    """(fiches des exemples de la calibration, info). Aucune devinette : None si aucune recette ne retrouve les chiffres de stats.

    Deux recettes de donnees : "images" (train.jsonl + eval_petit.jsonl : l'entrainement v6, G1 passe avec les images) et "texte"
    (train_texte.jsonl + eval_petit_texte.jsonl : le repli sur le texte seul, entrainement v4). Si plusieurs variantes retrouvent les
    chiffres mais avec des exemples differents, on garde l'UNION (le plus prudent : plus d'exemples exclus) et on le dit."""
    info = {"verifiee": False, "recette": None, "variante": None, "exemples_stats": n_exemples, "jetons_stats": n_jetons,
            "recettes_essayees": [], "variantes_compatibles": 0, "jeux_vus": [], "episodes": None, "part_jetons_image": None}
    if not n_exemples or not n_jetons:
        return None, info
    for recette, f_train, f_eval in RECETTES_CALIBRATION:
        p_train, p_eval = os.path.join(donnees, f_train), os.path.join(donnees, f_eval)
        if not (os.path.isfile(p_train) and os.path.isfile(p_eval)):
            continue
        info["recettes_essayees"].append(recette)
        train, evals = fiches_exemples(p_train, vocab, id_image), fiches_exemples(p_eval, vocab, id_image)
        trouvees = {}
        for variante, calib in candidats_calibration(train, evals, n_exemples):
            if len(calib) == n_exemples and sum(e["n"] for e in calib) == n_jetons:
                trouvees.setdefault(frozenset(e["id"] for e in calib), (variante, calib))
        if trouvees:
            variante, calib = next(iter(trouvees.values()))
            vus = {e["id"]: e for _, c in trouvees.values() for e in c}  # l'union des variantes compatibles
            info.update(verifiee=True, recette=recette, variante=variante, variantes_compatibles=len(trouvees),
                        jeux_vus=sorted({e["game"] for e in vus.values()}), episodes=len({episode(i) for i in vus}),
                        part_jetons_image=sum(e["n_image"] for e in calib) / max(1, sum(e["n"] for e in calib)))
            return list(vus.values()), info
    return None, info


def calibration_prudente(donnees):
    """Repli quand la calibration n'a pas pu etre reconstruite : on tient pour VU tout ce qui a pu l'etre (les exemples de
    eval_petit et un sur deux de train, dans la version texte), donc seuls les jeux absents de ces listes restent 'inedits'."""
    vus = {}
    for nom, pas in (("eval_petit_texte.jsonl", 1), ("train_texte.jsonl", 2)):
        chemin = os.path.join(donnees, nom)
        if os.path.isfile(chemin):
            for e in fiches_exemples(chemin)[::pas]:
                vus[e["id"]] = e
    return list(vus.values())


# ---------------------------------------------------------------------------------------------------------------------
# les sequences de mesure
# ---------------------------------------------------------------------------------------------------------------------
def entrelacer(groupes):
    """Fusionne des listes en gardant leurs proportions a chaque prefixe (si une passe est coupee, tous les groupes y sont)."""
    positions, out = [0] * len(groupes), []
    for _ in range(sum(len(g) for g in groupes)):
        _, i = min((positions[i] / len(g), i) for i, g in enumerate(groupes) if positions[i] < len(g))
        out.append(groupes[i][positions[i]])
        positions[i] += 1
    return out


def ordre_diversifie(fiches):
    """Ordre qui varie les jeux, puis les parties : le 1er exemple de la 1re partie de chaque jeu, puis de la 2e partie de chaque
    jeu... avant de prendre un 2e exemple d'une meme partie (deux exemples d'une partie ont presque le meme debut)."""
    parties = {}
    for f in sorted(fiches, key=lambda f: (f["jeu"], f["id"])):
        parties.setdefault(f["jeu"], {}).setdefault(episode(f["id"]), []).append(f)
    cles = []
    for jeu, eps in parties.items():
        for k, (_, liste) in enumerate(sorted(eps.items())):
            for rang, f in enumerate(liste):
                cles.append(((rang, k, jeu, f["id"]), f))
    return [f for _, f in sorted(cles, key=lambda c: c[0])]


def repartir(total, disponibles, poids):
    """Quotas par groupe : au prorata des poids (methode de Jefferson, deterministe), plafonnes par ce qui existe. Si un groupe
    manque d'exemples, les autres se partagent le reste."""
    quotas = {g: 0 for g in disponibles}
    for _ in range(total):
        encore = [g for g in disponibles if quotas[g] < disponibles[g]]
        if not encore:
            break
        quotas[max(encore, key=lambda g: (poids[g] / (quotas[g] + 1), g))] += 1
    return quotas


def selectionner_sequences(donnees, stats=None, min_len=2000, max_len=8000, n_eval=40, vocab=248320, id_image=None):
    """Contextes de jeu de 2 000 a 8 000 jetons que la CALIBRATION du plan n'a jamais lus, en version TEXTE (le serveur de la sonde
    ne recoit pas d'images : elles pesent 3 % des jetons de la calibration v6).

    Trois groupes, par ordre d'interet (poids 35 / 45 / 20 %) :
      inedits_eval      eval_texte.jsonl, jeux que ni l'entrainement ni la calibration n'ont vus ;
      inedits_train     train_texte.jsonl, jeux dont AUCUN exemple n'est dans la calibration (ce qui ressemble le plus aux jeux
                        caches du concours : des jeux que le plan n'a jamais vus) ;
      vus_autre_episode jeux vus par la calibration, mais dans des parties (bras + jeu) que la calibration n'a pas lues.
    Un exemple de la calibration (meme id) est toujours exclu, de meme que les exemples de ses parties pour les jeux vus."""
    st = {}
    if stats and os.path.isfile(stats):
        with open(stats, "r", encoding="utf-8") as f:
            st = json.load(f)
    calib, info = reconstruire_calibration(donnees, st.get("exemples"), st.get("jetons"), vocab, id_image)
    if calib is None:
        calib = calibration_prudente(donnees)
        info["jeux_vus"] = sorted({e["game"] for e in calib})
        info["episodes"] = len({episode(e["id"]) for e in calib})
    ids_calib = {e["id"] for e in calib}
    jeux_vus = {e["game"] for e in calib}
    parties_vues = {episode(e["id"]) for e in calib}
    info["reconstruction_verifiee"] = info["verifiee"]
    info["exemples_calibration"] = len(calib)
    info["jetons_calibration"] = sum(e["n"] for e in calib)

    pools = {g: [] for g, _ in POIDS_GROUPES}
    for source, nom in (("eval", "eval_texte.jsonl"), ("train", "train_texte.jsonl")):
        chemin = os.path.join(donnees, nom)
        if not os.path.isfile(chemin):
            continue
        with open(chemin, "r", encoding="utf-8") as f:
            for ligne in f:
                if not ligne.strip():
                    continue
                r = json.loads(ligne)
                if r["id"] in ids_calib or not min_len <= len(r["ids"]) <= max_len:
                    continue
                if r["game"] not in jeux_vus:
                    g = GROUPE_INEDITS_EVAL if source == "eval" else GROUPE_INEDITS_TRAIN
                elif episode(r["id"]) not in parties_vues:
                    g = GROUPE_VUS
                else:
                    continue
                pools[g].append({"ids": r["ids"], "groupe": g, "id": r["id"], "jeu": r["game"], "n_prompt": r["n_prompt"],
                                 "positions_cible": [i for i, m in enumerate(r["mask"]) if m > 0]})
    quotas = repartir(n_eval, {g: len(p) for g, p in pools.items()}, dict(POIDS_GROUPES))
    choisis = {g: ordre_diversifie(pools[g])[:quotas[g]] for g in pools}
    info["pools"] = {g: {"disponibles": len(pools[g]), "retenus": quotas[g], "jeux": dict(sorted(collections.Counter(
        f["jeu"] for f in choisis[g]).items()))} for g in pools}
    info["jeux_inedits"] = sorted({f["jeu"] for g in (GROUPE_INEDITS_EVAL, GROUPE_INEDITS_TRAIN) for f in choisis[g]})
    info["n_inedits"] = len(choisis[GROUPE_INEDITS_EVAL]) + len(choisis[GROUPE_INEDITS_TRAIN])
    return entrelacer([choisis[g] for g, _ in POIDS_GROUPES if choisis[g]]), info


# ---------------------------------------------------------------------------------------------------------------------
# le jeu de donnees
# ---------------------------------------------------------------------------------------------------------------------
def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def commit_court():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, capture_output=True, text=True, timeout=20)
        sale = subprocess.run(["git", "status", "--porcelain", "kaggle/elagage"], cwd=RACINE, capture_output=True, text=True, timeout=20)
        return (r.stdout.strip() or "?") + ("+modifs" if sale.stdout.strip() else "")
    except Exception:
        return "?"


def chemin_relatif(chemin):
    """Chemin depuis la racine du depot, avec des / ; le chemin absolu si le fichier est ailleurs."""
    try:
        rel = os.path.relpath(chemin, RACINE)
    except ValueError:  # autre lecteur
        rel = os.path.abspath(chemin)
    return (os.path.abspath(chemin) if rel.startswith("..") else rel).replace(os.sep, "/")


def lire_vocab_image(chemin):
    """(taille du vocabulaire, identifiant du jeton d'image) de la config du modele ; valeurs de Qwen3.8-Flash-Next si absente."""
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tc = cfg.get("text_config", cfg)
        return int(tc.get("vocab_size", 248320)), cfg.get("image_token_id", tc.get("image_token_id"))
    except (OSError, ValueError, TypeError):
        return 248320, 248056


def calculer_plan(chemin_stats, k, critere, config, source):
    """Le plan de plan_elagage.py, par le meme appel que sa ligne de commande (top-k du modele, formes de la config)."""
    stats = pe.charger_stats(chemin_stats)
    top_k = (config or {}).get("num_experts_per_tok") or 10
    return pe.construire_plan(stats, k, critere, top_k, config, source)


def verifier_plan(chemin, k, config):
    """Charge le plan comme le fera le patch, verifie K et le modele ; renvoie un resume pour le manifeste."""
    plan = fe.charger_plan(chemin)
    assert plan.garder == k, "%s : K=%d au lieu de %d" % (chemin, plan.garder, k)
    if config:
        fe.verifier_config(plan, SimpleNamespace(**config))
    with open(chemin, "r", encoding="utf-8") as f:
        brut = json.load(f)
    r = brut.get("rapport") or {}
    return {"k": plan.garder, "empreinte": plan.empreinte, "n_couches": plan.n_couches, "critere": brut.get("critere"),
            "masse_gardee": r.get("masse_gardee"), "affectations_gardees": r.get("affectations_gardees"),
            "places_top_k_deplacees_par_jeton": r.get("places_top_k_deplacees_par_jeton"), "stats": brut.get("stats")}


def construire_jeu(a, dest):
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    config = pe.lire_config(a.config) if a.config and os.path.isfile(a.config) else None
    fichiers = {}
    for nom in FICHIERS_PATCH:
        shutil.copy(os.path.join(ICI, nom), os.path.join(dest, nom))
        fichiers[nom] = None
    plans, stats_info = {}, None
    if not a.plans_dir:
        if not (a.stats and os.path.isfile(a.stats)):
            raise SystemExit("stats_experts.json introuvable : %s (--stats), et pas de --plans-dir" % a.stats)
        brut = pe.charger_stats(a.stats)
        stats_info = {"chemin": chemin_relatif(a.stats), "sha256": sha256(a.stats), "jetons": brut.get("jetons"),
                      "exemples": brut.get("exemples")}
    for k in (a.k_principal, a.k_secours):
        cible = os.path.join(dest, "plan_elagage_K%d.json" % k)
        if a.plans_dir:  # plans deja calcules ailleurs : copies tels quels (puis verifies comme les autres)
            src = os.path.join(a.plans_dir, "plan_elagage_K%d.json" % k)
            if not os.path.isfile(src):
                raise SystemExit("plan introuvable : %s (python plan_elagage.py stats_experts.json --garder %d ...)" % (src, k))
            shutil.copy(src, cible)
            origine = "copie de " + chemin_relatif(src)
        else:
            plan = calculer_plan(a.stats, k, a.critere, config, stats_info["chemin"])
            with open(cible, "w", encoding="utf-8") as f:
                json.dump(plan, f)
            origine = "plan_elagage.construire_plan(%s, garder=%d, critere=%s)" % (stats_info["chemin"], k, a.critere)
        plans["K%d" % k] = dict(verifier_plan(cible, k, config), origine=origine)
        fichiers["plan_elagage_K%d.json" % k] = None
    with open(a.probe, "r", encoding="utf-8") as f:
        probe = json.load(f)
    assert isinstance(probe, list) and probe and all("ids" in p for p in probe), "probe_hf.json : liste d'objets avec 'ids' attendue"
    shutil.copy(a.probe, os.path.join(dest, "probe_hf.json"))
    fichiers["probe_hf.json"] = None
    seqs, info_seq = [], {}
    if os.path.isdir(a.donnees_lora):
        vocab, id_image = lire_vocab_image(a.config)
        seqs, info_seq = selectionner_sequences(a.donnees_lora, a.stats if os.path.isfile(a.stats or "") else None,
                                                a.min_len, a.max_len, a.n_eval, vocab, id_image)
        with open(os.path.join(dest, "sequences_eval.json"), "w", encoding="utf-8") as f:
            json.dump(seqs, f)
        fichiers["sequences_eval.json"] = None
    with open(os.path.join(dest, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"title": "freud-arc-elagage", "id": ID_JEU, "licenses": [{"name": "CC0-1.0"}]}, f, indent=2)
    manifeste = {"genere_le": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit_court(), "plans": plans,
                 "stats_experts": stats_info,
                 "probe_hf": {"chemin": chemin_relatif(a.probe), "sha256": sha256(a.probe), "n": len(probe),
                              "longueurs": [len(p["ids"]) for p in probe]},
                 "sequences_eval": {"n": len(seqs), "info": info_seq,
                                    "par_groupe": {g: sum(1 for s in seqs if s["groupe"] == g) for g in sorted({s["groupe"] for s in seqs})},
                                    "jetons": sum(len(s["ids"]) for s in seqs)},
                 "sha256": {n: sha256(os.path.join(dest, n)) for n in sorted(fichiers)}}
    with open(os.path.join(dest, "MANIFESTE.json"), "w", encoding="utf-8") as f:
        json.dump(manifeste, f, indent=1)
    return manifeste


# ---------------------------------------------------------------------------------------------------------------------
# le noyau
# ---------------------------------------------------------------------------------------------------------------------
def metadonnees_noyau(a, v5):
    """kernel-metadata.json : celui de rep-par3l (modeles, jeux, image, machine) + notre jeu ; ni LoRA ni noyau source."""
    try:
        with open(a.meta_base, "r", encoding="utf-8") as f:
            base = json.load(f)
    except OSError:
        base = {"dataset_sources": [v5.ROUES], "competition_sources": ["arc-prize-2026-arc-agi-3"],
                "model_sources": [v5.MODELE, v5.DRAFTER], "machine_shape": "NvidiaRtxPro6000", "docker_image": v5.IMAGE}
    jeux = list(base["dataset_sources"])
    if a.sans_extras:
        jeux = [j for j in jeux if "pennyroyal" in j]
    if ID_JEU not in jeux:
        jeux.append(ID_JEU)
    return {"id": ID_NOYAU, "title": "FREUD-ARC sonde elagage", "code_file": SLUG_NOYAU + ".ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": jeux, "kernel_sources": [], "competition_sources": base.get("competition_sources", []),
            "model_sources": base["model_sources"], "machine_shape": base["machine_shape"], "docker_image": base["docker_image"]}


def cellules(a, v5, manifeste):
    params = dict(maxreq=a.maxreq, mamba=a.mamba, ctx=a.ctx, gdn="none", lecteurs=a.lecteurs, chunk_logprob=a.chunk_logprob)
    si = manifeste.get("stats_experts") or {}
    sq = manifeste["sequences_eval"]
    note = NOTE % dict(k1=a.k_principal, k2=a.k_secours, maxreq=a.maxreq, mamba=a.mamba, ctx=a.ctx, lecteurs=a.lecteurs,
                       chunk=a.chunk_logprob or 2048, limite=a.limite_min, date=manifeste["genere_le"], commit=manifeste["commit"],
                       stats=si.get("chemin") or "des plans fournis (--plans-dir)", exemples=si.get("exemples", "?"),
                       jetons=si.get("jetons", "?"),
                       sequences="%d de la sonde HF + %d contextes de jeu hors calibration %s" % (
                           manifeste["probe_hf"]["n"], sq["n"], sq["par_groupe"]))
    debut = CELLULE_DEBUT.replace("@LIMITE_S@", str(a.limite_min * 60)).replace("@K1@", str(a.k_principal)).replace("@K2@", str(a.k_secours))
    return [("markdown", note.split(NL)),
            ("code", debut.strip(NL).split(NL)),
            ("code", cellule_serveur(v5, **params).strip(NL).split(NL)),
            ("code", CELLULE_MESURES.strip(NL).split(NL)),
            ("code", CELLULE_FIN.strip(NL).split(NL))]


def ecrire_noyau(a, v5, manifeste, dest):
    os.makedirs(dest, exist_ok=True)
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, lignes) in enumerate(cellules(a, v5, manifeste)):
        src = NL.join(lignes)
        if t == "code":
            compile(src, "cellule %d" % i, "exec")
        c = {"cell_type": t, "metadata": {}, "source": src, "id": "c%02d" % i}
        if t == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    with open(os.path.join(dest, SLUG_NOYAU + ".ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    meta = metadonnees_noyau(a, v5)
    with open(os.path.join(dest, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def commandes(a, dest_jeu, dest_noyau):
    k = os.path.join(".venv", "Scripts", "kaggle.exe")

    def rel(p):
        try:
            return os.path.relpath(p, RACINE)
        except ValueError:  # autre lecteur : chemin absolu
            return os.path.abspath(p)

    return NL.join([
        "cd E:\\arc-agi-3",
        "# 1. creer le jeu de donnees (une fois) -- ou, pour le mettre a jour : datasets version ... -m \"sonde elagage\"",
        "%s datasets create -p %s -r zip" % (k, rel(dest_jeu)),
        "%s datasets status %s            # attendre 'ready'" % (k, ID_JEU),
        "# 2. pousser le noyau (il demarre tout seul, GPU RTX PRO 6000)",
        "%s kernels push -p %s" % (k, rel(dest_noyau)),
        "%s kernels status %s" % (k, ID_NOYAU),
        "# 3. recuperer les resultats (RESUME.txt, resume.json, serveur_*.log, compare_*.json ...)",
        "%s kernels output %s -p resultats_kaggle\\sonde_elagage" % (k, ID_NOYAU)])


def construire_parseur():
    d = lambda *p: os.path.join(RACINE, *p)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sortie-jeu", default=os.path.join(ICI, "jeu_kaggle"))
    ap.add_argument("--sortie-noyau", default=os.path.join(ICI, "sonde"))
    ap.add_argument("--plans-dir", default=None,
                    help="dossier de plans plan_elagage_K<k>.json DEJA calcules, copies tels quels (defaut : les plans sont calcules ici "
                         "depuis --stats par plan_elagage.py)")
    ap.add_argument("--critere", choices=pe.CRITERES, default="score", help="critere de classement des experts (voir plan_elagage.py)")
    ap.add_argument("--probe", default=d("resultats_kaggle", "entrainement_lora_v6", "run", "probe_hf.json"))
    ap.add_argument("--stats", default=d("resultats_kaggle", "entrainement_lora_v6", "run", "stats_experts.json"),
                    help="stats_experts.json de l'entrainement (calibration des plans ; sert aussi a retrouver les exemples a exclure)")
    ap.add_argument("--donnees-lora", default=d("data", "lora", "donnees_lora_v2"))
    ap.add_argument("--config", default=d("data", "lora", "tokenizer_qwen38", "config.json"))
    ap.add_argument("--meta-base", default=d("kaggle", "soumission_v5", "rep-par3l", "kernel-metadata.json"))
    ap.add_argument("--k-principal", type=int, default=384)
    ap.add_argument("--k-secours", type=int, default=448)
    ap.add_argument("--limite-min", type=int, default=130,
                    help="duree dure du NOTEBOOK en minutes (26/10 : 130 = deux chargements jusqu a 50 min + mesures ; ~2 h 15 de quota)")
    ap.add_argument("--lecteurs", type=int, default=4, help="lecteurs du chargeur de SGLang (4 comme rep-par3l v2 : la prechauffe fait le travail)")
    ap.add_argument("--chunk-logprob", type=int, default=512,
                    help="SGLANG_LOGPROB_CHUNK_SIZE des serveurs (defaut SGLang 2048 ; 512 = pic de memoire des logprobs d'entree divise par 4 ; 0 : ne rien changer)")
    ap.add_argument("--maxreq", type=int, default=20)
    ap.add_argument("--mamba", type=int, default=110)
    ap.add_argument("--ctx", type=int, default=139264)
    ap.add_argument("--min-len", type=int, default=2000)
    ap.add_argument("--max-len", type=int, default=8000)
    ap.add_argument("--n-eval", type=int, default=40, help="nombre de contextes de jeu hors calibration (la sonde HF s'y ajoute)")
    ap.add_argument("--sans-extras", action="store_true",
                    help="ne garde que les roues SGLang parmi les jeux de rep-par3l (le code h20 et les donnees LoRA ne servent pas ici)")
    return ap


def main(argv=None):
    v5 = modele_serveur()
    a = construire_parseur().parse_args(argv)
    manifeste = construire_jeu(a, a.sortie_jeu)
    meta = ecrire_noyau(a, v5, manifeste, a.sortie_noyau)
    print("jeu de donnees :", a.sortie_jeu)
    for k, p in manifeste["plans"].items():
        print("  plan %s : empreinte %s, masse de routage gardee min %.4f / mediane %.4f, places du top-k deplacees %.3f par jeton" % (
            k, p["empreinte"], p["masse_gardee"]["min"], p["masse_gardee"]["mediane"], p["places_top_k_deplacees_par_jeton"]))
    s = manifeste["sequences_eval"]
    info = s["info"] or {}
    if manifeste.get("stats_experts"):
        print("  plans calcules depuis %(chemin)s (%(exemples)s exemples, %(jetons)s jetons)" % manifeste["stats_experts"])
    print("  sequences : probe_hf %d x %s jetons (informatif) ; eval : %d sequences %s (%d jetons)" % (
        manifeste["probe_hf"]["n"], sorted(set(manifeste["probe_hf"]["longueurs"])), s["n"], s["par_groupe"], s["jetons"]))
    if info.get("reconstruction_verifiee"):
        print("  calibration retrouvee a l'unite pres (recette '%s', %s) : %d exemples, %d jetons, %d jeux, %d parties, images %.1f %% des jetons" % (
            info["recette"], info["variante"], info["exemples_calibration"], info["jetons_calibration"], len(info["jeux_vus"]),
            info["episodes"], 100 * (info.get("part_jetons_image") or 0)))
    elif info:
        print("  ATTENTION : calibration NON retrouvee (stats : %s exemples, %s jetons ; recettes essayees : %s) : repli prudent, tout ce "
              "qui a pu etre lu est exclu, mais rien n'est garanti hors calibration" % (
                  info.get("exemples_stats"), info.get("jetons_stats"), info.get("recettes_essayees")))
    for g, p in (info.get("pools") or {}).items():
        print("    %-18s %2d retenus sur %3d disponibles : %s" % (g, p["retenus"], p["disponibles"], p["jeux"]))
    print("noyau :", a.sortie_noyau, "|", meta["id"], "| jeux", meta["dataset_sources"], "| modeles", meta["model_sources"])
    print()
    print(commandes(a, a.sortie_jeu, a.sortie_noyau))
    return 0


if __name__ == "__main__":
    sys.exit(main())
