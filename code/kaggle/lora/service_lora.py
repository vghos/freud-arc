#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SERVICE LORA (option --lora des notebooks de jeu) : fusionner la LoRA, la pousser dans le serveur SGLang qui tourne, PROUVER
qu'elle a pris, et, au moindre doute, remettre les poids de base. Une LoRA ratee ne doit JAMAIS tuer un run.

Ce script ne contient aucune logique de fusion ni d'envoi : tout vient de `fusion_push.py` (importe comme module, dossier
`--code` ou recherche dans /kaggle/input). Il y ajoute l'ordre des operations, les delais, l'etat des poids et le rapport.

    python service_lora.py run --model DIR --lora L.safetensors --url http://127.0.0.1:8100 --statut lora_statut.json [...]

DEROULEMENT (tout est ecrit au fur et a mesure dans le fichier d'etat JSON) :
  0. pendant le chargement du serveur : import de fusion_push et du serialiseur de SGLang (imports lourds, hors du chemin critique) ;
  1. fusion sur le processeur, PENDANT que le serveur charge : W' = arrondi_bf16(W + gain * scaling * B @ A) -> overlay (~5 Go) ;
  2. attente du serveur (/health) ; il est inactif : la porte du notebook est encore fermee, aucun jeu n'a commence ;
  3. si probe_hf.json est la : logprobs d'entree du serveur AVANT (x2, pour le bruit) sur quelques sequences tronquees, coherence
     decodage / preremplissage AVANT, banc d'acceptation du brouillon MTP AVANT (information seule) ;
  4. poussee de l'overlay (disable_draft_model=true : le brouillon MTP garde ses poids), puis /flush_cache ; nvidia-smi est echantillonne
     pendant la poussee (plancher de memoire libre de la carte) ;
  5. logprobs APRES ; test a trois voies de fusion_push (verdict_prise : PRIS si cosinus >= 0,9 et pente dans [0,7 ; 1,3]) et,
     si le serveur rend les logprobs de sortie, coherence decodage / preremplissage (verdict_decodage) ;
  6. verdict PRIS -> on garde (puis banc d'acceptation MTP APRES, comparaison a -8 %). Sinon (ou si la poussee echoue) -> RETOUR
     ARRIERE : les poids de base des memes tenseurs, relus du checkpoint, sont repousses, puis verifies par les logprobs ; le run
     continue avec le modele de base.
Sans probe_hf.json (ou avec --sans-controle) la LoRA est poussee SANS preuve de prise : le journal et le motif le disent.

CODES DE SORTIE : 0 = LoRA appliquee ; 10 = LoRA non appliquee, poids de base CERTAINS ou tres probables ;
                  20 = LoRA non appliquee ET etat du serveur inconnu ou serveur mort : le notebook relance le serveur.
La derniere ligne imprimee est 'LORA_FIN <code>' : le superviseur du notebook s'en sert pour ne pas laisser un processus qui ne
sort pas retenir la porte.
ETAT DES POIDS (champ etat_poids du JSON) : base | lora | inconnu (pendant une poussee ou apres un retour arriere non prouve).
Le superviseur du notebook lit ce champ si ce processus est tue ou plante : 'inconnu' = relance du serveur ; pas de fichier = rien
n'a ete envoye (l'etat est ecrit avant tout envoi).
Champs utiles de l'etat : lora_appliquee, etat_poids, motif, code_sortie, etapes.{fusion, attente_serveur, mesures_avant, poussee,
controle, acceptation_mtp, retour_arriere, verif_retour_arriere}, gpu.{avant, pendant_poussee, apres_poussee}, serialiseur.

Ce qui n'est PAS verifiable sans GPU et que ce script ne peut que rapporter : duree reelle de la poussee, effet de l'IPC CUDA
depuis le notebook, memoire libre sur la carte pendant la poussee, prise des noms in_proj_* par load_weights, coherence du chemin de
decodage (graphes CUDA), chute eventuelle de l'acceptation du brouillon MTP.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

T0 = time.time()
FP = None                      # le module fusion_push, charge par charge_fusion_push()
VERSION_ETAT = 1


def log(*a):
    print("[lora %7.1f s] %s" % (time.time() - T0, " ".join(str(x) for x in a)), flush=True)


# ====================================================================================================================
# 1. ETAT (fichier JSON ecrit atomiquement a chaque etape)
# ====================================================================================================================
class Statut(object):
    def __init__(self, chemin, demande):
        self.chemin = chemin
        self.d = {"version": VERSION_ETAT, "demande": demande, "lora_appliquee": False, "etat_poids": "base",
                  "motif": "en cours", "etapes": {}, "debut_epoch": T0}
        self.ecrit()

    def etape(self, nom, **kw):
        self.d["etapes"].setdefault(nom, {}).update(kw)
        self.ecrit()

    def maj(self, **kw):
        self.d.update(kw)
        self.ecrit()

    def ecrit(self):
        if not self.chemin:
            return
        try:
            self.d["ecrit_a_s"] = round(time.time() - T0, 1)
            tmp = self.chemin + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.d, f, indent=1, ensure_ascii=False, default=str)
            os.replace(tmp, self.chemin)
        except Exception as e:
            print("[lora] ecriture de l'etat impossible : %s: %s" % (type(e).__name__, str(e)[:200]), flush=True)


# ====================================================================================================================
# 2. ENTREES : fusion_push, fichier LoRA, sonde
# ====================================================================================================================
API_ATTENDUE = ("commande_merge", "pousse", "tenseurs_overlay", "tenseurs_base", "logprobs_serveur", "metriques_logprobs",
                "verdict_prise", "coherence_decodage", "verdict_decodage", "attend_repos_et_vide", "http")


def charge_fusion_push(code, motif, pres_de=None):
    """Importe fusion_push comme module. Ordre : dossier `code`, sinon motif (glob) -- d'abord le candidat voisin du fichier LoRA,
    sinon le premier par ordre alphabetique --, sinon le dossier de ce script. Rend (module, chemin)."""
    global FP
    candidats = []
    if code:
        candidats.append(os.path.join(code, "fusion_push.py"))
    if motif:
        trouves = sorted(p for p in glob.glob(motif, recursive=True) if os.path.isfile(p))
        if pres_de:
            voisins = [p for p in trouves if os.path.dirname(os.path.abspath(p)) == os.path.dirname(os.path.abspath(pres_de))]
            trouves = voisins + [p for p in trouves if p not in voisins]
        if len(trouves) > 1:
            log("plusieurs fusion_push.py : %s (on prend le premier)" % trouves[:4])
        candidats += trouves
    candidats.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fusion_push.py"))
    for chemin in candidats:
        if not os.path.isfile(chemin):
            continue
        d = os.path.dirname(os.path.abspath(chemin))
        if d not in sys.path:
            sys.path.insert(0, d)
        import importlib
        FP = importlib.import_module("fusion_push")
        manque = [n for n in API_ATTENDUE if not hasattr(FP, n)]
        if manque:
            raise RuntimeError("fusion_push incompatible (%s) : fonctions absentes %s" % (chemin, manque))
        return FP, chemin
    raise RuntimeError("fusion_push.py introuvable (code=%r, motif=%r)" % (code, motif))


def resout_lora(arg):
    """Un fichier, un motif (glob recursif) ou un dossier contenant lora_retenue.safetensors -> chemin du fichier."""
    if os.path.isdir(arg):
        arg = os.path.join(arg, "lora_retenue.safetensors")
    trouves = [p for p in sorted(glob.glob(arg, recursive=True)) if os.path.isfile(p)]
    if not trouves:
        raise RuntimeError("fichier LoRA introuvable : %s" % arg)
    if len(trouves) > 1:
        pref = [p for p in trouves if "retenue" in os.path.basename(p)]
        log("plusieurs fichiers LoRA correspondent : %s" % trouves[:5])
        trouves = pref or trouves
    return trouves[0]


def charge_sonde(chemin, n, longueur, gain_fusion):
    """probe_hf.json -> liste de {ids, lp_lora, lp_base, gain}, tronquee a `n` sequences de `longueur` jetons au plus.
    Tronquer la FIN est exact (le logprob du jeton i+1 ne depend que des jetons <= i) et borne la memoire du serveur : les logits
    d'entree d'une sequence de 2 048 jetons font ~1 Go en bf16 et ~2 Go en fp32 sur 248 k mots, alors que le serveur tourne a
    --mem-fraction-static 0,96. Si le gain de la sonde differe de celui de la fusion, l'effet attendu est remis a l'echelle au
    premier ordre : lp_base + (g_fusion / g_sonde) * (lp_lora - lp_base)."""
    brut = json.load(open(chemin, encoding="utf-8"))
    if not isinstance(brut, list) or not brut:
        raise ValueError("sonde vide ou mal formee : %s" % chemin)
    sortie = []
    for p in brut:
        ids = [int(x) for x in p["ids"]][:longueur]
        if len(ids) < 8:
            continue
        k = len(ids) - 1
        lpl = [float(x) for x in p["lp_lora"]][:k]
        lpb = [float(x) for x in p["lp_base"]][:k]
        if len(lpl) != k or len(lpb) != k:
            raise ValueError("sonde incoherente : %d jetons mais %d / %d logprobs" % (len(ids), len(lpl), len(lpb)))
        gp = float(p.get("gain", 1.0)) or 1.0
        if abs(gp - gain_fusion) > 1e-9:
            r = gain_fusion / gp
            lpl = [b + r * (l - b) for l, b in zip(lpl, lpb)]
        sortie.append({"ids": ids, "lp_lora": lpl, "lp_base": lpb, "gain": float(gain_fusion)})
        if len(sortie) >= n:
            break
    if not sortie:
        raise ValueError("aucune sequence exploitable dans %s" % chemin)
    return sortie, sorted({float(p.get("gain", 1.0)) for p in brut})


# ====================================================================================================================
# 3. SERVEUR : attente, instantanes GPU, compteur des mises a jour
# ====================================================================================================================
def processus_vivant(pid):
    """Vrai si le processus existe et n'est pas un zombie (Linux). Ailleurs : on ne sait pas, on suppose vivant."""
    if not pid or not sys.platform.startswith("linux"):
        return True
    try:
        with open("/proc/%d/stat" % pid) as f:
            etat = f.read().rsplit(")", 1)[1].split()[0]
        return etat != "Z"
    except Exception:
        return False


def http_etat(url, chemin, timeout=10):
    try:
        with urllib.request.urlopen(url.rstrip("/") + chemin, timeout=timeout) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def serveur_repond(url, essais=3, pause=5.0):
    """Le serveur repond-il ? /health (un jeton genere) ou /v1/models, trois essais : un serveur inactif repond en quelques
    secondes ; un silence de 3 x 10 s veut dire mort ou bloque."""
    for k in range(essais):
        if http_etat(url, "/health") == 200 or http_etat(url, "/v1/models") == 200:
            return True
        if k + 1 < essais:
            time.sleep(pause)
    return False


def attend_serveur(url, delai, pid=0, pas=5.0):
    t = time.time()
    dernier = "aucune reponse"
    while time.time() - t < delai:
        if pid and not processus_vivant(pid):
            return False, "le processus du serveur (pid %d) a disparu" % pid
        st = http_etat(url, "/health")
        if st == 200:
            return True, "serveur pret apres %.0f s d'attente" % (time.time() - t)
        dernier = "aucune reponse" if st is None else "HTTP %s" % st
        time.sleep(pas)
    return False, "serveur toujours pas pret apres %d s (%s)" % (delai, dernier)


def instantane_gpu():
    """Memoire GPU utilisee / totale (Mo) d'apres nvidia-smi ; None si indisponible. Ne cree aucun contexte CUDA."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            return None
        u, t = [int(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"utilise_mo": u, "total_mo": t, "libre_mo": t - u}
    except Exception:
        return None


class EchantillonGPU(object):
    """Echantillonne nvidia-smi toutes les `pas` secondes pendant un bloc (la poussee) : pic d'utilisation et plancher de memoire
    libre. C'est la marge REELLE de la carte pendant la poussee (serveur regle a --mem-fraction-static 0,96, plus le contexte CUDA
    de ce processus), que seule une session GPU peut mesurer."""

    def __init__(self, pas=2.0):
        self.pas, self.arret, self.mesures, self.th = pas, threading.Event(), [], None

    def __enter__(self):
        def boucle():
            while not self.arret.is_set():
                m = instantane_gpu()
                if m:
                    self.mesures.append(m)
                self.arret.wait(self.pas)
        self.th = threading.Thread(target=boucle, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.arret.set()
        self.th.join(10)
        return False

    def resume(self):
        if not self.mesures:
            return None
        return {"echantillons": len(self.mesures), "pas_s": self.pas, "libre_min_mo": min(m["libre_mo"] for m in self.mesures),
                "utilise_max_mo": max(m["utilise_mo"] for m in self.mesures), "total_mo": self.mesures[-1]["total_mo"]}


_HTTP_ORIG = None


def installe_compteur_http():
    """Enveloppe fusion_push.http : compte les mises a jour de poids envoyees / acceptees / refusees. C'est ce qui dit, apres un
    echec, si QUELQUE CHOSE a pu etre ecrit dans le serveur (aucun envoi = poids intacts, certain)."""
    global _HTTP_ORIG
    if _HTTP_ORIG is None:
        _HTTP_ORIG = FP.http                     # toujours l'original, meme si executer() tourne plusieurs fois (tests)
    orig = _HTTP_ORIG
    cpt = {"envoyees": 0, "acceptees": 0, "refusees": 0}

    def http(url, chemin, corps=None, methode=None, timeout=600, essais=2):
        if chemin != "/update_weights_from_tensor":
            return orig(url, chemin, corps, methode, timeout, essais)
        cpt["envoyees"] += 1
        st, txt = orig(url, chemin, corps, methode, timeout, essais)     # une exception reste 'envoyee, sans reponse'
        ok = False
        if st == 200:
            try:
                ok = bool(json.loads(txt).get("success"))
            except Exception:
                ok = False
        cpt["acceptees" if ok else "refusees"] += 1
        return st, txt
    FP.http = http
    return cpt


# ====================================================================================================================
# 4. MESURES ET DECISION
# ====================================================================================================================
def plat(listes):
    return [x for s in listes for x in s]


def ecarts(a, b):
    """(moyenne, maximum) de |a - b| sur deux jeux de sequences."""
    pa, pb = plat(a), plat(b)
    if len(pa) != len(pb) or not pa:
        raise ValueError("mesures de longueurs differentes (%d / %d)" % (len(pa), len(pb)))
    d = [abs(x - y) for x, y in zip(pa, pb)]
    return sum(d) / len(d), max(d)


def bruit_repetition(avant):
    return ecarts(avant[0], avant[1])[0] if len(avant) > 1 else 0.0


def est_revenu_a_la_base(avant, apres):
    """Les logprobs d'entree d'APRES coincident-ils avec ceux d'AVANT la poussee (a la repetition pres) ? Rend (bool, details)."""
    moy, mx = ecarts(avant[0], apres[0])
    bruit = bruit_repetition(avant)
    ok = moy <= 1e-3 + 3 * bruit and mx <= 0.05 + 10 * bruit
    return ok, {"ecart_moy_abs": moy, "ecart_max": mx, "bruit_repetition_moy_abs": bruit, "identique_a_avant": bool(ok)}


def accepte(m, verdict, verdict_dec, politique):
    """(garder ?, motif). PRIS -> oui. INCONCLUANT (l'effet vu par HF est invisible) -> seulement si la politique le tolere ET si le
    serveur n'a pas deraille (son effet reste du meme ordre). Tout le reste -> non. Un decodage incoherent -> non."""
    if verdict_dec and verdict_dec.startswith("DECODAGE INCOHERENT"):
        return False, verdict_dec
    if verdict.startswith("PRIS"):
        return True, verdict
    if verdict.startswith("INCONCLUANT"):
        sain = m["effet_serveur_moy_abs"] < max(0.05, 3.0 * m["effet_hf_moy_abs"])
        if politique == "garde" and sain:
            return True, "INCONCLUANT (effet HF invisible, serveur sain) : LoRA gardee sans preuve de prise. " + verdict
        return False, verdict + (" [serveur deraille ?]" if not sain else " [politique : retirer]")
    return False, verdict


def resume_accord(probe, avant, apres):
    """Accord absolu serveur / HF (en nats par jeton) : le serveur d'avant contre la base HF, celui d'apres contre HF avec LoRA."""
    lb, ll = plat([p["lp_base"] for p in probe]), plat([p["lp_lora"] for p in probe])
    sa, sp = plat(avant[0]), plat(apres[0])
    n = len(lb)
    if not (len(ll) == len(sa) == len(sp) == n):
        return {}
    return {"avant_vs_hf_base": sum(abs(x - y) for x, y in zip(sa, lb)) / n,
            "apres_vs_hf_lora": sum(abs(x - y) for x, y in zip(sp, ll)) / n,
            "apres_vs_hf_base": sum(abs(x - y) for x, y in zip(sp, lb)) / n}


# ====================================================================================================================
# 5. FUSION, POUSSEE, RETOUR ARRIERE
# ====================================================================================================================
def choisit_travail(demande, besoin_octets):
    cands = [demande] if demande else []
    cands += ["/tmp/sgl/overlay_lora", "/kaggle/temp/overlay_lora", "/kaggle/tmp/overlay_lora", "/kaggle/working/overlay_lora"]
    notes = []
    for c in cands:
        base = c
        while base and not os.path.isdir(base):
            nouveau = os.path.dirname(base)
            if nouveau == base:
                break
            base = nouveau
        try:
            libre = shutil.disk_usage(base).free
        except Exception:
            continue
        notes.append("%s : %.1f Go libres" % (c, libre / 1e9))
        if libre >= besoin_octets:
            return c, notes
    if demande:
        return demande, notes + ["aucun dossier avec assez de place : on essaie quand meme %s" % demande]
    return cands[0], notes


def avec_delai(f, delai):
    """Execute f() dans un fil demon. Rend (\"ok\", valeur) | (\"erreur\", exception) | (\"delai\", None). Sans effet de bord sur le
    serveur : reserve a la fusion (processeur seul)."""
    res = {}

    def cible():
        try:
            res["v"] = f()
            res["e"] = "ok"
        except BaseException as e:               # SystemExit compris : commande_merge refuse par SystemExit
            res["x"] = e
            res["e"] = "erreur"
    th = threading.Thread(target=cible, daemon=True)
    th.start()
    th.join(delai)
    if th.is_alive():
        return "delai", None
    return res["e"], (res["v"] if res["e"] == "ok" else res["x"])


def pousse(a, flux):
    # disable_draft_model=True : seul le modele cible est mis a jour, le brouillon MTP garde ses propres poids
    return FP.pousse(a.url, flux, a.chunk_mb, a.device, True, 1, None)


def retour_arriere(a, st, noms):
    """Repousse les poids de BASE (relus du checkpoint) pour les tenseurs de l'overlay. Rend (ok, message)."""
    t = time.time()
    try:
        stat = pousse(a, FP.tenseurs_base(a.model, noms))
        st.etape("retour_arriere", duree_s=round(time.time() - t, 1), tenseurs=stat.get("tenseurs"), cache_vide=stat.get("cache_vide"))
        return True, "poids de base repousses (%d tenseurs)" % stat.get("tenseurs", 0)
    except BaseException as e:
        st.etape("retour_arriere", duree_s=round(time.time() - t, 1), erreur="%s: %s" % (type(e).__name__, str(e)[:500]))
        return False, "%s: %s" % (type(e).__name__, str(e)[:300])


# ====================================================================================================================
# 6. LE DEROULEMENT
# ====================================================================================================================
def executer(a):
    """Rend le code de sortie (0 / 10 / 20). N'ecrit jamais d'exception vers l'appelant."""
    demande = {"lora": a.lora, "gain": a.gain, "arrondi": a.arrondi, "exclude": a.exclude, "url": a.url, "modele": a.model,
               "chunk_mb": a.chunk_mb, "device": a.device, "inconcluant": a.inconcluant, "sans_controle": bool(a.sans_controle),
               "probe_n": a.probe_n, "probe_len": a.probe_len}
    st = Statut(a.statut, demande)
    try:
        return _executer(a, st)
    except BaseException as e:
        log("EXCEPTION NON GEREE :\n" + traceback.format_exc())
        st.maj(erreur="%s: %s" % (type(e).__name__, str(e)[:500]), traceback=traceback.format_exc()[-3000:])
        return fin(st, 20 if st.d["etat_poids"] == "inconnu" else 10, "exception non geree : %s: %s" % (type(e).__name__, str(e)[:200]))


def fin(st, code, motif):
    st.maj(code_sortie=code, motif=motif, lora_appliquee=(code == 0), duree_totale_s=round(time.time() - T0, 1))
    if code == 0:
        log("=== LORA APPLIQUEE : %s" % motif)
    elif code == 10:
        log("=== LORA NON APPLIQUEE (poids de base) : %s" % motif)
    else:
        log("=== LORA NON APPLIQUEE, ETAT DU SERVEUR INCONNU (relance necessaire) : %s" % motif)
    return code


def _executer(a, st):
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    # ---- 0. entrees
    try:
        lora = resout_lora(a.lora)
        _, chemin_fp = charge_fusion_push(a.code, a.code_motif, pres_de=lora)
    except BaseException as e:
        return fin(st, 10, "entrees inutilisables : %s: %s" % (type(e).__name__, str(e)[:300]))
    log("LoRA : %s ; fusion_push : %s" % (lora, chemin_fp))
    st.maj(fichiers={"lora": lora, "fusion_push": chemin_fp, "taille_lora_mo": round(os.path.getsize(lora) / 1e6, 1)})
    try:
        import torch
        torch.set_num_threads(max(1, a.threads))
    except Exception:
        pass
    probe, gains_probe, ids_list = None, None, None
    if not a.sans_controle and a.probe != "none":
        chemin_probe = a.probe if a.probe not in ("", "auto") else os.path.join(os.path.dirname(lora), "probe_hf.json")
        if os.path.isfile(chemin_probe):
            try:
                probe, gains_probe = charge_sonde(chemin_probe, a.probe_n, a.probe_len, a.gain)
                ids_list = [p["ids"] for p in probe]
                st.maj(sonde={"fichier": chemin_probe, "sequences": len(probe), "jetons": sum(len(i) for i in ids_list),
                              "gains_dans_le_fichier": gains_probe, "gain_fusion": a.gain})
                log("sonde : %d sequences, %d jetons (gains du fichier %s, gain de fusion %g)" %
                    (len(probe), sum(len(i) for i in ids_list), gains_probe, a.gain))
            except BaseException as e:
                return fin(st, 10, "sonde illisible (%s: %s) : par prudence la LoRA n'est pas appliquee "
                                   "(--sans-controle pour la pousser sans preuve)" % (type(e).__name__, str(e)[:200]))
        else:
            log("ATTENTION : pas de probe_hf.json (%s) : la LoRA sera poussee SANS PREUVE DE PRISE" % chemin_probe)
            st.maj(sonde={"fichier": None, "note": "absente : poussee sans controle"})
    else:
        log("ATTENTION : controle desactive (--sans-controle / --probe none) : la LoRA sera poussee SANS PREUVE DE PRISE")
        st.maj(sonde={"fichier": None, "note": "controle desactive"})

    # le serialiseur de SGLang (import lourd, ~10 s) est charge ICI, pendant le chargement du serveur, pas au moment de pousser
    try:
        origine = FP.serialiseur()[1]
        st.maj(serialiseur=origine)
        if origine != "sglang":
            log("ATTENTION : sglang n'est pas importable dans ce Python : serialisation de SECOURS (ForkingPickler + base64), a verifier sur GPU")
    except BaseException as e:
        st.maj(serialiseur="erreur : %s: %s" % (type(e).__name__, str(e)[:200]))
        log("serialiseur indisponible : %s: %s" % (type(e).__name__, str(e)[:200]))

    # ---- 1. fusion (processeur, en parallele du chargement du serveur)
    travail, notes = choisit_travail(a.travail, 8e9)
    overlay = os.path.join(travail, "overlay")
    st.etape("fusion", dossier=overlay, disque=notes, debut_s=round(time.time() - T0, 1))
    log("fusion vers %s (%s)" % (overlay, "; ".join(notes)))
    t = time.time()
    ns = argparse.Namespace(model=a.model, lora=lora, out=overlay, round=a.arrondi, gain=a.gain, exclude=a.exclude or None, seed=0,
                            shard_gb=a.shard_gb)
    etat_f, val = avec_delai(lambda: FP.commande_merge(ns), a.delai_fusion)
    if etat_f != "ok":
        motif = ("fusion trop longue (> %d s)" % a.delai_fusion) if etat_f == "delai" else \
            "fusion en echec : %s: %s" % (type(val).__name__, str(val)[:300])
        st.etape("fusion", duree_s=round(time.time() - t, 1), echec=motif)
        return fin(st, 10, motif)
    rap = {}
    try:
        rap = json.load(open(os.path.join(overlay, "merge_report.json"), encoding="utf-8"))
        if a.rapport_fusion:
            shutil.copyfile(os.path.join(overlay, "merge_report.json"), a.rapport_fusion)
    except Exception as e:
        log("rapport de fusion illisible : %s" % e)
    info = rap.get("info", {})
    st.etape("fusion", duree_s=round(time.time() - t, 1), tenseurs=info.get("n_tenseurs"), octets=info.get("octets"),
             scaling=info.get("scaling"), resume=rap.get("resume"), tenseurs_rho_sous_02pct=len(rap.get("tenseurs_rho_sous_0.2pct", [])))
    noms = list(json.load(open(os.path.join(overlay, "overlay.index.json"), encoding="utf-8"))["weight_map"])

    # ---- 2. attente du serveur
    t = time.time()
    log("attente du serveur %s (au plus %d s)" % (a.url, a.delai_serveur))
    ok, msg = attend_serveur(a.url, a.delai_serveur, a.pid_serveur)
    st.etape("attente_serveur", duree_s=round(time.time() - t, 1), ok=ok, message=msg)
    if not ok:
        return fin(st, 10, "serveur indisponible : " + msg)
    log(msg)
    st.etape("serveur_pret", a_s=round(time.time() - T0, 1))

    # ---- 3. mesures AVANT
    avant, dec_avant, prompts_dec, spec_avant = None, None, [], None
    gpu = {"avant": instantane_gpu()}
    if probe is not None:
        t = time.time()
        try:
            avant = FP.logprobs_serveur(a.url, ids_list, 2)
            if a.n_decode:
                prompts_dec = [p["ids"][: a.prompt_len_decode] for p in probe[: a.n_decode]]
                dec_avant = FP.coherence_decodage(a.url, prompts_dec, a.n_new_decode)
            spec_avant = mesure_spec(a, probe) if a.n_spec else None
            st.etape("mesures_avant", duree_s=round(time.time() - t, 1), bruit_repetition_moy_abs=bruit_repetition(avant),
                     decodage=dec_avant, acceptation_mtp=spec_avant)
        except BaseException as e:
            motif = "mesures de reference impossibles sur le serveur (%s: %s) : par prudence la LoRA n'est pas appliquee " \
                    "(--sans-controle pour la pousser sans preuve)" % (type(e).__name__, str(e)[:300])
            st.etape("mesures_avant", duree_s=round(time.time() - t, 1), echec=motif)
            return fin(st, 10 if serveur_repond(a.url) else 20, motif)

    # ---- 4. poussee
    cpt = installe_compteur_http()
    st.maj(etat_poids="inconnu")                  # pessimiste des le premier octet envoye
    t = time.time()
    st.etape("poussee", debut_s=round(time.time() - T0, 1))
    erreur_poussee = None
    echant = EchantillonGPU()
    try:
        with echant:
            stat = pousse(a, FP.tenseurs_overlay(overlay))
        st.etape("poussee", duree_s=round(time.time() - t, 1), tenseurs=stat.get("tenseurs"), octets=stat.get("octets"),
                 morceaux=stat.get("morceaux"), cache_vide=stat.get("cache_vide"), mises_a_jour=dict(cpt))
    except BaseException as e:
        erreur_poussee = "%s: %s" % (type(e).__name__, str(e)[:500])
        st.etape("poussee", duree_s=round(time.time() - t, 1), echec=erreur_poussee, mises_a_jour=dict(cpt))
        log("POUSSEE EN ECHEC : %s" % erreur_poussee)
    gpu["apres_poussee"] = instantane_gpu()
    gpu["pendant_poussee"] = echant.resume()
    st.maj(gpu=gpu)
    if gpu["pendant_poussee"]:
        log("GPU pendant la poussee : memoire libre minimale %d Mo sur %d Mo" % (gpu["pendant_poussee"]["libre_min_mo"], gpu["pendant_poussee"]["total_mo"]))

    garder, motif_decision, m, v, vd, dec_apres, apres = False, "", None, None, None, None, None
    if erreur_poussee is None:
        if probe is None:
            garder, motif_decision = True, "poussee acceptee par le serveur ; AUCUNE preuve de prise (pas de sonde / controle coupe)"
        else:
            # ---- 5. mesures APRES et verdict
            t = time.time()
            try:
                apres = FP.logprobs_serveur(a.url, ids_list, 1)
                dec_apres = FP.coherence_decodage(a.url, prompts_dec, a.n_new_decode) if a.n_decode else None
                m = FP.metriques_logprobs(probe, avant, apres)
                v = FP.verdict_prise(m)
                vd = FP.verdict_decodage(dec_avant, dec_apres, m["effet_hf_moy_abs"]) if a.n_decode else None
                garder, motif_decision = accepte(m, v, vd, a.inconcluant)
                accord = resume_accord(probe, avant, apres)
                st.etape("controle", duree_s=round(time.time() - t, 1), trois_voies=m, verdict=v, accord_absolu=accord,
                         decodage={"avant": dec_avant, "apres": dec_apres, "verdict": vd}, gardee=garder, motif=motif_decision)
                log("VERDICT trois voies : %s" % v)
                log("VERDICT decodage : %s" % vd)
                log("accord serveur/HF (nats par jeton) : %s ; cosinus %.3f, pente %.3f, effet HF %.4f, effet serveur %.4f" %
                    (json.dumps({k: round(x, 4) for k, x in accord.items()}), m["cosinus"], m["pente"], m["effet_hf_moy_abs"],
                     m["effet_serveur_moy_abs"]))
                if m["base_hf_vs_serveur_moy_abs"] > 0.3:
                    log("ATTENTION : la base HF et la base du serveur different de %.3f nat par jeton (meme modele ? meme sonde ?)" %
                        m["base_hf_vs_serveur_moy_abs"])
            except BaseException as e:
                garder, motif_decision = False, "controle impossible apres la poussee : %s: %s" % (type(e).__name__, str(e)[:300])
                st.etape("controle", duree_s=round(time.time() - t, 1), echec=motif_decision)
                log(motif_decision)

    if garder:
        st.maj(etat_poids="lora")
        if probe is not None and a.n_spec:
            spec_apres = mesure_spec(a, probe)
            rel, jugement = compare_spec(spec_avant, spec_apres)
            st.etape("acceptation_mtp", avant=spec_avant, apres=spec_apres, variation_relative=rel, jugement=jugement)
            log("ACCEPTATION MTP : avant %s ; apres %s ; variation %s : %s" % (
                (spec_avant or {}).get("longueur_acceptation"), (spec_apres or {}).get("longueur_acceptation"), rel, jugement))
        attend_final(a, st)
        return fin(st, 0, motif_decision)

    # ---- 6. la LoRA n'est PAS gardee : retour aux poids de base, prouve si possible
    raison = erreur_poussee or motif_decision or "non gardee"
    log("LA LORA N'EST PAS GARDEE : %s" % raison[:400])
    return reviens_a_la_base(a, st, noms, cpt, probe, ids_list, avant, raison, poussee_ok=(erreur_poussee is None))


def mesure_spec(a, probe):
    """Debit et longueur d'acceptation du brouillon MTP (fusion_push.banc_spec) sur quelques prompts de la sonde. INFORMATION SEULE :
    le brouillon garde ses poids (disable_draft_model), donc une LoRA qui change assez la loi du modele cible fait baisser
    l'acceptation. Ne leve jamais."""
    try:
        prompts = [p["ids"][: a.spec_prompt_len] for p in probe[: a.n_spec]]
        return FP.banc_spec(a.url, prompts, a.spec_max_new, 0.6)
    except BaseException as e:
        return {"erreur": "%s: %s" % (type(e).__name__, str(e)[:200])}


def compare_spec(avant, apres):
    """Variation relative de la longueur d'acceptation (None si non mesurable) et un jugement a seuil ecrit a l'avance (-8 %)."""
    try:
        la, lb = avant.get("longueur_acceptation"), apres.get("longueur_acceptation")
        if not la or not lb:
            return None, "non mesurable"
        rel = lb / la - 1
        return round(rel, 4), ("OK (baisse < 8 %)" if rel > -0.08 else "BAISSE > 8 % : le brouillon MTP decroche (fusionner moins fort ou distiller le brouillon)")
    except Exception:
        return None, "non mesurable"


def attend_final(a, st):
    """Dernier /flush_cache (le cache contient les sequences de la sonde) ; ne bloque pas plus de 30 s."""
    try:
        ok, msg = FP.attend_repos_et_vide(a.url, delai=30)
        st.etape("vidange_finale", ok=ok, message=msg)
    except BaseException as e:
        st.etape("vidange_finale", ok=False, message="%s: %s" % (type(e).__name__, str(e)[:200]))


def reviens_a_la_base(a, st, noms, cpt, probe, ids_list, avant, raison, poussee_ok):
    """La LoRA n'est pas gardee. Remet (et PROUVE, si une sonde existe) les poids de base. Codes : 10 base, 20 relance necessaire."""
    if not serveur_repond(a.url):
        st.maj(etat_poids="inconnu")
        return fin(st, 20, "le serveur ne repond plus (%s)" % raison[:200])
    if cpt["envoyees"] == 0:
        st.maj(etat_poids="base")
        attend_final(a, st)
        return fin(st, 10, "rien n'a ete envoye au serveur : poids de base intacts (%s)" % raison[:300])
    # la poussee a echoue en route : a-t-elle laisse des traces ? (lire des logprobs ne modifie rien)
    if not poussee_ok and probe is not None and avant is not None:
        try:
            maintenant = FP.logprobs_serveur(a.url, ids_list, 1)
            ok, det = est_revenu_a_la_base(avant, maintenant)
            st.etape("etat_apres_echec", **det)
            if ok:
                st.maj(etat_poids="base")
                attend_final(a, st)
                return fin(st, 10, "le serveur est reste en poids de base (logprobs identiques a ceux d'avant) : %s" % raison[:300])
        except BaseException as e:
            log("mesure d'etat apres echec impossible : %s: %s" % (type(e).__name__, str(e)[:200]))
    ok_rb, msg_rb = retour_arriere(a, st, noms)
    if not ok_rb:
        if cpt["acceptees"] == 0:
            # le serveur n'a jamais accepte aucune mise a jour (ni la LoRA ni la base) : rien n'a pu etre ecrit
            st.maj(etat_poids="base")
            return fin(st, 10, "le serveur refuse toute mise a jour de poids, donc rien n'a ete ecrit (probable) : %s | retour : %s" %
                       (raison[:200], msg_rb[:200]))
        st.maj(etat_poids="inconnu")
        return fin(st, 20, "retour arriere en echec apres des mises a jour acceptees : %s | %s" % (raison[:200], msg_rb[:200]))
    if probe is not None and avant is not None:
        try:
            apres_rb = FP.logprobs_serveur(a.url, ids_list, 1)
            ok, det = est_revenu_a_la_base(avant, apres_rb)
            st.etape("verif_retour_arriere", **det)
            if not ok:
                st.maj(etat_poids="inconnu")
                return fin(st, 20, "apres le retour arriere les logprobs ne coincident pas avec ceux d'avant (%s)" % json.dumps(det))
            log("retour arriere PROUVE : %s" % json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in det.items()}))
        except BaseException as e:
            st.maj(etat_poids="inconnu")
            return fin(st, 20, "retour arriere non verifiable : %s: %s" % (type(e).__name__, str(e)[:200]))
    st.maj(etat_poids="base")
    attend_final(a, st)
    return fin(st, 10, "poids de base restaures%s : %s" %
               ("" if probe is not None else " (non verifie : pas de sonde)", raison[:300]))


# ====================================================================================================================
# 7. LIGNE DE COMMANDE
# ====================================================================================================================
def construit_parseur():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="fusion, attente du serveur, poussee, controle, retour arriere si besoin")
    r.add_argument("--model", required=True, help="dossier du checkpoint de BASE (celui que le serveur a charge)")
    r.add_argument("--lora", required=True, help="lora_retenue.safetensors, motif glob ou dossier")
    r.add_argument("--url", default="http://127.0.0.1:8100", help="URL INTERNE du serveur SGLang")
    r.add_argument("--statut", default="lora_statut.json")
    r.add_argument("--code", default=None, help="dossier contenant fusion_push.py")
    r.add_argument("--code-motif", dest="code_motif", default=None, help="motif glob de fusion_push.py (ex. /kaggle/input/**/fusion_push.py)")
    r.add_argument("--gain", type=float, default=1.0)
    r.add_argument("--arrondi", choices=["rn", "sr"], default="rn")
    r.add_argument("--exclude", default="", help="regex de modules a ne pas fusionner (ex. shared_expert)")
    r.add_argument("--travail", default="", help="dossier de l'overlay (defaut : /tmp/sgl/overlay_lora si la place suffit)")
    r.add_argument("--shard-gb", dest="shard_gb", type=float, default=4.0)
    r.add_argument("--rapport-fusion", dest="rapport_fusion", default="", help="copie de merge_report.json")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--chunk-mb", dest="chunk_mb", type=float, default=128)
    r.add_argument("--threads", type=int, default=4, help="fils du calcul de fusion (le serveur charge en meme temps)")
    r.add_argument("--probe", default="auto", help="probe_hf.json (auto : a cote du fichier LoRA ; none : pas de controle)")
    r.add_argument("--probe-n", dest="probe_n", type=int, default=4)
    r.add_argument("--probe-len", dest="probe_len", type=int, default=512)
    r.add_argument("--n-decode", dest="n_decode", type=int, default=2)
    r.add_argument("--n-new-decode", dest="n_new_decode", type=int, default=32)
    r.add_argument("--prompt-len-decode", dest="prompt_len_decode", type=int, default=256)
    r.add_argument("--n-spec", dest="n_spec", type=int, default=4,
                   help="prompts du banc d'acceptation MTP avant / apres (information seule ; 0 : pas de mesure)")
    r.add_argument("--spec-max-new", dest="spec_max_new", type=int, default=160)
    r.add_argument("--spec-prompt-len", dest="spec_prompt_len", type=int, default=256)
    r.add_argument("--sans-controle", dest="sans_controle", action="store_true", help="pousser la LoRA sans mesure ni preuve")
    r.add_argument("--inconcluant", choices=["garde", "retire"], default="garde",
                   help="verdict INCONCLUANT (effet HF < 0,01 nat/jeton) : garder la LoRA (si le serveur est sain) ou la retirer")
    r.add_argument("--delai-serveur", dest="delai_serveur", type=int, default=3000)
    r.add_argument("--delai-fusion", dest="delai_fusion", type=int, default=1500)
    r.add_argument("--pid-serveur", dest="pid_serveur", type=int, default=0)
    return ap


def main():
    a = construit_parseur().parse_args()
    code = 20
    try:
        code = executer(a)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    log("LORA_FIN %d" % code)    # le superviseur du notebook s'en sert : il ne laisse pas un processus qui ne sort pas retenir la porte
    sys.stdout.flush()
    os._exit(code)           # un fil de fusion abandonne ne doit pas retenir le processus


if __name__ == "__main__":
    main()
