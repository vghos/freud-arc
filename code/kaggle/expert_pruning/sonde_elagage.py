#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sonde_elagage.py : ORCHESTRATION de la sonde GPU de l'elagage d'experts, en UNE session Kaggle (stdlib seule).

Le notebook (genere par genere_sonde.py) prepare le moteur et lance le 1er serveur EXACTEMENT comme nos notebooks de jeu (le code
vient du modele CELLULE_SERVEUR de kaggle/jeu_v5/genere.py, memes drapeaux, meme drafter, meme venv). Ce module prend la suite :

  phase 1  "base"  : serveur SANS plan (celui du notebook) -> logprobs x2 (base.json, base_bis.json = plancher de bruit) + debit /
                     acceptation MTP -> arret propre ;
  phase 2  "K384"  : meme serveur AVEC FREUD_ELAGAGE_PLAN=plan K384 et PYTHONPATH du patch (pour ce seul processus) -> confirme que
                     l'elagage a bien agi (lignes [elagage] du journal) -> memes mesures (1 passe) -> compare -> arret ;
  phase 3  "K448"  : seulement si K384 est DEGRADE / TROP DEGRADE (et confirme) et s'il reste du temps.

Garanties : duree dure LIMITE_S (100 min par defaut) ; chaque etape a son delai ; aucune etape ne leve vers le notebook ; le resume
(resume.json + RESUME.txt) est reecrit apres chaque etape, et par un chien de garde a LIMITE_S - 150 s qui coupe aussi les serveurs.
Tout ecrit sous <travail>/ (par defaut /kaggle/working/elagage) : serveur_<phase>.log, <phase>.json, compare_<phase>.json/.txt,
debit_<phase>_*.json, sonde.log, resume.json, RESUME.txt.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifie_elagage as ve  # noqa: E402

LIMITE_S = 6000  # 100 min : duree dure de la session
MARGE_FIN_S = 240  # reserve pour conclure : on n'entame rien qui ne tienne pas avant LIMITE_S - MARGE_FIN_S
GARDE_AVANT_LIMITE_S = 150  # le chien de garde coupe tout a LIMITE_S - 150 s
ATTENTE_PRET_MAX_S = 3000  # 50 min (26/10 : 2 100 s ne suffisaient pas sans prechauffe ; la session dure 130 min)
CHARGE_DEFAUT_S = 900  # estimation d'un chargement tant qu'on n'en a pas mesure un
PASSE_MAX_S = 480  # une passe de logprobs
MESURE_MIN_S = 600  # ce qu'il faut au moins apres un chargement pour qu'une phase serve a quelque chose
ARRET_S = 120  # arret propre du serveur + attente de la memoire GPU
SEQUENCES_DEBIT = (("seq", 1, 4, 0.0), ("c8", 8, 8, 0.6))  # (suffixe, concurrence, prompts, temperature)
VERSION_SGLANG_ANALYSEE = "0.5.19+gd00d88efc8d6"


def _lire_json(chemin):
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _fin_texte(chemin, n=6000):
    try:
        with open(chemin, "r", encoding="utf-8", errors="replace") as f:
            return f.read()[-n:]
    except OSError:
        return ""


def _nombre(x, motif="%.3f"):
    """Un nombre pour RESUME.txt : n/d si absent, formate sinon (jamais 1.3999999999999997)."""
    return "n/d" if x is None else motif % x if isinstance(x, (int, float)) else str(x)


def _trio(trio, motif="%.2f", unite=""):
    """[avant, apres, ecart] -> 'avant -> apres (ecart)'."""
    if not trio or trio[0] is None or trio[1] is None:
        return "n/d"
    return "%s -> %s%s%s" % (motif % trio[0], motif % trio[1], unite, "" if trio[2] is None else " (%s)" % (("%+" + motif[1:]) % trio[2]))


def _lire_texte(chemin):
    try:
        with open(chemin, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


class Sonde(object):
    def __init__(self, travail, jeu_dir, debut=None, limite_s=LIMITE_S, port=8000, python=None, k_principal=384, k_secours=448,
                 marge_fin_s=MARGE_FIN_S, passe_max_s=PASSE_MAX_S, attente_pret_max_s=ATTENTE_PRET_MAX_S, pas_s=5.0,
                 garde_avant_limite_s=GARDE_AVANT_LIMITE_S, mesure_min_s=MESURE_MIN_S, arret_s=ARRET_S):
        self.travail = travail
        self.jeu_dir = jeu_dir
        self.patch = os.path.join(travail, "patch")
        self.t0 = debut or time.time()
        self.limite_s = limite_s
        self.url = "http://127.0.0.1:%d" % port
        self.python = python or sys.executable
        self.k_principal, self.k_secours = k_principal, k_secours
        self.marge_fin_s, self.passe_max_s, self.attente_pret_max_s = marge_fin_s, passe_max_s, attente_pret_max_s
        self.pas_s, self.garde_avant_limite_s, self.mesure_min_s, self.arret_s = pas_s, garde_avant_limite_s, mesure_min_s, arret_s
        self.arret = threading.Event()
        self.serveurs = []
        self.enfants = []
        self.n_ref = None  # nombre de sequences de la 1re passe de la base : le meme partout ensuite
        self.t_passe = None  # duree de cette passe
        self.charge_ref_s = None  # temps de chargement mesure en phase 1
        self.resume = {"version": 1, "debut_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(self.t0)), "limite_s": limite_s,
                       "etat": "demarre", "sequences": None, "setup": {}, "phases": {}, "comparaisons": {}, "memoire_kv": {},
                       "erreurs": [], "verdict_global": None, "interrompu": None}
        os.makedirs(self.travail, exist_ok=True)

    # ------------------------------------------------------------------------------------------------------------------
    # temps, journal, resume
    # ------------------------------------------------------------------------------------------------------------------
    def ecoule(self):
        return time.time() - self.t0

    def reste(self):
        return self.limite_s - self.ecoule()

    def peut(self, duree_s):
        """Reste-t-il assez de temps pour `duree_s` secondes d'ouvrage, en gardant la marge de fin ?"""
        return self.reste() - self.marge_fin_s >= duree_s

    def log(self, *textes):
        ligne = "[sonde %5.0f s] %s" % (self.ecoule(), " ".join(str(t) for t in textes))
        print(ligne, flush=True)
        try:
            with open(os.path.join(self.travail, "sonde.log"), "a", encoding="utf-8") as f:
                f.write(ligne + "\n")
        except OSError:
            pass

    def erreur(self, texte):
        self.resume["erreurs"].append("[%5.0f s] %s" % (self.ecoule(), str(texte)[:1500]))
        self.log("ERREUR :", str(texte)[:600])
        self.ecrire_resume()

    def ecrire_resume(self):
        self.resume["duree_s"] = round(self.ecoule(), 1)
        try:
            ve.ecrire_json(os.path.join(self.travail, "resume.json"), self.resume)
        except Exception as e:  # le resume ne doit jamais faire echouer la sonde
            print("[sonde] resume illisible :", e, flush=True)

    # ------------------------------------------------------------------------------------------------------------------
    # preparation
    # ------------------------------------------------------------------------------------------------------------------
    def preparer(self):
        """Copie le jeu de donnees (patch, plans, outils) sous <travail>/patch, assemble les sequences, note l'environnement."""
        try:
            if os.path.abspath(self.jeu_dir) != os.path.abspath(self.patch):
                shutil.copytree(self.jeu_dir, self.patch, dirs_exist_ok=True)
        except Exception as e:
            self.erreur("copie du jeu de donnees : %s" % e)
        try:
            self.resume["sequences"] = self.preparer_sequences()
        except Exception as e:
            self.erreur("sequences : %s" % e)
        self.resume["setup"]["python_notebook"] = sys.version.split()[0]
        self.resume["setup"]["parametres"] = {"k_principal": self.k_principal, "k_secours": self.k_secours, "limite_s": self.limite_s,
                                              "marge_fin_s": self.marge_fin_s, "passe_max_s": self.passe_max_s,
                                              "attente_pret_max_s": self.attente_pret_max_s, "mesure_min_s": self.mesure_min_s}
        self.resume["setup"]["manifeste"] = _lire_json(os.path.join(self.patch, "MANIFESTE.json"))
        self.resume["setup"]["gpu"] = self.gpu_info()
        self.ecrire_resume()
        self.log("preparation faite ; sequences :", json.dumps((self.resume["sequences"] or {}).get("par_groupe")))

    def preparer_sequences(self):
        """sequences.json = probe_hf.json (avec ses logprobs HF) puis sequences_eval.json (contextes hors calibration)."""
        seqs = []
        probe = _lire_json(os.path.join(self.patch, "probe_hf.json")) or []
        for i, p in enumerate(probe):
            # informatif : les 2 048 premiers jetons de contextes d'entrainement (debut commun) ; lus par la calibration du plan, donc
            # ni dans le verdict ni dans les ecarts d'ensemble ; ils servent de reference HF (lp_base) et sont rapportes a part
            seqs.append({"ids": p["ids"], "groupe": "probe_hf", "id": "probe_hf/%d" % i, "lp_base": p.get("lp_base"), "informatif": True})
        ev = _lire_json(os.path.join(self.patch, "sequences_eval.json")) or []
        if isinstance(ev, dict):
            ev = ev.get("sequences", [])
        seqs.extend(ev)
        if not seqs:
            raise RuntimeError("aucune sequence : ni probe_hf.json ni sequences_eval.json dans %s" % self.patch)
        ve.ecrire_json(os.path.join(self.travail, "sequences.json"), seqs)
        par = {}
        for s in seqs:
            g = s.get("groupe") or "defaut"
            d = par.setdefault(g, {"n": 0, "jetons": 0, "longueur_min": None, "longueur_max": None})
            n = len(s["ids"])
            d["n"] += 1
            d["jetons"] += n
            d["longueur_min"] = n if d["longueur_min"] is None else min(d["longueur_min"], n)
            d["longueur_max"] = n if d["longueur_max"] is None else max(d["longueur_max"], n)
        info = {"n": len(seqs), "jetons": sum(len(s["ids"]) for s in seqs), "par_groupe": par,
                "note": None if len(ev) else "pas de sequences_eval.json : on n'a que probe_hf (peu de sequences, courtes)"}
        return info

    def gpu_info(self):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
            return (r.stdout or r.stderr).strip()[:300]
        except Exception as e:
            return "nvidia-smi indisponible : %s" % type(e).__name__

    def attente_max_base(self):
        """Delai maximum d'attente du 1er serveur (celui du notebook) : assez court pour laisser la place a la 2e phase."""
        return int(min(self.attente_pret_max_s, max(300, self.reste() - self.marge_fin_s - 2 * 600)))

    # ------------------------------------------------------------------------------------------------------------------
    # chien de garde
    # ------------------------------------------------------------------------------------------------------------------
    def demarrer_garde(self):
        def veille():
            delai = self.limite_s - self.garde_avant_limite_s - self.ecoule()
            if not self.arret.wait(max(delai, 0)):
                self.interrompre("limite de temps de %d s" % self.limite_s)

        threading.Thread(target=veille, name="sonde-garde", daemon=True).start()

    def interrompre(self, raison):
        """Coupe tout (clients puis serveurs), note la raison, ecrit le resume ; le fil principal se deroule ensuite de lui-meme."""
        self.resume["interrompu"] = raison
        self.arret.set()
        self.log("INTERRUPTION :", raison)
        self.ecrire_resume()  # d'abord ce qu'on a : si l'arret des processus traine, le resume existe deja
        for p in list(self.enfants):
            self._tuer(p, 2)
        for p in list(self.serveurs):
            self._tuer(p, 10)
        self.ecrire_resume()

    # ------------------------------------------------------------------------------------------------------------------
    # processus
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _tuer(proc, delai):
        """Arrete un processus lance en session propre (tout le groupe), poliment puis de force. Ne leve jamais."""
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                t = time.time()
                while proc.poll() is None and time.time() - t < delai:
                    time.sleep(0.2)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=15)
                except Exception:
                    pass
            # les enfants du groupe peuvent survivre au chef : un dernier coup de SIGKILL sur le groupe
            try:
                os.killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except Exception:
                pass
        except Exception:
            pass

    def gpu_libre(self, max_s=90):
        """Attend que la memoire de la carte revienne sous 3 000 Mio ; sans nvidia-smi on n'attend pas."""
        t = time.time()
        while time.time() - t < max_s:
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=15)
                if r.returncode != 0 or int(r.stdout.split()[0]) < 3000:
                    return True
            except Exception:
                return True
            time.sleep(min(3, max_s))
        return False

    def tuer_residus(self, marqueurs=("sgl/venv", "sglang::"), racine_proc="/proc"):
        """Tue les processus du moteur restes apres l'arret (Linux : /proc). Renvoie le nombre de processus tues.
        « sgl/venv » : le python du venv du moteur ; « sglang:: » : le titre que setproctitle donne aux processus de SGLang
        (sglang::scheduler_TP0...), qui remplace leur ligne de commande."""
        n = 0
        if not os.path.isdir(racine_proc):
            return n
        if isinstance(marqueurs, str):
            marqueurs = (marqueurs,)
        moi = os.getpid()
        for d in glob.glob(os.path.join(racine_proc, "[0-9]*")):
            try:
                pid = int(os.path.basename(d))
                if pid == moi:
                    continue
                with open(d + "/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
                if any(m in cmd for m in marqueurs):
                    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                    n += 1
            except Exception:
                continue
        return n

    def arreter(self, proc):
        """Arret propre d'un serveur : SIGTERM au groupe, SIGKILL si besoin, memoire GPU liberee, residus tues."""
        if proc is None:
            return
        self.log("arret du serveur (pid %s)" % getattr(proc, "pid", "?"))
        self._tuer(proc, 30)
        libre = self.gpu_libre(self.arret_s - 30)
        if not libre:
            n = self.tuer_residus()
            self.log("memoire GPU non revenue : %d processus residuels tues" % n)
            libre = self.gpu_libre(30)
        if proc in self.serveurs:
            self.serveurs.remove(proc)
        self.log("serveur arrete ; memoire GPU liberee :", libre)

    def arreter_tout(self):
        for p in list(self.serveurs):
            self._tuer(p, 10)
        self.serveurs = []

    def port_occupe(self):
        try:
            urllib.request.urlopen(self.url + "/health", timeout=3).read()
            return True
        except Exception:
            return False

    def lancer_serveur(self, ctx, nom, extra_env):
        """Relance le MEME serveur (memes args, meme env du notebook) avec des variables d'environnement en plus."""
        if self.port_occupe():  # un serveur precedent repond encore : il fausserait l'attente et les mesures
            self.log("le port repond encore avant la relance : on tue les residus du moteur")
            self.tuer_residus()
            time.sleep(min(5, self.pas_s))
        journal = os.path.join(self.travail, "serveur_%s.log" % nom)
        env = dict(ctx["env"])
        extra = dict(extra_env)
        if extra.get("PYTHONPATH") and env.get("PYTHONPATH"):  # le dossier du patch passe devant, l'existant reste derriere
            extra["PYTHONPATH"] = extra["PYTHONPATH"] + os.pathsep + env["PYTHONPATH"]
        env.update(extra)
        with open(journal, "w") as f:
            proc = subprocess.Popen([str(a) for a in ctx["args"]], env=env, stdout=f, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.serveurs.append(proc)
        pre = ctx.get("prechauffe")
        if pre:
            try:
                pre()
            except Exception as e:
                self.log("prechauffe non relancee :", e)
        return proc, journal

    def attendre_pret(self, proc, delai_s):
        """(pret, secondes, raison). Rend la main des que le serveur repond, meurt, ou que le delai / l'arret est atteint."""
        t = time.time()
        while time.time() - t < delai_s and not self.arret.is_set():
            if proc.poll() is not None:
                return False, time.time() - t, "processus termine (code %s)" % proc.returncode
            try:
                urllib.request.urlopen(self.url + "/health", timeout=5).read()
                return True, time.time() - t, "ok"
            except Exception:
                pass
            self.arret.wait(self.pas_s)
        return False, time.time() - t, "arret demande" if self.arret.is_set() else "delai de %d s depasse" % delai_s

    def cli(self, args, timeout, nom_log):
        """Lance verifie_elagage.py (copie du jeu de donnees) comme un humain le ferait ; rend le code, ne leve jamais."""
        cmd = [self.python, os.path.join(self.patch, "verifie_elagage.py")] + [str(a) for a in args]
        self.log("commande :", " ".join(cmd[1:]))
        try:
            with open(os.path.join(self.travail, nom_log), "w", encoding="utf-8") as f:
                p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=self.travail, start_new_session=True)
                self.enfants.append(p)
                try:
                    return p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.erreur("delai de %d s depasse pour : %s" % (timeout, " ".join(cmd[2:5])))
                    self._tuer(p, 5)
                    return -9
                finally:
                    if p in self.enfants:
                        self.enfants.remove(p)
        except Exception as e:
            self.erreur("commande impossible (%s) : %s" % (" ".join(cmd[2:4]), e))
            return -1

    # ------------------------------------------------------------------------------------------------------------------
    # mesures d'une phase
    # ------------------------------------------------------------------------------------------------------------------
    def budget_passe(self):
        """Secondes accordees a une passe de logprobs : bornees par PASSE_MAX_S, par la passe de reference et par le temps qui reste."""
        b = self.passe_max_s
        if self.t_passe:
            b = min(b, 1.5 * self.t_passe + 120)
        return int(max(30, min(b, self.reste() - self.marge_fin_s - 400)))

    def mesurer(self, nom, proc, passes):
        ph = self.resume["phases"][nom]
        seq = os.path.join(self.travail, "sequences.json")
        t_mesure = time.time()
        for k in range(passes):
            if self.arret.is_set() or proc.poll() is not None or not self.peut(120):
                ph.setdefault("avertissements", []).append("passe %d non faite (arret, serveur mort ou temps)" % k)
                break
            sortie = os.path.join(self.travail, nom + ("" if k == 0 else "_bis") + ".json")
            budget = self.budget_passe()
            cmd = ["logprobs", "--url", self.url, "--sequences", seq, "--out", sortie, "--top1", "--budget_s", budget,
                   "--timeout", 420]
            if k == 0:
                cmd += ["--warmup", 1]
            if self.n_ref:
                cmd += ["--max_seq", self.n_ref]
            t = time.time()
            rc = self.cli(cmd, budget + 600, "%s_logprobs%d.log" % (nom, k))
            res = _lire_json(sortie) or {}
            ph.setdefault("logprobs", []).append({
                "fichier": os.path.basename(sortie), "code": rc, "n_sequences": res.get("n_sequences"), "complete": res.get("complete"),
                "duree_s": round(time.time() - t, 1), "top1": res.get("top1"), "erreurs": (res.get("erreurs") or [])[:3]})
            if nom == "base" and k == 0 and res.get("n_sequences"):
                self.n_ref = res["n_sequences"]
                self.t_passe = time.time() - t
                (self.resume["sequences"] or {})["n_utilisees"] = self.n_ref
            self.ecrire_resume()
        groupes = self.groupes_debit()
        for suffixe, conc, n, temp in SEQUENCES_DEBIT:
            if self.arret.is_set() or proc.poll() is not None or not self.peut(200):
                break
            sortie = os.path.join(self.travail, "debit_%s_%s.json" % (nom, suffixe))
            cmd = ["debit", "--url", self.url, "--sequences", seq, "--out", sortie, "--n", n, "--max_new", 256,
                   "--temperature", temp, "--concurrence", conc, "--timeout", 300] + (["--groupes", groupes] if groupes else [])
            self.cli(cmd, 480, "%s_debit_%s.log" % (nom, suffixe))
            d = _lire_json(sortie) or {}
            ph.setdefault("debit", {})[suffixe] = {c: d.get(c) for c in (
                "requetes", "demandees", "concurrence", "temperature", "jetons_generes", "secondes", "jetons_par_s",
                "longueur_acceptation", "taux_acceptation", "verifications", "erreurs")}
            self.ecrire_resume()
        ph["mesure_s"] = round(time.time() - t_mesure, 1)

    def groupes_debit(self):
        """Les prompts de debit viennent de vrais contextes (avec n_prompt) plutot que de la sonde HF coupee a 2 000 jetons."""
        par = ((self.resume.get("sequences") or {}).get("par_groupe") or {})
        return ",".join(g for g in par if g != "probe_hf")

    def extraire(self, nom, journal):
        """Chiffres du journal du serveur ET de son API (/server_info : redondance si une phrase de journal a change)."""
        ph = self.resume["phases"][nom]
        ph["journal"] = os.path.basename(journal) if journal else None
        ph["journal_extrait"] = ve.extraire_journal(_lire_texte(journal)) if journal else None
        try:
            ph["etat_serveur"] = ve.etat_serveur(self.url, 20)
        except Exception as e:  # etat_serveur ne leve pas ; ceinture et bretelles
            ph["etat_serveur"] = {"erreur": "%s: %s" % (type(e).__name__, str(e)[:200])}
        self.ecrire_resume()

    # ------------------------------------------------------------------------------------------------------------------
    # comparaisons
    # ------------------------------------------------------------------------------------------------------------------
    def comparer_a_la_base(self, nom):
        base = _lire_json(os.path.join(self.travail, "base.json"))
        bis = _lire_json(os.path.join(self.travail, "base_bis.json"))
        x = _lire_json(os.path.join(self.travail, nom + ".json"))
        if not base or not x or not base.get("sequences") or not x.get("sequences"):
            self.resume["comparaisons"][nom] = {"verdict": "NON MESURABLE", "raison": "logprobs de la base ou de %s absents" % nom}
            return
        try:
            m = ve.comparer(base, x, bis if bis and bis.get("sequences") else None)
        except ValueError as e:
            self.resume["comparaisons"][nom] = {"verdict": "NON MESURABLE", "raison": str(e)}
            return
        ve.ecrire_json(os.path.join(self.travail, "compare_%s.json" % nom), m)
        with open(os.path.join(self.travail, "compare_%s.txt" % nom), "w", encoding="utf-8") as f:
            f.write(ve.texte_comparaison(m) + "\n")
        c = m.get("cible") or {}
        self.resume["comparaisons"][nom] = {
            "verdict": m["verdict"], "verdict_tout": m["verdict_tout"], "verdict_cible": m["verdict_cible"],
            "n_sequences": m["n_sequences_comparees"], "n_sequences_verdict": m["n_sequences"],
            "n_sequences_informatives": m["n_sequences_informatives"], "n_jetons": m["n_jetons"],
            "delta_nll": m["delta_nll"], "delta_nll_sem": m["delta_nll_sem_sequences"],
            "delta_nll_cible": c.get("delta_nll"), "delta_nll_cible_sem": c.get("delta_nll_sem_sequences"),
            "accord_top1": m["accord_top1"], "bruit_repetition_moy_abs": m["bruit_repetition_moy_abs"],
            "bruit_delta_nll": m["bruit_delta_nll"], "hf": m["hf"],
            "par_groupe": {g: {"delta_nll": d["tout"]["delta_nll"] if d["tout"] else None,
                               "delta_nll_sem": d["tout"]["delta_nll_sem_sequences"] if d["tout"] else None,
                               "delta_nll_cible": d["cible"]["delta_nll"] if d["cible"] else None,
                               "accord_top1": d["tout"]["accord_top1"] if d["tout"] else None,
                               "n_sequences": d["tout"]["n_sequences"] if d["tout"] else 0}
                           for g, d in m["par_groupe"].items()}}
        self.log("COMPARAISON", nom, ":", m["verdict"], "| ecart de NLL %+.4f" % m["delta_nll"])

    def comparer_memoire(self, nom):
        """Ecarts base -> phase elaguee : journaux (memoire des poids, jetons KV, acceptation) et API (poids, KV, capacite)."""
        pb, pn = self.resume["phases"].get("base") or {}, self.resume["phases"].get(nom) or {}
        res = {}
        a, b = pb.get("journal_extrait"), pn.get("journal_extrait")
        if a and b:
            res.update(ve.comparer_journaux(a, b))
        ea, eb = pb.get("etat_serveur"), pn.get("etat_serveur")
        if ea and eb and "erreur" not in ea and "erreur" not in eb:
            res["api"] = ve.comparer_etats(ea, eb)
        if res:
            self.resume["memoire_kv"][nom] = res

    # ------------------------------------------------------------------------------------------------------------------
    # phases
    # ------------------------------------------------------------------------------------------------------------------
    def phase_base(self, ctx):
        ph = self.resume["phases"].setdefault("base", {})
        ph.update(demarre=True, pret=bool(ctx.get("pret")), charge_s=ctx.get("charge_s"), plan=None)
        srv = ctx.get("serveur")
        if srv is not None and srv not in self.serveurs:
            self.serveurs.append(srv)
        journal = ctx.get("journal")
        if ctx.get("charge_s"):
            self.charge_ref_s = float(ctx["charge_s"])
        try:
            if not ctx.get("pret"):
                ph["echec"] = "serveur de base non pret" + (" (%s)" % ctx["echec_setup"][-300:] if ctx.get("echec_setup") else "")
                ph["journal_fin"] = _fin_texte(journal) if journal else ""
                self.erreur(ph["echec"])
                return False
            self.mesurer("base", srv, passes=2)
            self.extraire("base", journal)
            ph["ok"] = True
            return True
        except Exception:
            self.erreur("phase base : " + traceback.format_exc())
            return False
        finally:
            self.arreter(srv)
            self.ecrire_resume()

    def besoin_phase_s(self):
        charge = self.charge_ref_s or CHARGE_DEFAUT_S
        return 1.2 * charge + self.mesure_min_s + self.arret_s + self.marge_fin_s

    def phase_elague(self, ctx, k):
        nom = "K%d" % k
        ph = self.resume["phases"].setdefault(nom, {"k": k})
        plan = os.path.join(self.patch, "plan_elagage_K%d.json" % k)
        if not ctx.get("args") or not ctx.get("env"):
            ph["saute"] = "pas de commande de serveur (l'installation du moteur a echoue)"
            self.erreur(nom + " : " + ph["saute"])
            return False
        if not os.path.isfile(plan):
            ph["saute"] = "plan absent : %s" % plan
            self.erreur(ph["saute"])
            return False
        if not self.peut(self.besoin_phase_s() - self.marge_fin_s):
            ph["saute"] = "pas assez de temps (reste %.0f s, il en faut ~%.0f)" % (self.reste(), self.besoin_phase_s())
            self.log(nom, ":", ph["saute"])
            self.ecrire_resume()
            return False
        ph.update(demarre=True, plan=os.path.basename(plan))
        proc = None
        try:
            proc, journal = self.lancer_serveur(ctx, nom, {"PYTHONPATH": self.patch, "FREUD_ELAGAGE_PLAN": plan})
            delai = int(min(self.attente_pret_max_s, 1.6 * (self.charge_ref_s or CHARGE_DEFAUT_S) + 300,
                            self.reste() - self.marge_fin_s - self.mesure_min_s - self.arret_s))
            self.log(nom, ": serveur lance, attente d'au plus %d s" % delai)
            pret, secs, raison = self.attendre_pret(proc, max(delai, 5))
            ph.update(pret=pret, charge_s=round(secs, 1), journal=os.path.basename(journal))
            texte = _lire_texte(journal)
            ph["elagage"] = self.elagage_confirme(texte, k)
            ph["elagage_confirme"] = ph["elagage"]["config"] and ph["elagage"]["flux"]
            if not pret:
                ph["echec"] = "serveur %s non pret : %s" % (nom, raison)
                ph["journal_fin"] = texte[-6000:]
                ph["journal_extrait"] = ve.extraire_journal(texte)
                self.erreur(ph["echec"])
                return False
            if not ph["elagage_confirme"]:
                ph["echec"] = "L'ELAGAGE N'A PAS AGI (lignes [elagage] absentes du journal : sitecustomize non charge ?) : les mesures seraient celles de la base"
                ph["journal_extrait"] = ve.extraire_journal(texte)
                self.erreur(ph["echec"])
                return False
            self.mesurer(nom, proc, passes=1)
            self.extraire(nom, journal)
            self.comparer_a_la_base(nom)
            self.comparer_memoire(nom)
            ph["ok"] = True
            return True
        except Exception:
            self.erreur("phase %s : %s" % (nom, traceback.format_exc()))
            return False
        finally:
            self.arreter(proc)
            self.ecrire_resume()

    @staticmethod
    def elagage_confirme(texte, k):
        lignes = [l.strip() for l in texte.splitlines() if l.startswith("[elagage]")]
        return {"config": any("num_experts 512 -> %d" % k in l for l in lignes),
                "flux": any(l.startswith("[elagage] flux elague") for l in lignes),
                "erreurs": [l for l in lignes if "ERREUR" in l][:3], "lignes": lignes[:10]}

    def doit_lancer_secours(self):
        nom = "K%d" % self.k_principal
        c = self.resume["comparaisons"].get(nom)
        ph = self.resume["phases"].get(nom) or {}
        return bool(c and ve.est_degrade(c.get("verdict")) and ph.get("elagage_confirme"))

    # ------------------------------------------------------------------------------------------------------------------
    # deroulement complet
    # ------------------------------------------------------------------------------------------------------------------
    def executer(self, ctx):
        """Les trois phases a la suite. Ne leve jamais ; le resume dit ce qui a ete fait."""
        try:
            self.resume["etat"] = "en cours"
            if ctx.get("roues"):
                roues = sorted(glob.glob(os.path.join(ctx["roues"], "wheels", "sglang-*.whl")))
                self.resume["setup"]["roue_sglang"] = os.path.basename(roues[0]) if roues else None
                if roues and VERSION_SGLANG_ANALYSEE not in roues[0]:
                    self.erreur("ATTENTION : roue %s, le patch a ete ecrit pour sglang %s" % (os.path.basename(roues[0]), VERSION_SGLANG_ANALYSEE))
            base_ok = self.phase_base(ctx)
            if self.arret.is_set():
                return
            if not base_ok:
                self.log("la base n'a pas pu etre mesuree : on tente tout de meme la phase elaguee si le temps le permet")
            ok = self.phase_elague(ctx, self.k_principal)
            if not self.arret.is_set() and ok and self.doit_lancer_secours():
                self.log("K%d degrade : on mesure K%d" % (self.k_principal, self.k_secours))
                self.phase_elague(ctx, self.k_secours)
            elif ok:
                self.resume["phases"].setdefault("K%d" % self.k_secours, {"k": self.k_secours})["saute"] = \
                    "inutile : K%d n'est pas degrade" % self.k_principal
        except Exception:
            self.erreur("deroulement : " + traceback.format_exc())

    def conclure(self):
        """Verdict global, RESUME.txt, resume.json ; arrete tout serveur encore vivant."""
        try:
            self.arreter_tout()
            self.resume["etat"] = "interrompu" if self.resume.get("interrompu") else "termine"
            self.resume["verdict_global"] = self.verdict_global()
            texte = self.texte_resume()
            with open(os.path.join(self.travail, "RESUME.txt"), "w", encoding="utf-8") as f:
                f.write(texte + "\n")
            self.log("RESUME ecrit")
            print(texte, flush=True)
        except Exception:
            self.erreur("conclusion : " + traceback.format_exc())
        finally:
            self.arret.set()  # libere le chien de garde
            self.ecrire_resume()

    def verdict_global(self):
        parts = []
        for k in (self.k_principal, self.k_secours):
            nom = "K%d" % k
            c = self.resume["comparaisons"].get(nom)
            ph = self.resume["phases"].get(nom) or {}
            if c:
                parts.append("%s : %s (ecart de NLL %s)" % (nom, c["verdict"], "n/d" if c.get("delta_nll") is None else "%+.4f" % c["delta_nll"]))
            elif ph.get("echec"):
                parts.append("%s : ECHEC (%s)" % (nom, ph["echec"][:160]))
            elif ph.get("saute"):
                parts.append("%s : non mesure (%s)" % (nom, ph["saute"]))
        if not parts:
            return "INCOMPLET : aucune phase elaguee mesuree"
        return " ; ".join(parts)

    def texte_resume(self):
        r = self.resume
        out = ["== SONDE ELAGAGE : %s apres %.0f s (limite %d s) ==" % (r["etat"], self.ecoule(), self.limite_s)]
        s = r.get("sequences") or {}
        if s:
            out.append("sequences : %s (utilisees : %s) ; groupes : %s" % (
                s.get("n"), s.get("n_utilisees"), {g: d["n"] for g, d in (s.get("par_groupe") or {}).items()}))
        for nom in ("base", "K%d" % self.k_principal, "K%d" % self.k_secours):
            ph = r["phases"].get(nom)
            if not ph:
                continue
            if ph.get("saute") and not ph.get("demarre"):
                out.append("%-5s non fait : %s" % (nom, ph["saute"]))
                continue
            etat = "ok" if ph.get("ok") else ("ECHEC : %s" % ph["echec"][:140]) if ph.get("echec") else ("non fait : %s" % ph["saute"]) if ph.get("saute") else "?"
            j = ph.get("journal_extrait") or {}
            out.append("%-5s %s | charge %s s | mem poids %s GB | KV %s jetons | accept. MTP %s" % (
                nom, etat, _nombre(ph.get("charge_s"), "%.0f"), _nombre(j.get("mem_usage_gb"), "%.2f"),
                _nombre(j.get("kv_tokens") or j.get("max_total_num_tokens"), "%.0f"), _nombre(j.get("accept_len_moy"))))
            e = ph.get("etat_serveur")
            if e and "erreur" not in e:
                m = e.get("memory_usage") or {}
                out.append("      API : poids %s GB, KV %s GB (%s jetons), acceptation cumulee %s" % (
                    m.get("weight"), m.get("kvcache"), m.get("token_capacity"), e.get("avg_spec_accept_length")))
            elif e:
                out.append("      API : indisponible (%s)" % str(e.get("erreur"))[:120])
            for suffixe, d in (ph.get("debit") or {}).items():
                out.append("      debit %-3s : %s jetons/s, longueur d'acceptation %s (%s/%s requetes)" % (
                    suffixe, d.get("jetons_par_s"), d.get("longueur_acceptation"), d.get("requetes"), d.get("demandees")))
        def f(x, motif="%+.4f"):
            return "n/d" if x is None else motif % x

        for nom, c in r["comparaisons"].items():
            out.append("%s vs base : %s ; ecart de NLL %s (jetons de sortie : %s) ; top-1 %s ; bruit de la base %s" % (
                nom, c.get("verdict"), f(c.get("delta_nll")), f(c.get("delta_nll_cible")), f(c.get("accord_top1"), "%.3f"),
                f(c.get("bruit_repetition_moy_abs"), "%.4f")))
            for g, d in (c.get("par_groupe") or {}).items():
                out.append("      %-18s : ecart %s +/- %s (jetons de sortie : %s) ; top-1 %s ; %s seq.%s" % (
                    g, f(d.get("delta_nll")), f(d.get("delta_nll_sem"), "%.4f"), f(d.get("delta_nll_cible")),
                    f(d.get("accord_top1"), "%.3f"), d.get("n_sequences"), " (informatif, hors verdict)" if g == "probe_hf" else ""))
            if c.get("hf"):
                h = c["hf"]
                out.append("      contre HF (sonde, %d jetons) : NLL HF %.4f ; serveur de base %.4f -> %s %.4f ; |ecart| moyen par jeton %.3f -> %.3f" % (
                    h["n_jetons"], h["nll_hf"], h["nll_avant"], nom, h["nll_apres"], h["ecart_abs_avant_vs_hf"], h["ecart_abs_apres_vs_hf"]))
        for nom, m in r["memoire_kv"].items():
            if "mem_usage_gb" in m:  # [base, elague, ecart]
                out.append("%s vs base (journal) : memoire des poids %s ; jetons KV %s ; acceptation %s ; charge des poids %s" % (
                    nom, _trio(m["mem_usage_gb"], "%.2f", " GB"), _trio(m["kv_tokens"], "%.0f"), _trio(m["accept_len_moy"], "%.3f"),
                    _trio(m["charge_poids_s"], "%.0f", " s")))
            if m.get("api"):
                a = m["api"]
                out.append("%s vs base (API) : poids %s ; cache KV %s ; capacite en jetons %s ; acceptation cumulee %s" % (
                    nom, _trio(a["weight"], "%.2f", " GB"), _trio(a["kvcache"], "%.2f", " GB"), _trio(a["token_capacity"], "%.0f"),
                    _trio(a["avg_spec_accept_length"], "%.3f")))
        out.append("VERDICT GLOBAL : %s" % r["verdict_global"])
        if r["erreurs"]:
            out.append("erreurs (%d), premieres : %s" % (len(r["erreurs"]), " | ".join(e[:200] for e in r["erreurs"][:3])))
        return "\n".join(out)

    def echec_setup(self, trace):
        """Appele par le notebook quand sa cellule du serveur a leve : on le note et la suite constate pret=False."""
        self.resume["setup"]["echec"] = trace[-3000:]
        self.erreur("echec de la cellule du serveur : " + trace[-800:])
