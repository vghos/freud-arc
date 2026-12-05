#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_sonde.py : repetition SUR CPU de la sonde GPU de l'elagage (verifie_elagage etendu, sonde_elagage, genere_sonde).

  python -m unittest -v test_sonde        # depuis kaggle/elagage ; ~1 a 3 min (des sous-processus Python et un faux serveur)

Le faux serveur SGLang (faux_sglang.py) rejoue ce que la sonde lit : /health, /generate (logprobs d'entree + top-1, generation avec
spec_verify_ct), journal au format de SGLang 0.5.19 et lignes [elagage]. Les scenarios deroulent la VRAIE orchestration (processus
serveur reels, commandes verifie_elagage reelles, arret, relance, chien de garde) : seul le moteur est faux.
Les tests qui lisent les donnees du depot (generateur, notebook de bout en bout) sont sautes si elles manquent.
"""
import contextlib
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
RACINE = os.path.dirname(os.path.dirname(ICI))

import faux_sglang as faux  # noqa: E402
import genere_sonde as gs  # noqa: E402
import sonde_elagage as se  # noqa: E402
import verifie_elagage as ve  # noqa: E402

DONNEES = os.path.join(RACINE, "data", "lora", "donnees_lora_v2")
RUN_V6 = os.path.join(RACINE, "resultats_kaggle", "entrainement_lora_v6", "run")
PROBE, STATS = os.path.join(RUN_V6, "probe_hf.json"), os.path.join(RUN_V6, "stats_experts.json")
CONFIG_MODELE = os.path.join(RACINE, "data", "lora", "tokenizer_qwen38", "config.json")
REP_PAR3L = os.path.join(RACINE, "kaggle", "soumission_v5", "rep-par3l")
DONNEES_DISPONIBLES = all(os.path.isfile(p) for p in (
    os.path.join(DONNEES, "eval_texte.jsonl"), os.path.join(DONNEES, "eval_petit_texte.jsonl"),
    os.path.join(DONNEES, "train_texte.jsonl"), os.path.join(DONNEES, "train.jsonl"), os.path.join(DONNEES, "eval_petit.jsonl"),
    PROBE, STATS, CONFIG_MODELE))
# les 10 jeux et les 34 parties que la calibration v6 a lus (retrouves a l'unite pres, et verifies a part par un autre script)
JEUX_VUS_V6 = ["ar25", "r11l", "re86", "s5i5", "sb26", "sc25", "su15", "tn36", "tr87", "tu93"]


# Extrait VERBATIM d'un journal de serveur reel (Kaggle, 24/10, resultats_kaggle/par_24/par2/serveur.log, memes drapeaux que la sonde) :
# c'est le format que verifie_elagage.extraire_journal doit lire sur le GPU. La ligne du KV du brouillon MTP n'a pas d'etiquette.
JOURNAL_REEL_24_10 = "\n".join([
    "[2026-10-24 01:31:35] Load weight end. elapsed=2543.55 s, type=Qwen4ExpForConditionalGeneration, quant=auto-round, bits=4, "
    "avail mem=24.32 GB, mem usage=69.85 GB.",
    "[2026-10-24 01:32:23] Load weight end. elapsed=46.37 s, type=Qwen4ExpForCausalLMMTP, quant=compressed-tensors, avail mem=20.53 GB, "
    "mem usage=3.79 GB.",
    "[2026-10-24 01:32:23] Mamba Cache is allocated (gdn_mtp_cache_mode=none). max_mamba_cache_size: 110, conv_state size: 0.23GB, "
    "ssm_state size: 5.85GB intermediate_ssm_state_cache size: 0.00GB intermediate_conv_window_cache size: 0.09GB ",
    "[2026-10-24 01:32:25] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 803264, K size: 4.60 GB, V size: 4.60 GB",
    "[2026-10-24 01:32:25] Memory pool end. avail mem=4.60 GB",
    "[2026-10-24 01:32:25] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 803264, K size: 0.38 GB, V size: 0.38 GB",
    "[2026-10-24 01:32:25] Memory pool end. avail mem=3.76 GB",
    "[2026-10-24 01:34:52] Capture target verify CUDA graph end. elapsed=146.10 s, mem usage=0.71 GB, avail mem=4.64 GB.",
    "[2026-10-24 01:35:16] max_total_num_tokens=803264, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=20, "
    "context_len=139264, available_gpu_mem=3.85 GB",
    "[2026-10-24 01:35:42] Decode batch, #running-req: 20, #full token: 40768, full token usage: 0.05, mamba num: 76, mamba usage: 0.69, "
    "accept len: 2.92, accept rate: 0.64, cuda graph: True, gen throughput (token/s): 79.62, #queue-req: 0",
    "[2026-10-24 01:35:44] Decode batch, #running-req: 20, #full token: 49664, full token usage: 0.06, mamba num: 80, mamba usage: 0.73, "
    "accept len: 2.73, accept rate: 0.58, cuda graph: True, gen throughput (token/s): 885.87, #queue-req: 0",
])


def port_libre():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def ecrire_jeu_factice(dest, n_eval=6, longueur=60):
    """Un jeu de donnees minuscule au meme format que celui du generateur (2 sequences HF, 6 contextes en 2 groupes)."""
    os.makedirs(dest, exist_ok=True)
    for nom in ("verifie_elagage.py", "sonde_elagage.py"):
        shutil.copy(os.path.join(ICI, nom), dest)
    rnd = random.Random(0)
    probe = [{"ids": [rnd.randrange(1000) for _ in range(50)], "lp_base": [-1.0 - rnd.random() for _ in range(49)],
              "lp_lora": [], "gain": 1.0} for _ in range(2)]
    ev = []
    for i in range(n_eval):
        ev.append({"ids": [rnd.randrange(1000) for _ in range(longueur)], "groupe": "eval_hors_calib" if i % 3 else "jeux_inedits",
                   "id": "e%d" % i, "n_prompt": 40, "positions_cible": list(range(40, longueur))})
    with open(os.path.join(dest, "probe_hf.json"), "w") as f:
        json.dump(probe, f)
    with open(os.path.join(dest, "sequences_eval.json"), "w") as f:
        json.dump(ev, f)
    for k in (384, 448):
        with open(os.path.join(dest, "plan_elagage_K%d.json" % k), "w") as f:
            json.dump({"version": 1}, f)  # le faux serveur ne lit que le nom ; le vrai patch lit tout (voir test_elagage.py)


def lire(chemin):
    with open(chemin, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.processus = []
        self.addCleanup(self.tuer_processus)

    def tuer_processus(self):
        for p in self.processus:
            if p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=10)
                except Exception:
                    pass

    def chemin(self, *p):
        return os.path.join(self.tmp, *p)

    def faux_serveur_thread(self, **env):
        srv, url = faux.FauxSGLang(faux.reglages_depuis_env(env), sortie=lambda *a: None).lancer_thread()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return url


# ---------------------------------------------------------------------------------------------------------------------
# verifie_elagage etendu
# ---------------------------------------------------------------------------------------------------------------------
class TestVerifieEtendu(Base):
    def setUp(self):
        super().setUp()
        ecrire_jeu_factice(self.chemin("jeu"))
        self.sonde = se.Sonde(self.chemin("travail"), self.chemin("jeu"), limite_s=600)
        with contextlib.redirect_stdout(io.StringIO()):
            self.sonde.preparer()
        self.seq = self.chemin("travail", "sequences.json")

    def logprobs(self, url, sortie, *plus):
        with contextlib.redirect_stderr(io.StringIO()):
            rc = ve.main(["logprobs", "--url", url, "--sequences", self.seq, "--out", sortie, "--top1"] + list(plus))
        with open(sortie) as f:
            return rc, json.load(f)

    def test_sequences_assemblees_et_chargees(self):
        info = self.sonde.resume["sequences"]
        self.assertEqual((info["n"], {g: d["n"] for g, d in info["par_groupe"].items()}),
                         (8, {"probe_hf": 2, "eval_hors_calib": 4, "jeux_inedits": 2}))
        seqs = ve.charger_sequences(self.seq)
        self.assertEqual([s["groupe"] for s in seqs[:3]], ["probe_hf", "probe_hf", "jeux_inedits"])
        self.assertEqual(len(seqs[0]["ref_lp"]), 49)
        self.assertIsNone(seqs[0]["positions_cible"])
        self.assertEqual(seqs[2]["positions_cible"], list(range(40, 60)))
        self.assertEqual(len(ve.charger_sequences(self.seq, max_seq=3)), 3)
        self.assertEqual(max(len(s["ids"]) for s in ve.charger_sequences(self.seq, max_len=30)), 30)
        self.assertTrue(all(p < 30 for s in ve.charger_sequences(self.seq, max_len=30) for p in (s["positions_cible"] or [])))
        # la sonde HF est informative (debut commun de contextes vus par la calibration) ; les contextes de jeu ne le sont pas
        self.assertEqual([s["informatif"] for s in seqs], [True, True] + [False] * 6)

    def test_sequences_informatives_hors_verdict(self):
        def resultat(lps, informatifs=(), ref=None):
            seqs = []
            for i, lp in enumerate(lps):
                e = {"i": i, "n": len(lp) + 1, "lp": lp, "top1": None, "groupe": "probe_hf" if i in informatifs else "jeu", "id": "s%d" % i}
                if i in informatifs:
                    e["informatif"] = True
                    if ref:
                        e["ref_lp"] = ref
                seqs.append(e)
            return {"empreinte": "x", "sequences": seqs}

        base = [-1.0] * 10
        avant = resultat([base, base, base], informatifs=(0,), ref=[-1.2] * 10)
        apres = resultat([[-2.0] * 10, [-1.01] * 10, [-1.03] * 10], informatifs=(0,))  # la sonde perd 1 nat, les 2 contextes 0,01 et 0,03
        m = ve.comparer(avant, apres)
        self.assertAlmostEqual(m["delta_nll"], 0.02)  # la sequence informative ne pese pas
        self.assertEqual((m["n_sequences"], m["n_sequences_comparees"], m["n_sequences_informatives"]), (2, 3, 1))
        self.assertEqual(m["n_jetons"], 20)
        self.assertEqual(m["verdict"], "BON")
        self.assertAlmostEqual(m["par_groupe"]["probe_hf"]["tout"]["delta_nll"], 1.0)  # mais elle reste visible dans son groupe
        self.assertEqual(m["hf"]["n_jetons"], 10)  # et dans la comparaison a HF
        self.assertIn("1 sequence(s) informative(s) hors verdict", ve.texte_comparaison(m))
        # si TOUTES les sequences sont informatives, on les compte (sinon rien ne permettrait de conclure)
        tout = ve.comparer(resultat([base], informatifs=(0,)), resultat([[-1.5] * 10], informatifs=(0,)))
        self.assertAlmostEqual(tout["delta_nll"], 0.5)
        self.assertEqual((tout["n_sequences"], tout["n_sequences_informatives"], tout["verdict"]), (1, 0, "TROP DEGRADE"))
        # le drapeau voyage : fichier de sequences -> client -> fichier de logprobs
        url = self.faux_serveur_thread()
        _, b = self.logprobs(url, self.chemin("inf.json"), "--max_seq", "4")
        self.assertEqual([bool(s.get("informatif")) for s in b["sequences"]], [True, True, False, False])

    def test_logprobs_puis_comparaison_complete(self):
        base = self.faux_serveur_thread()
        elague = self.faux_serveur_thread(FREUD_ELAGAGE_PLAN="/x/plan_elagage_K384.json", FAUX_DEGRADE="384:0.05")
        rc, b = self.logprobs(base, self.chemin("base.json"), "--warmup", "1")
        _, bis = self.logprobs(base, self.chemin("base_bis.json"))
        rc2, e = self.logprobs(elague, self.chemin("K384.json"))
        self.assertEqual((rc, rc2, b["n_sequences"], b["complete"], b["top1"]), (0, 0, 8, True, True))
        self.assertEqual([s["i"] for s in b["sequences"]], list(range(8)))
        m = ve.comparer(b, e, bis)
        self.assertAlmostEqual(m["delta_nll"], 0.05, delta=0.002)
        self.assertAlmostEqual(m["cible"]["delta_nll"], 0.05, delta=0.002)
        self.assertEqual(m["verdict"], "ACCEPTABLE")  # 0.05 <= 0.08
        self.assertAlmostEqual(m["accord_top1"], 0.8, delta=0.08)
        self.assertLess(m["bruit_repetition_moy_abs"], 0.001)  # deux passes de la reference : presque identiques
        self.assertEqual(sorted(m["par_groupe"]), ["eval_hors_calib", "jeux_inedits", "probe_hf"])
        self.assertIsNone(m["par_groupe"]["probe_hf"]["cible"])  # la sonde HF n'a pas de positions de sortie
        self.assertIsNotNone(m["par_groupe"]["jeux_inedits"]["cible"])
        self.assertEqual(m["hf"]["n_jetons"], 2 * 49)  # seules les deux sequences de la sonde HF ont une reference
        texte = ve.texte_comparaison(m)
        for morceau in ("jetons de SORTIE", "groupe jeux_inedits", "reference HF", "plancher de bruit", "VERDICT : ACCEPTABLE"):
            self.assertIn(morceau, texte)
        # la comparaison de la base avec elle-meme est parfaite
        self.assertEqual(ve.comparer(b, b)["verdict"], "BON")

    def test_budget_partiel_alignement_et_reprise(self):
        lent = self.faux_serveur_thread(FAUX_LATENCE_S="0.1")
        rc, court = self.logprobs(lent, self.chemin("c.json"), "--max_seq", "3")
        self.assertEqual(rc, 0)
        self.assertEqual((court["n_sequences"], court["n_demandees"], court["complete"]), (3, 3, True))
        # un budget plus court qu'une requete : une sequence passe (le controle precede chaque lancement), le reste est note
        rc, un = self.logprobs(lent, self.chemin("u.json"), "--budget_s", "0.02")
        self.assertEqual(un["n_sequences"], 1)
        self.assertFalse(un["complete"])
        self.assertIn("budget", " ".join(un["erreurs"]))
        # la comparaison ne retient que les sequences communes, alignees par leur place
        complet = self.logprobs(lent, self.chemin("f.json"))[1]
        m = ve.comparer(complet, un)
        self.assertEqual(m["n_sequences_comparees"], 1)
        self.assertEqual(ve.comparer(complet, court)["n_sequences_comparees"], 3)

    def test_top1_refuse_par_le_serveur(self):
        url = self.faux_serveur_thread(FAUX_REFUSE_TOP1="1")
        rc, res = self.logprobs(url, self.chemin("t.json"))
        self.assertEqual((rc, res["n_sequences"], res["top1"]), (0, 8, False))
        self.assertIn("top-1 abandonne", " ".join(res["erreurs"]))
        self.assertTrue(all(s["top1"] is None for s in res["sequences"]))
        self.assertIsNone(ve.comparer(res, res)["accord_top1"])

    def test_serveur_mort_en_cours_de_route(self):
        url = self.faux_serveur_thread()
        srv_url = url.replace("127.0.0.1:%s" % url.rsplit(":", 1)[1], "127.0.0.1:1")  # port ferme : connexion refusee
        with contextlib.redirect_stderr(io.StringIO()):
            rc = ve.main(["logprobs", "--url", srv_url, "--sequences", self.seq, "--out", self.chemin("m.json"),
                          "--timeout", "5", "--warmup", "0"])
        with open(self.chemin("m.json")) as f:
            res = json.load(f)
        self.assertEqual((rc, res["n_sequences"]), (3, 0))
        self.assertGreaterEqual(len(res["erreurs"]), 2)  # arret apres deux echecs de suite

    def test_debit_et_filtre_de_groupes(self):
        url = self.faux_serveur_thread()
        for conc in (1, 4):
            sortie = self.chemin("d%d.json" % conc)
            with contextlib.redirect_stderr(io.StringIO()):
                rc = ve.main(["debit", "--url", url, "--sequences", self.seq, "--out", sortie, "--n", "4", "--max_new", "30",
                              "--concurrence", str(conc), "--groupes", "eval_hors_calib,jeux_inedits"])
            with open(sortie) as f:
                d = json.load(f)
            self.assertEqual((rc, d["requetes"], d["demandees"], d["concurrence"]), (0, 4, 4, conc))
            self.assertAlmostEqual(d["longueur_acceptation"], 3.0, delta=0.1)
            self.assertAlmostEqual(d["taux_acceptation"], 2.0 / 3.0, delta=0.03)  # (L - 1) / 3 brouillons proposes par verification
            self.assertTrue(all(r["prompt"] == 40 for r in d["par_requete"]))  # n_prompt des contextes, pas la sonde HF
            self.assertEqual(d["jetons_generes"], 4 * 30)
        # un filtre sans correspondance retombe sur toutes les sequences
        with contextlib.redirect_stderr(io.StringIO()):
            ve.main(["debit", "--url", url, "--sequences", self.seq, "--out", self.chemin("d3.json"), "--n", "1", "--max_new", "5",
                     "--groupes", "inconnu"])
        with open(self.chemin("d3.json")) as f:
            self.assertEqual(json.load(f)["requetes"], 1)

    def test_extraction_du_journal(self):
        base = ve.extraire_journal("\n".join(faux.lignes_demarrage(faux.reglages_depuis_env({}))))
        k384 = ve.extraire_journal("\n".join(faux.lignes_demarrage(faux.reglages_depuis_env(
            {"FREUD_ELAGAGE_PLAN": "/x/plan_elagage_K384.json"})) + ["Decode batch. #running-req: 2, accept len: 2.5, "
                                                                     "gen throughput (token/s): 123.4,"]))
        self.assertEqual(base["mem_usage_gb"], 69.85)
        self.assertAlmostEqual(k384["mem_usage_gb"], 69.85 - 14.6)
        self.assertEqual(base["kv_tokens"], 803264)
        self.assertEqual(k384["kv_tokens"], 803264 + 128 * 8800)
        self.assertEqual(base["kv_tokens_brouillon"], 803264 // 2)  # la ligne "Draft KV Cache" n'est pas prise pour la cible
        self.assertEqual(len(base["mem_usage_gb_liste"]), 2)  # cible puis brouillon
        self.assertEqual(base["max_total_num_tokens"], 803264)
        self.assertEqual(k384["accept_len_moy"], 2.5)
        self.assertEqual(k384["gen_throughput_moy"], 123.4)
        self.assertEqual(base["elagage"], [])
        self.assertEqual(len(k384["elagage"]), 3)
        e = ve.comparer_journaux(base, k384)
        self.assertAlmostEqual(e["mem_usage_gb"][2], -14.6)
        self.assertEqual(e["kv_tokens"][2], 128 * 8800)
        self.assertIsNone(e["accept_len_moy"][2])  # absent de la base
        vide = ve.extraire_journal("rien")
        self.assertTrue(all(vide[c] is None for c in ("mem_usage_gb", "kv_tokens", "max_total_num_tokens", "accept_len_moy")))
        alerte = ve.extraire_journal("[elagage] ERREUR dans le crochet de x : ErreurElagage: y\nTraceback (most recent call last):")
        self.assertEqual(len(alerte["alertes"]), 2)

    def test_extraction_sur_un_journal_reel(self):
        d = ve.extraire_journal(JOURNAL_REEL_24_10)
        self.assertEqual((d["mem_usage_gb"], d["charge_poids_s"], d["avail_mem_apres_poids_gb"]), (69.85, 2543.55, 24.32))
        self.assertEqual(d["mem_usage_gb_liste"], [69.85, 3.79])  # cible puis brouillon ; la ligne des graphes CUDA n'en fait pas partie
        self.assertEqual((d["kv_tokens"], d["kv_k_gb"], d["kv_v_gb"]), (803264, 4.6, 4.6))
        self.assertEqual(d["kv_tokens_brouillon"], 803264)  # 2e ligne "KV Cache is allocated", sans etiquette
        self.assertEqual((d["max_total_num_tokens"], d["avail_mem_pool_gb"]), (803264, 4.6))
        self.assertAlmostEqual(d["accept_len_moy"], (2.92 + 2.73) / 2)
        self.assertAlmostEqual(d["gen_throughput_moy"], (79.62 + 885.87) / 2)
        self.assertEqual((d["accept_len_n"], d["elagage"], d["alertes"]), (2, [], []))

    def test_etat_du_moteur_par_l_api(self):
        url = self.faux_serveur_thread()
        elague = self.faux_serveur_thread(FREUD_ELAGAGE_PLAN="/x/plan_elagage_K384.json")
        e0 = ve.etat_serveur(url, 5)
        self.assertEqual((e0["chemin"], e0["memory_usage"]["weight"], e0["memory_usage"]["token_capacity"], e0["max_total_num_tokens"]),
                         ("/server_info", 69.85, 803264, 803264))
        self.assertEqual(e0["memory_usage"]["graph"], {"decode": 1.2, "draft": 0.4})
        self.assertNotIn("avg_spec_accept_length", e0)  # aucune verification MTP avant la 1re generation (comme dans SGLang)
        ve.debit(url, [[1, 2, 3]], max_new=30)
        ve.debit(elague, [[1, 2, 3]], max_new=30)
        base, el = ve.etat_serveur(url, 5), ve.etat_serveur(elague, 5)
        self.assertAlmostEqual(base["avg_spec_accept_length"], 3.0)
        e = ve.comparer_etats(base, el)
        self.assertAlmostEqual(e["weight"][2], -14.6)
        self.assertEqual(e["token_capacity"][2], 128 * 8800)
        self.assertAlmostEqual(e["avg_spec_accept_length"][2], -0.08, delta=0.001)  # 3,0 - 8 x 0,01
        # ligne de commande : ecrit l'etat, rend 0 ; sans API rend 3
        sortie = self.chemin("etat.json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ve.main(["etat", "--url", url, "--out", sortie]), 0)
        with open(sortie) as f:
            self.assertEqual(json.load(f)["memory_usage"]["weight"], 69.85)

    def test_etat_du_moteur_sans_api_ou_ancien_nom(self):
        sans = self.faux_serveur_thread(FAUX_SANS_API="1")
        ancien = self.faux_serveur_thread(FAUX_SANS_API="ancien")
        pas = ve.etat_serveur(sans, 5)
        self.assertEqual(sorted(pas), ["erreur"])
        self.assertIn("404", pas["erreur"])
        self.assertIn("erreur", ve.etat_serveur("http://127.0.0.1:1", 2))  # connexion refusee : une erreur, pas une exception
        self.assertEqual(ve.etat_serveur(ancien, 5)["chemin"], "/get_server_info")  # repli sur l'ancien nom
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ve.main(["etat", "--url", sans, "--timeout", "3"]), 3)
        # comparaisons definies meme quand une lecture manque
        ok = ve.etat_serveur(ancien, 5)
        self.assertEqual(ve.comparer_etats(pas, ok)["weight"], [None, 69.85, None])
        self.assertEqual(ve.comparer_etats(None, None)["kvcache"], [None, None, None])


# ---------------------------------------------------------------------------------------------------------------------
# l'orchestration, avec de vrais processus serveur (faux moteur)
# ---------------------------------------------------------------------------------------------------------------------
class TestOrchestration(Base):
    def scenario(self, env_faux=None, limite_s=240, avec_espion=False, attente_base_s=20, **kw):
        ecrire_jeu_factice(self.chemin("jeu"))
        port = port_libre()
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FREUD_ELAGAGE_PLAN")}
        env.update(FAUX_CHARGE_S="0.3")
        env.update(env_faux or {})
        args = [sys.executable, os.path.join(ICI, "faux_sglang.py"), str(port)]
        params = dict(limite_s=limite_s, port=port, pas_s=0.1, marge_fin_s=5, passe_max_s=40, attente_pret_max_s=25,
                      garde_avant_limite_s=3, mesure_min_s=8, arret_s=40)
        params.update(kw)
        S = se.Sonde(self.chemin("travail"), self.chemin("jeu"), **params)
        S.commandes = []
        if avec_espion:
            vrai = S.cli

            def espion(a, timeout, nom_log):
                S.commandes.append([str(x) for x in a])
                return vrai(a, timeout, nom_log)

            S.cli = espion
        with contextlib.redirect_stdout(io.StringIO()):
            S.preparer()
            # phase 1 comme dans le notebook : le serveur de base est deja lance (journal sous <travail>/serveur_base.log)
            journal = self.chemin("travail", "serveur_base.log")
            with open(journal, "w") as f:
                srv = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            self.processus.append(srv)
            t = time.time()
            while time.time() - t < attente_base_s and not S.port_occupe():
                time.sleep(0.1)
            S.demarrer_garde()
            S.executer(dict(args=args, env=env, serveur=srv, pret=S.port_occupe(), charge_s=0.6, journal=journal, roues="",
                            prechauffe=None))
            S.conclure()
        return S

    def test_k384_bon_sans_secours(self):
        S = self.scenario(avec_espion=True)
        r = S.resume
        self.assertEqual((r["etat"], r["phases"]["base"]["ok"], r["phases"]["K384"]["ok"]), ("termine", True, True))
        self.assertTrue(r["phases"]["K384"]["elagage_confirme"])
        c = r["comparaisons"]["K384"]
        self.assertEqual(c["verdict"], "BON")  # 0,01 nat par jeton, top-1 a 96 %
        self.assertAlmostEqual(c["delta_nll"], 0.01, delta=0.002)
        self.assertIn("inutile", r["phases"]["K448"]["saute"])
        self.assertNotIn("K448", r["comparaisons"])
        m = r["memoire_kv"]["K384"]
        self.assertAlmostEqual(m["mem_usage_gb"][2], -14.6)
        self.assertEqual(m["kv_tokens"][2], 128 * 8800)
        # base : deux passes (la 2e = plancher de bruit), debit lu sur les deux formes de requetes
        self.assertEqual([l["fichier"] for l in r["phases"]["base"]["logprobs"]], ["base.json", "base_bis.json"])
        self.assertEqual(r["phases"]["base"]["logprobs"][0]["n_sequences"], 8)
        self.assertEqual(r["sequences"]["n_utilisees"], 8)
        for nom in ("base", "K384"):
            self.assertAlmostEqual(r["phases"][nom]["debit"]["seq"]["longueur_acceptation"], 3.0 if nom == "base" else 2.92, delta=0.1)
            self.assertEqual(r["phases"][nom]["debit"]["c8"]["requetes"], 6)  # 8 demandes, mais le jeu factice n'a que 6 contextes
        self.assertIn("VERDICT GLOBAL", S.texte_resume())
        # la meme information par l'API du moteur (redondance avec les journaux) : poids, cache KV, capacite, acceptation cumulee
        self.assertEqual(r["phases"]["base"]["etat_serveur"]["memory_usage"]["weight"], 69.85)
        self.assertEqual(r["phases"]["K384"]["etat_serveur"]["max_total_num_tokens"], 803264 + 128 * 8800)
        self.assertAlmostEqual(r["phases"]["base"]["etat_serveur"]["avg_spec_accept_length"], 3.0, delta=0.01)
        self.assertAlmostEqual(m["api"]["weight"][2], -14.6)
        self.assertEqual(m["api"]["token_capacity"][2], 128 * 8800)
        self.assertLess(m["api"]["avg_spec_accept_length"][2], 0)
        self.assertIn("API : poids 69.85 GB", S.texte_resume())
        self.assertIn("vs base (API)", S.texte_resume())
        for f in ("resume.json", "RESUME.txt", "serveur_base.log", "serveur_K384.log", "base.json", "base_bis.json", "K384.json",
                  "compare_K384.json", "compare_K384.txt", "sonde.log", "debit_base_seq.json", "debit_K384_c8.json"):
            self.assertTrue(os.path.isfile(self.chemin("travail", f)), f)
        with open(self.chemin("travail", "resume.json")) as f:
            self.assertEqual(json.load(f)["verdict_global"], S.resume["verdict_global"])
        # le patch n'est present que dans l'environnement du serveur elague (jamais dans celui de la base)
        self.assertNotIn("[elagage]", lire(self.chemin("travail", "serveur_base.log")))
        self.assertIn("[elagage] flux elague", lire(self.chemin("travail", "serveur_K384.log")))
        # chaque commande construite est acceptee par l'analyseur de verifie_elagage (c'est ce qui la ferait echouer sur Kaggle)
        self.assertGreaterEqual(len(S.commandes), 7)
        for cmd in S.commandes:
            ve.construire_parser().parse_args(cmd)
        # aucun serveur ne reste
        self.assertFalse(S.port_occupe())
        self.assertEqual(S.serveurs, [])

    def test_k384_degrade_declenche_k448(self):
        S = self.scenario({"FAUX_DEGRADE": "384:0.2,448:0.005"})
        r = S.resume
        self.assertEqual(r["comparaisons"]["K384"]["verdict"], "TROP DEGRADE")
        self.assertEqual(r["comparaisons"]["K448"]["verdict"], "BON")
        self.assertTrue(r["phases"]["K448"]["ok"] and r["phases"]["K448"]["elagage_confirme"])
        self.assertIn("K384 : TROP DEGRADE", r["verdict_global"])
        self.assertIn("K448 : BON", r["verdict_global"])
        self.assertTrue(os.path.isfile(self.chemin("travail", "serveur_K448.log")))
        self.assertIn("num_experts 512 -> 448", lire(self.chemin("travail", "serveur_K448.log")))
        self.assertAlmostEqual(r["memoire_kv"]["K448"]["mem_usage_gb"][2], -14.6 / 2)

    def test_elagage_sans_effet_est_refuse(self):
        S = self.scenario({"FAUX_SANS_LIGNES": "1"})
        ph = S.resume["phases"]["K384"]
        self.assertIn("N'A PAS AGI", ph["echec"])
        self.assertFalse(ph["elagage_confirme"])
        self.assertNotIn("K384", S.resume["comparaisons"])  # pas de comparaison base contre base
        self.assertNotIn("K448", S.resume["phases"])
        self.assertIn("ECHEC", S.resume["verdict_global"])
        self.assertNotIn("logprobs", ph)  # rien mesure : on n'a pas depense le temps de mesure

    def test_sans_api_le_resume_reste_complet(self):
        S = self.scenario({"FAUX_SANS_API": "1"})
        r = S.resume
        self.assertEqual((r["etat"], r["phases"]["base"]["ok"], r["phases"]["K384"]["ok"]), ("termine", True, True))
        self.assertIn("erreur", r["phases"]["base"]["etat_serveur"])
        self.assertEqual(r["comparaisons"]["K384"]["verdict"], "BON")
        m = r["memoire_kv"]["K384"]
        self.assertNotIn("api", m)  # pas d'API : les chiffres viennent des journaux seuls
        self.assertAlmostEqual(m["mem_usage_gb"][2], -14.6)
        self.assertIn("API : indisponible", S.texte_resume())

    def test_serveur_elague_qui_plante(self):
        S = self.scenario({"FAUX_MEURT_ELAGUE": "1"})
        ph = S.resume["phases"]["K384"]
        self.assertIn("non pret", ph["echec"])
        self.assertIn("processus termine", ph["echec"])
        self.assertIn("faux plantage", ph["journal_fin"])
        self.assertTrue(S.resume["phases"]["base"]["ok"])  # la base, elle, a ete mesuree
        self.assertEqual(S.resume["etat"], "termine")

    def test_manque_de_temps_saute_la_phase(self):
        S = self.scenario(mesure_min_s=100000)
        ph = S.resume["phases"]["K384"]
        self.assertIn("pas assez de temps", ph["saute"])
        self.assertTrue(S.resume["phases"]["base"]["ok"])
        self.assertIn("non mesure", S.resume["verdict_global"])
        self.assertFalse(os.path.exists(self.chemin("travail", "serveur_K384.log")))

    def test_base_non_prete(self):
        S = self.scenario({"FAUX_CHARGE_S": "60"}, attente_pret_max_s=3, limite_s=120, attente_base_s=1)  # le serveur ne repond pas assez vite
        # le scenario passe pret=S.port_occupe() (faux ici) : la base echoue, la phase elaguee est tentee puis echoue aussi
        self.assertFalse(S.resume["phases"]["base"].get("ok"))
        self.assertIn("serveur de base non pret", S.resume["phases"]["base"]["echec"])
        self.assertTrue(any("serveur de base" in e for e in S.resume["erreurs"]))
        self.assertFalse(S.port_occupe())

    def test_environnement_du_serveur_elague(self):
        """PYTHONPATH du patch DEVANT l'existant (jamais a la place), plan defini, reste de l'environnement du notebook intact."""
        ecrire_jeu_factice(self.chemin("jeu"))
        S = se.Sonde(self.chemin("travail"), self.chemin("jeu"), limite_s=600, port=port_libre(), pas_s=0.1)
        with contextlib.redirect_stdout(io.StringIO()):
            S.preparer()
        sortie = self.chemin("env.json")
        code = ("import os, sys, json; json.dump({k: os.environ.get(k) for k in ('PYTHONPATH', 'FREUD_ELAGAGE_PLAN', 'AUTRE')}, "
                "open(sys.argv[1], 'w'))")
        for deja in (None, "/deja/la"):
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FREUD_ELAGAGE_PLAN")}
            env["AUTRE"] = "x"
            if deja:
                env["PYTHONPATH"] = deja
            with contextlib.redirect_stdout(io.StringIO()):
                proc, _ = S.lancer_serveur({"args": [sys.executable, "-c", code, sortie], "env": env}, "essai",
                                           {"PYTHONPATH": S.patch, "FREUD_ELAGAGE_PLAN": "/x/plan_elagage_K384.json"})
            proc.wait(timeout=60)
            with open(sortie) as f:
                vu = json.load(f)
            self.assertEqual(vu["PYTHONPATH"], S.patch + (os.pathsep + deja if deja else ""))
            self.assertEqual((vu["FREUD_ELAGAGE_PLAN"], vu["AUTRE"]), ("/x/plan_elagage_K384.json", "x"))
            self.assertNotIn("FREUD_ELAGAGE_PLAN", env)  # l'environnement du notebook (et donc de la base) n'est pas modifie
            self.assertEqual(env.get("PYTHONPATH"), deja)

    def test_tuer_residus_par_marqueur(self):
        """Faux /proc : seuls les processus dont la ligne de commande porte un marqueur du moteur sont tues (sous Linux, SGLang
        remplace la ligne de commande de ses processus par « sglang::scheduler_TP0 » ; le python du venv porte « sgl/venv »)."""
        ecrire_jeu_factice(self.chemin("jeu"))
        S = se.Sonde(self.chemin("travail"), self.chemin("jeu"), limite_s=600)
        dormeurs = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(3)]
        self.processus.extend(dormeurs)
        proc = self.chemin("proc")
        cmdlines = [b"sglang::scheduler_TP0\0", b"/tmp/sgl/venv/bin/python\0-c\0spawn_main\0", b"/usr/bin/python3\0-m\0ipykernel_launcher\0"]
        for p, cmd in zip(dormeurs, cmdlines):
            os.makedirs(os.path.join(proc, str(p.pid)))
            with open(os.path.join(proc, str(p.pid), "cmdline"), "wb") as f:
                f.write(cmd)
        os.makedirs(os.path.join(proc, "self"))  # une entree non numerique est ignoree
        self.assertEqual(S.tuer_residus(racine_proc=proc), 2)
        for p in dormeurs[:2]:
            p.wait(timeout=30)
        self.assertIsNone(dormeurs[2].poll())  # le noyau du notebook n'est pas touche
        self.assertEqual(S.tuer_residus(racine_proc=self.chemin("absent")), 0)  # pas de /proc (Windows, macOS) : rien

    def test_chien_de_garde_coupe_tout(self):
        ecrire_jeu_factice(self.chemin("jeu"))
        S = se.Sonde(self.chemin("travail"), self.chemin("jeu"), limite_s=4, garde_avant_limite_s=2, pas_s=0.1)
        # un serveur vivant que le chien de garde doit tuer
        port = port_libre()
        env = dict(os.environ, FAUX_CHARGE_S="0.1")
        with open(self.chemin("s.log"), "w") as f:
            srv = subprocess.Popen([sys.executable, os.path.join(ICI, "faux_sglang.py"), str(port)], env=env, stdout=f,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        self.processus.append(srv)
        S.serveurs.append(srv)
        with contextlib.redirect_stdout(io.StringIO()):
            S.demarrer_garde()
            t = time.time()
            while srv.poll() is None and time.time() - t < 20:  # le garde ecrit le resume puis tue le serveur
                time.sleep(0.1)
        self.assertTrue(S.arret.is_set())
        self.assertIn("limite de temps", S.resume["interrompu"])
        self.assertIsNotNone(srv.poll())  # tue
        with open(self.chemin("travail", "resume.json")) as f:
            self.assertIn("limite de temps", json.load(f)["interrompu"])

    def test_budgets(self):
        ecrire_jeu_factice(self.chemin("jeu"))
        S = se.Sonde(self.chemin("travail"), self.chemin("jeu"), limite_s=6000)
        self.assertEqual(S.attente_max_base(), 3000)  # 50 min au plus (26/10)
        self.assertAlmostEqual(S.besoin_phase_s(), 1.2 * se.CHARGE_DEFAUT_S + se.MESURE_MIN_S + se.ARRET_S + se.MARGE_FIN_S)
        S.t_passe = 100
        self.assertEqual(S.budget_passe(), 270)  # 1,5 x la passe de reference + 120 s
        S.t0 -= 5900  # il ne reste que ~100 s
        self.assertEqual(S.budget_passe(), 30)  # plancher
        self.assertFalse(S.peut(10))


# ---------------------------------------------------------------------------------------------------------------------
# choix des sequences : la logique de calibration et de groupes, sur un jeu JOUET (sans les donnees du depot)
# ---------------------------------------------------------------------------------------------------------------------
def exemple_jouet(id_, jeu, n, n_prompt=None, images=0, w=1.0):
    """Un exemple au format des jsonl d'entrainement : ids, mask (0 contexte, 1 reflexion, 2 appel), w, game, id, n_prompt."""
    n_prompt = n_prompt or n // 2
    ids = [(7 * i + len(id_)) % 900 + 1 for i in range(n)]
    for i in range(images):
        ids[1 + i] = 999  # jeton d'image du jouet
    reste = n - n_prompt
    return {"ids": ids, "mask": [0] * n_prompt + [1] * (reste // 2) + [2] * (reste - reste // 2), "w": w, "game": jeu, "id": id_,
            "level": 1, "n_prompt": n_prompt}


def ecrire_jsonl(chemin, exemples):
    with open(chemin, "w", encoding="utf-8") as f:
        for e in exemples:
            f.write(json.dumps(e) + "\n")


def monde_jouet(dossier):
    """Calibration = (train[::2] + evals)[:6] = T0 T2 T4 T6 T8 + EP0 ; jeux vus : gA, gB, gF ; parties vues : p/gA-1, q/gA-2, p/gB-1,
    q/gB-2, u/gF-1. Retourne (ids calibration, nombre de jetons de la calibration)."""
    jeux = ["gA", "gC", "gA", "gC", "gB", "gD", "gB", "gD", "gA", "gC"]
    parties = ["p/gA-1", "p/gC-1", "p/gA-1", "p/gC-1", "p/gB-1", "p/gD-1", "q/gB-2", "p/gD-1", "q/gA-2", "p/gC-1"]
    train = [exemple_jouet("%s/%d" % (parties[i], i), jeux[i], 30 + 3 * i, images=2 if i < 3 else 0) for i in range(10)]
    evals = [exemple_jouet("u/gF-1/0", "gF", 44), exemple_jouet("u/gF-1/1", "gF", 47)]
    extra = [exemple_jouet("e/gE-1/0", "gE", 40), exemple_jouet("e/gE-1/1", "gE", 42),        # jeu d'evaluation jamais vu
             exemple_jouet("t/gA-5/0", "gA", 48),                                              # jeu vu, autre partie
             exemple_jouet("e/gE-1/2", "gE", 10), exemple_jouet("e/gE-1/3", "gE", 100),        # hors des bornes de longueur
             exemple_jouet("p/gA-1/9", "gA", 36),                                              # jeu vu, MEME partie que T0
             exemple_jouet("r/gA-3/0", "gA", 38), exemple_jouet("s/gB-4/0", "gB", 39)]         # jeux vus, autres parties
    for nom_train, nom_eval in (("train.jsonl", "eval_petit.jsonl"), ("train_texte.jsonl", "eval_petit_texte.jsonl")):
        ecrire_jsonl(os.path.join(dossier, nom_train), train)
        ecrire_jsonl(os.path.join(dossier, nom_eval), evals)
    ecrire_jsonl(os.path.join(dossier, "eval_texte.jsonl"), extra)
    calib = [train[i] for i in (0, 2, 4, 6, 8)] + evals[:1]
    return {e["id"] for e in calib}, sum(len(e["ids"]) for e in calib)


class TestSelection(Base):
    def test_repartir(self):
        poids = dict(gs.POIDS_GROUPES)
        self.assertEqual(gs.repartir(40, {g: 100 for g in poids}, poids),
                         {gs.GROUPE_INEDITS_EVAL: 14, gs.GROUPE_INEDITS_TRAIN: 18, gs.GROUPE_VUS: 8})
        self.assertEqual(gs.repartir(4, {gs.GROUPE_INEDITS_EVAL: 2, gs.GROUPE_INEDITS_TRAIN: 5, gs.GROUPE_VUS: 3}, poids),
                         {gs.GROUPE_INEDITS_EVAL: 1, gs.GROUPE_INEDITS_TRAIN: 2, gs.GROUPE_VUS: 1})
        # un groupe qui manque d'exemples : les autres se partagent le reste ; jamais plus que ce qui existe
        q = gs.repartir(40, {gs.GROUPE_INEDITS_EVAL: 3, gs.GROUPE_INEDITS_TRAIN: 100, gs.GROUPE_VUS: 100}, poids)
        self.assertEqual((q[gs.GROUPE_INEDITS_EVAL], sum(q.values())), (3, 40))
        self.assertEqual(sum(gs.repartir(40, {gs.GROUPE_INEDITS_EVAL: 2, gs.GROUPE_INEDITS_TRAIN: 1, gs.GROUPE_VUS: 0}, poids).values()), 3)
        self.assertEqual(gs.repartir(0, {gs.GROUPE_INEDITS_EVAL: 5}, {gs.GROUPE_INEDITS_EVAL: 1.0}), {gs.GROUPE_INEDITS_EVAL: 0})

    def test_ordre_diversifie_et_entrelacement(self):
        f = [{"jeu": j, "id": "%s/%s/%d" % (p, j, k)} for j, p, n in (("g1", "a", 3), ("g1", "b", 2), ("g2", "a", 3), ("g3", "c", 1)) for k in range(n)]
        ordre = gs.ordre_diversifie(f)
        self.assertEqual(len(ordre), len(f))
        # d'abord un exemple par jeu (1re partie de chacun), puis la 2e partie de chaque jeu, avant tout 2e exemple d'une meme partie
        self.assertEqual([e["jeu"] for e in ordre[:3]], ["g1", "g2", "g3"])
        self.assertEqual([gs.episode(e["id"]) for e in ordre[:4]], ["a/g1", "a/g2", "c/g3", "b/g1"])
        self.assertEqual(ordre[4]["id"], "a/g1/1")
        self.assertEqual(sorted(e["id"] for e in ordre), sorted(e["id"] for e in f))  # une permutation
        # entrelacement : a chaque prefixe, les groupes gardent leurs proportions
        mix = gs.entrelacer([["a"] * 4, ["b"] * 2, ["c"] * 2])
        self.assertEqual(sorted(mix[:4]), ["a", "a", "b", "c"])
        self.assertEqual(sorted(mix), ["a"] * 4 + ["b"] * 2 + ["c"] * 2)

    def test_calibration_et_groupes_sur_le_jeu_jouet(self):
        monde = self.chemin("monde")
        os.makedirs(monde)
        ids_calib, jetons = monde_jouet(monde)
        stats = self.chemin("stats.json")
        with open(stats, "w") as f:
            json.dump({"exemples": 6, "jetons": jetons}, f)
        seqs, info = gs.selectionner_sequences(monde, stats, min_len=20, max_len=60, n_eval=100, vocab=1000, id_image=999)
        self.assertTrue(info["reconstruction_verifiee"])
        self.assertEqual((info["recette"], info["exemples_calibration"], info["jetons_calibration"]), ("images", 6, jetons))
        self.assertEqual(info["jeux_vus"], ["gA", "gB", "gF"])
        self.assertEqual(info["episodes"], 5)
        self.assertGreater(info["part_jetons_image"], 0)  # T0 T1 T2 portent 2 jetons d'image ; T0 et T2 sont dans la calibration
        par_groupe = {}
        for s in seqs:
            par_groupe.setdefault(s["groupe"], set()).add(s["id"])
        self.assertEqual(par_groupe[gs.GROUPE_INEDITS_EVAL], {"e/gE-1/0", "e/gE-1/1"})
        self.assertEqual(par_groupe[gs.GROUPE_INEDITS_TRAIN], {"p/gC-1/1", "p/gC-1/3", "p/gD-1/5", "p/gD-1/7", "p/gC-1/9"})
        self.assertEqual(par_groupe[gs.GROUPE_VUS], {"t/gA-5/0", "r/gA-3/0", "s/gB-4/0"})
        tous = set().union(*par_groupe.values())
        self.assertFalse(tous & ids_calib)                  # aucun exemple de la calibration
        self.assertNotIn("p/gA-1/9", tous)                  # ni un exemple d'une partie que la calibration a lue
        self.assertNotIn("e/gE-1/2", tous)                  # ni hors des bornes de longueur
        self.assertNotIn("e/gE-1/3", tous)
        self.assertEqual(info["pools"][gs.GROUPE_INEDITS_TRAIN], {"disponibles": 5, "retenus": 5, "jeux": {"gC": 3, "gD": 2}})
        self.assertEqual(info["n_inedits"], 7)
        # champs d'une sequence : cible apres le prompt
        s = next(s for s in seqs if s["id"] == "e/gE-1/0")
        self.assertEqual((len(s["ids"]), s["n_prompt"], s["jeu"]), (40, 20, "gE"))
        self.assertEqual(s["positions_cible"], list(range(20, 40)))
        # quotas : n_eval borne le total, avec les proportions 35 / 45 / 20
        seqs4, info4 = gs.selectionner_sequences(monde, stats, min_len=20, max_len=60, n_eval=4, vocab=1000, id_image=999)
        self.assertEqual(sorted(collections_compte(seqs4).items()),
                         [(gs.GROUPE_INEDITS_EVAL, 1), (gs.GROUPE_INEDITS_TRAIN, 2), (gs.GROUPE_VUS, 1)])
        self.assertEqual(len({s["groupe"] for s in seqs4[:3]}), 3)  # entrelacement : les 3 groupes dans les 3 premieres

    def test_recette_texte_et_calibration_non_retrouvee(self):
        monde = self.chemin("monde")
        os.makedirs(monde)
        ids_calib, jetons = monde_jouet(monde)
        stats = self.chemin("stats.json")
        with open(stats, "w") as f:
            json.dump({"exemples": 6, "jetons": jetons}, f)
        os.remove(os.path.join(monde, "train.jsonl"))
        os.remove(os.path.join(monde, "eval_petit.jsonl"))
        calib, info = gs.reconstruire_calibration(monde, 6, jetons, 1000, 999)  # repli sur le texte seul (entrainement v4)
        self.assertEqual((info["verifiee"], info["recette"], info["recettes_essayees"]), (True, "texte", ["texte"]))
        self.assertEqual({e["id"] for e in calib}, ids_calib)
        # des chiffres que nulle variante ne retrouve : aucune devinette, repli prudent (tout ce qui a pu etre lu est exclu)
        calib, info = gs.reconstruire_calibration(monde, 6, jetons + 1, 1000, 999)
        self.assertIsNone(calib)
        self.assertFalse(info["verifiee"])
        with open(stats, "w") as f:
            json.dump({"exemples": 6, "jetons": jetons + 1}, f)
        seqs, info = gs.selectionner_sequences(monde, stats, min_len=20, max_len=60, n_eval=100, vocab=1000, id_image=999)
        self.assertFalse(info["reconstruction_verifiee"])
        self.assertEqual(info["jeux_vus"], ["gA", "gB", "gF"])  # eval_petit_texte en entier + un exemple de train_texte sur deux
        self.assertFalse({s["id"] for s in seqs} & ids_calib)
        self.assertEqual({s["jeu"] for s in seqs if s["groupe"].startswith("inedits")}, {"gE", "gC", "gD"})
        # pas de stats du tout : meme repli
        seqs2, info2 = gs.selectionner_sequences(monde, None, min_len=20, max_len=60, vocab=1000, id_image=999)
        self.assertFalse(info2["reconstruction_verifiee"])


def collections_compte(seqs):
    out = {}
    for s in seqs:
        out[s["groupe"]] = out.get(s["groupe"], 0) + 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# le generateur et le notebook (donnees reelles du depot : entrainement v6)
# ---------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(DONNEES_DISPONIBLES, "donnees du depot absentes (stats_experts et probe_hf de l'entrainement v6, donnees_lora_v2)")
class TestGenerateur(Base):
    @classmethod
    def setUpClass(cls):
        """Le jeu et le noyau sont fabriques UNE fois (la lecture de train.jsonl, 62 Mo, prend quelques secondes) ; les tests qui
        veulent d'autres options re-ecrivent seulement le noyau (noyau_avec), a partir du manifeste."""
        cls.dossier = tempfile.mkdtemp()
        cls.jeu, cls.noyau = os.path.join(cls.dossier, "jeu"), os.path.join(cls.dossier, "noyau")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cls.rc = gs.main(["--sortie-jeu", cls.jeu, "--sortie-noyau", cls.noyau])
        cls.sortie = out.getvalue()
        with open(os.path.join(cls.jeu, "MANIFESTE.json"), encoding="utf-8") as f:
            cls.manifeste = json.load(f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dossier, True)

    def noyau_avec(self, *plus):
        """Re-ecrit le noyau seul avec d'autres options (le jeu n'est pas refait) ; rend le dossier du noyau."""
        a = gs.construire_parseur().parse_args(["--sortie-jeu", self.jeu, "--sortie-noyau", self.chemin("noyau")] + list(plus))
        gs.ecrire_noyau(a, gs.modele_serveur(), self.manifeste, a.sortie_noyau)
        return a.sortie_noyau

    def cellules(self, dossier=None):
        with open(os.path.join(dossier or self.noyau, "freud-arc-sonde-elagage.ipynb"), encoding="utf-8") as f:
            nb = json.load(f)
        return [c["source"] for c in nb["cells"]], nb

    def test_jeu_de_donnees(self):
        self.assertEqual(self.rc, 0)
        self.assertIn("kernels push", self.sortie)
        self.assertIn("datasets create", self.sortie)
        self.assertEqual(sorted(os.listdir(self.jeu)), sorted([
            "MANIFESTE.json", "dataset-metadata.json", "freud_elagage.py", "plan_elagage_K384.json", "plan_elagage_K448.json",
            "probe_hf.json", "sequences_eval.json", "sitecustomize.py", "sonde_elagage.py", "verifie_elagage.py"]))
        with open(os.path.join(self.jeu, "dataset-metadata.json")) as f:
            self.assertEqual(json.load(f)["id"], "cakpovital/freud-arc-elagage")
        man = self.manifeste
        self.assertEqual((man["plans"]["K384"]["k"], man["plans"]["K448"]["k"]), (384, 448))
        # les fichiers du patch sont ceux du depot, octet pour octet ; la sonde HF est celle de l'entrainement v6
        for nom in gs.FICHIERS_PATCH:
            with open(os.path.join(ICI, nom), "rb") as a, open(os.path.join(self.jeu, nom), "rb") as b:
                self.assertEqual(a.read(), b.read(), nom)
        with open(PROBE, "rb") as a, open(os.path.join(self.jeu, "probe_hf.json"), "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertEqual(man["probe_hf"]["sha256"], gs.sha256(PROBE))
        # les sequences : 2 000 a 8 000 jetons, cible apres le prompt, 40 contextes, jamais ceux de la calibration
        with open(os.path.join(self.jeu, "sequences_eval.json")) as f:
            ev = json.load(f)
        self.assertEqual(len(ev), 40)
        self.assertEqual(collections_compte(ev), {gs.GROUPE_INEDITS_EVAL: 14, gs.GROUPE_INEDITS_TRAIN: 18, gs.GROUPE_VUS: 8})
        self.assertTrue(all(2000 <= len(s["ids"]) <= 8000 for s in ev))
        self.assertTrue(all(s["positions_cible"] and min(s["positions_cible"]) >= s["n_prompt"] - 1 and
                            max(s["positions_cible"]) < len(s["ids"]) for s in ev))
        self.assertEqual(sum(len(s["ids"]) for s in ev), man["sequences_eval"]["jetons"])
        # entrelacement : les premiers prefixes contiennent les trois groupes
        self.assertEqual({s["groupe"] for s in ev[:6]}, {gs.GROUPE_INEDITS_EVAL, gs.GROUPE_INEDITS_TRAIN, gs.GROUPE_VUS})
        # les jeux des groupes "inedits" ne sont dans la calibration (10 jeux), ceux du 3e groupe y sont
        jeux = {g: {s["jeu"] for s in ev if s["groupe"] == g} for g in collections_compte(ev)}
        self.assertFalse((jeux[gs.GROUPE_INEDITS_EVAL] | jeux[gs.GROUPE_INEDITS_TRAIN]) & set(JEUX_VUS_V6))
        self.assertTrue(jeux[gs.GROUPE_VUS] <= set(JEUX_VUS_V6))
        self.assertEqual(jeux[gs.GROUPE_INEDITS_EVAL], {"cd82", "ft09", "lp85", "sp80", "vc33"})  # les 5 jeux d'evaluation, tous representes
        self.assertGreaterEqual(len(jeux[gs.GROUPE_INEDITS_TRAIN]), 8)

    def test_calibration_v6_retrouvee_a_l_unite_pres(self):
        info = self.manifeste["sequences_eval"]["info"]
        self.assertIs(info["reconstruction_verifiee"], True)
        self.assertEqual((info["recette"], info["exemples_calibration"], info["jetons_calibration"]), ("images", 120, 1246858))
        self.assertEqual(info["variante"], "budget de 301 exemples sur 671")  # la ligne « BUDGET : ... 301 exemples sur 671 » du journal
        self.assertEqual((info["jeux_vus"], info["episodes"]), (JEUX_VUS_V6, 34))
        self.assertEqual(info["variantes_compatibles"], 1)
        self.assertTrue(0.030 < info["part_jetons_image"] < 0.032)  # 39 232 jetons d'image sur 1 246 858
        # tailles des pools, mesurees a part par un autre script : 40 contextes d'evaluation, 52 d'entrainement (jeux inedits), 17 (autres parties)
        self.assertEqual({g: p["disponibles"] for g, p in info["pools"].items()},
                         {gs.GROUPE_INEDITS_EVAL: 40, gs.GROUPE_INEDITS_TRAIN: 52, gs.GROUPE_VUS: 17})

    def test_calibration_v4_recette_texte(self):
        """Les chiffres de l'entrainement v4 (repli sur le texte : 82 exemples, 611 851 jetons) sont aussi retrouves."""
        calib, info = gs.reconstruire_calibration(DONNEES, 82, 611851)
        self.assertTrue(info["verifiee"], info)
        self.assertEqual(info["recette"], "texte")
        self.assertEqual(info["variantes_compatibles"], 1)
        self.assertEqual(len(calib), 82)
        self.assertEqual(sum(e["n"] for e in calib), 611851)
        self.assertEqual(sum(1 for e in calib if e["game"] in ("cd82", "ft09", "lp85", "sp80", "vc33")), 60)  # eval_petit_texte en entier

    def test_plans_calcules_comme_la_ligne_de_commande(self):
        import plan_elagage as pe
        for k in (384, 448):
            sortie = self.chemin("cli_K%d.json" % k)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pe.main([STATS, "--garder", str(k), "--critere", "score", "--config", CONFIG_MODELE, "--sortie", sortie]), 0)
            with open(sortie) as f, open(os.path.join(self.jeu, "plan_elagage_K%d.json" % k)) as g:
                cli, mien = json.load(f), json.load(g)
            self.assertEqual((cli["empreinte"], cli["couches"]), (mien["empreinte"], mien["couches"]))
            self.assertEqual(mien["stats"], {"source": "resultats_kaggle/entrainement_lora_v6/run/stats_experts.json",
                                             "jetons": 1246858, "exemples": 120})
            self.assertEqual(mien["critere"], "score")
        m = self.manifeste
        self.assertEqual(m["plans"]["K384"]["empreinte"], "87e977c354499ad2")  # plans v6 (les plans v4 : 38cfaa59400a83eb / 0dfc8d117e23221e)
        self.assertEqual(m["plans"]["K448"]["empreinte"], "f12f762524b91b6b")
        self.assertEqual(m["stats_experts"]["sha256"], gs.sha256(STATS))
        self.assertTrue(m["plans"]["K384"]["origine"].startswith("plan_elagage.construire_plan("))
        self.assertGreater(m["plans"]["K384"]["masse_gardee"]["min"], 0.96)
        # les plans sont chargeables par le patch lui-meme, contre la config du modele
        import freud_elagage as fe
        for k in (384, 448):
            plan = fe.charger_plan(os.path.join(self.jeu, "plan_elagage_K%d.json" % k))
            self.assertEqual(plan.garder, k)

    def test_plans_deja_calcules_copies(self):
        plans = self.chemin("plans")
        os.makedirs(plans)
        for k in (384, 448):
            shutil.copy(os.path.join(self.jeu, "plan_elagage_K%d.json" % k), plans)
        a = gs.construire_parseur().parse_args(["--plans-dir", plans, "--donnees-lora", self.chemin("absent"),
                                                "--sortie-jeu", self.chemin("jeu2"), "--sortie-noyau", self.chemin("noyau2")])
        man = gs.construire_jeu(a, a.sortie_jeu)
        self.assertIsNone(man["stats_experts"])
        self.assertTrue(man["plans"]["K384"]["origine"].startswith("copie de "))
        self.assertEqual(man["plans"]["K384"]["empreinte"], self.manifeste["plans"]["K384"]["empreinte"])
        self.assertNotIn("sequences_eval.json", os.listdir(self.chemin("jeu2")))
        self.assertEqual(man["sequences_eval"]["n"], 0)
        gs.ecrire_noyau(a, gs.modele_serveur(), man, a.sortie_noyau)  # la note du notebook se fabrique aussi sans stats

    def test_metadonnees_du_noyau(self):
        with open(os.path.join(self.noyau, "kernel-metadata.json")) as f:
            meta = json.load(f)
        with open(os.path.join(REP_PAR3L, "kernel-metadata.json")) as f:
            ref = json.load(f)
        self.assertEqual(meta["id"], "cakpovital/freud-arc-sonde-elagage")
        self.assertEqual(meta["code_file"], "freud-arc-sonde-elagage.ipynb")
        self.assertTrue(meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"])
        for cle in ("model_sources", "docker_image", "machine_shape", "competition_sources", "kernel_type", "language"):
            self.assertEqual(meta[cle], ref[cle], cle)
        self.assertEqual(meta["dataset_sources"], ref["dataset_sources"] + ["cakpovital/freud-arc-elagage"])
        self.assertEqual(meta["kernel_sources"], [])  # pas de LoRA
        self.assertEqual(meta["title"].lower().replace(" ", "-"), "freud-arc-sonde-elagage")
        with open(os.path.join(self.noyau_avec("--sans-extras"), "kernel-metadata.json")) as f:
            self.assertEqual(json.load(f)["dataset_sources"], ["dfranzen/pennyroyal-v253", "cakpovital/freud-arc-elagage"])

    def test_cellules_et_serveur(self):
        src, nb = self.cellules(self.noyau_avec("--limite-min", "90"))
        self.assertEqual([c["cell_type"] for c in nb["cells"]], ["markdown", "code", "code", "code", "code"])
        for i, s in enumerate(src):
            if nb["cells"][i]["cell_type"] == "code":
                compile(s, "cellule %d" % i, "exec")
        self.assertIn("SONDE_LIMITE_S', 5400", src[1])
        for morceau in ("entrainement_lora_v6/run/stats_experts.json", "120 exemples", "1246858 jetons", "inedits_eval"):
            self.assertIn(morceau, src[0], morceau)
        serveur = src[2]
        for morceau in ("MAXREQ, CTX, GDN, MAMBA, LECTEURS = 20, 139264, 'none', 110, 4", "def _prechauffe_poids(dossier, fils=16, bloc=2 ** 30):", "'--weight-loader-prefetch-num-threads', str(LECTEURS)",
                        "'--speculative-algorithm', 'NEXTN'", "'--speculative-draft-model-path'", "JOURNAL = TRAVAIL + '/serveur_base.log'",
                        "T_CHARGE = time.time() - t0", "ATTENTE_MAX_1 = SONDE.attente_max_base()", "not SONDE.arret.is_set()",
                        "SONDE.echec_setup(_tb.format_exc())", "'--port', '8000'", "uv_roue = sorted(roues.glob('uv-*.whl'))[0]",
                        "'NUMPY_MADVISE_HUGEPAGE': '0', 'SGLANG_LOGPROB_CHUNK_SIZE': '512'})"):
            self.assertIn(morceau, serveur, morceau)
        self.assertNotIn("2400", serveur)
        self.assertNotIn("PYTHONPATH'] =", serveur)  # la base tourne SANS le patch
        # --chunk-logprob 0 : rien n'est ajoute a l'environnement du serveur ; et la tranche choisie est bien ecrite
        self.assertNotIn("SGLANG_LOGPROB_CHUNK_SIZE", self.cellules(self.noyau_avec("--chunk-logprob", "0"))[0][2])
        self.assertIn("'SGLANG_LOGPROB_CHUNK_SIZE': '256'})", self.cellules(self.noyau_avec("--chunk-logprob", "256"))[0][2])

    @unittest.skipUnless(os.path.isfile(os.path.join(REP_PAR3L, "freud-arc-rep-par3l.ipynb")), "rep-par3l absent")
    def test_cellule_serveur_identique_a_celle_de_rep_par3l(self):
        """Memes drapeaux, meme drafter, meme venv : le texte du serveur de la sonde == celui de rep-par3l, moins ce qu'on sait."""
        src, _ = self.cellules()
        # seule difference d'environnement voulue : les tranches de logprobs d'entree (voir genere_sonde.cellule_serveur)
        sonde = src[2].replace(", 'SGLANG_LOGPROB_CHUNK_SIZE': '512'})", "})").split("\n")
        with open(os.path.join(REP_PAR3L, "freud-arc-rep-par3l.ipynb"), encoding="utf-8") as f:
            nb = json.load(f)
        cellule = nb["cells"][2]["source"]
        cellule = "".join(cellule) if isinstance(cellule, list) else cellule
        ref = cellule.split("    # >>> LORA")[0].rstrip().split("\n")  # le bloc LoRA ne nous concerne pas
        ref = [l.replace("'--port', '8100'", "'--port', '8000'").replace(
            "JOURNAL = '/kaggle/working/serveur.log'", "JOURNAL = TRAVAIL + '/serveur_base.log'") for l in ref]
        ref = [l.split("   # 26/10 : 16 lecteurs")[0] for l in ref]  # commentaire ajoute a la main dans le notebook
        ref = [l for l in ref if l.strip()]
        # le notebook de reference s'arrete a la creation du fil de prechauffe ; la sonde y ajoute l'attente de sa cellule
        sonde = [l for l in sonde if l.strip()]
        debut = [l for l in sonde if not l.startswith("try:")]  # on retire l'enveloppe try/except
        i_fin = next(i for i, l in enumerate(debut) if "t0 = time.time(); pret = False" in l)
        corps = debut[:i_fin]
        # la cellule de reference commence par "if SOUMISSION or REPETITION:" (4 espaces de retrait aussi)
        ref = ref[1:]
        self.assertEqual(corps, ref)

    def test_notebook_de_bout_en_bout_avec_le_faux_moteur(self):
        """Les cellules 1, 3 et 4 DU NOTEBOOK GENERE, executees telles quelles ; la cellule 2 (installation du vrai moteur) est
        remplacee par le lancement du faux serveur sous les memes noms (args, env, serveur, pret, T_CHARGE, JOURNAL)."""
        src, _ = self.cellules()
        entree = self.chemin("kaggle_input", "datasets", "cakpovital", "freud-arc-elagage")
        shutil.copytree(self.jeu, entree)
        travail = self.chemin("kaggle_working", "elagage")
        os.environ["SONDE_ENTREE"], os.environ["SONDE_TRAVAIL"] = self.chemin("kaggle_input"), travail
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("SONDE_ENTREE", "SONDE_TRAVAIL", "SONDE_LIMITE_S")])
        avant_chemin = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), avant_chemin))
        ns = {"__name__": "__main__"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src[1], "cellule 1", "exec"), ns)
            S = ns["SONDE"]
            S.pas_s, S.arret_s = 0.2, 40
            self.assertEqual(S.limite_s, 7800)  # 130 min (26/10 : deux chargements jusqu'a 50 min + mesures)
            self.assertTrue(os.path.isfile(os.path.join(travail, "sequences.json")))
            # cellule 2 remplacee : memes noms que ceux que la vraie cellule laisse dans l'espace de noms
            port = 8000
            if S.port_occupe():
                self.skipTest("le port 8000 est deja pris sur cette machine")
            S.url = "http://127.0.0.1:%d" % port
            args = [sys.executable, os.path.join(ICI, "faux_sglang.py"), str(port)]
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FREUD_ELAGAGE_PLAN")}
            env.update(FAUX_CHARGE_S="0.3")
            journal = os.path.join(travail, "serveur_base.log")
            with open(journal, "w") as f:
                serveur = subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            self.processus.append(serveur)
            t = time.time()
            while time.time() - t < 20 and not S.port_occupe():
                time.sleep(0.1)
            ns.update(args=args, env=env, serveur=serveur, pret=True, T_CHARGE=0.6, JOURNAL=journal, ROUES="")
            exec(compile(src[3], "cellule 3", "exec"), ns)
            exec(compile(src[4], "cellule 4", "exec"), ns)
        r = S.resume
        self.assertEqual((r["etat"], r["phases"]["base"]["ok"], r["phases"]["K384"]["ok"]), ("termine", True, True))
        self.assertEqual(r["comparaisons"]["K384"]["verdict"], "BON")
        self.assertEqual(r["sequences"]["n"], 44)  # 4 (sonde HF) + 40 (contextes hors calibration)
        self.assertEqual(r["sequences"]["n_utilisees"], 44)
        self.assertEqual(r["setup"]["manifeste"]["plans"]["K384"]["k"], 384)
        c = r["comparaisons"]["K384"]
        self.assertEqual(set(c["par_groupe"]), {"probe_hf", gs.GROUPE_INEDITS_EVAL, gs.GROUPE_INEDITS_TRAIN, gs.GROUPE_VUS})
        self.assertEqual((c["n_sequences"], c["n_sequences_verdict"], c["n_sequences_informatives"]), (44, 40, 4))  # la sonde HF : hors verdict
        self.assertIn("(informatif, hors verdict)", S.texte_resume())
        self.assertIn("contre HF", S.texte_resume())
        # le serveur elague a recu le VRAI plan par PYTHONPATH + FREUD_ELAGAGE_PLAN : le vrai sitecustomize s'est execute au demarrage
        j = lire(os.path.join(travail, "serveur_K384.log"))
        self.assertIn("num_experts 512 -> 384", j)
        self.assertFalse(S.port_occupe())
        self.assertTrue(os.path.isfile(os.path.join(travail, "RESUME.txt")))
        # les logprobs ont ete pris sur les VRAIS contextes (8 000 jetons au plus) : 4 x 2048 + les 40 de l'evaluation
        with open(os.path.join(travail, "base.json")) as f:
            base = json.load(f)
        with open(os.path.join(travail, "patch", "sequences_eval.json")) as f:
            eval_ids = json.load(f)
        self.assertEqual(sum(s["n"] for s in base["sequences"]), 4 * 2048 + sum(len(s["ids"]) for s in eval_ids))
        self.assertEqual([s.get("informatif") for s in base["sequences"][:4]], [True] * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
