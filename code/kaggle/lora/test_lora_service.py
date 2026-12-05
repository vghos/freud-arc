#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests CPU de l'option --lora des notebooks (porte TCP, service LoRA, superviseur du notebook, generateurs).

    python test_lora_service.py [porte] [unites] [service] [bloc] [linux] [generateurs]      # sans argument : tout
Interpreteur : celui du venv de test (torch CPU + transformers 5.16 + safetensors) ; PYTHONIOENCODING=utf-8.
Les parties sans torch (porte, bloc, linux, generateurs) tournent aussi sous Linux, comme le notebook (Python 3.12), par exemple :
    docker run --rm -v E:\\arc-agi-3:/repo:ro -w /repo/kaggle/lora python:3.12-slim python test_lora_service.py porte bloc linux generateurs

  porte        relais TCP : refus avant l'ouverture, demi-fermeture, flux SSE, corps de 6 Mo, 40 connexions, depart du client
               propage au serveur, serveur absent puis revenu ;
  unites       fonctions pures de service_lora.py (sonde tronquee et remise a l'echelle, verdict, etat 'revenu a la base'...) ;
  service      le service LoRA contre le FAUX serveur SGLang de fusion_push.py (modele jouet) : succes en sous-processus (ligne de
               commande, code de sortie, etat JSON), puis, en processus, un serveur qui saute des noms, qui refuse toute mise a jour,
               qui tombe en route, qui meurt, qui ne rend pas les mesures, sans sonde, LoRA absente, effet invisible ;
  bloc         le bloc ajoute au notebook, execute avec de faux service / faux serveur : porte fermee pendant le service, ouverte
               apres, relance du serveur si l'etat est inconnu, delai total, plantage du service ;
  generateurs  genere.py et banc_parallele.py avec --lora (cellules compilables, port interne, sources Kaggle) et SANS --lora
               (rep-par1 regenere a l'octet pres).
"""
import argparse
import base64
import copy
import gc
import glob
import hashlib
import http.server
import importlib.util
import json
import os
import pickle
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
SV5 = os.path.join(RACINE, "kaggle", "soumission_v5")
ECHECS = []
T0 = time.time()


def ok(nom, cond, detail=""):
    print("[%6.1f s] %s %s%s" % (time.time() - T0, "PASS" if cond else "FAIL", nom, (" : " + str(detail)[:300]) if detail != "" else ""), flush=True)
    if not cond:
        ECHECS.append(nom)
    return cond


def charge(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def port_libre():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def attend(cond, delai=20.0, pas=0.1):
    t = time.time()
    while time.time() - t < delai:
        try:
            if cond():
                return True
        except Exception:
            pass
        time.sleep(pas)
    return False


# ====================================================================================================================
# 1. PORTE TCP
# ====================================================================================================================
class Dorsal(socketserver.ThreadingTCPServer):
    """Faux serveur HTTP a octets crus : /ok, /sse (5 evenements espaces), /echo (renvoie le corps), /hang (attend le depart du client)."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port):
        self.ferme_a = []
        srv = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                s = self.request
                tampon = b""
                while b"\r\n\r\n" not in tampon:
                    d = s.recv(65536)
                    if not d:
                        return
                    tampon += d
                tete, _, reste = tampon.partition(b"\r\n\r\n")
                ligne = tete.split(b"\r\n")[0].decode()
                chemin = ligne.split(" ")[1]
                n = 0
                for l in tete.split(b"\r\n")[1:]:
                    if l.lower().startswith(b"content-length:"):
                        n = int(l.split(b":")[1])
                corps = reste
                while len(corps) < n:
                    d = s.recv(1 << 20)
                    if not d:
                        return
                    corps += d
                if chemin == "/ok":
                    s.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                elif chemin == "/echo":
                    s.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(corps) + corps)
                elif chemin == "/sse":
                    s.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                    for i in range(5):
                        piece = b"data: %d\n\n" % i
                        s.sendall(b"%x\r\n" % len(piece) + piece + b"\r\n")
                        time.sleep(0.15)
                    s.sendall(b"0\r\n\r\n")
                elif chemin == "/hang":
                    while True:
                        try:
                            d = s.recv(4096)
                        except OSError:
                            d = b""
                        if not d:
                            srv.ferme_a.append(time.time())
                            return
        super().__init__(("127.0.0.1", port), H)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def arrete(self):
        self.shutdown()
        self.server_close()


def requete_brute(port, chemin, corps=b"", demi_fermeture=False, delai=30.0, instants=None):
    s = socket.create_connection(("127.0.0.1", port), timeout=delai)
    s.sendall(("POST" if corps else "GET").encode() + b" " + chemin.encode() + b" HTTP/1.1\r\nHost: x\r\nContent-Length: " +
              str(len(corps)).encode() + b"\r\n\r\n" + corps)
    if demi_fermeture:
        s.shutdown(socket.SHUT_WR)
    rep = b""
    while True:
        d = s.recv(1 << 20)
        if not d:
            break
        rep += d
        if instants is not None:
            instants.append((time.time(), len(rep)))
    s.close()
    return rep


def test_porte():
    print("=== PORTE TCP")
    p_pub, p_int = port_libre(), port_libre()
    try:
        socket.create_connection(("127.0.0.1", p_pub), timeout=1).close()
        ok("porte : avant le lancement du relais, rien n'ecoute", False)
    except OSError:
        ok("porte : avant le lancement du relais, rien n'ecoute (connexion refusee)", True)
    dorsal = Dorsal(p_int)
    relais = subprocess.Popen([sys.executable, os.path.join(ICI, "porte_tcp.py"), "--ecoute", str(p_pub), "--vers", str(p_int),
                               "--bilan-s", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        def ecoute():
            socket.create_connection(("127.0.0.1", p_pub), timeout=1).close()
            return True
        ok("porte : le relais ecoute apres son lancement", attend(ecoute, 20))
        rep = requete_brute(p_pub, "/ok")
        ok("porte : GET transmis", rep.endswith(b"ok") and rep.startswith(b"HTTP/1.1 200"), rep[:60])
        rep = requete_brute(p_pub, "/ok", demi_fermeture=True)
        ok("porte : demi-fermeture du client (requete puis SHUT_WR) : la reponse arrive quand meme", rep.endswith(b"ok"), rep[:60])
        inst = []
        t = time.time()
        rep = requete_brute(p_pub, "/sse", instants=inst)
        ok("porte : flux SSE complet (5 evenements)", rep.count(b"data: ") == 5, rep[-80:])
        premier = next((a for a, n in inst if n >= 60), None)
        ok("porte : le flux arrive au fil de l'eau, pas d'un bloc a la fin", premier is not None and premier - t < 0.5 and inst[-1][0] - t > 0.55,
           (round((premier or 0) - t, 2), round(inst[-1][0] - t, 2)))
        corps = os.urandom(6 * 1024 * 1024)
        rep = requete_brute(p_pub, "/echo", corps)
        ok("porte : corps de 6 Mo renvoye intact (contre-pression)", rep.partition(b"\r\n\r\n")[2] == corps, len(rep))
        resultats = []

        def une():
            resultats.append(requete_brute(p_pub, "/ok").endswith(b"ok"))
        ths = [threading.Thread(target=une) for _ in range(40)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        ok("porte : 40 connexions simultanees", len(resultats) == 40 and all(resultats), (len(resultats), sum(resultats)))
        avant = len(dorsal.ferme_a)
        s = socket.create_connection(("127.0.0.1", p_pub), timeout=5)
        s.sendall(b"GET /hang HTTP/1.1\r\nHost: x\r\n\r\n")
        time.sleep(0.4)
        s.close()
        ok("porte : le depart du client est propage au serveur (SGLang abandonnerait la requete)",
           attend(lambda: len(dorsal.ferme_a) > avant, 5), len(dorsal.ferme_a))
        dorsal.arrete()
        t = time.time()
        try:
            rep = requete_brute(p_pub, "/ok", delai=5)
        except OSError:
            rep = b""
        ok("porte : serveur absent -> la connexion est fermee vite, sans bloquer", rep == b"" and time.time() - t < 3, round(time.time() - t, 2))
        ok("porte : le relais survit au serveur absent", relais.poll() is None)
        dorsal = Dorsal(p_int)
        ok("porte : serveur revenu -> les requetes passent a nouveau", attend(lambda: requete_brute(p_pub, "/ok").endswith(b"ok"), 10))
    finally:
        relais.kill()
        relais.wait()
        try:
            dorsal.arrete()
        except Exception:
            pass
    try:
        socket.create_connection(("127.0.0.1", p_pub), timeout=1).close()
        ok("porte : relais arrete -> connexion refusee", False)
    except OSError:
        ok("porte : relais arrete -> connexion refusee", True)
    # le port public deja pris : sortie 3 avec un message clair
    occupe = socket.socket()
    occupe.bind(("127.0.0.1", 0))
    occupe.listen(1)
    r = subprocess.run([sys.executable, os.path.join(ICI, "porte_tcp.py"), "--ecoute", str(occupe.getsockname()[1]), "--vers", str(p_int),
                        "--bilan-s", "0"], capture_output=True, text=True, timeout=30)
    occupe.close()
    ok("porte : port public deja pris -> code 3 et message", r.returncode == 3 and "IMPOSSIBLE" in r.stdout, (r.returncode, r.stdout[-100:]))


# ====================================================================================================================
# 2. FONCTIONS PURES DU SERVICE
# ====================================================================================================================
def charge_service():
    sys.path.insert(0, ICI)
    return charge("service_lora", os.path.join(ICI, "service_lora.py"))


def test_unites(SL):
    print("=== UNITES")
    d = tempfile.mkdtemp(prefix="lora_unites_")
    ids = list(range(100, 140))
    probe = [{"ids": ids, "lp_lora": [-1.0 - 0.1 * (i % 3) for i in range(39)], "lp_base": [-1.0] * 39, "gain": 1.0},
             {"ids": ids[:20], "lp_lora": [-0.5] * 19, "lp_base": [-0.6] * 19, "gain": 1.0}]
    chemin = os.path.join(d, "probe_hf.json")
    json.dump(probe, open(chemin, "w"))
    p, gains = SL.charge_sonde(chemin, 1, 30, 1.0)
    ok("sonde : tronquee a n=1 sequence de 30 jetons, logprobs alignes (29)", len(p) == 1 and len(p[0]["ids"]) == 30 and len(p[0]["lp_lora"]) == 29,
       (len(p), len(p[0]["ids"])))
    p2, _ = SL.charge_sonde(chemin, 4, 512, 2.0)
    eff = [a - b for a, b in zip(p2[0]["lp_lora"], p2[0]["lp_base"])]
    eff1 = [a - b for a, b in zip(probe[0]["lp_lora"], probe[0]["lp_base"])]
    ok("sonde : gain de fusion 2 pour une sonde a gain 1 -> effet attendu double (premier ordre)",
       all(abs(x - 2 * y) < 1e-9 for x, y in zip(eff, eff1)) and p2[0]["gain"] == 2.0)
    mauvais = os.path.join(d, "mauvais.json")
    json.dump([{"ids": ids, "lp_lora": [0.0] * 5, "lp_base": [0.0] * 5}], open(mauvais, "w"))
    try:
        SL.charge_sonde(mauvais, 4, 512, 1.0)
        ok("sonde : longueurs incoherentes -> erreur", False)
    except ValueError as e:
        ok("sonde : longueurs incoherentes -> erreur", "incoherente" in str(e), str(e)[:80])
    # verdicts : on s'appuie sur fusion_push (charge ci-dessous) ; ici la logique propre au service
    m_sain = {"effet_serveur_moy_abs": 0.002, "effet_hf_moy_abs": 0.001}
    m_fou = {"effet_serveur_moy_abs": 0.8, "effet_hf_moy_abs": 0.001}
    inconc = "INCONCLUANT : l'effet de la LoRA vu par HF est < 0,01 nat par jeton"
    ok("verdict : PRIS -> garder", SL.accepte({}, "PRIS", None, "garde")[0] is True)
    ok("verdict : PRIS mais decodage incoherent -> retirer", SL.accepte({}, "PRIS", "DECODAGE INCOHERENT : ...", "garde")[0] is False)
    ok("verdict : decodage non mesurable n'empeche pas de garder", SL.accepte({}, "PRIS", "NON MESURABLE : x", "garde")[0] is True)
    ok("verdict : INCONCLUANT + serveur sain + politique garde -> garder", SL.accepte(m_sain, inconc, None, "garde")[0] is True)
    ok("verdict : INCONCLUANT + serveur sain + politique retire -> retirer", SL.accepte(m_sain, inconc, None, "retire")[0] is False)
    ok("verdict : INCONCLUANT mais serveur deraille -> retirer", SL.accepte(m_fou, inconc, None, "garde")[0] is False)
    for v in ("NON PRIS : x", "PARTIEL : x", "BRUITE : x", "INCOHERENT : x"):
        ok("verdict : %s -> retirer" % v.split(" ")[0] + " " + v.split(" ")[1], SL.accepte({}, v, None, "garde")[0] is False)
    avant = [[[-1.0, -2.0, -3.0]], [[-1.0 + 1e-4, -2.0, -3.0]]]
    r, det = SL.est_revenu_a_la_base(avant, [[[-1.0, -2.0, -3.0]]])
    ok("etat : logprobs identiques (au bruit pres) -> revenu a la base", r, det)
    r, det = SL.est_revenu_a_la_base(avant, [[[-1.0, -2.3, -3.0]]])
    ok("etat : un jeton a 0,3 nat d'ecart -> pas revenu a la base", not r, det)
    rel, jug = SL.compare_spec({"longueur_acceptation": 2.0}, {"longueur_acceptation": 1.7})
    ok("acceptation MTP : baisse de 15 % -> jugement BAISSE", rel == -0.15 and jug.startswith("BAISSE"), (rel, jug))
    rel, jug = SL.compare_spec({"longueur_acceptation": 2.0}, {"longueur_acceptation": 1.95})
    ok("acceptation MTP : baisse de 2,5 % -> OK", jug.startswith("OK"), (rel, jug))
    ok("acceptation MTP : mesure absente -> non mesurable", SL.compare_spec({"erreur": "x"}, {"longueur_acceptation": 2.0})[0] is None)
    # choix du dossier de travail et de la LoRA
    lib, notes = SL.choisit_travail(os.path.join(d, "ov"), 1e3)
    ok("travail : dossier demande retenu s'il y a la place", lib == os.path.join(d, "ov"), notes)
    lib, notes = SL.choisit_travail(os.path.join(d, "ov"), 1e18)
    ok("travail : plus de place nulle part -> on essaie quand meme le dossier demande", lib == os.path.join(d, "ov"), notes)
    open(os.path.join(d, "lora_retenue.safetensors"), "wb").write(b"x")
    open(os.path.join(d, "lora_final.safetensors"), "wb").write(b"y")
    ok("lora : dossier -> lora_retenue.safetensors", SL.resout_lora(d).endswith("lora_retenue.safetensors"))
    ok("lora : motif glob avec ** -> prefere 'retenue'", SL.resout_lora(os.path.join(d, "**", "lora_*.safetensors")).endswith("lora_retenue.safetensors"))
    try:
        SL.resout_lora(os.path.join(d, "n_existe_pas", "*.safetensors"))
        ok("lora : introuvable -> erreur", False)
    except RuntimeError as e:
        ok("lora : introuvable -> erreur", "introuvable" in str(e))
    # processus_vivant n'a de sens que sous Linux ; ailleurs il rend True
    ok("pid : sous Windows on suppose vivant", SL.processus_vivant(123456) is True or sys.platform.startswith("linux"))
    # fusion_push : candidat voisin du fichier LoRA prefere
    voisin = os.path.join(d, "jeu_a")
    autre = os.path.join(d, "jeu_b")
    os.makedirs(voisin)
    os.makedirs(autre)
    shutil.copy(os.path.join(ICI, "fusion_push.py"), os.path.join(autre, "fusion_push.py"))
    shutil.copy(os.path.join(ICI, "fusion_push.py"), os.path.join(voisin, "fusion_push.py"))
    sys.modules.pop("fusion_push", None)
    sys.path[:] = [x for x in sys.path if x not in (ICI, autre, voisin)]
    _, chemin_fp = SL.charge_fusion_push(None, os.path.join(d, "**", "fusion_push.py"), pres_de=os.path.join(autre, "lora.safetensors"))
    ok("fusion_push : le candidat voisin de la LoRA est prefere", os.path.dirname(chemin_fp) == autre, chemin_fp)
    sys.modules.pop("fusion_push", None)
    sys.path[:] = [x for x in sys.path if x not in (ICI, autre, voisin)]


# ====================================================================================================================
# 3. SERVICE CONTRE LE FAUX SERVEUR SGLANG
# ====================================================================================================================
class Intercepteur(object):
    """Petit serveur HTTP place devant le faux SGLang pour provoquer des pannes : politique(chemin, corps, self) rend None (on
    transmet), (code, texte) (on repond a la place du serveur) ou \"mort\" (connexion coupee sans reponse)."""

    def __init__(self, cible_url):
        self.cible = cible_url
        self.politique = None
        self.n_maj = 0
        self.journal = []
        dehors = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def passe(self, methode):
                n = int(self.headers.get("Content-Length", 0) or 0)
                corps = self.rfile.read(n) if n else b""
                if self.path == "/update_weights_from_tensor":
                    dehors.n_maj += 1
                dehors.journal.append(self.path)
                dec = dehors.politique(self.path, corps, dehors) if dehors.politique else None
                if dec == "mort":
                    self.connection.close()
                    return
                if dec is not None:
                    code, txt = dec
                    data = txt.encode()
                else:
                    req = urllib.request.Request(dehors.cible + self.path, data=corps if methode == "POST" else None, method=methode,
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=300) as r:
                            code, data = r.status, r.read()
                    except urllib.error.HTTPError as e:
                        code, data = e.code, e.read()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.passe("GET")

            def do_POST(self):
                self.passe("POST")
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.th.start()

    def url(self):
        return "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def stop(self):
        self.httpd.shutdown()


def prepare_jouet(torch, FP, SL, d):
    """Checkpoint jouet bf16, deux LoRA (effet net / effet invisible) et leurs sondes HF, modele 'serveur' de base."""
    sys.path.insert(0, ICI)
    import train_lora as TL
    TL.installe_indexeur_rapide()
    dev = torch.device("cpu")
    base = TL.modele_jouet(0, dtype=torch.bfloat16)
    ck = os.path.join(d, "ckpt")
    base.save_pretrained(ck)
    del base
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Q4
    tr = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
    tr.eval()
    for p in tr.parameters():
        p.requires_grad_(False)
    TL.injecte_lora(tr, "attn+shared", r=4, alpha=8, min_layer=0, seed=1)
    gb = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for n_, p in tr.named_parameters():
            if n_.endswith(".lora_B"):
                p.copy_(torch.randn(p.shape, generator=gb) * 0.3)
    gg = torch.Generator().manual_seed(2)
    seqs = [torch.randint(10, 290, (n,), generator=gg).tolist() for n in (48, 64, 56)]
    sorties = {}
    for nom, facteur in (("net", 1.0), ("faible", 0.002)):
        dd = os.path.join(d, nom)
        os.makedirs(dd)
        with torch.no_grad():
            if facteur != 1.0:
                for n_, p in tr.named_parameters():
                    if n_.endswith(".lora_B"):
                        p.mul_(facteur)
        TL.exporte_safetensors(TL.etat_lora(tr), os.path.join(dd, "lora_retenue.safetensors"), 4, 8)
        TL.ecrit_probe(tr, seqs, dev, os.path.join(dd, "probe_hf.json"), gain=1.0)
        sorties[nom] = dd
    del tr
    gc.collect()
    srv_model = Q4.from_pretrained(ck, dtype=torch.bfloat16, device_map={"": "cpu"})
    srv_model.eval()
    TL.LORA_ACTIF[0] = False
    return TL, ck, sorties, srv_model, dev


def lit_json(chemin):
    return json.load(open(chemin, encoding="utf-8"))


def lance_service(SL, url, ck, dd, statut, extra=(), travail=None):
    argv = ["run", "--model", ck, "--lora", os.path.join(dd, "lora_retenue.safetensors"), "--url", url, "--statut", statut,
            "--code", ICI, "--device", "cpu", "--chunk-mb", "0.02", "--travail", travail or os.path.join(os.path.dirname(statut), "ov"),
            "--probe-len", "512", "--n-decode", "1", "--n-new-decode", "8", "--threads", "2", "--delai-serveur", "30",
            "--shard-gb", "0.0001"] + list(extra)
    return SL.executer(SL.construit_parseur().parse_args(argv)), lit_json(statut)


def test_service(SL):
    print("=== SERVICE LORA (modele jouet, faux serveur SGLang)")
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, ICI)
    FP, _ = SL.charge_fusion_push(ICI, None)
    d = tempfile.mkdtemp(prefix="lora_service_")
    TL, ck, dirs, srv_model, dev = prepare_jouet(torch, FP, SL, d)
    torch.multiprocessing.set_sharing_strategy("file_system")
    etat_base = {k: v.clone() for k, v in srv_model.state_dict().items()}

    def calc(ids):
        return TL.logprobs_sequence(srv_model, ids, dev)

    def decode_glouton(ids, n):
        suite, sortie = list(ids), []
        for _ in range(n):
            with torch.no_grad():
                lg = srv_model(input_ids=torch.tensor([suite]), use_cache=False).logits[0, -1].float()
            lp = torch.log_softmax(lg, -1)
            t_ = int(lp.argmax())
            sortie.append((float(lp[t_]), t_))
            suite.append(t_)
        return sortie
    faux = FP.FauxSGLang(srv_model, calc, decode=decode_glouton)
    inter = Intercepteur(faux.url())

    def remet_a_zero():
        with torch.no_grad():
            srv_model.load_state_dict(etat_base)
        faux.saute = None
        inter.politique = None
        inter.n_maj = 0
        inter.journal.clear()

    def ecart_base():
        with torch.no_grad():
            return max(float((srv_model.state_dict()[k].float() - v.float()).abs().max()) for k, v in etat_base.items())

    def dossier():
        x = tempfile.mkdtemp(dir=d, prefix="sc_")
        return x, os.path.join(x, "statut.json")

    try:
        # ---- S1 : succes, en SOUS-PROCESSUS (ligne de commande, code de sortie, fichier d'etat)
        remet_a_zero()
        x, statut = dossier()
        cmd = [sys.executable, os.path.join(ICI, "service_lora.py"), "run", "--model", ck, "--lora", os.path.join(dirs["net"], "lora_retenue.safetensors"),
               "--url", inter.url(), "--statut", statut, "--code", ICI, "--device", "cpu", "--chunk-mb", "0.02", "--travail", os.path.join(x, "ov"),
               "--probe-len", "512", "--n-decode", "2", "--n-new-decode", "8", "--threads", "2", "--delai-serveur", "30", "--shard-gb", "0.0001",
               "--rapport-fusion", os.path.join(x, "rapport.json")]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
        st = lit_json(statut)
        ok("S1 sous-processus : code de sortie 0", r.returncode == 0, (r.returncode, r.stdout[-300:], r.stderr[-300:]))
        ok("S1 la derniere ligne imprimee est le marqueur LORA_FIN 0 (le superviseur du notebook s'en sert)",
           r.stdout.strip().splitlines()[-1].endswith("LORA_FIN 0"), r.stdout.strip().splitlines()[-1:])
        ok("S1 etat JSON : lora_appliquee, etat_poids=lora, code_sortie=0", st["lora_appliquee"] is True and st["etat_poids"] == "lora" and st["code_sortie"] == 0,
           {k: st.get(k) for k in ("lora_appliquee", "etat_poids", "code_sortie", "motif")})
        c = st["etapes"]["controle"]
        ok("S1 verdict PRIS, cosinus >= 0,9, pente ~ 1", c["verdict"] == "PRIS" and c["trois_voies"]["cosinus"] >= 0.9 and 0.7 <= c["trois_voies"]["pente"] <= 1.3,
           {k: c["trois_voies"][k] for k in ("cosinus", "pente", "effet_hf_moy_abs", "effet_serveur_moy_abs")})
        ok("S1 accord absolu serveur/HF ecrit (avant_vs_hf_base, apres_vs_hf_lora)", {"avant_vs_hf_base", "apres_vs_hf_lora", "apres_vs_hf_base"} <= set(c["accord_absolu"]),
           c["accord_absolu"])
        ok("S1 chronologie : fusion, attente, mesures, poussee presentes", all(k in st["etapes"] for k in ("fusion", "attente_serveur", "mesures_avant", "poussee", "controle")))
        ok("S1 la poussee a envoye plusieurs morceaux, tous acceptes, flush_cache=false, disable_draft_model=true",
           st["etapes"]["poussee"]["mises_a_jour"]["envoyees"] >= 4 and st["etapes"]["poussee"]["mises_a_jour"]["refusees"] == 0
           and all(not j["flush"] and j["draft"] for j in faux.journal if j["route"] == "update"), st["etapes"]["poussee"]["mises_a_jour"])
        ok("S1 rapport de fusion copie", os.path.exists(os.path.join(x, "rapport.json")))
        mtp = st["etapes"].get("acceptation_mtp", {})
        ok("S1 acceptation MTP mesuree avant / apres (faux serveur : 2,0 partout, variation 0)", mtp.get("variation_relative") == 0.0
           and mtp["avant"]["longueur_acceptation"] == 2.0 and mtp["jugement"].startswith("OK"), mtp)
        ok("S1 serialiseur consigne (secours dans le venv de test, sans sglang)", st.get("serialiseur") == "secours", st.get("serialiseur"))
        ok("S1 le serveur est bien passe aux poids LoRA (ecart a la base > 0)", ecart_base() > 0.0, ecart_base())
        probe = lit_json(os.path.join(dirs["net"], "probe_hf.json"))
        lp = calc(probe[0]["ids"])
        e_lora = sum(abs(a - b) for a, b in zip(lp, probe[0]["lp_lora"])) / len(lp)
        e_base = sum(abs(a - b) for a, b in zip(lp, probe[0]["lp_base"])) / len(lp)
        ok("S1 les logprobs du serveur sont ceux de HF AVEC la LoRA (pas ceux de la base)", e_lora < e_base and e_lora < 0.1, (round(e_lora, 4), round(e_base, 4)))

        # ---- S2 : le serveur SAUTE les shared_expert -> PARTIEL -> retour arriere prouve
        remet_a_zero()
        faux.saute = r"shared_expert"
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S2 serveur qui saute des noms : code 10, LoRA non appliquee, poids de base", code == 10 and st["lora_appliquee"] is False and st["etat_poids"] == "base",
           (code, st["motif"][:200]))
        ok("S2 verdict PARTIEL enregistre", st["etapes"]["controle"]["verdict"].startswith("PARTIEL"), st["etapes"]["controle"]["verdict"][:60])
        ok("S2 retour arriere PROUVE (logprobs identiques a ceux d'avant)", st["etapes"]["verif_retour_arriere"]["identique_a_avant"] is True,
           st["etapes"].get("verif_retour_arriere"))
        ok("S2 le serveur est revenu aux poids de base (ecart exact 0)", ecart_base() == 0.0, ecart_base())

        # ---- S3 : le serveur REFUSE toute mise a jour (HTTP 400), sonde presente -> reste en base, sans retour arriere inutile
        remet_a_zero()
        inter.politique = lambda chemin, corps, i: (400, json.dumps({"success": False, "message": "non supporte"})) if chemin == "/update_weights_from_tensor" else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S3 refus de toute mise a jour : code 10, poids de base", code == 10 and st["etat_poids"] == "base" and st["lora_appliquee"] is False, (code, st["motif"][:200]))
        ok("S3 le service a verifie par les logprobs que rien n'a bouge", st["etapes"].get("etat_apres_echec", {}).get("identique_a_avant") is True, st["etapes"].get("etat_apres_echec"))
        ok("S3 une seule mise a jour tentee (pas de retour arriere superflu)", inter.n_maj == 1, inter.n_maj)

        # ---- S4 : meme refus, SANS sonde (--sans-controle) : retour arriere tente, refuse aussi, rien n'a ete accepte -> base
        remet_a_zero()
        inter.politique = lambda chemin, corps, i: (400, json.dumps({"success": False, "message": "non supporte"})) if chemin == "/update_weights_from_tensor" else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut, extra=["--sans-controle"])
        ok("S4 refus sans sonde : code 10 (aucune mise a jour jamais acceptee => rien d'ecrit)", code == 10 and st["etat_poids"] == "base", (code, st["motif"][:240]))
        ok("S4 le retour arriere a bien ete tente", "retour_arriere" in st["etapes"] and inter.n_maj == 2, (inter.n_maj, list(st["etapes"])))

        # ---- S5 : le 2e morceau echoue (500) puis le serveur redevient sain : retour arriere et preuve
        remet_a_zero()
        etat_pannes = {"envoyees": 0, "reparee": False}

        def tombe_au_2e(chemin, corps, i):
            if chemin == "/update_weights_from_tensor":
                etat_pannes["envoyees"] += 1
                if etat_pannes["envoyees"] == 2:
                    return 500, "boom"
            return None
        inter.politique = tombe_au_2e
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S5 echec au 2e morceau puis retour arriere : code 10, poids de base prouves",
           code == 10 and st["etat_poids"] == "base" and st["etapes"]["verif_retour_arriere"]["identique_a_avant"] is True, (code, st["motif"][:200]))
        ok("S5 le serveur est revenu aux poids de base (ecart exact 0)", ecart_base() == 0.0, ecart_base())

        # ---- S6 : le 2e morceau echoue ET le retour arriere echoue aussi -> etat inconnu, code 20
        remet_a_zero()
        etat_pannes["envoyees"] = 0
        inter.politique = lambda chemin, corps, i: (500, "boom") if (chemin == "/update_weights_from_tensor" and i.n_maj >= 2) else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S6 echec de la poussee ET du retour arriere : code 20, etat_poids=inconnu", code == 20 and st["etat_poids"] == "inconnu", (code, st["etat_poids"], st["motif"][:200]))

        # ---- S7 : le serveur MEURT pendant la poussee (connexions coupees) -> code 20
        remet_a_zero()
        inter.politique = lambda chemin, corps, i: "mort" if i.n_maj >= 2 else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S7 serveur mort pendant la poussee : code 20", code == 20 and st["etat_poids"] == "inconnu", (code, st["etat_poids"], st["motif"][:200]))

        # ---- S8 : le serveur ne rend pas les mesures de reference (/generate en 500) : par prudence, pas de LoRA
        remet_a_zero()
        inter.politique = lambda chemin, corps, i: (500, "pas de logprobs") if chemin == "/generate" else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut)
        ok("S8 mesures de reference impossibles : code 10, rien n'a ete envoye", code == 10 and inter.n_maj == 0 and st["etat_poids"] == "base", (code, inter.n_maj, st["motif"][:160]))
        remet_a_zero()
        inter.politique = lambda chemin, corps, i: (500, "pas de logprobs") if chemin == "/generate" else None
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["net"], statut, extra=["--sans-controle"])
        ok("S8b ... mais avec --sans-controle la LoRA est poussee sans preuve : code 0", code == 0 and st["etat_poids"] == "lora", (code, st["motif"][:200]))

        # ---- S9 : pas de fichier de sonde -> poussee sans preuve, dite clairement
        remet_a_zero()
        x, statut = dossier()
        sans = os.path.join(x, "lora_seule")
        os.makedirs(sans)
        shutil.copy(os.path.join(dirs["net"], "lora_retenue.safetensors"), sans)
        code, st = lance_service(SL, inter.url(), ck, sans, statut)
        ok("S9 sans probe_hf.json : LoRA poussee sans preuve (code 0), le motif le dit", code == 0 and "AUCUNE preuve" in st["motif"], (code, st["motif"][:200]))

        # ---- S10 : LoRA introuvable / fusion_push introuvable : code 10, aucun envoi
        remet_a_zero()
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, os.path.join(x, "n_existe_pas"), statut)
        ok("S10 LoRA introuvable : code 10 et motif lisible", code == 10 and "introuvable" in st["motif"], (code, st["motif"][:200]))

        # ---- S11 : effet invisible (INCONCLUANT) : garde par defaut, retire avec --inconcluant retire
        remet_a_zero()
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["faible"], statut)
        ok("S11 effet HF invisible + serveur sain : verdict INCONCLUANT, gardee sans preuve (code 0)",
           code == 0 and st["etapes"]["controle"]["verdict"].startswith("INCONCLUANT"), (code, st["etapes"]["controle"]["verdict"][:80]))
        remet_a_zero()
        x, statut = dossier()
        code, st = lance_service(SL, inter.url(), ck, dirs["faible"], statut, extra=["--inconcluant", "retire"])
        ok("S11b ... avec --inconcluant retire : retour arriere prouve (code 10)",
           code == 10 and st["etapes"]["verif_retour_arriere"]["identique_a_avant"] is True and ecart_base() == 0.0, (code, st["motif"][:200]))

        # ---- S12 : le serveur n'est jamais pret : code 10 apres le delai (aucun envoi), le notebook n'a rien a relancer
        remet_a_zero()
        x, statut = dossier()
        code, st = lance_service(SL, "http://127.0.0.1:%d" % port_libre(), ck, dirs["net"], statut, extra=["--delai-serveur", "3"])
        ok("S12 serveur jamais pret : code 10, motif lisible", code == 10 and "indisponible" in st["motif"], (code, st["motif"][:200]))
    finally:
        inter.stop()
        faux.stop()
        gc.collect()


# ====================================================================================================================
# 4. LE BLOC DU NOTEBOOK (superviseur) AVEC DE FAUX SERVICE ET FAUX SERVEUR
# ====================================================================================================================
FAUX_SERVICE = r'''
import json, os, sys, time
mode = os.environ.get("FAUX_MODE", "ok")
statut = sys.argv[sys.argv.index("--statut") + 1]
def ecrit(d):
    with open(statut, "w") as f:
        json.dump(d, f)
print("faux service lance, mode", mode, flush=True)
time.sleep(float(os.environ.get("FAUX_DUREE", "1.5")))
if mode == "ok":
    ecrit({"etat_poids": "lora", "lora_appliquee": True, "motif": "faux : PRIS"}); print("fini ok", flush=True); sys.exit(0)
if mode == "base":
    ecrit({"etat_poids": "base", "lora_appliquee": False, "motif": "faux : poids de base"}); sys.exit(10)
if mode == "inconnu":
    ecrit({"etat_poids": "inconnu", "lora_appliquee": False, "motif": "faux : etat inconnu"}); sys.exit(20)
if mode == "crash":
    raise SystemExit(1)
if mode == "marque_et_pend":
    ecrit({"etat_poids": "lora", "lora_appliquee": True, "motif": "faux : PRIS mais le processus ne sort pas"})
    print("LORA_FIN 0", flush=True); time.sleep(600)
if mode == "argv":
    open(statut + ".argv", "w").write(json.dumps(sys.argv[1:]))
    ecrit({"etat_poids": "base", "lora_appliquee": False, "motif": "faux : argv enregistre"}); sys.exit(10)
if mode == "pend":
    ecrit({"etat_poids": "inconnu", "lora_appliquee": False, "motif": "faux : bloque en pleine poussee"}); time.sleep(600)
'''

FAUX_SERVEUR = r'''
import http.server, os, sys
port = int(sys.argv[1])
with open(os.environ["FAUX_LANCEMENTS"], "a") as f:
    f.write("lancement %d\n" % os.getpid())
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        corps = b"ok"
        self.send_response(200); self.send_header("Content-Length", str(len(corps))); self.end_headers(); self.wfile.write(corps)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def cfg_test(d, p_pub, p_int, **kw):
    cfg = {"lora": "x", "motif": "/kaggle/input/x/lora_retenue.safetensors", "code_motif": "/kaggle/input/**/fusion_push.py", "gain": 1.0,
           "arrondi": "rn", "exclude": "", "inconcluant": "garde", "sans_controle": False, "port_public": p_pub, "port_interne": p_int,
           "threads": 1, "probe_len": 512, "n_decode": 2, "n_spec": 0, "echec": "base", "attente_fin_s": 30, "delai_total": 600,
           "delai_relance": 60, "pause_relance": 0.2, "guet_porte_s": 0.3, "travail": os.path.join(d, "ov"), "datasets": [], "noyaux": []}
    cfg.update(kw)
    return cfg


def scenario_bloc(LO, mode, attendu, duree_service="1.5", delai_total=None, relance_attendue=False, pause=0.2, cfg_extra=None, ns_extra=None):
    from pathlib import Path
    d = tempfile.mkdtemp(prefix="lora_bloc_")
    p_pub, p_int = port_libre(), port_libre()
    open(os.path.join(d, "faux_serveur.py"), "w").write(FAUX_SERVEUR)
    lancements = os.path.join(d, "lancements.txt")
    cfg = cfg_test(d, p_pub, p_int, **dict({"delai_total": delai_total or 600, "pause_relance": pause}, **(cfg_extra or {})))
    bloc = LO.rend_bloc(cfg, texte_service=FAUX_SERVICE, dossier=d)
    compile(bloc, "bloc", "exec")
    env = dict(os.environ, FAUX_MODE=mode, FAUX_DUREE=duree_service, FAUX_LANCEMENTS=lancements, PYTHONIOENCODING="utf-8")
    args = [sys.executable, os.path.join(d, "faux_serveur.py"), str(p_int)]
    serveur = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    ns = {"os": os, "sys": sys, "time": time, "json": json, "signal": __import__("signal"), "subprocess": subprocess, "urllib": urllib,
          "PY": Path(sys.executable), "MODELE": Path(d), "vue": None, "JOURNAL": os.path.join(d, "serveur.log"), "env": env, "args": args,
          "serveur": serveur, "_prechauffe": lambda *a, **k: None}
    ns.update(ns_extra or {})
    attend(lambda: os.path.exists(lancements) and port_ouvert(p_int), 20)
    exec(bloc, ns)
    res = {"dossier": d}
    time.sleep(0.5)
    res["porte_fermee_pendant_le_service"] = not port_ouvert(p_pub)
    fin = attend(lambda: "superviseur" in (lit_si(os.path.join(d, "lora_statut.json")) or {}), 90)
    res["statut"] = lit_si(os.path.join(d, "lora_statut.json")) or {}
    res["termine"] = fin
    if fin:
        res["porte_ouverte"] = attend(lambda: port_ouvert(p_pub), 10)
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % p_pub, timeout=10) as r:
                res["via_la_porte"] = (r.status, r.read())
        except Exception as e:
            res["via_la_porte"] = repr(e)
    res["lancements"] = len(open(lancements).read().splitlines()) if os.path.exists(lancements) else 0
    res["serveur_remplace"] = ns["serveur"] is not serveur
    ns["_lora_arret"].set()
    time.sleep(0.8)
    for p in (ns["_lora_etat"]["porte"], ns["serveur"], serveur, ns["_lora_etat"]["proc"]):
        try:
            if p is not None and p.poll() is None:
                p.kill()
        except Exception:
            pass
    return res


def port_ouvert(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def lit_si(chemin):
    try:
        return json.load(open(chemin, encoding="utf-8"))
    except Exception:
        return None


def test_bloc():
    print("=== BLOC DU NOTEBOOK (superviseur, porte, relance)")
    LO = charge("lora_option_test", os.path.join(SV5, "lora_option.py"))
    r = scenario_bloc(LO, "ok", "lora")
    ok("bloc/ok : la porte est FERMEE tant que le service tourne", r["porte_fermee_pendant_le_service"])
    ok("bloc/ok : service termine, porte OUVERTE ensuite, requete via la porte servie par le serveur", r["termine"] and r.get("porte_ouverte") and r["via_la_porte"] == (200, b"ok"), r.get("via_la_porte"))
    ok("bloc/ok : etat final = lora, serveur NON relance (1 seul lancement)", r["statut"]["superviseur"]["etat_final"] == "lora" and r["lancements"] == 1 and not r["serveur_remplace"],
       (r["statut"].get("superviseur"), r["lancements"]))
    r = scenario_bloc(LO, "base", "base")
    ok("bloc/base : code 10, etat base : pas de relance, porte ouverte", r["termine"] and r["statut"]["superviseur"]["etat_final"] == "base" and r["lancements"] == 1 and r.get("porte_ouverte"),
       (r["statut"].get("superviseur"), r["lancements"]))
    r = scenario_bloc(LO, "inconnu", "relance")
    ok("bloc/inconnu : etat des poids inconnu -> le serveur est RELANCE (2 lancements, objet remplace) puis la porte s'ouvre",
       r["termine"] and r["lancements"] == 2 and r["serveur_remplace"] and r["statut"]["superviseur"]["etat_final"] == "base_apres_relance" and r.get("porte_ouverte")
       and r["via_la_porte"] == (200, b"ok"), (r["statut"].get("superviseur"), r["lancements"]))
    # la ligne de commande REELLE construite par le bloc doit etre acceptee par l'analyseur du vrai service_lora.py
    r = scenario_bloc(LO, "argv", "base")
    argv = lit_si(os.path.join(r["dossier"], "lora_statut.json.argv")) or []
    SL = charge_service()
    try:
        ns = SL.construit_parseur().parse_args(argv)
        coherent = (ns.cmd == "run" and ns.model == r["dossier"] and ns.url.startswith("http://127.0.0.1:") and ns.gain == 1.0 and ns.arrondi == "rn"
                    and ns.lora == "/kaggle/input/x/lora_retenue.safetensors" and ns.code_motif == "/kaggle/input/**/fusion_push.py"
                    and ns.probe_len == 512 and ns.n_decode == 2 and ns.n_spec == 0 and ns.threads == 1 and ns.pid_serveur > 0 and not ns.sans_controle
                    and ns.inconcluant == "garde" and ns.exclude == "")
        ok("bloc/argv : la commande construite par le bloc est acceptee par l'analyseur de service_lora.py, valeurs conformes", coherent, argv)
    except SystemExit:
        ok("bloc/argv : la commande construite par le bloc est acceptee par l'analyseur de service_lora.py", False, argv)
    r = scenario_bloc(LO, "marque_et_pend", "lora", cfg_extra={"attente_fin_s": 2})
    ok("bloc/marqueur : le service imprime LORA_FIN puis ne sort pas -> arrete apres le delai, verdict lu (lora), porte ouverte",
       r["termine"] and r["statut"]["superviseur"]["etat_final"] == "lora" and r["statut"]["superviseur"]["code_service"] == 0 and r.get("porte_ouverte"),
       r["statut"].get("superviseur"))
    appels = []
    r = scenario_bloc(LO, "base", "base", cfg_extra={"echec": "abort"}, ns_extra={"_LORA_TEST_ABORT": lambda code: appels.append(code)})
    ok("bloc/abort : LoRA non appliquee avec --lora-echec abort -> arret demande (code 3) et la porte reste FERMEE",
       r["termine"] and appels == [3] and r["statut"]["superviseur"]["abandon"] is True and not r.get("porte_ouverte"), (appels, r["statut"].get("superviseur")))
    appels = []
    r = scenario_bloc(LO, "ok", "lora", cfg_extra={"echec": "abort"}, ns_extra={"_LORA_TEST_ABORT": lambda code: appels.append(code)})
    ok("bloc/abort : LoRA appliquee avec --lora-echec abort -> pas d'arret, porte ouverte", r["termine"] and appels == [] and r.get("porte_ouverte"), appels)
    r = scenario_bloc(LO, "crash", "base")
    ok("bloc/crash : le service plante sans rien ecrire -> poids de base, pas de relance, porte ouverte quand meme",
       r["termine"] and r["lancements"] == 1 and r.get("porte_ouverte") and r["statut"]["superviseur"]["etat_final"] == "base", (r["statut"].get("superviseur"), r["lancements"]))
    r = scenario_bloc(LO, "pend", "relance", delai_total=3)
    ok("bloc/delai : service bloque en pleine poussee -> arrete au delai total, serveur relance, porte ouverte",
       r["termine"] and r["lancements"] == 2 and r["statut"]["superviseur"]["etat_final"] == "base_apres_relance" and r.get("porte_ouverte"), (r["statut"].get("superviseur"), r["lancements"]))
    # serveur mort avant la fin du service (code 0 mais serveur disparu) -> relance
    d_ok = scenario_bloc_serveur_mort(LO)
    ok("bloc/serveur mort : service 'ok' mais serveur disparu entre-temps -> relance, porte ouverte",
       d_ok["termine"] and d_ok["lancements"] == 2 and d_ok.get("porte_ouverte"), (d_ok["statut"].get("superviseur"), d_ok["lancements"]))


def scenario_bloc_serveur_mort(LO):
    """Meme montage, mais on tue le faux serveur pendant que le faux service 'travaille'."""
    from pathlib import Path
    d = tempfile.mkdtemp(prefix="lora_bloc_mort_")
    p_pub, p_int = port_libre(), port_libre()
    open(os.path.join(d, "faux_serveur.py"), "w").write(FAUX_SERVEUR)
    lancements = os.path.join(d, "lancements.txt")
    cfg = cfg_test(d, p_pub, p_int)
    env = dict(os.environ, FAUX_MODE="ok", FAUX_DUREE="3", FAUX_LANCEMENTS=lancements, PYTHONIOENCODING="utf-8")
    args = [sys.executable, os.path.join(d, "faux_serveur.py"), str(p_int)]
    serveur = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    ns = {"os": os, "sys": sys, "time": time, "json": json, "signal": __import__("signal"), "subprocess": subprocess, "urllib": urllib,
          "PY": Path(sys.executable), "MODELE": Path(d), "vue": None, "JOURNAL": os.path.join(d, "serveur.log"), "env": env, "args": args,
          "serveur": serveur, "_prechauffe": lambda *a, **k: None}
    attend(lambda: os.path.exists(lancements) and port_ouvert(p_int), 20)
    exec(LO.rend_bloc(cfg, texte_service=FAUX_SERVICE, dossier=d), ns)
    time.sleep(1.0)
    serveur.kill()
    serveur.wait()
    res = {}
    res["termine"] = attend(lambda: "superviseur" in (lit_si(os.path.join(d, "lora_statut.json")) or {}), 90)
    res["statut"] = lit_si(os.path.join(d, "lora_statut.json")) or {}
    res["porte_ouverte"] = attend(lambda: port_ouvert(p_pub), 10)
    res["lancements"] = len(open(lancements).read().splitlines())
    ns["_lora_arret"].set()
    time.sleep(0.8)
    for p in (ns["_lora_etat"]["porte"], ns["serveur"]):
        try:
            if p is not None and p.poll() is None:
                p.kill()
        except Exception:
            pass
    return res


# ====================================================================================================================
# 4b. SPECIFICITES LINUX (le notebook tourne sous Linux ; ces points n'ont pas de sens sous Windows)
# ====================================================================================================================
def test_linux():
    print("=== LINUX (processus, groupes, /proc)")
    if not sys.platform.startswith("linux"):
        print("   (ignore : ce n'est pas Linux)")
        return
    import signal
    SL = charge_service()
    # un processus qui sort sans que son parent le recolte reste « zombie » : kill(pid, 0) reussit, /proc/<pid>/stat dit « Z »
    zombie = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(1.0)
    ok("pid : un zombie n'est pas un processus vivant", SL.processus_vivant(zombie.pid) is False)
    zombie.wait()
    vivant = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ok("pid : un processus qui tourne est vivant", SL.processus_vivant(vivant.pid) is True)
    vivant.kill()
    vivant.wait()
    ok("pid : un processus recolte n'existe plus", SL.processus_vivant(vivant.pid) is False)
    # killpg sur une session propre emporte aussi les petits-enfants (SGLang lance ses processus de calcul en enfants)
    pere = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                             "print('ok', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    pere.stdout.readline()
    os.killpg(pere.pid, signal.SIGTERM)
    ok("groupe : killpg(SIGTERM) arrete le pere lance en session propre", attend(lambda: pere.poll() is not None, 10), pere.poll())
    ok("groupe : ... et son code de sortie est -SIGTERM", pere.poll() == -signal.SIGTERM, pere.poll())


# ====================================================================================================================
# 5. GENERATEURS
# ====================================================================================================================
def test_generateurs():
    print("=== GENERATEURS")
    d = tempfile.mkdtemp(prefix="lora_gen_")
    for nom in ("rep-l74", "rep-l83o", "rep-l74r", "rep-l81p", "rep-l80", "rep-par1"):
        if os.path.isdir(os.path.join(SV5, nom)):
            shutil.copytree(os.path.join(SV5, nom), os.path.join(d, "kaggle", "soumission_v5", nom))
    ici = os.path.join(d, "kaggle", "soumission_v5")
    os.makedirs(ici, exist_ok=True)
    shutil.copy(os.path.join(RACINE, "jeux_partage.json"), os.path.join(d, "jeux_partage.json"))
    # ---- banc_parallele SANS --lora : rep-par1 regenere a l'octet pres
    bp = charge("bp_test", os.path.join(SV5, "banc_parallele.py"))
    bp.ICI = ici
    sys.argv = ["banc_parallele.py", "--nom", "par1x", "--bras", "rep-l83o,rep-l74r,rep-l81p,rep-l80"]
    bp.main()
    for f in ("freud-arc-rep-par1x.ipynb", "kernel-metadata.json"):
        nouveau = open(os.path.join(ici, "rep-par1x", f), "rb").read()
        if f.endswith(".ipynb"):
            # le nom de l'essai change (par1x) : on compare apres normalisation de ce seul nom
            # fins de ligne normalisees : le depot Windows (autocrlf) les a en CRLF, un generateur lance sous Linux les ecrit en LF
            nouveau_n = nouveau.replace(b"\r\n", b"\n").replace(b"par1x", b"par1")
            ref_n = open(os.path.join(SV5, "rep-par1", "freud-arc-rep-par1.ipynb"), "rb").read().replace(b"\r\n", b"\n")
            ok("banc_parallele sans --lora : rep-par1 regenere identique a l'octet pres (hors nom de l'essai, fins de ligne normalisees)",
               nouveau_n == ref_n, (len(nouveau_n), len(ref_n)))
        else:
            ref_n = open(os.path.join(SV5, "rep-par1", "kernel-metadata.json"), "rb").read().replace(b"\r\n", b"\n")
            ok("banc_parallele sans --lora : kernel-metadata identique (hors nom)", nouveau.replace(b"\r\n", b"\n").replace(b"par1x", b"par1") == ref_n)
    # ---- banc_parallele AVEC --lora
    bp = charge("bp_test2", os.path.join(SV5, "banc_parallele.py"))
    bp.ICI = ici
    sys.argv = ["banc_parallele.py", "--nom", "par3", "--bras", "rep-l83o,rep-l74r", "--lora", "cakpovital/freud-arc-lora-v1", "--lora-gain", "1.0"]
    bp.main()
    nb = json.load(open(os.path.join(ici, "rep-par3", "freud-arc-rep-par3.ipynb"), encoding="utf-8"))
    srv = "".join(nb["cells"][2]["source"]) if isinstance(nb["cells"][2]["source"], list) else nb["cells"][2]["source"]
    verifie_cellule_lora("banc_parallele --lora", srv, nb)
    ok("banc_parallele --lora : la ligne MAXREQ du banc (20 requetes, 110 Mamba) est conservee", "MAXREQ, CTX, GDN, MAMBA, LECTEURS = 20, 139264, 'none', 110, 4" in srv)
    meta = json.load(open(os.path.join(ici, "rep-par3", "kernel-metadata.json"), encoding="utf-8"))
    ok("banc_parallele --lora : jeux attaches = code h20, moteur, jeu LoRA, jeu de fusion_push", meta["dataset_sources"] == [
        "cakpovital/freud-arc-code-h20", "dfranzen/pennyroyal-v253", "cakpovital/freud-arc-lora-v1", "cakpovital/freud-arc-roues-lora"], meta["dataset_sources"])
    ok("banc_parallele --lora : la cellule du cadre n'a pas bouge (memes K lancements)", "BRAS_PAR" in "".join(nb["cells"][3]["source"]))
    # ---- genere.py AVEC --lora (et refus sans --slug)
    g = charge("gen_test", os.path.join(SV5, "genere.py"))
    g.ICI = ici
    sys.argv = ["genere.py", "--slug", "freud-arc-soumission-lora", "--lora", "/kaggle/input/**/lora_retenue.safetensors", "--lora-dataset", "cakpovital/freud-arc-lora-v1",
                "--lora-kernel", "cakpovital/freud-arc-entrainement-lora", "--lora-gain", "2.0", "--lora-exclude", "shared_expert"]
    g.main()
    nb = json.load(open(os.path.join(ici, "soumission-lora", "freud-arc-soumission-lora.ipynb"), encoding="utf-8"))
    verifie_cellule_lora("genere --lora", nb["cells"][2]["source"], nb)
    meta = json.load(open(os.path.join(ici, "soumission-lora", "kernel-metadata.json"), encoding="utf-8"))
    ok("genere --lora : jeux et noyaux attaches", "cakpovital/freud-arc-lora-v1" in meta["dataset_sources"] and meta["kernel_sources"] == ["cakpovital/freud-arc-entrainement-lora"],
       (meta["dataset_sources"], meta["kernel_sources"]))
    cfg_txt = nb["cells"][2]["source"]
    ok("genere --lora : gain et exclusion dans la configuration du bloc", "'gain': 2.0" in cfg_txt and "'exclude': 'shared_expert'" in cfg_txt)
    sys.argv = ["genere.py", "--lora", "cakpovital/freud-arc-lora-v1"]
    try:
        g.main()
        ok("genere --lora sans --slug : refuse (ne pas ecraser le notebook de reference)", False)
    except SystemExit as e:
        ok("genere --lora sans --slug : refuse (ne pas ecraser le notebook de reference)", e.code == 2)
    # ---- variante LoRA d'un notebook deja genere (lora_option.py en ligne de commande)
    lo = charge("lo_test", os.path.join(SV5, "lora_option.py"))
    lo.ICI = ici
    sys.argv = ["lora_option.py", "--base", "rep-l74r", "--sortie", "rep-l74r-lora", "--nom", "l74rl", "--lora", "cakpovital/freud-arc-lora-v1"]
    lo.principal()
    nb = json.load(open(os.path.join(ici, "rep-l74r-lora", "freud-arc-rep-l74rl.ipynb"), encoding="utf-8"))
    meta = json.load(open(os.path.join(ici, "rep-l74r-lora", "kernel-metadata.json"), encoding="utf-8"))
    i_srv = next(k for k, c in enumerate(nb["cells"]) if "MAXREQ, CTX, GDN, MAMBA, LECTEURS = " in "".join(c["source"]))
    verifie_cellule_lora("lora_option (variante)", "".join(nb["cells"][i_srv]["source"]), nb)
    ok("lora_option : id du noyau renomme, jeux LoRA attaches", meta["id"] == "cakpovital/freud-arc-rep-l74rl" and "cakpovital/freud-arc-lora-v1" in meta["dataset_sources"], meta["id"])
    # refus de la double injection
    try:
        lo.injecte_serveur("".join(nb["cells"][i_srv]["source"]),
                           lo.config(lo.ajoute_arguments(argparse.ArgumentParser()).parse_args(["--lora", "a/b"])))
        ok("lora_option : double injection refusee", False)
    except AssertionError as e:
        ok("lora_option : double injection refusee", "deja" in str(e), str(e)[:60])
    try:
        lo.injecte_serveur("x = 1\n", {"port_interne": 8100})
        ok("lora_option : cellule inattendue refusee", False)
    except AssertionError as e:
        ok("lora_option : cellule inattendue refusee", "introuvable" in str(e) or "multiple" in str(e), str(e)[:60])


def verifie_cellule_lora(nom, srv, nb):
    for k, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]) if isinstance(c["source"], list) else c["source"], "cellule %d" % k, "exec")
    ok(nom + " : toutes les cellules de code compilent", True)
    ok(nom + " : SGLang sur le port interne 8100, plus rien sur 8000 dans la cellule du serveur", "'--port', '8100'" in srv and "'--port', '8000'" not in srv)
    ok(nom + " : un seul bloc LoRA, a la fin de la cellule du serveur", srv.count("# >>> LORA (option --lora)") == 1 and srv.rstrip().endswith("(LORA['port_public'], LORA['port_interne']))"))
    ok(nom + " : les deux scripts sont embarques", "lora_service.py', 'w'" in srv and "lora_porte.py', 'w'" in srv and "PORTE OUVERTE" in srv)
    ok(nom + " : le bloc reste dans le 'if SOUMISSION or REPETITION'", all((l.startswith("    ") or not l.strip()) for l in srv.split("# >>> LORA")[1].split("\n")[1:]), "")


# ====================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parties", nargs="*", default=["porte", "unites", "service", "bloc", "linux", "generateurs"])
    a = ap.parse_args()
    SL = None
    for p in a.parties:
        try:
            if p == "porte":
                test_porte()
            elif p == "unites":
                SL = SL or charge_service()
                test_unites(SL)
            elif p == "service":
                SL = SL or charge_service()
                test_service(SL)
            elif p == "bloc":
                test_bloc()
            elif p == "linux":
                test_linux()
            elif p == "generateurs":
                test_generateurs()
            else:
                raise SystemExit("partie inconnue : %s" % p)
        except Exception:
            ok("%s : exception non geree" % p, False, traceback.format_exc()[-1500:])
    print("=" * 100)
    if ECHECS:
        print("ECHECS (%d) :" % len(ECHECS))
        for e in ECHECS:
            print("  -", e)
        sys.exit(1)
    print("TOUT PASSE (%.0f s)" % (time.time() - T0))


if __name__ == "__main__":
    main()
