#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_bancs.py (27/10) : les cellules PROPRES a Colab du notebook de seance (genere_bancs.py), executees en local avec
des doublures : faux serveur du modele (port 8000), faux serveurs de jeux (ports 8001-8002), faux Colab (runtime.unassign
note), faux CLI Kaggle (publication notee). Ce qui est verifie :
  * le garde-fou rend la machine sur une erreur, pas sur une interruption a la main ;
  * l'attente laisse passer une LoRA appliquee, et arrete sur LoRA non appliquee, abandon du superviseur, serveur mort ;
  * le rangement deplace ce que le banc a cree, copie les journaux du serveur et de la LoRA, et publie ;
  * entre deux bancs : les serveurs de jeux sont arretes et les ports liberes ; un port encore pris arrete la seance.
Le code des bancs eux-memes (cellules 1 a 3 de Kaggle) n'est pas rejoue ici : il tourne tel quel depuis le 24/10.

    python kaggle/colab/test_bancs.py
"""
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request

ICI = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ICI, "freud-arc-colab-seance1.ipynb")
NL = chr(10)


def main():
    cellules = [c["source"] for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]

    def cellule(debut):
        t = [c for c in cellules if c.startswith(debut)]
        assert t, debut
        return t[0]

    tmp = tempfile.mkdtemp(prefix="test_bancs_")
    W = os.path.join(tmp, "working").replace("\\", "/")
    os.makedirs(W)
    meminfo = os.path.join(tmp, "meminfo").replace("\\", "/")
    open(meminfo, "w").write("MemAvailable:   123456789 kB" + NL)

    # 28/10 : Windows reserve parfois les ports 7962-8061 (plages d'exclusion dynamiques) : les ports des cellules
    # (8000 pour le modele, 8001-8010 pour les jeux) sont remplaces par des ports libres
    def prepare(src):
        return (src.replace("/content/kaggle/working", W).replace("/proc/meminfo", meminfo)
                .replace("127.0.0.1:8000", "127.0.0.1:%d" % PORT_MODELE).replace("range(8001, 8011)", "range(18001, 18011)"))

    # faux Colab et faux IPython
    rappels, rendus = [], []
    ip = types.SimpleNamespace(events=types.SimpleNamespace(register=lambda nom, f: rappels.append((nom, f))))
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    runtime = types.ModuleType("google.colab.runtime")
    runtime.unassign = lambda: rendus.append(time.time())
    colab.runtime, google.colab = runtime, colab
    sys.modules.update({"google": google, "google.colab": colab, "google.colab.runtime": runtime})

    # faux serveur du modele
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Cache flushed.")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    PORT_MODELE = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    # faux serveurs de jeux (meme nom de script que les vrais) et faux pkill / faux kaggle
    jeux_py = os.path.join(tmp, "serveur_jeux.py")
    open(jeux_py, "w").write("import socket, sys, time" + NL + "s = socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1])));"
                             " s.listen(); print('pret', flush=True); time.sleep(600)" + NL)
    jeux = []

    def lance_jeux(port):
        p = subprocess.Popen([sys.executable, jeux_py, str(port)], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "pret"
        jeux.append(p)

    publies = []
    vrai_run = subprocess.run

    def faux_run(cmd, *a, **k):
        if cmd[:2] == ["pkill", "-f"] and cmd[2] == "serveur_jeux.py":
            for p in jeux:
                p.kill()
                p.wait()
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "kaggle":
            publies.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return vrai_run(cmd, *a, **k)

    faux_sp = types.SimpleNamespace(run=faux_run, Popen=subprocess.Popen, CompletedProcess=subprocess.CompletedProcess)
    ns = {"__name__": "__main__", "get_ipython": lambda: ip, "NL": NL, "os": os, "sys": sys, "json": json, "time": time,
          "shutil": shutil, "subprocess": faux_sp, "urllib": urllib, "glob": __import__("glob"), "UTILISATEUR": "essai",
          "DEBUT": time.time(), "DEBUT_SEANCE": time.time(), "JOURNAL": W + "/serveur.log"}
    open(W + "/serveur.log", "w").write("serveur : pret" + NL)

    def execute(debut, attendu=None):
        """Execute une cellule ; attendu = morceau du message d'arret attendu (SystemExit), sinon aucune erreur."""
        try:
            exec(prepare(cellule(debut)), ns)
        except SystemExit as e:
            assert attendu and attendu in str(e), (debut, str(e))
            return e
        assert attendu is None, (debut, "pas d'arret, attendu : " + attendu)
        return None

    # 1. garde-fou
    execute("# 0. GARDE-FOU")
    assert rappels and rappels[0][0] == "post_run_cell"
    garde = rappels[0][1]
    execute("# 2 bis. PUBLICATION")
    garde(types.SimpleNamespace(error_in_exec=None))
    garde(types.SimpleNamespace(error_in_exec=KeyboardInterrupt()))
    assert not rendus and not publies, "le garde-fou ne doit rien faire sans erreur ni sur interruption"
    garde(types.SimpleNamespace(error_in_exec=SystemExit("essai")))
    assert len(rendus) == 1 and publies and publies[-1][:3] == ["kaggle", "datasets", "version"], (rendus, publies)
    print("garde-fou : ok (rend la machine sur erreur, publie ce qui existe ; rien sur interruption)")

    # 2. attente du serveur et de la LoRA
    statut = W + "/lora_statut.json"

    def ecrit_statut(**k):
        d = {"lora_appliquee": k.get("appliquee", True), "motif": "poussee acceptee",
             "superviseur": {"porte_ouverte": k.get("porte", True), "abandon": k.get("abandon", False), "erreur": None}}
        json.dump(d, open(statut, "w"))

    ecrit_statut()
    execute("# 6. ATTENTE")
    ecrit_statut(appliquee=False)
    execute("# 6. ATTENTE", "LoRA NON appliquee")
    ecrit_statut(porte=False, abandon=True)
    execute("# 6. ATTENTE", "abandon du superviseur")
    # serveur mort : on raccourcit le delai de 15 min pour le test
    ecrit_statut(porte=False)
    mort = subprocess.Popen([sys.executable, "-c", "pass"])
    mort.wait()
    ns["serveur"] = mort
    src = cellule("# 6. ATTENTE").replace("> 900", "> 1").replace("time.sleep(30)", "time.sleep(1)")
    try:
        exec(prepare(src), ns)
        raise AssertionError("serveur mort non detecte")
    except SystemExit as e:
        assert "arrete depuis 15 min" in str(e), str(e)
    del ns["serveur"]
    print("attente : ok (passe si LoRA appliquee ; arret sur LoRA non appliquee, abandon, serveur mort)")

    # 3. rangement d'un banc
    ecrit_statut()
    execute("# 7. BANC par4o")
    os.makedirs(W + "/l78/journal")
    open(W + "/l78/journal/appels.jsonl", "w").write("{}" + NL)
    open(W + "/feuilles.jsonl", "w").write("{}" + NL)
    open(W + "/cadre_l78.log", "w").write("fin" + NL)
    n_pub = len(publies)
    execute("# 8. RESULTATS DU BANC par4o")
    r = W + "/resultats/par4o"
    assert os.path.exists(r + "/l78/journal/appels.jsonl") and os.path.exists(r + "/feuilles.jsonl"), os.listdir(r)
    assert os.path.exists(r + "/serveur.log") and os.path.exists(r + "/lora_statut.json"), "copies des journaux"
    assert os.path.exists(W + "/serveur.log") and os.path.exists(W + "/lora_statut.json"), "les originaux restent"
    assert not os.path.exists(W + "/feuilles.jsonl") and not os.path.exists(W + "/l78"), "deplaces"
    assert len(publies) == n_pub + 1 and "par4o (seance1)" in publies[-1], publies[-1]
    print("rangement : ok (deplace ce que le banc a cree, copie les journaux, publie)")

    # 4. entre deux bancs
    lance_jeux(18001)
    lance_jeux(18002)
    execute("# 9. ENTRE DEUX BANCS")
    assert all(p.poll() is not None for p in jeux), "serveurs de jeux encore vivants"
    # un port encore pris (un serveur de jeux que pkill n'atteint pas) : arret
    s = socket.socket()
    s.bind(("127.0.0.1", 18003))
    s.listen()
    execute("# 9. ENTRE DEUX BANCS", "port 18003 encore pris")
    s.close()
    print("entre deux bancs : ok (serveurs de jeux arretes, ports verifies ; arret si un port reste pris)")
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print("TEST BANCS COLAB : TOUT PASSE")


if __name__ == "__main__":
    main()
