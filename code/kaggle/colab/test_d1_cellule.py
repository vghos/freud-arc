#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_d1_cellule.py (27/10) : la cellule D1 v2 des notebooks Colab (genere_bancs.py --d1 / --d1-seul), executee en
local avec le faux serveur du modele de analyse/test_d1_v2.py (port 8000) et un faux jeu de donnees freud-arc-d1-v2
(d1_v2.py et d1.py copies tels quels, 2 niveaux synthetiques). Verifie : les six etapes tournent (premier jet,
verification, deux tours de correction, verifications), le niveau rate au premier jet est rattrape, le journal de chaque
etape est ecrit, les journaux du serveur et de la LoRA sont copies, le resultat est publie.

    <python avec numpy> kaggle/colab/test_d1_cellule.py
"""
import glob
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import test_d1_v2 as T                                        # noqa: E402

NL = chr(10)


def cellule_d1(nom):
    nb = json.load(open(os.path.join(ICI, "freud-arc-colab-%s.ipynb" % nom), encoding="utf-8"))
    srcs = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]
    t = [s for s in srcs if s.startswith("# 10. D1 v2")]
    assert len(t) == 1, (nom, len(t))
    assert "@BUDGET@" not in t[0] and "@CORR@" not in t[0], "gabarit non rempli"
    return t[0]


def main():
    src = cellule_d1("d1court")                         # 28/10 : celui que l'on lance
    assert "'--tour', '2'" in src, "deux tours de correction"
    # 28/10 : le serveur de la seance D1 seule laisse de la marge (le premier lancement est mort de manque de memoire)
    nb = json.load(open(os.path.join(ICI, "freud-arc-colab-d1court.ipynb"), encoding="utf-8"))
    c2 = [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in nb["cells"]
          if c["cell_type"] == "code"]
    c2 = [s for s in c2 if s.startswith("# 5. BANC")][0]
    for attendu in ("MAXREQ, CTX, GDN, MAMBA, LECTEURS = 16, 139264, 'none', 48, 4", "'--mem-fraction-static', '0.92'",
                    "'--chunked-prefill-size', '4096', '--max-prefill-tokens', '8192'"):
        assert attendu in c2, attendu
    assert "'--n-train', '2', '--fils', '3'" in src and src.count("'--fils', '4'") == 2, "tirages par niveau, demandes en vol"
    print("serveur de la seance D1 : ok (16 requetes, 48 etats Mamba, memoire 0,92, preremplissage par 4 096)")
    tmp = tempfile.mkdtemp(prefix="test_d1_cellule_")
    E, W = os.path.join(tmp, "input").replace("\\", "/"), os.path.join(tmp, "working").replace("\\", "/")
    jeu = os.path.join(E, "freud-arc-d1-v2")
    os.makedirs(jeu)
    os.makedirs(W)
    shutil.copy(os.path.join(RACINE, "analyse", "d1_v2.py"), jeu)
    shutil.copy(os.path.join(RACINE, "freud_arc", "d1.py"), jeu)
    niveaux, invs = T.niveaux_essai()
    json.dump(invs, open(os.path.join(jeu, "invites.json"), "w"))
    # 28/10 : Kaggle decompresse niveaux.json.gz a la publication : le jeu Colab contient niveaux.json
    json.dump(niveaux, open(os.path.join(jeu, "niveaux.json"), "w", encoding="utf-8"))
    open(W + "/serveur.log", "w").write("serveur : pret" + NL)
    json.dump({"lora_appliquee": True}, open(W + "/lora_statut.json", "w"))
    srv, url, corrections = T.faux_serveur(0)          # 28/10 : port libre (Windows reserve parfois 7962-8061)
    publies = []
    ns = {"__name__": "__main__", "os": os, "sys": sys, "json": json, "time": time, "shutil": shutil,
          "subprocess": subprocess, "glob": glob, "signal": signal, "NL": NL, "RES": W + "/resultats",
          "DEBUT_SEANCE": time.time(), "NOM_SEANCE": "essai", "publie": publies.append,
          "serveur": types.SimpleNamespace()}         # sans pid : l'arret du serveur echoue sans dommage (try)
    exec(src.replace("/content/kaggle/input", E).replace("/content/kaggle/working", W)
         .replace("http://127.0.0.1:8000/v1", url), ns)
    S = W + "/resultats/d1_v2"
    tirs = [json.loads(l) for l in open(S + "/tirages.jsonl")]
    vs = {(v["id"], v["k"]): v for v in (json.loads(l) for l in open(S + "/verif.jsonl"))}
    # premier jet : cd82 (evaluation, 4 demandes : 3 reponses du faux serveur) + ar25 (entrainement, --n-train 2) ;
    # correction : 2 parents x 2
    assert len(tirs) == 9 and len(vs) == 9, (len(tirs), len(vs))
    assert sum(1 for t in tirs if t["id"] == "essai/ar25/n1" and t["k"] < 100) == 2, "2 tirages par niveau d'entrainement"
    assert vs[("essai/ar25/n1", 100)]["bilan"]["valide"] and len(corrections) == 2
    journaux = sorted(os.path.basename(f) for f in glob.glob(S + "/*.log"))
    assert journaux == ["0_tire.log", "1_verifie.log", "2_corrige.log", "3_verifie.log", "4_corrige.log",
                        "5_verifie.log", "serveur.log"], journaux
    fin = open(S + "/5_verifie.log").read()
    assert "train : correction 1 : 1 niveaux, 4 tirages" in fin and "cumul : 1 niveaux sur 1 (100 %)" in fin, fin
    assert "tour 2 : 0 parents" in open(S + "/4_corrige.log").read()
    assert os.path.exists(S + "/lora_statut.json") and publies == ["d1_v2 (essai)"], publies
    print("cellule D1 : ok (premier jet, verification, 2 tours de correction ; ar25 rattrape ; journaux, publication)")
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print("TEST CELLULE D1 COLAB : TOUT PASSE")


if __name__ == "__main__":
    main()
