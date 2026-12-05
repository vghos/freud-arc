# -*- coding: utf-8 -*-
"""REPETITION LOCALE DU BANC D (18/10), sans GPU : la chaine complete (cadre officiel, notre adaptateur, passerelle
locale FIDELE en mode competition) sur trois copies renommees, construites comme dans le notebook du banc :
  - ar25t1 (temoin, niveau 3) : le raisonneur de paille REJOUE les gestes de l74 sur ce niveau ; la feuille doit porter
    3 niveaux (2 du prefixe + le niveau cible), et la partie s'arreter au niveau franchi ;
  - cn04d1 (bloquant, niveau 2) : paille ; la feuille doit porter au moins 1 niveau (le prefixe passe par la passerelle) ;
  - tu93d1 (bloquant, niveau 6) : paille ; prefixe de 147 gestes AVEC des morts et des RESET automatiques ; la feuille
    doit porter au moins 5 niveaux (le RESET de la passerelle en mode competition rejoue bien le niveau en cours).

    python analyse/test_repetition_banc_d.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import lit                                          # noqa: E402

BANC = os.path.join(RACINE, "kaggle", "banc_d", "banc.json")
COPIES = ["ar25t1", "cn04d1", "tu93d1"]
NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION7": "UNDO"}
banc = json.load(open(BANC, encoding="utf-8"))

# les copies, comme dans le notebook (kaggle/banc_d/genere.py)
jeux = tempfile.mkdtemp(prefix="jeux_banc_")
for m in sorted(glob.glob(os.path.join(RACINE, "data", "competition", "environment_files", "*", "*", "metadata.json"))):
    meta0 = json.load(open(m))
    nom, version = meta0["game_id"].split("-", 1)
    for copie in COPIES:
        if banc[copie]["jeu"] != nom:
            continue
        dst = os.path.join(jeux, copie, version)
        shutil.copytree(os.path.dirname(m), dst, dirs_exist_ok=True)
        meta = dict(meta0)
        meta["game_id"] = copie + "-" + version
        meta["class_name"] = meta.get("class_name") or (nom[0].upper() + nom[1:])
        json.dump(meta, open(os.path.join(dst, "metadata.json"), "w"))
e = banc["ar25t1"]
d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
f = [x for x in os.listdir(d) if x.startswith("ar25-")][0]
gestes = [g for a in lit(os.path.join(d, f)) if a["niveau"] == e["cible"] for g in a["gestes"] if g[0] != "RESET"]
seq = [dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]] for g in gestes]

dossier = tempfile.mkdtemp(prefix="test_banc_d_")
sortie = os.path.join(dossier, "bilan.json")
env = dict(os.environ, PYTHONIOENCODING="utf-8", FREUD_BANC=BANC, FREUD_GARDES="0", FREUD_FONCTIONS="1")
cmd = [sys.executable, os.path.join(RACINE, "kaggle", "soumission", "repetition.py"),
       "--jeux", ",".join(COPIES), "--agent", "v4", "--faux", "rejoue", "--rejoue", json.dumps({"ar25t1": seq}),
       "--stale", "5", "--appels", str(len(seq) + 3), "--echeance", "1200", "--actions", "400", "--veille", "0",
       "--port", "8014", "--dossier-jeux", jeux, "--sortie-json", sortie]
journal = os.path.join(dossier, "repetition.log")
p = subprocess.run(cmd, stdout=open(journal, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env, timeout=2400)
b = json.load(open(sortie, encoding="utf-8")) if os.path.exists(sortie) else {"feuilles": []}
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


feuille = next((x for x in b["feuilles"] if not x["inactivite"]), b["feuilles"][-1] if b["feuilles"] else {"jeux": {}})
niv = {k.split("-")[0]: v["niveaux"] for k, v in feuille["jeux"].items()}
print("feuille :", niv, "| dossier", dossier)
verifie("la feuille est fermee par le cadre (pas par inactivite)", b["feuilles"] and not feuille.get("inactivite"))
verifie("ar25t1 : prefixe + niveau cible franchi par le rejeu (3 niveaux)", niv.get("ar25t1") == 3, niv)
verifie("cn04d1 : le prefixe passe par la passerelle (au moins 1 niveau)", niv.get("cn04d1", 0) >= 1, niv)
verifie("tu93d1 : prefixe avec morts et RESET (au moins 5 niveaux)", niv.get("tu93d1", 0) >= 5, niv)
j = {}
for jf in glob.glob(os.path.join(os.path.dirname(sortie), "..", "repetition_*", "journal", "*.jsonl")):
    pass
texte = open(journal, encoding="utf-8", errors="replace").read()
verifie("aucune trace d'erreur Python dans le journal du cadre", "Traceback" not in texte, texte[-300:])
print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
