# -*- coding: utf-8 -*-
"""REPETITION LOCALE DE S2 (v58b) AVANT L'ENVOI : la chronologie de la soumission (cadre lance tout de suite, modele
pret apres 150 s, passerelle fidele fermant apres 1 min sans action), avec les REGLAGES EXACTS de l'agent S2
(kaggle/soumission_v5/soumission_s2/reglages_agent.json : image x10, image de difference, image de la mort, bac a
sable) et le code local (= freud-arc-code-dev 686eede). ls20 rejoue sa partie gagnante ; ft09 et g50t jouent la paille.
Criteres : gestes de veille pendant l'attente ; aucune fermeture pour inactivite ; la feuille fermee par le cadre porte
le niveau 1 de ls20 ; aucune erreur Python dans le journal du cadre.

    python analyse/test_repetition_s2.py
"""
import json
import os
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAGNANTE = ["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP", "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]
# --reglages <fichier> : les reglages d'une autre soumission (ex. soumission_s3/reglages_agent.json)
reglages = json.load(open(sys.argv[sys.argv.index("--reglages") + 1] if "--reglages" in sys.argv else
                          os.path.join(RACINE, "kaggle", "soumission_v5", "soumission_s2", "reglages_agent.json"),
                          encoding="utf-8"))
# --en-plus CLE=VALEUR,... : des reglages ajoutes a ceux de S2 (ex. H1 : FREUD_SANS_ETAT=1,FREUD_FONCTIONS=1)
if "--en-plus" in sys.argv:
    reglages.update(dict(kv.split("=", 1) for kv in sys.argv[sys.argv.index("--en-plus") + 1].split(",")))
dossier = tempfile.mkdtemp(prefix="test_s2_")
sortie = os.path.join(dossier, "bilan.json")
env = dict(os.environ, PYTHONIOENCODING="utf-8")
env.update(reglages)
cmd = [sys.executable, os.path.join(RACINE, "kaggle", "soumission", "repetition.py"),
       "--jeux", "ls20,ft09,g50t", "--agent", "v4", "--faux", "rejoue", "--rejoue", json.dumps({"ls20": GAGNANTE}),
       "--stale", "1", "--attente-modele", "150", "--appels", "40", "--echeance", "1500", "--actions", "300",
       "--veille", "20", "--port", "8013", "--llm", "http://127.0.0.1:8768/v1", "--sortie-json", sortie]
journal = os.path.join(dossier, "repetition.log")
p = subprocess.run(cmd, stdout=open(journal, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env, timeout=2400)
b = json.load(open(sortie, encoding="utf-8")) if os.path.exists(sortie) else {"feuilles": []}
texte = open(journal, encoding="utf-8", errors="replace").read()
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def niveaux_ls20(feuille):
    return max([v["niveaux"] for k, v in feuille["jeux"].items() if k.startswith("ls20")] or [0])


print("reglages :", {k: reglages.get(k) for k in ("FREUD_AGRANDI", "FREUD_IMAGE_DIFF", "FREUD_IMAGE_MORT", "FREUD_SANS_ETAT", "FREUD_FONCTIONS",
                                                  "FREUD_BAC_A_SABLE")})
print("%d s, %d feuille(s), %d geste(s) de veille ; %s" % (
    b.get("duree_s", -1), len(b["feuilles"]), b.get("veilles", 0),
    " | ".join("%s : ls20 %d niv." % ("INACTIVITE" if f["inactivite"] else "cadre", niveaux_ls20(f))
               for f in b["feuilles"])))
# le cadre officiel finit par os.kill(os.getpid(), SIGINT) depuis un fil : sous Windows, c'est TerminateProcess avec
# le code 2 (= SIGINT) ; sous Linux (Kaggle, Colab), le signal arrive au fil principal, qui sort avec 0
verifie("code retour de la repetition (0, ou 2 sous Windows)", p.returncode == 0 or (os.name == "nt" and p.returncode == 2),
        str(p.returncode))
verifie("des gestes de veille pendant l'attente du modele", b.get("veilles", 0) >= 1, str(b.get("veilles")))
verifie("aucune fermeture pour inactivite", b["feuilles"] and not any(f["inactivite"] for f in b["feuilles"]))
verifie("la feuille fermee par le cadre porte le niveau 1 de ls20",
        any(not f["inactivite"] and niveaux_ls20(f) >= 1 for f in b["feuilles"]))
verifie("aucune trace d'erreur Python dans le journal", "Traceback" not in texte,
        texte[texte.find("Traceback"):][:300] if "Traceback" in texte else "")
print()
print("journaux : %s" % dossier)
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
