# -*- coding: utf-8 -*-
"""TEST v4.23 : la feuille de score survit-elle a l'attente du modele ? (soumission n° 3 : 0,00 le 14/10/2026)

On rejoue la VRAIE chronologie d'une soumission, en local et sans GPU, avec l'outil de repetition :
  - la passerelle locale fidele (boucle de fermeture des feuilles inactives), ici apres 1 min au lieu de 15 ;
  - un faux serveur du modele qui ne repond qu'apres 150 s (SGLang chargeant ses poids : ~25 min sans prechauffe) ;
  - le cadre officiel demarre TOUT DE SUITE, comme en soumission, avec notre adaptateur my_agent.py ;
  - ls20 rejoue sa partie gagnante (niveau 1 en 14 actions) ; ft09 joue la paille.
Bras A, veille coupee : la feuille doit etre fermee POUR INACTIVITE, ls20 a zero niveau -> le 0,00 est reproduit.
Bras B, veille toutes les 20 s : aucune fermeture pour inactivite, et la passerelle enregistre le niveau de ls20.

    python analyse/test_veille_passerelle.py
"""
import json
import os
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAGNANTE = ["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP", "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]
COMMUN = ["--jeux", "ls20,ft09", "--agent", "v4", "--faux", "rejoue", "--rejoue", json.dumps({"ls20": GAGNANTE}),
          "--stale", "1", "--attente-modele", "150", "--appels", "40", "--echeance", "1500", "--actions", "300"]
dossier = tempfile.mkdtemp(prefix="test_veille_")
bras = {"A (veille coupee)": ["--veille", "0", "--port", "8011", "--llm", "http://127.0.0.1:8766/v1"],
        "B (veille 20 s)": ["--veille", "20", "--port", "8012", "--llm", "http://127.0.0.1:8767/v1"]}
procs = {}
for nom, opts in bras.items():
    sortie = os.path.join(dossier, nom[0] + ".json")
    procs[nom] = (subprocess.Popen([sys.executable, os.path.join(RACINE, "kaggle", "soumission", "repetition.py")]
                                   + COMMUN + opts + ["--sortie-json", sortie],
                                   stdout=open(os.path.join(dossier, nom[0] + ".log"), "w", encoding="utf-8"),
                                   stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8")), sortie)
bilans = {}
for nom, (p, sortie) in procs.items():
    p.wait(timeout=1800)
    bilans[nom] = json.load(open(sortie, encoding="utf-8")) if os.path.exists(sortie) else {"feuilles": []}
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def niveaux_ls20(feuille):
    return max([v["niveaux"] for k, v in feuille["jeux"].items() if k.startswith("ls20")] or [0])


for nom, b in bilans.items():
    print("%s : %d s, %d feuille(s) enregistree(s), %d geste(s) de veille ; %s" % (
        nom, b.get("duree_s", -1), len(b["feuilles"]), b.get("veilles", 0),
        " | ".join("%s : ls20 %d niv." % ("INACTIVITE" if f["inactivite"] else "cadre", niveaux_ls20(f))
                   for f in b["feuilles"])))
A, B = bilans["A (veille coupee)"], bilans["B (veille 20 s)"]
verifie("A : la passerelle ferme la feuille pour inactivite pendant le chargement",
        any(f["inactivite"] for f in A["feuilles"]))
verifie("A : ...et n'enregistre aucun niveau de ls20 (le 0,00 est reproduit)",
        all(niveaux_ls20(f) == 0 for f in A["feuilles"]))
verifie("B : des gestes de veille ont ete faits pendant l'attente", B.get("veilles", 0) >= 1, str(B.get("veilles")))
verifie("B : aucune fermeture pour inactivite", not any(f["inactivite"] for f in B["feuilles"]))
verifie("B : la feuille fermee par le cadre porte le niveau 1 de ls20",
        any(not f["inactivite"] and niveaux_ls20(f) >= 1 for f in B["feuilles"]))
print()
print("journaux : %s" % dossier)
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
