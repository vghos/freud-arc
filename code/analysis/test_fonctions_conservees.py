# -*- coding: utf-8 -*-
"""TEST : les fonctions que le modele definit survivent-elles a un redemarrage du REPL, et sont-elles annoncees ?
(v4.21, inspire de la mesure de la solution publique : ~7 appels par niveau franchi chez eux, ~20 chez nous.)

    python analyse/test_fonctions_conservees.py
"""
import logging
import os
import sys

os.environ["FREUD_FONCTIONS"] = "1"
os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
p = PartieV4(arc.make("ls20"), "ls20", raisonneur=None, actions_max=50, tours_max=10, echeance_jeu_s=120,
             images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
p.frame = p.env.reset()
p.niveau = 0
p._demarre_repl()
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-66s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def noms():
    return [f["nom"] for f in (p.fonctions or [])]


# 1. Le cas reel de la solution publique (lp85) : un import, une table de coordonnees SUR PLUSIEURS LIGNES, une
#    fonction qui s'en sert ; plus un etat calcule, qui n'est PAS une constante et ne doit pas etre rejoue.
s, err, _ = p._execute(
    "import math\n"
    "SLOTS = [(1, 2),\n"
    "         (3, 4)]\n"
    "etat_courant = len(SLOTS) * math.pi\n"
    "def somme_slots(k=1):\n"
    "    '''somme des coordonnees des emplacements, fois k'''\n"
    "    return k * sum(r + c for r, c in SLOTS)\n"
    "def double(x):\n"
    "    return 2 * x\n"
    "print(somme_slots(), double(21))\n")
verifie("definition executee sans erreur", err is None and s.strip() == "10 42", repr(s.strip()))
verifie("les deux fonctions sont annoncees", sorted(noms()) == ["double", "somme_slots"], str(noms()))
verifie("signature et 1re ligne du docstring remontent",
        any(f["nom"] == "somme_slots" and f["sig"] == "(k=1)" and "somme des coordonnees" in f["doc"]
            for f in p.fonctions))

# 2. Une fonction qui plante a l'appel reste gardee : le modele doit pouvoir la corriger.
s, err, _ = p._execute("def casse():\n    return 1/0\nprint(casse())\n")
verifie("une fonction qui plante a l'appel reste gardee", err is not None and "casse" in noms())

# 3. Le message d'etape les annonce.
c = p._message_etape()["content"]
txt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict))
verifie("le message d'etape contient YOUR FUNCTIONS et les signatures",
        "YOUR FUNCTIONS" in txt and "double(x)" in txt and "somme_slots(k=1)" in txt)

# 4. Redemarrage du REPL (code trop lent, plantage) : tout doit revenir, chaque verification isolee.
p.repl.tue()
p._demarre_repl()
s, err, _ = p._execute("print(double(5))\n")
verifie("apres redemarrage : double() rappelable", err is None and s.strip() == "10", repr(s.strip()))
s, err, _ = p._execute("print(somme_slots(2))\n")
verifie("apres redemarrage : somme_slots() marche (constante multiligne rejouee)",
        err is None and s.strip() == "20", repr(s.strip()) + " " + str(err)[-120:])
s, err, _ = p._execute("print(round(math.cos(0)))\n")
verifie("apres redemarrage : l'import est rejoue", err is None and s.strip() == "1", repr(s.strip()))
s, err, _ = p._execute("print('etat_courant' in globals())\n")
verifie("une affectation NON litterale n'est pas rejouee", s.strip() == "False", repr(s.strip()))
verifie("apres redemarrage : les fonctions sont toujours annoncees",
        sorted(noms()) == ["casse", "double", "somme_slots"], str(noms()))

# 5. Redefinir remplace ; ecraser par autre chose retire de l'annonce.
s, err, _ = p._execute("def double(x):\n    return 3 * x\nprint(double(2))\n")
verifie("une fonction redefinie remplace l'ancienne", s.strip() == "6", repr(s.strip()))
p._execute("double = 5\nprint(double)\n")
verifie("une fonction ecrasee par un entier n'est plus annoncee", "double" not in noms(), str(noms()))

print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
p.repl.tue()
sys.exit(1 if echecs else 0)
