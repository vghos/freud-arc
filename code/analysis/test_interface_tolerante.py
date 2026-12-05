# -*- coding: utf-8 -*-
"""TEST v4.24 : l'interface tolerante accepte les formes qui faisaient echouer ~120 appels sur 4 116 (v55 + v56,
analyse/appels_sans_action.py), et sans l'option rien ne change.

    python analyse/test_interface_tolerante.py
"""
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-70s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def partie(jeu, tolerant):
    os.environ["FREUD_TOLERANT"] = "1" if tolerant else "0"     # lu par le REPL, qui herite de l'environnement
    p = PartieV4(arc.make(jeu), jeu, raisonneur=None, actions_max=50, tours_max=10, echeance_jeu_s=120,
                 images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.frame = p.env.reset()
    p.niveau = 0
    p._demarre_repl()
    return p


def run(p, code):
    s, err, _ = p._execute(code)
    return (s or "").strip(), err


print("AVEC l'interface tolerante (tn36 : un jeu a clics)")
p = partie("tn36", True)
s, err = run(p, "seg = segmentation()\no = list(seg)[0]\nprint(o.color == o['color'], o.id == o['id'])")
verifie("o.color et o.id se lisent comme o['color'] et o['id']", err is None and s == "True True", repr(s) + str(err))
s, err = run(p, "seg = segmentation()\nprint(seg[0]['id'], len(seg[0:2]), seg[-1]['id'] == list(seg)[-1]['id'])")
verifie("seg[0], seg[0:2], seg[-1] indexent les objets", err is None and s.startswith("0 2 True"), repr(s) + str(err))
s, err = run(p, "print(type(segmentation()['nodes']).__name__, segmentation()['background'] is not None)")
verifie("seg['nodes'] et seg['background'] gardent leur sens de dict", err is None and s == "list True", repr(s))
s, err = run(p, "n0 = M.stats['actions']\nr = act('CLICK:33,21')\nprint(M.stats['actions'] - n0)")
verifie("act('CLICK:33,21') joue un clic, en (ligne 33, colonne 21)",
        err is None and s.splitlines()[0] == "1" and "CLICK(row 33, col 21)" in s, repr(s[:120]) + str(err))
# la lecture des formes, directement (une sequence s'arrete d'elle-meme au premier geste sans effet visible)
s, err = run(p, "u = act.__globals__['_une']\nprint(u('CLICK 10 5'), u('CLICK(row=12, col=7)'), u('click(3, 4)'),"
                " u('CLICK(col=7, row=12)'), u(('CLICK', 12, 7)), u('UP'))")
verifie("formes lues : espaces, noms (dans les deux ordres), minuscules ; le tuple inchange",
        err is None and s == "('ACTION6', 5, 10) ('ACTION6', 7, 12) ('ACTION6', 4, 3) ('ACTION6', 7, 12) "
                             "('ACTION6', 7, 12) ('ACTION1', None, None)", repr(s) + str(err))
s, err = run(p, "def double(x):\n    '''deux fois x'''\n    return 2 * x\nprint(double(4))")
s, err = run(p, "import inspect\nprint(inspect.getsource(double))")
verifie("inspect.getsource retrouve une fonction tapee a un tour precedent", err is None and "return 2 * x" in s,
        repr(s[-160:]) + str(err)[-200:])
s, err = run(p, "x = 1\ny = x.color\n")
verifie("un traceback montre la ligne fautive", err is not None and "y = x.color" in err, str(err)[-200:])
p.repl.tue()

print("SANS l'option : rien ne change")
q = partie("tn36", False)
s, err = run(q, "o = list(segmentation())[0]\nprint(o.color)")
verifie("o.color leve toujours AttributeError", err is not None and "AttributeError" in err, str(err)[-120:])
s, err = run(q, "print(segmentation()[0])")
verifie("seg[0] leve toujours KeyError", err is not None and "KeyError" in err, str(err)[-120:])
s, err = run(q, "act('CLICK:33,21')")
verifie("act('CLICK:33,21') leve toujours « unknown action »", err is not None and "unknown action" in err,
        str(err)[-120:])
q.repl.tue()
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
