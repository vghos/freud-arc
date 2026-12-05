# -*- coding: utf-8 -*-
"""TEST v4.36 : les correctifs tires de la relecture n° 8 (18/10), chacun derriere une option, sur des situations
REELLES rejouees depuis les journaux de l74 (analyse/rejoue_journal.py) :

1. FREUD_ANIM_LONGUE (sb26, 9e geste : SPACE de 118 images) : l'animation est gardee, compactee ; frames() la rend.
   Sans l'option : frames() rend en silence l'animation PRECEDENTE (le defaut trouve par Argon).
2. FREUD_COUP_GAGNANT (cn04, niveau 1) : le rapport du coup gagnant dit ce qu'il a fait sur l'ancien plateau.
3. FREUD_H_MORT (lp85, mort au 19e geste) : H garde la chaine g1 -> g0 a travers la mort (entree RESET automatique).
4. FREUD_CLIGNOTE (r11l, niveau 2, 14e geste : le clic refuse) : le rapport signale la zone qui clignote.
5. FREUD_AGIR_ERREURS=0 (ls20, FREUD_AGIR=3) : un appel en erreur ne compte pas dans la paralysie.
Et sans les options : rien ne change.

    python analyse/test_v436.py
"""
import json
import logging
import os
import sys

import numpy as np

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_GARDES"] = "0"            # les sequences rejouees ne s'arretent pas sur un geste sans effet
os.environ["FREUD_QUOTA_EXEC"] = "500"
os.environ["FREUD_ANIMATIONS"] = "1"
os.environ["FREUD_TIMELINE"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade, joue as joue_geste, lit             # noqa: E402

arc = arcade()
JOURNAUX = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION7": "UNDO"}
OPTIONS = ("FREUD_ANIM_LONGUE", "FREUD_COUP_GAGNANT", "FREUD_H_MORT", "FREUD_CLIGNOTE", "FREUD_AGIR", "FREUD_AGIR_ERREURS")
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


def gestes(jeu, n):
    """Les n premiers gestes du journal de l74 (sans les RESET automatiques), coupes en segments : un niveau franchi
    ou une mort arrete une sequence d'act() ; chaque segment devient un appel."""
    f = [x for x in os.listdir(JOURNAUX) if x.startswith(jeu + "-")][0]
    tous = [g for a in lit(os.path.join(JOURNAUX, f)) for g in a["gestes"] if g[0] != "RESET"][:n]
    env = arc.make(jeu)
    fd = env.reset()
    segs, cur = [], []
    for g in tous:
        niv = fd.levels_completed or 0
        fd = joue_geste(env, g)
        cur.append(g)
        if (fd.levels_completed or 0) > niv or fd.state.name == "GAME_OVER":
            segs.append(cur)
            cur = []
            if fd.state.name == "GAME_OVER":
                from arcengine import GameAction
                fd = env.step(GameAction.RESET)
    if cur:
        segs.append(cur)
    return segs


def code_act(seg):
    elems = [dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]] for g in seg]
    return "print(act(%r))" % (elems,)


from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402


class Script(object):
    """Rejoue une liste de reponses : ('py', code) ou ('fin', texte)."""
    def __init__(self, pas):
        self.pas, self.n, self.vus = pas, 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        sorte, x = self.pas[self.n]
        self.n += 1
        if sorte == "fin":
            return dict(texte=x, appels=[], raisonnement="", fin="stop")
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, env):
    for k in OPTIONS:
        os.environ.pop(k, None)
    os.environ.update(env)
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=600,
                 images=False, noms=True, pensee=1, contexte_max=65536, epoques=False)
    p.joue()
    sorties = [x["content"] for x in p.messages if x.get("role") == "tool"]
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, sorties


print("1. ANIMATIONS LONGUES (sb26 : le 9e geste, un SPACE de 118 images, franchit le niveau 1)")
segs = gestes("sb26", 9)
avant_space = [g for s in segs for g in s][:-1]
pas = [("py", code_act(avant_space)), ("py", "print(act('SPACE'))"), ("py", "fs = frames()\nprint('N', len(fs))"),
       ("py", "timeline(limit=3)")]
for opt in ("1", "0"):
    p, s = partie("sb26", pas, {"FREUD_ANIM_LONGUE": opt})
    if opt == "1":
        verifie("le SPACE franchit le niveau (le rapport d'un coup gagnant n'annonce pas frames(), voulu)",
                "LEVEL COMPLETED" in s[1], s[1][:120])
        n = int(s[2].split("N")[-1].strip()) if "N " in s[2] else -1
        verifie("frames() rend l'animation du SPACE (plus de 9 images, 61 au plus)", 9 < n <= 61, s[2][-160:])
        verifie("frames() dit de quelle action viennent les images", "frames of SPACE" in s[2], s[2][:160])
        verifie("timeline() numerote les images d'origine", "(frames " in s[3], s[3][:200])
    else:
        n = int(s[2].split("N")[-1].strip()) if "N " in s[2] else -1
        verifie("sans l'option : le defaut d'origine (frames() rend une animation plus courte, pas le SPACE)",
                "frames()" not in s[1] and n <= 41, (n, s[1][-120:]))

print("1b. ANIMATION LONGUE QUI NE GAGNE PAS (g50t : le 29e geste est un SPACE de 50 images)")
segs = gestes("g50t", 29)
avant = [g for s in segs for g in s][:-1]
pas = [("py", code_act(avant)), ("py", code_act(segs[-1][-1:])), ("py", "print('N', len(frames()))")]
p, s = partie("g50t", pas, {"FREUD_ANIM_LONGUE": "1"})
verifie("le rapport annonce les images gardees (sur 50) et frames() les rend",
        "of its 50 frames kept" in s[1] and "frames of SPACE" in s[2], (s[1][-200:], s[2][:120]))

print("2. LE COUP GAGNANT (cn04, niveau 1)")
segs = gestes("cn04", 400)
pas = [("py", code_act(segs[0]))]
for opt in ("1", "0"):
    p, s = partie("cn04", pas, {"FREUD_COUP_GAGNANT": opt})
    if opt == "1":
        verifie("le niveau est franchi et le rapport dit ce qu'a fait le coup gagnant",
                "LEVEL COMPLETED" in s[0] and "What your winning action did on the old board" in s[0],
                s[0][s[0].find("LEVEL COMPLETED"):][:300])
    else:
        verifie("sans l'option : le rapport d'avant", "LEVEL COMPLETED" in s[0] and "winning action did" not in s[0])

print("3. LA MORT DANS H (lp85 : mort au 19e geste)")
segs = gestes("lp85", 19)
verif = ("import numpy as np\nok = all(np.array_equal(np.asarray(H[i]['g1']), np.asarray(H[i + 1]['g0'])) "
         "for i in range(len(H) - 1))\nprint('CHAINE', ok, [h['action'] for h in H][-3:], H[-2].get('auto'))")
pas = [("py", code_act(s)) for s in segs] + [("py", "print(act(dict(action='CLICK', row=0, col=0)))"), ("py", verif)]
for opt in ("1", "0"):
    p, s = partie("lp85", pas, {"FREUD_H_MORT": opt})
    morts = [x for x in s if "GAME OVER" in x]
    if opt == "1":
        verifie("la mort a lieu, et le rapport annonce l'entree RESET de H", morts and "automatic RESET" in morts[0],
                morts[0][-160:] if morts else s[-3:])
        verifie("H reste une chaine (g1 -> g0) a travers la mort ; l'entree RESET est marquee auto",
                "CHAINE True" in s[-1] and "'RESET'" in s[-1] and s[-1].strip().endswith("True"), s[-1][-160:])
    else:
        verifie("sans l'option : la chaine se rompt a la mort (le defaut d'origine)", "CHAINE False" in s[-1], s[-1][-160:])

print("4. LE CLIGNOTEMENT (r11l, niveau 2 : le clic refuse)")
segs = gestes("r11l", 14)
tous = [g for s in segs for g in s]
pas = [("py", code_act(s)) for s in gestes("r11l", 13)] + [("py", code_act(tous[-1:]))]
p, s = partie("r11l", [("py", code_act(s)) for s in segs], {"FREUD_CLIGNOTE": "1"})
verifie("dans une sequence de plus de 3 gestes, la ligne coupee garde FLASHED", "FLASHED" in s[-1],
        s[-1][-240:])
for opt in ("1", "0"):
    p, s = partie("r11l", pas, {"FREUD_CLIGNOTE": opt})
    if opt == "1":
        verifie("le rapport du 14e geste signale la zone qui clignote (rangees 24-28, colonnes 24-28)",
                "FLASHED" in s[-1] and "rows 24-28 cols 24-28" in s[-1], s[-1][s[-1].find("FLASHED"):][:240])
    else:
        verifie("sans l'option : pas de FLASHED", not any("FLASHED" in x for x in s))

print("5. UN APPEL EN ERREUR NE COMPTE PAS DANS LA PARALYSIE (ls20, FREUD_AGIR=3)")
pas = [("py", "print('look 1')"), ("py", "print('look 2')")] + [("py", "raise ValueError('oops %d')" % i) for i in (1, 2, 3)] \
      + [("py", "print('look 3')"), ("py", "print('look 4')")]
p, s = partie("ls20", pas, {"FREUD_AGIR": "3", "FREUD_AGIR_ERREURS": "0"})
verifie("avec l'option : les trois erreurs sont executees", all("oops %d" % i in s[1 + i] for i in (1, 2, 3)), s[2:5])
verifie("avec l'option : look 3 est execute, look 4 est refuse", "look 3" in s[5] and "REFUSED" in s[6], (s[5][:40], s[6][:60]))
p, s = partie("ls20", pas, {"FREUD_AGIR": "3"})
verifie("sans l'option : l'erreur compte, refus des le 2e appel en erreur", "oops 1" in s[2] and "REFUSED" in s[3] and
        "REFUSED" in s[5], (s[2][:40], s[3][:60]))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
