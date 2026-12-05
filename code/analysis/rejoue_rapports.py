# -*- coding: utf-8 -*-
"""REJEU DES RAPPORTS D'ACTION (v4.40, relecture n° 10, 19/10). Toutes les actions des 25 jeux de S4d (journaux de
l74) sont rejouees dans le harnais, appel par appel (les gestes d'un appel du journal = un act()), avec et sans
FREUD_RAPPORT2 ; on recompte sur les rapports produits les defauts que analyse/frequences_n10.py mesurait sur les
sorties journalisees :
  - ligne de sequence coupee au milieu d'une phrase (« ... » a ~170 caracteres) ;
  - barre du bord decrite comme un objet (« shrank white 1x64 at rows 63-63 ») ;
  - « N identical ... which went where is ambiguous » ;
  - animation comparee a l'image finale.
Et ce que v4.40 ajoute : barres resumees, objets couverts ou decouverts, appariements supposes, cases expliquees par
leurs couleurs, actions dont seule la barre a bouge. Les reglages sont ceux de l76 (le bras de reference du 24/10),
sauf FREUD_GARDES=0 (une sequence rejouee ne doit pas s'arreter sur un geste sans effet) et un quota d'actions par
appel releve.

    python analyse/rejoue_rapports.py [jeu ...]          (tous les jeux du journal de l74 par defaut)
    python analyse/rejoue_rapports.py --nouveau [jeu ...]   (seulement avec FREUD_RAPPORT2, et des exemples par defaut)
"""
import glob
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict

logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade, joue as joue_geste, lit             # noqa: E402

JOURNAUX = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION7": "UNDO",
        "RESET": "RESET"}
FIXES = dict(FREUD_NOMS_PARLANTS="1", FREUD_GARDES="0", FREUD_QUOTA_EXEC="500", FREUD_ANIMATIONS="1",
             FREUD_TIMELINE="1", FREUD_ROTATIONS="1", FREUD_SEG2="1", FREUD_TOLERANT="1", FREUD_RELATIONS="1",
             FREUD_MONDE="0", FREUD_VUE_LETTRES="1", FREUD_CLIGNOTE="1", FREUD_ANIM_LONGUE="1", FREUD_COUP_GAGNANT="1",
             FREUD_H_MORT="1", FREUD_BUDGET_JEU="0", FREUD_TOUR_FERME="0", FREUD_AGIR="0")
GESTES = ("UP:", "DOWN:", "LEFT:", "RIGHT:", "SPACE:", "CLICK(", "UNDO:", "RESET:")
ZONE_HUD = re.compile(r"at rows (0-0|6[0-3]-6[0-3]) cols|at \((0|6[0-3]),\d+\)|cols (0-0|63-63)\b|1x6[0-4]|6[0-4]x1\b")


def appels_joues(jeu, arc):
    """Les appels du journal qui ont joue, en listes d'elements pour act() ; un RESET qui suit une mort est celui du
    harnais (automatique) et n'est pas redemande."""
    f = [x for x in os.listdir(JOURNAUX) if x.startswith(jeu + "-")][0]
    env = arc.make(jeu)
    fd = env.reset()
    out = []
    for a in lit(os.path.join(JOURNAUX, f)):
        elems = []
        for g in a["gestes"]:
            mort = fd is not None and fd.state.name == "GAME_OVER"
            if g[0] == "RESET":
                from arcengine import GameAction
                fd = env.step(GameAction.RESET)
                if not mort:
                    elems.append("RESET")
                continue
            fd = joue_geste(env, g)
            elems.append(("CLICK", int(g[2]), int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]])
        if elems:
            out.append(elems)
    return out


class Script(object):
    """Rejoue les appels ; garde chaque sortie d'outil a son arrivee (une compaction ne la perd pas)."""
    def __init__(self, pas):
        self.pas, self.n, self.sorties = pas, 0, {}

    def message(self, messages, outils=None, max_jetons=None, **k):
        for m in messages:
            if m.get("role") == "tool" and m.get("tool_call_id") not in self.sorties:
                self.sorties[m.get("tool_call_id")] = m.get("content") or ""
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": "print(act(%r))" % (self.pas[self.n - 1],)})}}])


def rejoue(jeu, appels, arc, rapport2):
    for k in list(os.environ):
        if k.startswith("FREUD_"):
            os.environ.pop(k)
    os.environ.update(FIXES)
    os.environ["FREUD_RAPPORT2"] = "1" if rapport2 else "0"
    from freud_arc.repl.harnais_v4 import PartieV4
    s = Script(appels)
    t0 = time.time()
    p = PartieV4(arc.make(jeu), jeu, raisonneur=s, actions_max=100000, tours_max=len(appels) + 2, echeance_jeu_s=7200,
                 images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    return [s.sorties.get("c%d" % (i + 1), "") for i in range(len(appels))], time.time() - t0, p.niveau


def defauts(sortie):
    """Les defauts et les marques de v4.40 dans une sortie d'act()."""
    lignes = [l for l in sortie.splitlines() if l.startswith(GESTES)]
    d = {}
    if any(len(l) >= 168 and l.endswith("...") and not l.endswith(", ...") for l in lignes):
        # (une trajectoire « MOVES frame by frame: ... » finit par « , ... » par construction : pas une coupe)
        d["coupee au milieu d'une phrase"] = 1
    if any(ZONE_HUD.search(l) and ("shrank" in l or "grew" in l) for l in lignes):
        d["barre decrite comme un objet"] = 1
    if "which went where is ambiguous" in sortie:
        d["identiques ambigus"] = 1
    if "compared with the final image" in sortie:
        d["animation comparee a l'image finale"] = 1
    if re.search(r"; \+\d+ more \(", sortie):
        d["(v4.40) ligne raccourcie entre deux phrases"] = 1
    if re.search(r"; \+\d+ more \([^)]*moved", sortie) and not any("moved by" in l for l in lignes):
        d["(v4.40) deplacement omis par le raccourci"] = 1
    if "bar at " in sortie:
        d["(v4.40) barre resumee"] = 1
    if "only the INTERFACE changed (bar at" in sortie:
        d["(v4.40) seule la barre a bouge -> sans effet"] = 1
    if "covered by" in sortie or "uncovered" in sortie:
        d["(v4.40) couvert / decouvert"] = 1
    if "nearest pairing, assumed" in sortie:
        d["(v4.40) appariement suppose"] = 1
    if "cells changed besides" in sortie or "; cells: " in sortie:
        d["(v4.40) cases expliquees par couleurs"] = 1
    if "(together)" in sortie or re.search(r"object \(\d+ cells, \d+ pieces\)", sortie):
        d["(v4.40) pieces collees reunies"] = 1
    if "merged: " in sortie or "split: " in sortie:
        d["(v4.40) fusion / scission"] = 1
    if re.search(r"identical [^:]*: \d+ before", sortie):
        d["(v4.40) identiques comptes (sans appariement)"] = 1
    if " on the background (" in sortie:
        d["(v4.40) clic sur le fond"] = 1
    if "On the death frame" in sortie:
        d["(v4.40) mort decrite"] = 1
    return d, lignes


def main():
    arc = arcade()
    nouveau = "--nouveau" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    exemples = defaultdict(list)
    jeux = args or sorted(set(os.path.basename(f).split("-")[0] for f in glob.glob(os.path.join(JOURNAUX, "*.jsonl"))))
    tot = {False: defaultdict(lambda: [0, set()]), True: defaultdict(lambda: [0, set()])}
    longueurs = {False: [0, 0, 0], True: [0, 0, 0]}          # caracteres, lignes de geste, appels
    temps = {False: 0.0, True: 0.0}
    n_appels, divergences = 0, []
    for jeu in jeux:
        appels = appels_joues(jeu, arc)
        n_appels += len(appels)
        niveaux = {}
        for mode in ((True,) if nouveau else (False, True)):
            sorties, duree, niveaux[mode] = rejoue(jeu, appels, arc, mode)
            temps[mode] += duree
            for s in sorties:
                d, lignes = defauts(s)
                longueurs[mode][0] += len(s)
                longueurs[mode][1] += len(lignes)
                longueurs[mode][2] += 1
                for k in d:
                    tot[mode][k][0] += 1
                    tot[mode][k][1].add(jeu)
                    if mode and len(exemples[k]) < 4 and not k.startswith("(v4.40)"):
                        exemples[k].append((jeu, s[:700]))
        if not nouveau and niveaux[False] != niveaux[True]:
            divergences.append((jeu, niveaux[False], niveaux[True]))
        print("%-6s %4d appels qui jouent ; niveaux atteints %s / %d ; %.0f s / %.0f s" % (
            jeu, len(appels), niveaux.get(False, "-"), niveaux[True], temps[False], temps[True]), flush=True)
    print()
    print("%d appels qui jouent, %d jeux (reglages de l76 ; GARDES=0)" % (n_appels, len(jeux)))
    print("%-52s %18s %18s" % ("", "sans RAPPORT2", "avec RAPPORT2"))
    cles = sorted(set(tot[False]) | set(tot[True]), key=lambda k: (k.startswith("(v4.40)"), k))
    for k in cles:
        a, b = tot[False].get(k, [0, set()]), tot[True].get(k, [0, set()])
        print("%-52s %6d (%2d jeux)     %6d (%2d jeux)" % (k, a[0], len(a[1]), b[0], len(b[1])))
    for mode in (False, True):
        c, l, n = longueurs[mode]
        print("%s : %d caracteres de sorties (%.0f par appel), %d lignes de geste ; %.0f s de rejeu" % (
            "avec RAPPORT2" if mode else "sans RAPPORT2", c, c / max(1, n), l, temps[mode]))
    print("divergences de niveaux entre les deux rejeux : %s" % (divergences or "aucune"))
    for k, ex in exemples.items():
        print()
        print("EXEMPLES (avec RAPPORT2) : %s" % k)
        for jeu, x in ex:
            print("  [%s] %s" % (jeu, x.replace(chr(10), " / ")[:700]))


if __name__ == "__main__":
    main()
