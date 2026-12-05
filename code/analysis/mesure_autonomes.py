# -*- coding: utf-8 -*-
"""OBJETS AUTONOMES (relecture n° 10, Sonnet D8 ; 20/10) : combien d'actions de S4d n'ont fait bouger QUE des objets qui
bougent d'eux-memes ? wa30, appel 5 : « SPACE, RIGHT x5, SPACE » joue 7 actions contre un mur ; l'orange (et la boite
qu'il tire) bougeait a chaque action, si bien que la regle « une action sans effet arrete la sequence » ne s'est jamais
declenchee, et que rien ne disait que l'avatar etait immobile.

Methode : toutes les actions des 25 jeux du journal de l74 rejouees une par appel, rapports v4.40 (FREUD_RAPPORT2) ;
pour chaque action, les objets deplaces (« moved by (dr,dc) [rows, cols]: X at ... ») ; un objet est AUTONOME s'il a
bouge du MEME vecteur sous au moins deux actions DIFFERENTES parmi les 4 dernieres transitions du niveau. On compte les
actions dont tous les changements sont des deplacements d'objets autonomes (plus des barres) : sans effet propre du
joueur. Et parmi elles, celles qui tombaient AU MILIEU d'une sequence du journal (actions que la regle d'arret aurait
epargnees : les suivantes de la meme sequence).

    python analyse/mesure_autonomes.py [jeu ...]
"""
import os
import re
import sys
from collections import defaultdict

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import rejoue_rapports as R                                              # noqa: E402

MOUVEMENT = re.compile(r"moved by \(([+-]\d+),([+-]\d+)\) \[rows, cols\]: (.+?) at ")
GESTE = re.compile(r"^(UP|DOWN|LEFT|RIGHT|SPACE|CLICK|UNDO|RESET)\b")


def phrases(ligne):
    """Les phrases d'une ligne de rapport (hors suites « | ... »), et le nom du geste."""
    tete = ligne.split(" | ")[0]
    nom, _, corps = tete.partition(": ")
    return nom.split("(")[0].split(" ")[0], [p for p in corps.split("; ") if p]


def main():
    arc = R.arcade()
    jeux = sys.argv[1:] or sorted(set(f.split("-")[0] for f in os.listdir(R.JOURNAUX) if f.endswith(".jsonl")))
    tot = defaultdict(int)
    par_jeu = {}
    exemples = []
    for jeu in jeux:
        appels = R.appels_joues(jeu, arc)
        unes = [[e] for a in appels for e in a]                       # une action par appel : chaque ligne entiere
        dans_seq = [k > 0 for a in appels for k in range(len(a))]     # l'action suivait une autre dans son appel
        fin_seq = [k < len(a) - 1 for a in appels for k in range(len(a))]
        sorties, _, _ = R.rejoue(jeu, unes, arc, True)
        recents = []                                                  # (geste, {objet: vecteur}) du niveau
        n_auto = n_auto_seq = 0
        for i, s in enumerate(sorties):
            lignes = [l for l in s.splitlines() if GESTE.match(l)]
            if not lignes:
                continue
            l = lignes[0]
            if "LEVEL COMPLETED" in l or "GAME OVER" in l:
                recents = []
                continue
            geste, ph = phrases(l)
            mouv = {}
            autres = []
            for p in ph:
                m = MOUVEMENT.match(p)
                if m:
                    mouv[m.group(3)] = (int(m.group(1)), int(m.group(2)))
                elif not p.startswith("bar at ") and not p.startswith("only the INTERFACE") and p != "nothing changed":
                    autres.append(p)
            autonomes = set()
            for obj, v in mouv.items():
                gestes = set(g for g, mv in recents[-4:] if mv.get(obj) == v)
                if gestes - {geste}:
                    autonomes.add(obj)
            tot["actions"] += 1
            if mouv and set(mouv) <= autonomes and not autres:
                n_auto += 1
                if fin_seq[i]:
                    n_auto_seq += 1                                   # la suite de la sequence aurait ete epargnee
                if len(exemples) < 6:
                    exemples.append("%s #%d %s" % (jeu, i + 1, l[:220]))
            recents.append((geste, mouv))
        tot["autonomes"] += n_auto
        tot["autonomes_avant_fin_de_sequence"] += n_auto_seq
        par_jeu[jeu] = (len(unes), n_auto, n_auto_seq)
        print("%-6s %4d actions ; sans effet propre (seuls des objets autonomes bougent) : %3d ; dont au milieu d'une "
              "sequence : %3d" % (jeu, len(unes), n_auto, n_auto_seq), flush=True)
    print()
    print("%d actions ; %d sans effet propre du joueur (%.1f %%) ; %d au milieu d'une sequence (la regle d'arret les "
          "aurait arretees)" % (tot["actions"], tot["autonomes"], 100.0 * tot["autonomes"] / max(1, tot["actions"]),
                                tot["autonomes_avant_fin_de_sequence"]))
    print("jeux touches : %s" % sorted(j for j, v in par_jeu.items() if v[1]))
    for e in exemples:
        print("  " + e)


if __name__ == "__main__":
    main()
