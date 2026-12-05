# -*- coding: utf-8 -*-
"""REJEU EXACT D'UN JEU A PARTIR DE NOS JOURNAUX (18/10, relecture n° 8 : banc differentiel des niveaux bloquants).

Depuis le 17/10, chaque geste joue est journalise avec l'appel qui l'a demande (sortie d'appel, champ « gestes », RESET
automatiques apres une mort compris). Ce module :
  - extrait la suite des gestes d'un journal, et le prefixe qui amene au debut d'un niveau donne ;
  - rejoue ces gestes dans le jeu local (arc_agi, mode hors ligne) ;
  - VERIFIE le determinisme : apres les gestes de chaque appel, le nombre de niveaux franchis doit etre celui que le
    journal donne a l'appel suivant (Sonnet : « verifier d'abord le determinisme »).

    python analyse/rejoue_journal.py resultats_kaggle/vague_samedi/l74      (verification sur tous les jeux du bras)
"""
import glob
import json
import logging
import os
import sys

import numpy as np

logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JEUX = os.path.join(RACINE, "data", "competition", "environment_files")


def lit(f):
    """Les appels du journal, dans l'ordre : dict(niveau, gestes) ; les gestes sont ceux de la sortie de l'appel."""
    out, cur = [], None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = dict(niveau=int(x.get("niveau") or 0), gestes=[], notes=x.get("notes"))
            out.append(cur)
        elif "sortie" in x and cur is not None:
            cur["gestes"] += [list(g) for g in (x.get("gestes") or [])]
    return out


def prefixe(appels, niveau_cible):
    """Les gestes qui amenent au debut du niveau d'indice niveau_cible (0 = le premier), et l'index du premier appel
    passe sur ce niveau ; None si le journal n'y arrive pas."""
    gestes = []
    for i, a in enumerate(appels):
        if a["niveau"] >= niveau_cible:
            return gestes, i
        gestes += a["gestes"]
    return None


def joue(env, g):
    from arcengine import GameAction
    a = GameAction[g[0]]
    if a is GameAction.ACTION6:
        return env.step(a, data={"x": max(0, min(63, int(g[1]))), "y": max(0, min(63, int(g[2])))})
    return env.step(a)


def arcade(dossier=JEUX):
    from arc_agi import Arcade, OperationMode
    return Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=dossier)


def verifie(f, arc=None):
    """Rejoue tout le journal ; rend (appels concordants, appels compares, premier ecart)."""
    arc = arc or arcade()
    jeu = os.path.basename(f).split("-")[0]
    appels = lit(f)
    env = arc.make(jeu)
    fd = env.reset()
    ok, n, ecart = 0, 0, None
    for i, a in enumerate(appels[:-1]):
        for g in a["gestes"]:
            fd = joue(env, g)
        niv = int(getattr(fd, "levels_completed", 0) or 0)
        attendu = appels[i + 1]["niveau"]
        n += 1
        if niv == attendu:
            ok += 1
        elif ecart is None:
            ecart = (i + 1, attendu, niv)
    return ok, n, ecart


def empreinte(fd):
    g = np.asarray(fd.frame[-1]) if fd is not None and fd.frame else np.zeros((1, 1))
    return hash(g.tobytes())


if __name__ == "__main__":
    d = sys.argv[1]
    arc = arcade()
    tot_ok = tot = 0
    for f in sorted(glob.glob(os.path.join(d, "journal", "*.jsonl"))):
        ok, n, ecart = verifie(f, arc)
        tot_ok += ok
        tot += n
        print("%-6s %4d / %4d appels concordants%s" % (os.path.basename(f).split("-")[0], ok, n,
              "" if ecart is None else " ; premier ecart a l'appel %d : journal niveau %d, rejeu %d" % ecart))
    print("TOTAL %d / %d" % (tot_ok, tot))
