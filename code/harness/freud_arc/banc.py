# -*- coding: utf-8 -*-
"""
LE BANC LOCAL — LE SCORE OFFICIEL D'ARC-AGI-3, SUR LES 25 JEUX PUBLICS

POURQUOI CE FICHIER
  Kaggle ne donne qu'un score par soumission, sur des jeux caches, et peu de
  soumissions par jour. Pour decider vite et proprement, il faut mesurer CHEZ
  NOUS, avec la MEME regle de score, chaque idee contre la reference. C'est la
  discipline du projet de trading : on compare a un temoin, on ecrit la regle
  avant, et un chiffre se lit avec son ecart-type (plusieurs graines).

LA REGLE DE SCORE (page Kaggle de la competition, 11/10/2026)
  - par niveau franchi : (actions humaines / actions de l'agent), borne a 1,
    PUIS au carre. Un agent a 2x les actions humaines garde 0,25 du niveau ;
  - par jeu : moyenne ponderee par le NUMERO du niveau (1, 2, 3...) ; un niveau
    non franchi vaut 0 ;
  - total : moyenne des jeux.
  La documentation ARC parle d'un plafond a 1,15 (au lieu de 1) : on calcule
  les deux, la decision se prend sur la regle Kaggle.
  Actions humaines = `baseline_actions` de chaque jeu (mediane haute des
  testeurs, par niveau).

COMPTAGE DES ACTIONS
  Toute action envoyee compte, RESET de niveau compris (lecture prudente : la
  methodologie ne dit pas qu'un RESET serait gratuit). Le RESET initial qui
  demarre la partie ne compte pas. Les actions d'un niveau vont de son debut au
  pas qui le franchit.

MODE COMPETITION, REPRODUIT
  Un seul `make` par jeu, aucun reset de PARTIE (l'agent ne peut que demander
  un RESET de niveau apres GAME_OVER), pas d'acces au code du jeu.

Usage :
    python -m freud_arc.banc --agent explorateur --budget 3000 --graines 1,2,3
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime

DOSSIER_JEUX = os.environ.get("ARC_JEUX", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "competition", "environment_files"))


def fabrique_agent(nom, graine):
    if nom == "hasard":
        from .agents.hasard import AgentHasard
        return AgentHasard(graine)
    if nom == "explorateur":
        from .agents.explorateur import AgentExplorateur
        return AgentExplorateur(graine)
    if nom == "monde":
        from .agents.monde import AgentMonde
        return AgentMonde(graine)
    if nom == "scientifique":
        from .agents.scientifique import AgentScientifique
        return AgentScientifique(graine)
    if nom == "enqueteur":
        from .agents.enqueteur import AgentEnqueteur
        return AgentEnqueteur(graine)
    raise ValueError("agent inconnu : %r" % nom)


def score_jeu(actions_par_niveau, baseline, plafond=1.0):
    """Score d'un jeu dans [0, 1] : moyenne ponderee par le numero du niveau."""
    n = len(baseline)
    if n == 0:
        return 0.0
    num, franchi = 0.0, 0.0
    for i, b in enumerate(baseline):
        if i < len(actions_par_niveau) and actions_par_niveau[i] > 0:
            # docs.arcprize.org/methodology : level_score = (humain / agent)^2, PLAFONNE a 1,15 (le score du
            # niveau, pas le ratio : corrige le 12/10/2026 — l'ancien calcul laissait monter un niveau a 1,32)
            r = float(b) / float(actions_par_niveau[i])
            num += (i + 1) * min(r * r, plafond)
            franchi += i + 1
    # arc_agi/scorecard.py (to_score) : le score d'un jeu ne depasse jamais la part ponderee des niveaux franchis —
    # le bonus de 1,15 compense un niveau lent, il ne fait pas passer un jeu au-dessus de 100 % (corrige le 13/10)
    return min(num, franchi) / (n * (n + 1) / 2.0)


def joue_un_jeu(args):
    """Joue UN jeu, du premier RESET jusqu'a la victoire ou au budget d'actions."""
    game_id, nom_agent, graine, budget = args
    import logging
    logging.disable(logging.INFO)
    from arc_agi import Arcade, OperationMode
    from arcengine.enums import GameState
    t0 = time.time()
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)
    info = next(e for e in arc.get_environments() if e.game_id == game_id)
    env = arc.make(game_id.split("-")[0])
    frame = env.reset()
    agent = fabrique_agent(nom_agent, graine)
    agent.debut_jeu(info, frame)
    par_niveau, compte, total, game_over = [], 0, 0, 0
    niveau = frame.levels_completed or 0
    erreur = None
    try:
        while total < budget and frame is not None and frame.state is not GameState.WIN:
            action, data = agent.choisit(frame)
            apres = env.step(action, data=data) if data else env.step(action)
            total += 1
            compte += 1
            if apres is None:
                erreur = "step a rendu None"
                break
            if apres.state is GameState.GAME_OVER:
                game_over += 1
            agent.observe(frame, action, data, apres)
            if (apres.levels_completed or 0) > niveau:
                par_niveau.append(compte)
                compte = 0
                niveau = apres.levels_completed
            frame = apres
    except Exception as e:   # un agent qui plante ne doit pas tuer le banc
        erreur = "%s: %s" % (type(e).__name__, str(e)[:200])
    base = list(info.baseline_actions or [])
    return dict(jeu=game_id, agent=nom_agent, graine=graine, budget=budget,
                actions_par_niveau=par_niveau, baseline=base, niveaux=len(base),
                franchis=len(par_niveau), actions=total, game_over=game_over,
                victoire=bool(frame is not None and frame.state is GameState.WIN),
                score=score_jeu(par_niveau, base), score_115=score_jeu(par_niveau, base, 1.15),
                duree_s=round(time.time() - t0, 1), erreur=erreur,
                bilan=agent.bilan() if hasattr(agent, "bilan") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="explorateur")
    ap.add_argument("--jeux", default="", help="ids separes par des virgules (prefixes acceptes) ; vide = les 25")
    ap.add_argument("--budget", type=int, default=3000, help="actions max par jeu")
    ap.add_argument("--graines", default="1")
    ap.add_argument("--processus", type=int, default=2)
    ap.add_argument("--sortie", default=os.path.join("resultats"))
    ap.add_argument("--partage", default="", choices=["", "developpement", "controle"],
                    help="jeux_partage.json (tire le 12/10) : on regle sur « developpement », on ne fait que "
                         "verifier sur « controle »")
    a = ap.parse_args()
    import logging
    logging.disable(logging.INFO)
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)
    ids = sorted(e.game_id for e in arc.get_environments())
    if a.jeux:
        voulus = [x.strip() for x in a.jeux.split(",") if x.strip()]
        ids = [i for i in ids if any(i.startswith(v) for v in voulus)]
    if a.partage:
        f_partage = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jeux_partage.json")
        garde = json.load(open(f_partage, encoding="utf-8"))[a.partage]
        ids = [i for i in ids if any(i.startswith(v) for v in garde)]
    graines = [int(g) for g in a.graines.split(",")]
    taches = [(i, a.agent, g, a.budget) for g in graines for i in ids]
    t0 = time.time()
    with mp.Pool(a.processus) as pool:
        res = pool.map(joue_un_jeu, taches)
    os.makedirs(a.sortie, exist_ok=True)
    tag = "%s_%s_b%d" % (a.agent, datetime.now().strftime("%Y%m%d_%H%M%S"), a.budget)
    with open(os.path.join(a.sortie, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    # resume : par jeu (moyenne des graines), puis total
    print("%-14s %8s %9s %8s %7s %s" % ("jeu", "niveaux", "actions", "score", "s1.15", "erreur"))
    par_jeu = {}
    for r in res:
        par_jeu.setdefault(r["jeu"], []).append(r)
    totaux, totaux_115 = [], []
    for j, rs in sorted(par_jeu.items()):
        sc = sum(r["score"] for r in rs) / len(rs)
        totaux.append(sc)
        totaux_115.append(sum(r["score_115"] for r in rs) / len(rs))
        print("%-14s %3.1f/%-4d %9.0f %7.2f%% %6.2f%% %s" % (
            j, sum(r["franchis"] for r in rs) / len(rs), rs[0]["niveaux"],
            sum(r["actions"] for r in rs) / len(rs), 100 * sc,
            100 * sum(r["score_115"] for r in rs) / len(rs), rs[0]["erreur"] or ""))
    # La metrique OFFICIELLE plafonne chaque niveau a 1,15 (docs.arcprize.org/methodology,
    # verifie le 12/10/2026) ; le plafond a 1 reste affiche pour la continuite des journaux.
    print("\nSCORE TOTAL %s : %.2f %% officiel (plafond 1,15) ; %.2f %% au plafond 1  (%d jeux, graines %s, budget %d, %.0f s) -> %s"
          % (a.agent, 100 * sum(totaux_115) / max(len(totaux_115), 1), 100 * sum(totaux) / max(len(totaux), 1),
             len(totaux), a.graines, a.budget, time.time() - t0, os.path.join(a.sortie, tag + ".json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
