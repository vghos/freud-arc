# -*- coding: utf-8 -*-
"""EPREUVE D'ADAPTATION « QUAND LE PROBLEME CHANGE » (idee de l'utilisateur, 16/10 ; enonce du concours : « the real
test of intelligence begins when the problem changes »).

Pour un jeu : le VRAI moteur rejoue la solution la plus courte du niveau 1 (trouvee par notre oracle, recherche en
largeur dans le vrai moteur), puis joue 60 coups au hasard dans le niveau 2 (remise du niveau a zero a chaque game
over), dont 20 RETENUS pour le juge. Le paquet montre : le niveau 1 et la partie qui le gagne, puis le premier plateau
du niveau 2 et 40 de ses transitions. Il demande ce qui a change, les regles du niveau 2 en programme (jugees sur les
20 coups caches, par le meme juge), le but du niveau 2, et la methode d'adaptation. Meme protection que T1-T4 :
couleurs permutees, actions renommees, cle chez nous.

    python analyse/paquet_adaptation.py [jeu:niveau_cible ..., defaut : ls20:2 tn36:2 tu93:4]
    -> resultats/banc_adaptation/<jeu>_n<cible>.npz ; paquets_raisonneurs/T5-xxxx.md ... ; cles/<alias>.json (prive)
"""
import json
import logging
import os
import random
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
sys.path.insert(0, RACINE)
import oracle_bfs as O                                              # noqa: E402
from paquet_raisonneurs import HEX, NOMS, decrit_changement, texte_grille   # noqa: E402

DONNEES = os.path.join(RACINE, "resultats", "banc_adaptation")
SORTIE = os.path.join(RACINE, "paquets_raisonneurs")

CONSIGNE = """# Unknown game study — adaptation test {n} ({alias})

You are studying an UNKNOWN grid game that nobody has described to you. Nothing about it is public: the colors and the
action names below are arbitrary codes. This test is about ADAPTATION: you first see {avant} and the short sequence of
actions that WON each of them; then the game moves to LEVEL {cible}, which may reuse the same mechanics, change them, or
add new ones.

## The data
- The board is a 64 x 64 grid. Each cell holds a value 0-15, written here as one character `0-9a-f` (16 colors, codes
  are arbitrary). `grid[r][c]`: row r from 0 (top) to 63, column c from 0 (left) to 63.
- Actions seen in this game: {actions}.{clic}
- Part A: for each of {avant}: its first board, then its winning sequence, each action with every cell it changed
  (`(row,col) before>after`; a large change is shown as the changed area before and after). The last action of each
  sequence completes that level.
- Part B: the first board of LEVEL {cible}, then {n_hist} transitions of LEVEL {cible} played at RANDOM (when a game over
  happens, the level restarts from its first board, shown as a reset).

## Your tasks (answer all five, in this order)
1. **What changed**: compare level {cible} with the earlier levels. Which mechanics carry over, which elements are new, which rules are
   different? Show your reasoning and the evidence for each conclusion.
2. **The rules of level {cible} as a program**: write ONE Python code block defining
   `predict(grid, action, row=None, col=None)` -> the next grid, for LEVEL 2. `grid` is a 64x64 numpy int array (values
   0-15); `action` is one of {actions_liste}{clic_arg}; return a 64x64 array. It will be judged on level-{cible} transitions
   from OTHER board states that you have not seen. numpy is available as `np`. No file or network access.
3. **The goal of level {cible}**, with your evidence and your confidence, and the shortest plan you would try.
4. **Your adaptation method, for another model**: a short checklist for ANY game whose next level changes: what to
   check first, which cheap probes to spend, how to tell which old rules still hold.
5. **The cost**: how many real actions would you spend in level {cible} before playing your plan, and on what?

Please also say whether you executed code while answering (a code tool or interpreter), and which.

{partie_a}

## Part B — level {cible}: first board
```
{plateau2}
```

## Part B — transitions of level {cible}
{transitions}
"""


def genere(jeu, cible=2, n=60, part_retenue=0.33, budget_etats=4000, budget_s=600):
    """Les niveaux 1 .. cible-1 resolus par l'oracle et rejoues par le vrai moteur ; puis n coups au hasard dans le
    niveau `cible`. Rend (chemin du npz, actions de chaque solution, transitions du niveau cible, retenues)."""
    logging.disable(logging.WARNING)
    from arc_agi import Arcade, OperationMode
    from arcengine import ActionInput
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=O.JEUX)
    info = [e for e in arc.available_environments if e.game_id.startswith(jeu)][0]
    env = arc.make(info.game_id)
    fr = env.reset()
    game = env._game
    g = O._grille(fr)
    solutions, departs = [], []
    for niveau in range(1, cible):
        departs.append(g.copy())
        chemin, etats, raison = O.bfs_niveau(game, budget_etats, budget_s, g)
        if chemin is None:
            raise RuntimeError("%s : niveau %d non resolu par l'oracle (%s)" % (jeu, niveau, raison))
        game.level_reset()
        sol = []
        for a in chemin:
            fr = O._joue(game, a)
            g1 = O._grille(fr)
            d = dict(a[1]) if a[1] else {}
            sol.append((g.astype(np.uint8), int(a[0].value), d.get("x", -1), d.get("y", -1), g1.astype(np.uint8)))
            g = g1
        if game._current_level_index < niveau:
            raise RuntimeError("%s : le chemin rejoue ne franchit pas le niveau %d" % (jeu, niveau))
        solutions.append(sol)
    # le niveau cible : coups au hasard
    rnd = random.Random("adaptation-%s-%d" % (jeu, cible))
    depart = g.copy()
    trans, essais = [], 0
    while len(trans) < n and essais < 20 * n:
        essais += 1
        va = game._get_valid_actions()
        if not va:
            break
        a = rnd.choice(va)
        data = dict(a.data or {})
        fr = game.perform_action(ActionInput(id=a.id, data=data), raw=True)
        g1 = O._grille(fr) if fr is not None and fr.frame else g
        trans.append((g.astype(np.uint8), int(a.id.value), data.get("x", -1), data.get("y", -1), g1.astype(np.uint8)))
        if game._current_level_index > cible - 1 or game._state.name == "WIN":
            break                                           # niveau cible franchi par hasard : on s'arrete la
        if game._state.name == "GAME_OVER":
            game.level_reset()
            fr = game.perform_action(ActionInput(id=0, data={}), raw=True) if game._state.name == "GAME_OVER" else fr
            g = O._grille(fr) if fr is not None and fr.frame else depart
        else:
            g = g1
    juge = set(random.Random("juge-%s-%d" % (jeu, cible)).sample(range(len(trans)),
                                                                 max(1, int(round(part_retenue * len(trans))))))
    os.makedirs(DONNEES, exist_ok=True)
    chemin_npz = os.path.join(DONNEES, "%s_n%d.npz" % (jeu, cible))
    tableaux = dict(g0=np.stack([t[0] for t in trans]), g1=np.stack([t[4] for t in trans]),
                    action=np.array([[t[1], t[2], t[3]] for t in trans], dtype=np.int16),
                    retenue=np.array([i in juge for i in range(len(trans))]), depart=depart.astype(np.uint8),
                    cible=np.array(cible))
    for k, sol in enumerate(solutions, 1):
        tableaux["n%d_g0" % k] = np.stack([t[0] for t in sol])
        tableaux["n%d_g1" % k] = np.stack([t[4] for t in sol])
        tableaux["n%d_action" % k] = np.array([[t[1], t[2], t[3]] for t in sol], dtype=np.int16)
    np.savez_compressed(chemin_npz, **tableaux)
    return chemin_npz, [len(s) for s in solutions], len(trans), len(juge)


def paquet(jeu, cible, n):
    d = np.load(os.path.join(DONNEES, "%s_n%d.npz" % (jeu, cible)))
    alea = random.Random("freud-arc-adaptation-%s-%d" % (jeu, cible))
    pi = list(range(16))
    alea.shuffle(pi)
    pi = np.array(pi)
    alias = "T%d-%s" % (n, "".join(alea.choice("KMPQRVWXZ") for _ in range(4)))
    niveaux_resolus = list(range(1, cible))
    vus = {NOMS[int(d["action"][i][0])] for i in range(len(d["g0"])) if not d["retenue"][i]}
    for k in niveaux_resolus:
        vus |= {NOMS[int(a[0])] for a in d["n%d_action" % k]}
    vus = sorted(vus)
    lettres = list("ABCDEF")
    alea.shuffle(lettres)
    noms = {v: (lettres.pop() if v != "CLICK" else "CLICK") for v in vus}

    def nom_action(a, x, y):
        return noms[NOMS[a]] + (" at (row %d, col %d)" % (y, x) if NOMS[a] == "CLICK" else "")

    blocs = []
    for k in niveaux_resolus:
        sol = []
        for i in range(len(d["n%d_g0" % k])):
            a, x, y = (int(v) for v in d["n%d_action" % k][i])
            sol.append("**L%d.s%02d** action %s -> %s" % (k, i + 1, nom_action(a, x, y),
                                                         decrit_changement(pi[d["n%d_g0" % k][i].astype(int)],
                                                                           pi[d["n%d_g1" % k][i].astype(int)])))
        sol[-1] += " **-> LEVEL %d COMPLETED**" % k
        blocs.append("## Part A — level %d: first board\n```\n%s\n```\n\n## Part A — the winning sequence of level %d\n%s"
                     % (k, texte_grille(pi[d["n%d_g0" % k][0].astype(int)]), k, "\n\n".join(sol)))
    hist = [i for i in range(len(d["g0"])) if not d["retenue"][i]]
    lignes, prec = [], pi[d["depart"].astype(int)]
    for k, i in enumerate(hist):
        g0, g1 = pi[d["g0"][i].astype(int)], pi[d["g1"][i].astype(int)]
        if (g0 != prec).any():
            lignes.append("**(game over or skipped entry: the board became)** " + decrit_changement(prec, g0))
        a, x, y = (int(v) for v in d["action"][i])
        lignes.append("**t%02d** action %s -> %s" % (k + 1, nom_action(a, x, y), decrit_changement(g0, g1)))
        prec = g1
    actions = ", ".join(sorted(v for v in noms.values() if v != "CLICK")) + (", CLICK" if "CLICK" in noms else "")
    avant = "level 1" if cible == 2 else "levels 1 to %d" % (cible - 1)
    texte = CONSIGNE.format(n=n, alias=alias, actions=actions, avant=avant, cible=cible,
                            clic=(" CLICK takes a cell: CLICK at (row, col)." if "CLICK" in noms else ""),
                            n_hist=len(hist), actions_liste=", ".join('"%s"' % v for v in sorted(noms.values())),
                            clic_arg=(" (for CLICK, row and col give the clicked cell)" if "CLICK" in noms else ""),
                            partie_a="\n\n".join(blocs), plateau2=texte_grille(pi[d["depart"].astype(int)]),
                            transitions="\n\n".join(lignes))
    open(os.path.join(SORTIE, alias + ".md"), "w", encoding="utf-8").write(texte)
    os.makedirs(os.path.join(SORTIE, "cles"), exist_ok=True)
    json.dump(dict(jeu=jeu, alias=alias, pi=pi.tolist(), actions=noms, niveau=cible,
                   donnees=os.path.relpath(os.path.join(DONNEES, "%s_n%d.npz" % (jeu, cible)), RACINE)),
              open(os.path.join(SORTIE, "cles", alias + ".json"), "w", encoding="utf-8"), indent=1)
    return alias, len(texte)


def main():
    """Arguments : jeu:niveau_cible ... (defaut : ls20:2 tn36:2 tu93:4)."""
    epreuves = sys.argv[1:] or ["ls20:2", "tn36:2", "tu93:4"]
    for n, e in enumerate(epreuves, 5):
        jeu, cible = e.split(":") if ":" in e else (e, "2")
        npz, n_sol, n2, r = genere(jeu, int(cible))
        alias, taille = paquet(jeu, int(cible), n)
        print("%s : niveaux resolus en %s actions ; niveau %s : %d transitions dont %d retenues ; paquet %s (%d caracteres)"
              % (jeu, n_sol, cible, n2, r, alias, taille))


if __name__ == "__main__":
    main()
