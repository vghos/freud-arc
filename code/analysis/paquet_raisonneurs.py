# -*- coding: utf-8 -*-
"""ETUDE DES RAISONNEURS DE POINTE (idee de l'utilisateur, 15/10) : comment les IA les plus fortes s'adaptent-elles a un
jeu inconnu, et quelle METHODE peut-on en tirer pour notre agent ? (On en tire une methode, codee par nous ; notre
modele n'est jamais entraine sur leurs reponses.)

Le paquet reprend EXACTEMENT la tache du banc de synthese (levier 4) : 40 transitions enregistrees par le vrai moteur
(jeu au hasard, niveau 1), 20 autres RETENUES pour le juge. Contre la triche (ces 25 jeux sont publics) :
  - les couleurs sont permutees et les actions renommees (A, B, C... ; CLICK garde ses coordonnees) : rien ne permet
    de reconnaitre un jeu connu ; la cle reste chez nous (paquets_raisonneurs/cles/, a ne jamais envoyer) ;
  - on juge un PROGRAMME (predict) sur des transitions qu'aucune IA n'a vues, avec le meme juge que pour Qwen
    (analyse/juge_raisonneurs.py) : on ne peut pas bluffer.

    python analyse/paquet_raisonneurs.py [jeux, defaut : ls20 tu93 ft09 sb26]
    -> paquets_raisonneurs/T1_<alias>.md ... (a coller tel quel dans chaque IA), cles/<alias>.json (prive)
"""
import json
import os
import random
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DONNEES = os.path.join(RACINE, "resultats", "banc_synthese")
SORTIE = os.path.join(RACINE, "paquets_raisonneurs")
NOMS = {1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT", 5: "SPACE", 6: "CLICK", 7: "UNDO"}
HEX = "0123456789abcdef"
DIFF_MAX = 120                     # au-dela, on montre la zone changee en entier (avant / apres)

CONSIGNE = """# Unknown game study — test {n} ({alias})

You are studying an UNKNOWN grid game that nobody has described to you. Nothing about it is public: the colors and the
action names below are arbitrary codes. Your job is to learn how it works from evidence alone, the way a careful
scientist would, and to show HOW you do it.

## The data
- The board is a 64 x 64 grid. Each cell holds a value 0-15, written here as one character `0-9a-f` (16 colors, codes
  are arbitrary). `grid[r][c]`: row r from 0 (top) to 63, column c from 0 (left) to 63.
- Actions seen in this game: {actions}.{clic}
- Below: the board before the first transition, then {n_hist} recorded transitions of the SAME level, played at random.
  For each transition: the action, then every cell that changed (`(row,col) before>after`); a large change is shown as
  the changed area before and after. When a game over happens, the board is reset to a starting state (shown).
- Some cells may form a bar or counter that changes at almost every action (a timer or energy gauge).

## Your tasks (answer all five, in this order)
1. **Reasoning**: think step by step through the evidence and show your reasoning: what you notice first, which
   hypotheses you form, how you test them against the transitions, which ones you reject and why.
2. **The rules as a program**: write ONE Python code block defining
   `predict(grid, action, row=None, col=None)` -> the next grid. `grid` is a 64x64 numpy int array (values 0-15, the
   codes used here); `action` is one of {actions_liste}{clic_arg}; return a 64x64 array. It must encode the GENERAL rule
   of this level: it will be judged on transitions from OTHER board states that you have not seen (a lookup of the
   recorded boards scores zero). numpy is available as `np`. No file or network access.
3. **The goal**: what do you think the player must achieve to complete the level? Give your evidence and your
   confidence.
4. **Your method, for another model**: write the procedure you followed as a short checklist that a weaker model could
   apply to ANY unknown game of this kind (what to look at first, how to form and test hypotheses, how to notice that
   a rule is wrong, how to decide what to try next).
5. **When the problem changes**: if the next level of this game showed elements you have never seen, how would you
   adapt your model with as few actions as possible?

Please also say whether you executed code while answering (a code tool or interpreter), and which.

## Board before the first transition
```
{plateau}
```

## Recorded transitions
{transitions}
"""


def texte_grille(g):
    return "\n".join("".join(HEX[int(v)] for v in ligne) for ligne in g)


def zone(g, r0, r1, c0, c1):
    return "\n".join("%02d " % r + "".join(HEX[int(v)] for v in g[r, c0:c1 + 1]) for r in range(r0, r1 + 1))


def decrit_changement(a, b):
    """Les cases changees de a vers b : liste, ou zone avant/apres si elles sont nombreuses."""
    m = a != b
    n = int(m.sum())
    if n == 0:
        return "no cell changed"
    rr, cc = np.nonzero(m)
    if n <= DIFF_MAX:
        return "%d cells changed: %s" % (n, " ".join("(%d,%d) %s>%s" % (r, c, HEX[int(a[r, c])], HEX[int(b[r, c])])
                                                   for r, c in zip(rr, cc)))
    r0, r1, c0, c1 = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
    return ("%d cells changed, within rows %d-%d, cols %d-%d. Area before (row number, then cols %d..%d):\n```\n%s\n```\n"
            "Area after:\n```\n%s\n```" % (n, r0, r1, c0, c1, c0, c1, zone(a, r0, r1, c0, c1), zone(b, r0, r1, c0, c1)))


def paquet(jeu, n):
    d = np.load(os.path.join(DONNEES, jeu + "_n1.npz"))
    alea = random.Random("freud-arc-raisonneurs-" + jeu)
    pi = list(range(16))
    alea.shuffle(pi)
    pi = np.array(pi)                                   # couleur d'origine -> code montre
    alias = "T%d-%s" % (n, "".join(alea.choice("KMPQRVWXZ") for _ in range(4)))
    hist = [i for i in range(len(d["g0"])) if not d["retenue"][i]]
    vus = sorted({NOMS[int(d["action"][i][0])] for i in hist})
    lettres = list("ABCDEF")
    alea.shuffle(lettres)
    noms = {}
    for v in vus:
        if v != "CLICK":
            noms[v] = lettres.pop()
    if "CLICK" in vus:
        noms["CLICK"] = "CLICK"
    lignes, prec = [], None
    for k, i in enumerate(hist):
        g0, g1 = pi[d["g0"][i].astype(int)], pi[d["g1"][i].astype(int)]
        a, x, y = (int(v) for v in d["action"][i])
        if prec is not None and (g0 != prec).any():
            lignes.append("**(game over: the board was reset)** " + decrit_changement(prec, g0))
        nom = noms[NOMS[a]] + (" at (row %d, col %d)" % (y, x) if NOMS[a] == "CLICK" else "")
        lignes.append("**t%02d** action %s -> %s" % (k + 1, nom, decrit_changement(g0, g1)))
        prec = g1
    premier = pi[d["g0"][hist[0]].astype(int)]
    actions = ", ".join(sorted(v for v in noms.values() if v != "CLICK")) + (", CLICK" if "CLICK" in noms else "")
    texte = CONSIGNE.format(n=n, alias=alias, actions=actions,
                            clic=(" CLICK takes a cell: CLICK at (row, col)." if "CLICK" in noms else ""),
                            n_hist=len(hist), actions_liste=", ".join('"%s"' % v for v in sorted(noms.values())),
                            clic_arg=(" (for CLICK, row and col give the clicked cell)" if "CLICK" in noms else ""),
                            plateau=texte_grille(premier), transitions="\n\n".join(lignes))
    os.makedirs(os.path.join(SORTIE, "cles"), exist_ok=True)
    nom_fichier = "%s.md" % alias
    open(os.path.join(SORTIE, nom_fichier), "w", encoding="utf-8").write(texte)
    json.dump(dict(jeu=jeu, alias=alias, pi=pi.tolist(), actions=noms),
              open(os.path.join(SORTIE, "cles", alias + ".json"), "w", encoding="utf-8"), indent=1)
    return alias, len(texte)


def main():
    jeux = sys.argv[1:] or ["ls20", "tu93", "ft09", "sb26"]
    for n, jeu in enumerate(jeux, 1):
        alias, taille = paquet(jeu, n)
        print("%s : %s (%d caracteres)" % (jeu, alias, taille))


if __name__ == "__main__":
    main()
