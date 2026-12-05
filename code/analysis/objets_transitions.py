# -*- coding: utf-8 -*-
"""ARGON L1 et GPT L2-L3, TESTES SUR CPU (relecture n° 11, 20/10) : un modele du monde FACTORISE PAR OBJET est-il a
portee ? On regenere toutes les transitions de l74 (moteur local, gestes du journal), on les decoupe en objets
(composantes 4-connexes d'une couleur, fond exclu) et on mesure :
  A1a  combien d'objets change une action (Argon : « un sous-ensemble infime ») ;
  A1b  une TABLE « (action, sorte d'objet) -> effet », apprise en ligne sur le niveau, predit-elle la transition
       suivante (objet par objet, et la transition entiere) ? Et en tenant de cote les 30 % derniers (GPT L2) ;
  A1c  les contradictions : meme action, meme sorte d'objet, effets differents (le « residu » d'Argon) ;
  G7   les entites multicolores : des objets de couleurs differentes, adjacents, deplaces du meme vecteur.
Comparaison : l'apprenant general de E75 predisait 12 % des transitions (grille entiere) des niveaux bloquants.

    python analyse/objets_transitions.py [bras]
"""
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict, deque

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import numpy as np                                                      # noqa: E402
from rejoue_journal import arcade, joue as joue_geste                  # noqa: E402

BRAS = sys.argv[1] if len(sys.argv) > 1 else "l74"
ENTITES = len(sys.argv) > 2 and sys.argv[2] == "entites"     # 8-connexe, toutes couleurs hors fond : une entite


def transitions(jeu, arc):
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", BRAS, "journal")
    f = os.path.join(d, [x for x in os.listdir(d) if x.startswith(jeu + "-")][0])
    gestes = []
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "sortie" in x and "jetons_sortie" not in x:
            gestes += [list(g) for g in (x.get("gestes") or [])]
    from arcengine import GameAction
    env = arc.make(jeu)
    fd = env.reset()
    g0 = np.asarray(fd.frame[-1], dtype=np.int16)
    out = []
    for g in gestes:
        niv = int(fd.levels_completed or 0)
        try:
            fd = env.step(GameAction.RESET) if g[0] == "RESET" else joue_geste(env, g)
        except Exception:
            break
        g1 = np.asarray(fd.frame[-1], dtype=np.int16)
        if g[0] != "RESET" and int(fd.levels_completed or 0) == niv and fd.state.name != "GAME_OVER":
            out.append(dict(niveau=niv, action=g[0], x=g[1] if len(g) > 1 else None, y=g[2] if len(g) > 2 else None,
                            g0=g0, g1=g1))
        g0 = g1
    return out


def objets(g):
    fond = int(np.bincount(g.ravel()).argmax())
    h, w = g.shape
    vu = np.zeros_like(g, dtype=bool)
    res = []
    for r in range(h):
        for c in range(w):
            if vu[r, c] or g[r, c] == fond:
                continue
            col = int(g[r, c])
            cases = []
            q = deque([(r, c)])
            vu[r, c] = True
            voisins = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)) if ENTITES else                 ((1, 0), (-1, 0), (0, 1), (0, -1))
            while q:
                a, b = q.popleft()
                cases.append((a, b))
                for da, db in voisins:
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and not vu[x, y] and (g[x, y] == col if not ENTITES else g[x, y] != fond):
                        vu[x, y] = True
                        q.append((x, y))
            if ENTITES:
                col = tuple(sorted(Counter(int(g[a, b]) for a, b in cases).items()))
            r0 = min(a for a, _ in cases)
            c0 = min(b for _, b in cases)
            forme = frozenset((a - r0, b - c0, int(g[a, b])) for a, b in cases) if ENTITES else                 frozenset((a - r0, b - c0) for a, b in cases)
            res.append(dict(couleur=col, cases=frozenset(cases), haut=(r0, c0), forme=forme, taille=len(cases)))
    return res, fond


def effets(o0, o1):
    """Pour chaque objet d'avant : 'same', ('move', dr, dc), ('recolor', c), 'gone' ; et les nouveaux d'apres."""
    par_cases1 = {o["cases"]: o for o in o1}
    eff = {}
    restants1 = set(range(len(o1)))
    index1 = {id(o): i for i, o in enumerate(o1)}
    for i, o in enumerate(o0):
        p = par_cases1.get(o["cases"])
        if p is not None:
            restants1.discard(index1[id(p)])
            eff[i] = "same" if p["couleur"] == o["couleur"] else ("recolor", p["couleur"])
    # deplacements : meme couleur et meme forme, le plus proche
    for i, o in enumerate(o0):
        if i in eff:
            continue
        best, bd = None, None
        for j in restants1:
            p = o1[j]
            if p["couleur"] == o["couleur"] and p["forme"] == o["forme"]:
                d = abs(p["haut"][0] - o["haut"][0]) + abs(p["haut"][1] - o["haut"][1])
                if bd is None or d < bd:
                    best, bd = j, d
        if best is not None:
            restants1.discard(best)
            p = o1[best]
            eff[i] = ("move", p["haut"][0] - o["haut"][0], p["haut"][1] - o["haut"][1])
        else:
            eff[i] = "gone"
    nouveaux = [o1[j] for j in restants1]
    return eff, nouveaux


def sorte(o):
    return (o["couleur"], o["forme"]) if o["taille"] <= 400 else (o["couleur"], "grand")


def cle_action(t, o0, o):
    if t["action"] == "ACTION6":
        cible = None
        for p in o0:
            if (t["y"], t["x"]) in p["cases"]:
                cible = p
                break
        rel = "self" if cible is o else "other"
        return ("CLICK", sorte(cible) if cible is not None else "fond", rel, sorte(o))
    return (t["action"], sorte(o))


def main():
    arc = arcade()
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", BRAS, "journal")
    jeux = sorted(set(f.split("-")[0] for f in os.listdir(d) if f.endswith(".jsonl")))
    changes_n, part, multi, n_tr = [], [], 0, 0
    exact_t, objets_ok, objets_tot, chg_ok, chg_tot = 0, 0, 0, 0, 0
    niveaux_contra, niveaux_tot, contra_n = 0, 0, []
    hold_exact_niv, hold_acc = [], []
    par_jeu = {}
    erreurs = Counter()
    for jeu in jeux:
        tr = transitions(jeu, arc)
        par_niveau = defaultdict(list)
        for t in tr:
            par_niveau[t["niveau"]].append(t)
        je, jn = 0, 0
        for niv, lst in par_niveau.items():
            table = defaultdict(Counter)
            vus = defaultdict(set)
            preds = []
            for t in lst:
                o0, _ = objets(t["g0"])
                o1, _ = objets(t["g1"])
                eff, nouveaux = effets(o0, o1)
                n_tr += 1
                n_chg = sum(1 for e in eff.values() if e != "same") + len(nouveaux)
                changes_n.append(n_chg)
                part.append(n_chg / max(1, len(o0)))
                # G7 : objets deplaces du meme vecteur, de couleurs differentes, adjacents
                mv = defaultdict(list)
                for i, e in eff.items():
                    if isinstance(e, tuple) and e[0] == "move":
                        mv[(e[1], e[2])].append(o0[i])
                for vec, os_ in mv.items():
                    if len(set(o["couleur"] for o in os_)) >= 2:
                        cases = [o["cases"] for o in os_]
                        adj = any(any((a + da, b + db) in cases[j] for a, b in cases[i] for da in (-1, 0, 1)
                                      for db in (-1, 0, 1)) for i in range(len(cases)) for j in range(len(cases)) if i != j)
                        if adj:
                            multi += 1
                            break
                # A1b : prediction en ligne par la table apprise sur ce niveau
                tout_ok = not nouveaux
                for i, o in enumerate(o0):
                    k = cle_action(t, o0, o)
                    p = table[k].most_common(1)[0][0] if table[k] else "same"
                    ok = p == eff[i]
                    objets_tot += 1
                    objets_ok += ok
                    if eff[i] != "same":
                        chg_tot += 1
                        chg_ok += ok
                    if not ok:
                        tout_ok = False
                        erreurs[("bloque" if (isinstance(p, tuple) and p[0] == "move" and eff[i] == "same") else
                                 "deplacement inattendu" if (p == "same" and isinstance(eff[i], tuple) and eff[i][0] == "move")
                                 else "autre vecteur" if (isinstance(p, tuple) and isinstance(eff[i], tuple) and p[0] == eff[i][0] == "move")
                                 else "jamais vu" if not table[k] else "autre")] += 1
                exact_t += tout_ok
                je += tout_ok
                jn += 1
                preds.append(tout_ok)
                for i, o in enumerate(o0):
                    k = cle_action(t, o0, o)
                    table[k][eff[i]] += 1
                    vus[k].add(eff[i])
            # A1c : contradictions sur ce niveau
            niveaux_tot += 1
            nc = sum(1 for k, s in vus.items() if len(s) >= 2)
            contra_n.append(nc)
            niveaux_contra += nc > 0
            # GPT L2 : les 30 % derniers, tenus de cote (la table est alors celle des 70 % premiers ; en ligne, la
            # table continue d'apprendre : on prend la prediction en ligne, qui est l'optimum de ce que sait la table)
            if len(lst) >= 6:
                k0 = int(len(lst) * 0.7)
                hold = preds[k0:]
                hold_acc.append(sum(hold) / len(hold))
                hold_exact_niv.append(all(hold))
        par_jeu[jeu] = (je, jn)
        print("%-5s %4d transitions ; transitions predites exactement (objets) : %3.0f %%" % (
            jeu, jn, 100.0 * je / max(1, jn)), flush=True)
    print()
    print("A1a  objets changes par action : mediane %.0f, 75e centile %.0f ; part des objets du plateau : mediane %.1f %% ;"
          " actions qui changent 3 objets ou moins : %.0f %%" % (
              st.median(changes_n), sorted(changes_n)[int(len(changes_n) * 0.75)], 100 * st.median(part),
              100.0 * sum(1 for n in changes_n if n <= 3) / len(changes_n)))
    print("A1b  table (action, sorte d'objet) -> effet, apprise en ligne sur le niveau : %d transitions ; exactes (tous les "
          "objets, aucun nouveau) %.1f %% ; objets bien predits %.1f %% ; parmi les objets QUI CHANGENT : %.1f %%" % (
              n_tr, 100.0 * exact_t / n_tr, 100.0 * objets_ok / objets_tot, 100.0 * chg_ok / max(1, chg_tot)))
    print("     erreurs : %s" % ", ".join("%s %d" % kv for kv in erreurs.most_common()))
    print("     30 %% derniers de chaque niveau (>= 6 transitions, %d niveaux) : exactes %.1f %% en moyenne ; niveaux ou "
          "TOUTES sont exactes : %.0f %%" % (len(hold_acc), 100 * st.mean(hold_acc), 100.0 * sum(hold_exact_niv) / len(hold_exact_niv)))
    print("A1c  niveaux avec au moins une contradiction (meme action, meme sorte, effets differents) : %d / %d (%.0f %%) ;"
          " contradictions par niveau : mediane %.0f, max %d" % (
              niveaux_contra, niveaux_tot, 100.0 * niveaux_contra / niveaux_tot, st.median(contra_n), max(contra_n)))
    print("G7   transitions ou des objets de couleurs differentes, adjacents, bougent ensemble : %d / %d (%.1f %%)" % (
        multi, n_tr, 100.0 * multi / n_tr))


if __name__ == "__main__":
    main()
