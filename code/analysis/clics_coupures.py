# -*- coding: utf-8 -*-
"""Argon A4d (classes d'equivalence de clics) et GPT L6 (contrat d'execution : couper sur divergence, pas sur « aucun
effet visible »), mesures sur l74.
  A4d : un clic est REDONDANT si, plus tot sur le niveau, un clic sur la meme SORTE d'objet (couleur, forme) a produit le
        meme type d'effet (rien / se recolore / bouge / autre). Combien d'actions ces repetitions coutent-elles ?
  G6  : sequences coupees par « no visible effect » ; l'appel suivant rejoue-t-il la suite coupee (la coupe a coute un
        appel) ou fait-il autre chose (la coupe a evite des actions inutiles) ?"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter, defaultdict
from objets_transitions import transitions, objets, effets, sorte
from rejoue_journal import arcade
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
arc = arcade()
tot, red, par_jeu = 0, 0, Counter()
for f in sorted(os.listdir(D)):
    jeu = f.split("-")[0]
    vus = defaultdict(set)
    for t in transitions(jeu, arc):
        if t["action"] != "ACTION6":
            continue
        o0, _ = objets(t["g0"]); o1, _ = objets(t["g1"])
        cible = next((o for o in o0 if (t["y"], t["x"]) in o["cases"]), None)
        cl = sorte(cible) if cible is not None else "fond"
        eff, nouv = effets(o0, o1)
        types = frozenset((e if isinstance(e, str) else e[0]) for e in eff.values() if e != "same") | (
            frozenset(["new"]) if nouv else frozenset())
        sig = types if types else frozenset(["rien"])
        tot += 1
        if sig in vus[(t["niveau"], cl)]:
            red += 1; par_jeu[jeu] += 1
        vus[(t["niveau"], cl)].add(sig)
print("A4d : %d clics dans l74 ; %d (%.0f %%) repetent sur la meme sorte d'objet un effet deja observe au niveau" % (
    tot, red, 100.0 * red / max(1, tot)))
print("      jeux les plus touches : %s" % par_jeu.most_common(6))
# G6
coupes, rejoue, autre, restes = 0, 0, 0, []
for f in sorted(os.listdir(D)):
    lignes = [json.loads(l) for l in open(os.path.join(D, f), encoding="utf-8")]
    sorties = [x for x in lignes if "sortie" in x and "jetons_sortie" not in x]
    for i, x in enumerate(sorties):
        s = x.get("sortie") or ""
        if "had no visible effect;" in s and "actions not played" in s:
            coupes += 1
            import re
            m = re.search(r"no visible effect; (\d+) actions not played", s)
            restes.append(int(m.group(1)) if m else 0)
            g = [tuple(v) for v in (x.get("gestes") or [])]
            suite = [tuple(v) for v in (sorties[i + 1].get("gestes") or [])] if i + 1 < len(sorties) else []
            # la suite coupee : on ne la connait pas (non jouee) ; proxy : l'appel suivant rejoue-t-il le DERNIER geste
            # joue (le meme geste, sans effet) ? ou repart-il sur autre chose ?
            if suite and g and suite[0] == g[-1]:
                rejoue += 1
            else:
                autre += 1
print("G6  : %d sequences coupees sur « aucun effet visible » (%d actions non jouees en tout, mediane %d) ; l'appel suivant "
      "recommence par le geste sans effet : %d ; part sur autre chose : %d" % (
          coupes, sum(restes), sorted(restes)[len(restes) // 2] if restes else 0, rejoue, autre))
