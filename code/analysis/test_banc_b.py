# -*- coding: utf-8 -*-
"""ESSAI A BLANC DU BANC B (cellule Colab « 8. BANC B », sans modele) : le RaisonneurB de la cellule, greffe sur un
modele simule, sur de vrais niveaux enregistres.
  - la consigne recoit la phrase du budget UNE fois (et pas a chaque appel) ;
  - un modele qui explore sans fin recoit le rappel avant son 4e appel (« 5 calls left »), et un seul ;
  - un modele qui ecrit predict des le 1er appel ne recoit aucun rappel ;
  - predict_ecrit / rappel sont justes, et le juge note le predict ecrit apres le rappel (identite = plancher).

    python analyse/test_banc_b.py [jeux...]
"""
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "kaggle", "colab"))
from freud_arc.banc_synthese import banc_jeu                     # noqa: E402
import genere as colab                                            # noqa: E402

DONNEES = os.path.join(RACINE, "resultats", "banc_synthese")
IDENTITE = "def predict(g, a, r, c):\n    return g.copy()\nprint(check(predict)[:2])\n"


class Simule(object):
    """Explore (print(len(H))) tant qu'on ne lui demande rien ; ecrit l'identite apres un rappel, ou d'emblee."""
    def __init__(self, d_emblee=False):
        self.d_emblee, self.vus = d_emblee, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append(json.loads(json.dumps(messages)))
        n = sum(1 for m in messages if m.get("role") == "assistant")
        rappel = messages[-1].get("role") == "user" and "calls left" in messages[-1]["content"]
        code = IDENTITE if (rappel or (self.d_emblee and n == 0)) else "print(len(H))"
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}])

    def bilan(self):
        return dict(appels=len(self.vus), echecs=0)


# la classe de la cellule, telle qu'elle part dans le notebook, greffee sur le modele simule
src = colab.BANC_B
espace = {"Raisonneur": Simule}
exec(src[src.index("BUDGET_B = ("):src.index("def un_b(f):")], espace)
RaisonneurB, BUDGET_B = espace["RaisonneurB"], espace["BUDGET_B"]

jeux = sys.argv[1:] or ["ls20", "ft09"]
echecs = []
for jeu in jeux:
    chemin = os.path.join(DONNEES, jeu + "_n1.npz")
    r = RaisonneurB()
    b = banc_jeu(chemin, r, appels_max=8)
    systemes = [v[0]["content"] for v in r.vus]
    rappels = [m["content"] for v in r.vus[-1:] for m in v if m.get("role") == "user" and "calls left" in m["content"]]
    quatrieme = r.vus[3][-1] if len(r.vus) > 3 else {}
    p = RaisonneurB(d_emblee=True)
    b2 = banc_jeu(chemin, p, appels_max=8)
    plancher = banc_jeu(chemin, RaisonneurB(d_emblee=True), appels_max=1)["retenues_exactes"]
    print("%s : %d appels, rappel %s, predict %s, retenues %d/20 | d'emblee : rappel %s, predict %s, retenues %d/20" % (
        jeu, b["appels"], r.rappel, r.ecrit, b["retenues_exactes"], p.rappel, p.ecrit, b2["retenues_exactes"]))
    if not all(s.count(BUDGET_B.strip()) == 1 for s in systemes):
        echecs.append(jeu + " : la phrase du budget doit figurer une fois dans la consigne, a chaque appel")
    if not (r.rappel and r.ecrit and len(rappels) == 1 and quatrieme.get("role") == "user"
            and quatrieme["content"].startswith("5 calls left")):
        echecs.append(jeu + " : le rappel doit arriver une fois, juste avant le 4e appel (%r)" % quatrieme)
    if p.rappel or not p.ecrit:
        echecs.append(jeu + " : pas de rappel si predict est ecrit des le 1er appel")
    if not (b["retenues_exactes"] == b2["retenues_exactes"] == plancher):
        echecs.append(jeu + " : le predict ecrit apres le rappel doit etre juge comme l'identite")
print("ECHECS : %s" % ("; ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
