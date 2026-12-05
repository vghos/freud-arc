# -*- coding: utf-8 -*-
"""LE JUGE DE L'ETUDE DES RAISONNEURS : la reponse d'une IA (texte colle dans un fichier) est jugee EXACTEMENT comme
Qwen au banc de synthese. Son predict, ecrit dans l'espace transforme (couleurs permutees, actions renommees), est
enveloppe par la transformation inverse, puis rejoue par check() dans notre REPL (bac a sable) sur les 40 transitions
d'historique et sur les 20 RETENUES qu'elle n'a jamais vues, cases de jauge ignorees.

    python analyse/juge_raisonneurs.py <alias, ex. T1-PWPV> <reponse.txt> [--ia NOM]
    python analyse/juge_raisonneurs.py --test        (verifie l'enveloppe et le juge, sans IA)
"""
import json
import os
import re
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_BAC_A_SABLE"] = "1"
from freud_arc.banc_synthese import _charge, _charge_repl, _execute, _juge      # noqa: E402
from freud_arc.repl.harnais import Travailleur                                    # noqa: E402

CLES = os.path.join(RACINE, "paquets_raisonneurs", "cles")
DONNEES = os.path.join(RACINE, "resultats", "banc_synthese")

ENVELOPPE = """import numpy as _np
_PI = _np.array(%(pi)r)
_INV = _np.argsort(_PI)
_ALIAS = %(alias)r
%(code)s
_predict_ia = predict
def predict(g, a, r=None, c=None):
    gg = _PI[_np.asarray(g, dtype=int)]
    out = _predict_ia(gg.copy(), _ALIAS.get(a, a), r, c)
    return _INV[_np.asarray(out, dtype=int)]
"""


def code_de(reponse):
    """Le dernier bloc Python qui definit predict."""
    blocs = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reponse, re.S)
    blocs = [b for b in blocs if "def predict" in b]
    return blocs[-1] if blocs else None


def juge(alias, code):
    cle = json.load(open(os.path.join(CLES, alias + ".json"), encoding="utf-8"))
    # epreuves d'adaptation (T5 et suivantes) : les donnees du niveau vise, nommees dans la cle
    histoire, retenues = _charge(os.path.join(RACINE, cle["donnees"]) if cle.get("donnees")
                                 else os.path.join(DONNEES, cle["jeu"] + "_n1.npz"))
    env = ENVELOPPE % dict(pi=cle["pi"], alias=cle["actions"], code=code)
    repl = Travailleur()
    try:
        _charge_repl(repl, histoire)
        s, err, tue = _execute(repl, env, echeance=120)
        if err:
            return dict(jeu=cle["jeu"], erreur=err[-400:])
        h = _juge(repl, histoire)
        # _juge recharge le REPL : on redefinit la fonction avant de juger les retenues
        _charge_repl(repl, retenues)
        _execute(repl, env, echeance=120)
        r = _juge(repl, retenues)
    finally:
        repl.tue()
    return dict(jeu=cle["jeu"], historique_exact=h[0], historique=h[1], retenues_exactes=r[0], retenues=r[1])


def qwen(jeu):
    """Ce que Qwen a fait sur le meme jeu (bancs A et B)."""
    out = {}
    for nom, f in (("A", "resultats_colab/banc_1/resultats_synthese.json"),
                   ("B", "resultats_colab/banc_b/resultats_synthese_b.json")):
        p = os.path.join(RACINE, f)
        if os.path.exists(p):
            for b in json.load(open(p, encoding="utf-8"))["resultats"]:
                if b.get("jeu") == jeu:
                    out[nom] = b.get("retenues_exactes")
    return out


def test():
    """L'enveloppe traduit bien couleurs et actions ; le juge rend les planchers connus pour l'identite."""
    echecs = []
    alias = sorted(f[:-5] for f in os.listdir(CLES))[0]
    cle = json.load(open(os.path.join(CLES, alias + ".json"), encoding="utf-8"))
    pi = np.array(cle["pi"])
    espace = {}
    vu = []
    code = ("def predict(grid, action, row=None, col=None):\n    vu.append(action)\n    g = grid.copy()\n"
            "    g[g == %d] = %d\n    return g\n" % (pi[5], pi[7]))
    exec(ENVELOPPE % dict(pi=cle["pi"], alias=cle["actions"], code=code), dict(espace, vu=vu))
    ns = dict(vu=vu)
    exec(ENVELOPPE % dict(pi=cle["pi"], alias=cle["actions"], code=code), ns)
    g = np.full((64, 64), 5)
    out = ns["predict"](g, "UP" if "UP" in cle["actions"] else "CLICK", 1, 2)
    if not (out == 7).all():
        echecs.append("couleurs : la case 5 devait devenir 7 dans l'espace d'origine")
    attendu = cle["actions"].get("UP", "CLICK")
    if vu[-1] != attendu:
        echecs.append("actions : %r recu au lieu de %r" % (vu[-1], attendu))
    ident = "```python\ndef predict(grid, action, row=None, col=None):\n    return grid.copy()\n```"
    for a in sorted(f[:-5] for f in os.listdir(CLES)):
        r = juge(a, code_de(ident))
        print("  identite %s (%s) : historique %s/%s, retenues %s/%s" % (
            a, r.get("jeu"), r.get("historique_exact"), r.get("historique"), r.get("retenues_exactes"), r.get("retenues")))
        if a.startswith("T2-") and (r.get("historique_exact"), r.get("retenues_exactes")) != (24, 11):
            echecs.append("tu93 : l'identite doit faire 24/40 et 11/20 (plancher du banc)")
    print("ECHECS : %s" % ("; ".join(echecs) if echecs else "aucun"))
    return 1 if echecs else 0


def main():
    if "--test" in sys.argv:
        return test()
    alias, fichier = sys.argv[1], sys.argv[2]
    ia = sys.argv[sys.argv.index("--ia") + 1] if "--ia" in sys.argv else os.path.basename(fichier)
    code = code_de(open(fichier, encoding="utf-8").read())
    if not code:
        print("%s %s : aucun bloc Python avec def predict" % (ia, alias))
        return 1
    r = juge(alias, code)
    r.update(ia=ia, alias=alias, qwen=qwen(r.get("jeu")))
    print(json.dumps(r, ensure_ascii=False))
    with open(os.path.join(RACINE, "paquets_raisonneurs", "resultats.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
