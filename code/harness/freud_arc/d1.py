# -*- coding: utf-8 -*-
"""TEST PREALABLE DU LEVIER D1 (relecture n° 9, Sonnet) : la partie qui tourne sur Kaggle, avec le serveur du modele.
Voir analyse/d1_faisabilite.py (preparation des donnees, critere, garde-fous).

    python -m freud_arc.d1 --serveur http://127.0.0.1:8000/v1 --sortie /kaggle/working/d1.json
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

DONNEES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "donnees", "d1_transitions.json")
GARDEES = 2


def invite(niv, cachees=GARDEES):
    """cachees : les dernieres transitions que l'invite ne montre pas (D1 : 2, pour la verification ; en jeu, v5.3 : 0)."""
    vues = niv["resumes"][:len(niv["resumes"]) - cachees]
    return ("You are studying an unknown grid game (64x64 grid, 16 colors written as hex digits 0-f). Here is the board "
            "at the start of the level, one row per line:\n" + "\n".join(niv["depart"]) + "\n\nThe player then took these "
            "actions; for each, what changed (object by object):\n" + "\n".join(vues) + "\n\nWrite a WORLD MODEL of this "
            "level as two Python functions:\n"
            "def abstract(grid):  # grid: numpy array 64x64 of ints 0-15 -> a SMALL hashable state (a tuple of ints)\n"
            "    ...              # capturing exactly what the actions change (positions, lengths, colors...)\n"
            "def step(state, action, row, col):  # action in UP, DOWN, LEFT, RIGHT, SPACE, CLICK, UNDO; row/col for CLICK\n"
            "    ...              # -> the next state\n"
            "They will be checked on ALL transitions of this level (including ones not shown): step(abstract(before), "
            "action, row, col) must equal abstract(after), and abstract must see every real change. Use only numpy. "
            "Answer with one ```python code block and nothing else.")


VERIFICATEUR = r'''
import json, sys
import numpy as np
code = open(sys.argv[1], encoding="utf-8").read()
niv = json.load(open(sys.argv[2], encoding="utf-8"))
HEX = "0123456789abcdef"
def g(t):
    return np.array([[HEX.index(ch) for ch in ligne] for ligne in t], dtype=np.int16)
espace = {"np": np}
exec(compile(code, "<modele>", "exec"), espace)
abstract, step = espace["abstract"], espace["step"]
exactes = vues_ok = changes = 0
tr = niv["transitions"]
for t in tr:
    g0, g1 = g(t["g0"]), g(t["g1"])
    s0, s1 = abstract(g0), abstract(g1)
    if (g0 != g1).sum() > 2:          # un vrai changement (au-dela d'un compteur)
        changes += 1
        vues_ok += s0 != s1
    exactes += step(s0, t["action"], t["row"], t["col"]) == s1
gardees = sum(step(abstract(g(t["g0"])), t["action"], t["row"], t["col"]) == abstract(g(t["g1"])) for t in tr[-2:])
print(json.dumps(dict(exactes=exactes, total=len(tr), gardees=int(gardees), voit=vues_ok, changes=changes)))
'''


def verifie_code(code, niv, delai=20):
    """Execute le modele propose dans un processus a part (delai) ; rend le bilan, ou None si erreur."""
    d = tempfile.mkdtemp(prefix="d1_")
    fc, fn, fv = os.path.join(d, "m.py"), os.path.join(d, "n.json"), os.path.join(d, "v.py")
    open(fc, "w", encoding="utf-8").write(code)
    json.dump(niv, open(fn, "w", encoding="utf-8"))
    open(fv, "w", encoding="utf-8").write(VERIFICATEUR)
    try:
        r = subprocess.run([sys.executable, "-I", fv, fc, fn], capture_output=True, text=True, timeout=delai)
        b = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    b["exact"] = b["exactes"] == b["total"]
    b["non_trivial"] = b["changes"] > 0 and b["voit"] >= 0.8 * b["changes"]
    b["valide"] = b["exact"] and b["non_trivial"]
    return b


def message_retour(r, delai):
    """Le retour d'une correction (D1 v2, 27/10 ; en jeu, v5.3) : r = le detail des erreurs sur les transitions montrees
    (erreur, vues, exactes, types, plantages, fausses, invisibles), None si le modele n'a pas fini dans le delai."""
    fin = ("Fix the world model. Again: step(abstract(before), action, row, col) must equal abstract(after) on EVERY "
           "transition of this level (including ones not shown), and abstract must see every real change. Use only "
           "numpy. Answer with one ```python code block and nothing else.")
    if r is None:
        return ("Your world model did not finish within %d s on the transitions shown above (too slow, or a loop that "
                "never ends).\n\n" % delai) + fin
    if r["erreur"]:
        return "Your code failed before checking anything:\n" + r["erreur"].strip() + "\n\n" + fin
    lignes = ["Your world model was checked on the %d transitions shown above: step was exact on %d of them."
              % (r["vues"], r["exactes"])]
    if r["types"]:
        lignes.append("abstract returned a %s: it must return a small hashable tuple of plain ints." % r["types"])
    lignes += ["- " + x for x in r["plantages"][:2] + r["fausses"][:4]]
    if len(r["fausses"]) > 4:
        lignes.append("- ... and %d more wrong transitions" % (len(r["fausses"]) - 4))
    lignes += ["- " + x for x in r["invisibles"][:3]]
    if not (r["types"] or r["plantages"] or r["fausses"] or r["invisibles"]):
        lignes.append("So it fits every transition shown, but it is wrong on (or blind to a change in) at least one "
                      "transition NOT shown: make it general (no hard-coded positions, counts or step numbers).")
    return "\n".join(lignes) + "\n\n" + fin


def code_de(texte):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", texte or "", re.S)
    return m[-1] if m else None


def demande(serveur, niv, n, pensee, max_jetons):
    corps = {"model": "freud", "messages": [{"role": "user", "content": invite(niv)}], "n": n, "temperature": 0.8,
             "top_p": 0.95, "max_tokens": max_jetons,
             "chat_template_kwargs": {"enable_thinking": bool(pensee)}}
    req = urllib.request.Request(serveur.rstrip("/") + "/chat/completions", data=json.dumps(corps).encode(),
                                 headers={"Content-Type": "application/json"})
    rep = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return [c["message"].get("content") or "" for c in rep["choices"]]


def run(serveur, sortie, n=8):
    niveaux = json.load(open(DONNEES, encoding="utf-8"))
    res = []
    # 19/10 : le premier passage butait sur la limite (2 500 / 6 000 jetons : 194 reponses sur 227 coupees avant la fin
    # du bloc de code) ; limites relevees, et les textes bruts sont gardes pour le diagnostic
    for pensee, max_jetons, n_tirages in ((False, 8000, n), (True, 16000, 6)):
        for niv in niveaux:
            t0 = time.time()
            try:
                textes = demande(serveur, niv, n_tirages, pensee, max_jetons)
            except Exception as e:
                res.append(dict(jeu=niv["jeu"], niveau=niv["niveau"], pensee=pensee, erreur=repr(e)[:200]))
                continue
            bilans = [verifie_code(code_de(t), niv) if code_de(t) else None for t in textes]
            valides = sum(1 for b in bilans if b and b["valide"])
            res.append(dict(jeu=niv["jeu"], niveau=niv["niveau"], pensee=pensee, valides=valides, tirages=len(textes),
                            meilleur=max([b["exactes"] / max(1, b["total"]) for b in bilans if b] or [0]),
                            secondes=round(time.time() - t0, 1), bilans=bilans,
                            textes=[(t or "")[-6000:] for t in textes]))
            print("%s n%d pensee=%s : %d/%d valides, meilleur %.0f %%" % (
                niv["jeu"], niv["niveau"] + 1, pensee, valides, len(textes), 100 * res[-1]["meilleur"]), flush=True)
            json.dump(res, open(sortie, "w"), indent=1)
    for pensee in (False, True):
        r = [x for x in res if x.get("pensee") == pensee and "valides" in x]
        k = sum(1 for x in r if x["valides"] > 0)
        print("pensee=%s : %d niveaux sur %d ont au moins un modele exact et non trivial (%.0f %% ; seuil 25 %%)" % (
            pensee, k, len(r), 100.0 * k / max(1, len(r))))


if __name__ == "__main__":
    a = sys.argv
    run(a[a.index("--serveur") + 1], a[a.index("--sortie") + 1])
