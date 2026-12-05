# -*- coding: utf-8 -*-
"""
BANC DES MODELES — QUI SAIT ECRIRE (ET REPARER) UN MODELE DU MONDE ?

POURQUOI (relectures externes du 12/10/2026) : l'agent v3 repose sur une competence
precise du raisonneur : a partir de transitions observees, ecrire une fonction Python
`predict(grid, action, x, y)` qui predit l'image suivante, puis la REPARER quand on lui
montre ses erreurs. « Ne choisissez pas le modele, mesurez-le » (Kimi) : chaque
candidat est juge ici sur les memes traces des jeux de DEVELOPPEMENT.

LA TACHE, PAR JEU
  - 70 % premiers pas = l'experience montree ; 30 % derniers = la validation, jamais montree ;
  - l'invite donne l'image de depart en entier, puis chaque transition montree sous forme
    de cases changees (ligne, colonne, avant -> apres) ;
  - le modele ecrit `predict` ; on l'execute dans un sous-processus (echeance) sur la
    validation : image exacte, et F1 des cases changees ;
  - REPARATION : on lui rend son code et trois echecs (cases attendues contre predites),
    il corrige, on remesure.

LE TEMOIN : la fonction identite (« rien ne change »). Sur ls20, presque chaque pas
change la jauge : l'identite y echoue ; sur ft09, la plupart des clics ne changent rien :
l'identite y reussit souvent. Un modele ne vaut que ce qu'il apporte AU-DELA d'elle.

    python -m freud_arc.banc_modeles --traces kaggle/traces --essai-identite   (controle local)
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HEX = "0123456789abcdef"
PART_MONTREE = 0.7
TRANSITIONS_MAX = 20       # transitions montrees au plus (les plus informatives : celles qui changent)
CASES_MAX = 40             # cases changees listees par transition

CONSIGNE = """You are reverse-engineering an unknown turn-based puzzle game played on a grid.
The grid is 64x64; each cell holds a color 0-15 (shown below as one hex digit per cell, rows top to bottom).
Actions: ACTION1-ACTION4 are often moves (up, down, left, right) but check it; ACTION5 is a game-specific
action; ACTION6 is a click at column x, row y; ACTION7 is undo.

Below: the starting grid, then observed transitions (action, then every cell that changed: row, col, before->after).
Some cells may be an interface (a counter or energy bar) that changes at every action.

Write a Python function

    def predict(grid, action, x=None, y=None):
        ...
        return new_grid

where grid is a list of 64 lists of 64 ints, action is a string like "ACTION3", and the result is the
predicted next grid (same format). Infer GENERAL rules (objects, movement, collisions, counters, effects of clicks)
that explain the observations; do not hard-code the observed steps. If an action's effect is unknown,
return the grid unchanged except for rules you are confident about. You may use numpy.
Answer with exactly one ```python code block containing predict and any helpers."""


def lit(trace_txt):
    return [[int(c, 16) for c in ligne] for ligne in trace_txt]


def changements(g0, g1):
    out = []
    for r, (a, b) in enumerate(zip(g0, g1)):
        for c, (u, v) in enumerate(zip(a, b)):
            if u != v:
                out.append((r, c, int(u, 16) if isinstance(u, str) else u, int(v, 16) if isinstance(v, str) else v))
    return out


def decoupe(trace):
    n = len(trace["pas"])
    k = max(1, int(round(PART_MONTREE * n)))
    return trace["pas"][:k], trace["pas"][k:]


def geste(p):
    return p["action"] + ("(x=%d, y=%d)" % (p["x"], p["y"]) if p["action"] == "ACTION6" and p["x"] is not None else "")


def invite(trace):
    montres, _ = decoupe(trace)
    im = trace["images"]
    choisis = [p for p in montres if im[p["i0"]] != im[p["i1"]]]
    sans_effet = [p for p in montres if im[p["i0"]] == im[p["i1"]]]
    choisis = choisis[:TRANSITIONS_MAX - min(3, len(sans_effet))] + sans_effet[:3]
    choisis.sort(key=lambda p: p["i0"])
    lignes = [CONSIGNE, "", "Available actions in this game: " + ", ".join(trace["actions_disponibles"]), "",
              "STARTING GRID (step 0):"]
    lignes += im[montres[0]["i0"]] if montres else im[0]
    lignes.append("")
    lignes.append("OBSERVED TRANSITIONS (from the state reached by the previous steps; some steps omitted):")
    for p in choisis:
        ch = changements(im[p["i0"]], im[p["i1"]])
        txt = "; ".join("(%d,%d) %s->%s" % (r, c, HEX[a], HEX[b]) for r, c, a, b in ch[:CASES_MAX])
        extra = " (+%d more cells)" % (len(ch) - CASES_MAX) if len(ch) > CASES_MAX else ""
        evt = ""
        if p["niveau1"] > p["niveau0"]:
            evt = " [LEVEL COMPLETED: the board was replaced]"
        elif p["etat1"] == "GAME_OVER":
            evt = " [GAME OVER]"
        lignes.append("step %d: %s -> %s%s%s" % (p["i0"], geste(p), txt if ch else "nothing changed", extra, evt))
    return chr(10).join(lignes)


def extrait_code(texte):
    if not texte:
        return None
    blocs = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", texte, flags=re.S)
    if blocs:
        return max(blocs, key=len)
    return texte if "def predict" in texte else None


EVALUATEUR = r'''
import json, sys, traceback
espace = {}
try:
    exec(open(sys.argv[1], encoding="utf-8").read(), espace)
    predict = espace["predict"]
except Exception as e:
    print(json.dumps({"erreur_code": repr(e)[:300]})); sys.exit(0)
cas = json.load(open(sys.argv[2], encoding="utf-8"))
res = []
for c in cas:
    try:
        out = predict([list(r) for r in c["g0"]], c["action"], c["x"], c["y"])
        out = [[int(v) for v in r] for r in out]
        res.append(out)
    except Exception as e:
        res.append({"erreur": repr(e)[:200]})
print(json.dumps({"sorties": res}))
'''


def evalue(code, trace, quels="validation", echeance=60):
    """Execute `predict` sur les pas demandes ; rend un dict de mesures."""
    montres, valides = decoupe(trace)
    pas = valides if quels == "validation" else montres
    im = trace["images"]
    cas = [dict(g0=lit(im[p["i0"]]), g1=lit(im[p["i1"]]), action=p["action"], x=p["x"], y=p["y"])
           for p in pas if p["niveau1"] == p["niveau0"]]
    if not cas:
        return dict(n=0)
    with tempfile.TemporaryDirectory() as d:
        f_code, f_cas = os.path.join(d, "modele.py"), os.path.join(d, "cas.json")
        open(f_code, "w", encoding="utf-8").write(code or "def predict(grid, action, x=None, y=None):\n    return grid\n")
        json.dump([{k: v for k, v in c.items() if k != "g1"} for c in cas], open(f_cas, "w", encoding="utf-8"))
        f_eval = os.path.join(d, "evalue.py")
        open(f_eval, "w", encoding="utf-8").write(EVALUATEUR)
        try:
            r = subprocess.run([sys.executable, f_eval, f_code, f_cas], capture_output=True, text=True, timeout=echeance)
            sortie = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {"erreur_code": r.stderr[-300:]}
        except subprocess.TimeoutExpired:
            sortie = {"erreur_code": "echeance depassee"}
        except Exception as e:
            sortie = {"erreur_code": repr(e)[:300]}
    if "erreur_code" in sortie:
        return dict(n=len(cas), erreur=sortie["erreur_code"], exact=0.0, f1=0.0)
    exacts, f1s, echecs = [], [], []
    for c, out in zip(cas, sortie["sorties"]):
        if isinstance(out, dict) or len(out) != len(c["g1"]) or any(len(a) != len(b) for a, b in zip(out, c["g1"])):
            exacts.append(0.0); f1s.append(0.0); echecs.append((c, None)); continue
        vrai = {(r, cc, v) for r, row in enumerate(c["g1"]) for cc, v in enumerate(row) if c["g0"][r][cc] != v}
        pred = {(r, cc, v) for r, row in enumerate(out) for cc, v in enumerate(row) if c["g0"][r][cc] != v}
        exact = float(out == c["g1"])
        if not vrai and not pred:
            f1 = 1.0
        else:
            tp = len(vrai & pred)
            f1 = 2.0 * tp / max(len(vrai) + len(pred), 1)
        exacts.append(exact); f1s.append(f1)
        if exact < 1.0:
            echecs.append((c, out))
    return dict(n=len(cas), exact=sum(exacts) / len(cas), f1=sum(f1s) / len(cas), echecs=echecs[:3])


def invite_reparation(trace, code, mesure_montree):
    """Le code et trois echecs sur l'experience MONTREE (jamais sur la validation)."""
    morceaux = [invite(trace), "", "YOUR CURRENT CODE:", "```python", code or "", "```", "",
                "It fails on these observed transitions (expected vs your prediction, changed cells only):"]
    for c, out in mesure_montree.get("echecs", []):
        vrai = changements(c["g0"], c["g1"])
        pred = changements(c["g0"], out) if out is not None else []
        morceaux.append("- %s: expected %s ; you predicted %s" % (
            c["action"] + ("(x=%s, y=%s)" % (c["x"], c["y"]) if c["action"] == "ACTION6" else ""),
            "; ".join("(%d,%d) %s->%s" % (r, cc, HEX[a], HEX[b]) for r, cc, a, b in vrai[:CASES_MAX]) or "no change",
            ("; ".join("(%d,%d) %s->%s" % (r, cc, HEX[a], HEX[b]) for r, cc, a, b in pred[:CASES_MAX]) or "no change")
            if out is not None else "an error or a malformed grid"))
    if "erreur" in mesure_montree:
        morceaux.append("- your code raised: " + mesure_montree["erreur"])
    morceaux.append("")
    morceaux.append("Fix the rules (not the specific cases) and answer with one complete ```python block.")
    return chr(10).join(morceaux)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=os.path.join("kaggle", "traces"))
    ap.add_argument("--essai-identite", action="store_true")
    a = ap.parse_args()
    for f in sorted(glob.glob(os.path.join(a.traces, "*.json"))):
        t = json.load(open(f, encoding="utf-8"))
        m = evalue(None, t)
        print("%-14s identite : exact %.2f, F1 %.2f sur %d pas de validation ; invite %d caracteres"
              % (t["jeu"], m.get("exact", 0), m.get("f1", 0), m.get("n", 0), len(invite(t))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
