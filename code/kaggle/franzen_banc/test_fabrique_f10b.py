# -*- coding: utf-8 -*-
"""test_fabrique_f10b.py (1/11, relecture n23) : le fabricant du notebook de soumission F10 en configuration B.
    python kaggle/franzen_banc/test_fabrique_f10b.py
Verifie : (1) avec les parametres de F9 (24 / 26 / 124 / 0,97 / 116) la sortie est IDENTIQUE a la source sauf l'en-tete de la cellule 0 ; (2) avec ceux de B (26 / 28 / 134 / 0,985 / 108) exactement trois lignes
changent (plus l'en-tete) et valent ce qu'il faut ; (3) les cellules de code compilent ; (4) metadonnees et attendus ; (5) rien n'est ecrit dans le depot (sortie temporaire).
"""
import ast
import json
import os
import shutil
import sys
import tempfile

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import fabrique_f10b as F  # noqa: E402

ECHECS = []


def verifie(cond, msg):
    print(("  ok  " if cond else "  ECHEC ") + msg)
    if not cond:
        ECHECS.append(msg)


tmp = tempfile.mkdtemp()
src = json.load(open(os.path.join(F.F7, "notebook_f10", "freud-arc-franzen-f7-f10.ipynb"), encoding="utf-8"))
txt = lambda nb: ["".join(c["source"]) for c in nb["cells"]]

print("1. parametres de F9 : identique a la source sauf l'en-tete")
r = F.fabrique("f10", "essai9", 24, 26, 124, 0.97, 116, tmp)
nb = json.load(open(os.path.join(r["dossier"], r["slug"] + ".ipynb"), encoding="utf-8"))
a, b = txt(src), txt(nb)
verifie(len(a) == len(b) and r["cellules_changees"] == [0], "cellules changees : %s (attendu [0])" % r["cellules_changees"])
verifie(all(x == y for x, y in zip(a[1:], b[1:])) and b[0].endswith(a[0]), "toutes les autres cellules identiques ; la cellule 0 garde son texte")

print("2. parametres de B")
r = F.fabrique("f10", "essaib", 26, 28, 134, 0.985, 108, tmp)
nb = json.load(open(os.path.join(r["dossier"], r["slug"] + ".ipynb"), encoding="utf-8"))
b = txt(nb)
diff = [i for i in range(len(a)) if a[i] != b[i]]
verifie(len(diff) == len(r["cellules_changees"]) and 0 in diff and len(diff) == 4, "cellules changees %s (en-tete + 3 lignes)" % diff)
lignes_a = {l for t in a for l in t.splitlines()}
lignes_b = {l for t in b for l in t.splitlines()}
nouv, disp = sorted(lignes_b - lignes_a), sorted(lignes_a - lignes_b)
nouv = [l for l in nouv if not l.startswith("# VARIANTE n23") and l.strip()]
verifie(len(nouv) == 3 and len(disp) == 3, "trois lignes remplacees (%d nouvelles, %d disparues)" % (len(nouv), len(disp)))
txt_b = "\n".join(b)
verifie("416, 26, 3000000, 134, 28" in txt_b, "REAP : 26 places, 134 etats, 28 flux")
verifie("MEMFRAC=0.985)" in txt_b and "MEMFRAC=0.97)" not in txt_b, "fraction memoire 0,985")
verifie("(108+12)*1024," in txt_b and "(116+12)*1024," not in txt_b, "fenetre du harnais (108+12)*1024")
verifie("(116+12+8)*1024" in txt_b, "contexte du serveur inchange (116+12+8)*1024")
verifie("'FREUD_FACTEURS': 'DIFF=off,T=on,TOUR=off,LIT=off,BLANKFIX=on'" in txt_b, "facteurs de F10 inchanges")

print("3. compilation")
def compile_tout(nbk):
    n, mauvais = 0, []
    for i, c in enumerate(nbk["cells"]):
        t = "".join(c["source"])
        if c["cell_type"] != "code" or t.startswith("%%"):
            continue
        t2 = chr(10).join(l for l in t.splitlines() if not l.lstrip().startswith(("!", "%")))
        try:
            compile(t2, "cellule%d" % i, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            n += 1
        except SyntaxError as e:
            mauvais.append((i, e.msg, e.lineno))
    return n, mauvais


n_src, mauvais_src = compile_tout(src)
n_b, mauvais_b = compile_tout(nb)
verifie(n_b == n_src and mauvais_b == mauvais_src, "%d cellules de code compilent, comme la source (%d ; erreurs identiques : %s)" % (n_b, n_src, mauvais_b))

print("4. metadonnees et attendus")
meta = json.load(open(os.path.join(r["dossier"], "kernel-metadata.json"), encoding="utf-8"))
verifie(meta["id"] == "cakpovital/freud-arc-franzen-f7-essaib" and meta["code_file"] == "freud-arc-franzen-f7-essaib.ipynb" and meta["is_private"] is True, "metadonnees : %s" % meta["id"])
att = json.load(open(os.path.join(tmp, "attendus_essaib.json")))
verifie(att["bs"] == 26 and 2400000 <= att["capacite"] <= 2550000 and att["memoire"] == 2.5, "attendus : %s (capacite calculee %d)" % (att, r["capacite_calculee"]))
verifie(not os.path.exists(os.path.join(F.F7, "notebook_essaib")) and not os.path.exists(os.path.join(F.F7, "notebook_f10b")), "rien d'ecrit dans kaggle/franzen_f7")
shutil.rmtree(tmp, ignore_errors=True)
print()
print("TOUS LES TESTS PASSENT" if not ECHECS else "ECHECS : %d" % len(ECHECS))
sys.exit(1 if ECHECS else 0)
