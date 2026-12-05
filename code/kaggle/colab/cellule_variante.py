# -*- coding: utf-8 -*-
"""UNE VARIANTE DE BRAS SUR COLAB, EN UNE CELLULE A COLLER dans une session ou le modele est deja charge (15/10,
« iterer sans relache » : pas de rechargement de 25 min par essai). La cellule installe le jeu de code demande a la
place du code courant, lance le bras (reglages de v58b + ajouts), publie, et libere la machine si --fin.

    python kaggle/colab/cellule_variante.py --nom v60 --code cakpovital/freud-arc-code-h3 \
        --reglages FREUD_SANS_ETAT=1,FREUD_FONCTIONS=1,FREUD_NOUVEAU=1,FREUD_SURPRISE=1 [--fin]
    -> imprime la cellule (et l'ecrit dans kaggle/colab/cellules/<nom>.py)
"""
import argparse
import os

ICI = os.path.dirname(os.path.abspath(__file__))

MODELE = """# BRAS %(nom)s (%(note)s) dans CETTE session, sans recharger le modele : code %(code)s, reglages de v58b + %(ajouts)s
import subprocess, shutil, os, glob
subprocess.run(['pkill', '-f', 'passerelle.py'])
dest = '/content/kaggle/input/datasets/%(code)s'
shutil.rmtree(dest, ignore_errors=True)
os.makedirs(dest, exist_ok=True)
r = subprocess.run(['kaggle', 'datasets', 'download', '%(code)s', '-p', dest, '--unzip', '-q'], capture_output=True, text=True)
assert os.path.exists(dest + '/freud_arc/repl/harnais_v4.py'), (r.stdout + r.stderr)[-500:]
print('code :', open(dest + '/VERSION.txt').read().strip())
for autre in glob.glob('/content/kaggle/input/datasets/cakpovital/freud-arc-code*'):
    if autre != dest:
        shutil.rmtree(autre, ignore_errors=True)
shutil.rmtree('/content/kaggle/working/freud_arc', ignore_errors=True)
shutil.copytree(dest + '/freud_arc', '/content/kaggle/working/freud_arc')
BRAS['%(nom)s'] = dict(BRAS['v58b'], **%(ajouts)r)
print(lance_bras('%(nom)s'))
"""
FIN = """from google.colab import runtime
runtime.unassign()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--reglages", default="")
    ap.add_argument("--note", default="variante")
    ap.add_argument("--fin", action="store_true", help="liberer la machine apres le bras")
    a = ap.parse_args()
    ajouts = dict(kv.split("=", 1) for kv in a.reglages.split(",") if kv)
    cellule = MODELE % dict(nom=a.nom, code=a.code, ajouts=ajouts, note=a.note) + (FIN if a.fin else "")
    compile(cellule, "cellule", "exec")
    os.makedirs(os.path.join(ICI, "cellules"), exist_ok=True)
    open(os.path.join(ICI, "cellules", a.nom + ".py"), "w", encoding="utf-8", newline="\n").write(cellule)
    print(cellule)


if __name__ == "__main__":
    main()
