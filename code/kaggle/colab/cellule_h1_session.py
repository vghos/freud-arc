# H1 DANS LA SESSION EN COURS (15/10, nuit), sans recharger le modele. L'utilisateur avait importe la PREMIERE version
# du notebook de reprise (sans H1, code freud-arc-code-dev) : cette cellule, mise en file derriere v58a, installe le
# code H1 (freud-arc-code-h1 : seul freud_arc/repl/harnais_v4.py differe), lance le bras v59, puis libere la machine.
import subprocess, shutil, os
subprocess.run(['pkill', '-f', 'passerelle.py'])                  # une passerelle restee d'un bras interrompu
dest = '/content/kaggle/input/datasets/cakpovital/freud-arc-code-h1'
os.makedirs(dest, exist_ok=True)
r = subprocess.run(['kaggle', 'datasets', 'download', 'cakpovital/freud-arc-code-h1', '-p', dest, '--unzip', '-q'],
                   capture_output=True, text=True)
assert 'FREUD_SANS_ETAT' in open(dest + '/freud_arc/repl/harnais_v4.py').read(), (r.stdout + r.stderr)[-500:]
print('code H1 :', open(dest + '/VERSION.txt').read().strip())
shutil.rmtree('/content/kaggle/input/datasets/cakpovital/freud-arc-code-dev', ignore_errors=True)
shutil.rmtree('/content/kaggle/working/freud_arc', ignore_errors=True)
shutil.copytree(dest + '/freud_arc', '/content/kaggle/working/freud_arc')
BRAS['v59'] = dict(BRAS['v58b'], FREUD_SANS_ETAT='1', FREUD_FONCTIONS='1')
print(lance_bras('v59'))
from google.colab import runtime
runtime.unassign()
