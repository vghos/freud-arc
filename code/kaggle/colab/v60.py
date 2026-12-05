# BRAS v60 (H3 + H4, base v58b) dans CETTE session, sans recharger le modele : code cakpovital/freud-arc-code-h3, reglages de v58b + {'FREUD_NOUVEAU': '1', 'FREUD_SURPRISE': '1'}
import subprocess, shutil, os, glob
subprocess.run(['pkill', '-f', 'passerelle.py'])
dest = '/content/kaggle/input/datasets/cakpovital/freud-arc-code-h3'
shutil.rmtree(dest, ignore_errors=True)
os.makedirs(dest, exist_ok=True)
r = subprocess.run(['kaggle', 'datasets', 'download', 'cakpovital/freud-arc-code-h3', '-p', dest, '--unzip', '-q'], capture_output=True, text=True)
assert os.path.exists(dest + '/freud_arc/repl/harnais_v4.py'), (r.stdout + r.stderr)[-500:]
print('code :', open(dest + '/VERSION.txt').read().strip())
for autre in glob.glob('/content/kaggle/input/datasets/cakpovital/freud-arc-code*'):
    if autre != dest:
        shutil.rmtree(autre, ignore_errors=True)
shutil.rmtree('/content/kaggle/working/freud_arc', ignore_errors=True)
shutil.copytree(dest + '/freud_arc', '/content/kaggle/working/freud_arc')
BRAS['v60'] = dict(BRAS['v58b'], **{'FREUD_NOUVEAU': '1', 'FREUD_SURPRISE': '1'})
print(lance_bras('v60'))
from google.colab import runtime
runtime.unassign()
