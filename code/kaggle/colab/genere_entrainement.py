#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_entrainement.py (27/10) : notebook GOOGLE COLAB (runtime G4 = RTX PRO 6000 Blackwell, 96 Go : la carte de Kaggle)
pour le post-entrainement LoRA HORS QUOTA Kaggle (l'utilisateur prend des unites Colab, 27/10).

Le pilote de Kaggle (kaggle/entrainement_lora/pilote_entrainement.py, celui de la v6 : NLL reservee -8,03 % dans HF,
-8,45 % une fois servie, E92) tourne TEL QUEL : seuls changent les chemins (/kaggle -> /content/kaggle, comme genere.py) et
le budget. Ce qui s'ajoute pour Colab :
  * les cellules eprouvees du 14/10 (genere.py) : sonde de la machine (on s'arrete avant de consommer si ce n'est pas un
    G4), identifiants Kaggle depuis les secrets Colab, modele par le montage Colab ou, a defaut, par le Drive ;
  * les jeux de donnees de l'entrainement : cakpovital/freud-arc-roues-lora (roues hors ligne : pur Python, abi3, regex
    cp312 ET cp313) et cakpovital/freud-arc-donnees-lora (donnees + scripts les plus recents) ;
  * des POINTS DE REPRISE copies sur le Drive toutes les 10 min (MyDrive/freud-arc-entrainement/<NOM_RUN>) : une session
    coupee reprend ou elle en etait (train_lora.py reprend seul de latest.pt quand --no_resume est absent) ;
  * a la fin, la LoRA et ses controles publies dans un jeu Kaggle PRIVE (<utilisateur>/freud-arc-lora-colab), que nos
    notebooks Kaggle attachent (--lora cakpovital/freud-arc-lora-colab) ; puis la machine est rendue.

    python kaggle/colab/genere_entrainement.py [--nom tour2] [--budget 420]
        -> kaggle/colab/freud-arc-colab-entrainement.ipynb (a ouvrir dans Colab, runtime G4)
"""
import argparse
import importlib.util
import json
import os
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
MODELE = "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1"
JEUX = ("cakpovital/freud-arc-roues-lora", "cakpovital/freud-arc-donnees-lora")


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


REGLAGES = r'''
# 4. REGLAGES DE LA SESSION
NOM_RUN = @NOM@                    # dossier des points de reprise : MyDrive/freud-arc-entrainement/<NOM_RUN>
BUDGET_MIN = @BUDGET@              # minutes d'entrainement apres le chargement et les controles G1
JEU_LORA = UTILISATEUR + '/freud-arc-lora-colab'     # jeu Kaggle PRIVE ou la LoRA est publiee a la fin
print('session', NOM_RUN, '| budget', BUDGET_MIN, 'min | publication :', JEU_LORA)
'''

REPRISE = r'''
# 5. POINTS DE REPRISE SUR LE DRIVE : une session coupee (onglet ferme, unites epuisees) reprend ou elle en etait
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
DRIVE_RUN = '/content/drive/MyDrive/freud-arc-entrainement/' + NOM_RUN
RUN = '/kaggle/working/run'
os.makedirs(DRIVE_RUN, exist_ok=True)
os.makedirs(RUN, exist_ok=True)
for f in sorted(os.listdir(DRIVE_RUN)):
    if f.endswith('.part'):
        continue
    if not os.path.exists(os.path.join(RUN, f)):
        shutil.copy(os.path.join(DRIVE_RUN, f), os.path.join(RUN, f))
        print('reprise :', f, 'recopie depuis le Drive')
import threading as _th_drive
def _vers_drive():
    for f in sorted(os.listdir(RUN)):
        src = os.path.join(RUN, f)
        if os.path.isfile(src):
            try:
                shutil.copy(src, os.path.join(DRIVE_RUN, f + '.part'))
                os.replace(os.path.join(DRIVE_RUN, f + '.part'), os.path.join(DRIVE_RUN, f))
            except Exception as e:
                print('copie vers le Drive :', f, repr(e)[:160], flush=True)
def _sauve_toutes_les_10_min():
    while True:
        time.sleep(600)
        _vers_drive()
_th_drive.Thread(target=_sauve_toutes_les_10_min, daemon=True).start()
print('points de reprise copies toutes les 10 min vers', DRIVE_RUN, '(contenu actuel :', sorted(os.listdir(RUN)), ')')
'''

PUBLICATION = r'''
# 7. LA LORA ET SES CONTROLES : sur le Drive, puis dans un jeu Kaggle PRIVE (nos notebooks Kaggle l'attachent)
_vers_drive()
PUB = '/kaggle/working/publication'
os.makedirs(PUB, exist_ok=True)
gardes = []
for f in ('lora_retenue.safetensors', 'probe_hf.json', 'resume.json', 'portes_g1.json', 'train.log', 'stats_experts.json'):
    if os.path.exists(os.path.join(RUN, f)):
        shutil.copy(os.path.join(RUN, f), os.path.join(PUB, f))
        gardes.append(f)
print('a publier :', gardes)
if 'lora_retenue.safetensors' not in gardes:
    print('PAS DE LORA RETENUE (elle ne battait pas la base sur l evaluation reservee, ou la session a ete coupee) :'
          ' rien n est publie ; les points de reprise sont sur le Drive (' + DRIVE_RUN + ')')
else:
    json.dump({'title': 'freud-arc-lora-colab', 'id': JEU_LORA, 'licenses': [{'name': 'CC0-1.0'}]},
              open(os.path.join(PUB, 'dataset-metadata.json'), 'w'))
    r = subprocess.run(['kaggle', 'datasets', 'version', '-p', PUB, '-m', 'LoRA ' + NOM_RUN, '-q'], capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run(['kaggle', 'datasets', 'create', '-p', PUB, '-q'], capture_output=True, text=True)
    print('publication', JEU_LORA, ':', 'ok' if r.returncode == 0 else (r.stdout + r.stderr)[-400:])
'''


GARDE_FOU = r'''
# 0. GARDE-FOU (28/10) : si une cellule echoue (machine inadaptee, modele introuvable, G1 rouge, pilote en erreur), la
#    MACHINE EST RENDUE : un G4 qui attend consomme des unites. Les points de reprise sont deja sur le Drive (toutes les
#    10 min) : l'entrainement reprend la ou il en etait (ici, ou sur Kaggle). Une interruption a la main ne declenche rien.
def _garde_fou(resultat):
    e = getattr(resultat, 'error_in_exec', None)
    if e is None or isinstance(e, KeyboardInterrupt):
        return
    print('ECHEC (%s) : la machine est rendue ; les points de reprise sont sur le Drive' % repr(e)[:300], flush=True)
    from google.colab import runtime
    runtime.unassign()
get_ipython().events.register('post_run_cell', _garde_fou)
print('garde-fou en place')
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", default="tour2")
    ap.add_argument("--budget", type=int, default=420, help="minutes d'entrainement (v6 : 240 pour 301 exemples sur 671)")
    # 28/10 (v8, une seule seance) : l'arret anticipe sert de pilote. Par defaut le pilote evalue tous les 25 pas (accum 8 :
    # ~200 exemples) avec une patience de 3 : sur ~400 exemples il ne se declencherait jamais. Vides : pilote inchange.
    ap.add_argument("--eval_every", type=int, default=0, help="pas entre deux evaluations (0 : celui du pilote, 25)")
    ap.add_argument("--patience", type=int, default=0, help="evaluations sans progres avant l'arret (0 : defaut du script, 3)")
    a = ap.parse_args()
    G = _module("colab_genere", os.path.join(ICI, "genere.py"))
    liste = [x for x in json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8")) if x[0] == MODELE]
    assert liste and sum(x[2] for x in liste) > 1e11, "liste des fichiers du modele introuvable"
    vieux = "for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):"
    assert G.TELECHARGEMENTS.count(vieux) == 1
    telech = (G.TELECHARGEMENTS.replace(vieux, "for jeu_de_donnees in %r:" % (JEUX,))
              .replace("@FICHIERS@", repr(liste)).replace("@MODELES@", repr([MODELE])))
    pilote = open(os.path.join(RACINE, "kaggle", "entrainement_lora", "pilote_entrainement.py"), encoding="utf-8").read()
    vb = "BUDGET_MIN = 240"
    assert pilote.count(vb) == 1 and pilote.count('if __name__ == "__main__":') == 1
    pilote = pilote.replace(vb, "BUDGET_MIN = %d" % a.budget)
    if a.eval_every or a.patience:
        ve = '"--eval_every", "25",'
        assert pilote.count(ve) == 1, "option --eval_every du pilote introuvable"
        neuf = '"--eval_every", "%d",' % (a.eval_every or 25)
        if a.patience:
            neuf += ' "--patience", "%d",' % a.patience
        pilote = pilote.replace(ve, neuf)
    # le pilote reecrit son journal au demarrage : sur Colab, une reprise garde l'ancien (on ajoute)
    vj = 'open(JOURNAL, "w").close()'
    assert pilote.count(vj) == 1
    pilote = pilote.replace(vj, 'open(JOURNAL, "a").close()')
    reglages = REGLAGES.replace("@NOM@", repr(a.nom)).replace("@BUDGET@", str(a.budget))
    entete = ["# FREUD-ARC : post-entrainement LoRA sur Colab (runtime G4, RTX PRO 6000 96 Go)",
              "",
              "Genere par `kaggle/colab/genere_entrainement.py` (session `%s`, %d min d'entrainement). Executer les cellules dans "
              "l'ordre ; l'onglet doit rester ouvert (les unites payantes ne tournent pas en arriere-plan). Une session "
              "coupee se relance telle quelle : elle reprend du dernier point de reprise du Drive." % (a.nom, a.budget),
              "",
              "Secrets Colab requis : `KAGGLE_API_TOKEN` (ou `KAGGLE_USERNAME` + `KAGGLE_KEY`), acces du notebook active.",
              "",
              "**Version du %s UTC** (a verifier : c'est la derniere publiee)." % time.strftime("%d/%m %H:%M", time.gmtime())]
    cellules = [("markdown", entete),
                ("code", GARDE_FOU.strip("\n").split("\n")),
                ("code", G.SONDE.strip("\n").split("\n")),
                ("code", G.IDENTIFIANTS.strip("\n").split("\n")),
                ("code", telech.strip("\n").split("\n")),
                ("code", reglages.strip("\n").split("\n")),
                ("code", REPRISE.strip("\n").split("\n")),
                ("code", ["# 6. LE PILOTE D'ENTRAINEMENT DE KAGGLE (kaggle/entrainement_lora/pilote_entrainement.py), tel quel"]
                 + pilote.strip("\n").split("\n")),
                ("code", PUBLICATION.strip("\n").split("\n"))]
    G.ecrit(cellules, "freud-arc-colab-entrainement.ipynb")


if __name__ == "__main__":
    main()
