# -*- coding: utf-8 -*-
"""JEU DU SECOND TOUR D'ENTRAINEMENT (28/10) : data/lora/donnees_lora_v3, futur jeu Kaggle cakpovital/freud-arc-donnees-lora.

  1. les caches du premier tour (8 bras du 24/10, data/lora/donnees_lora_v2/cache) et celui des jeux PERTURBES de par4m
     (l78-par4m : le levier « rotations et recolorations » de la recherche du 27/10 ; ses copies des 5 jeux reserves vont a
     l'evaluation), fusionnes par fabrique_donnees.py --phase fusion (memes plafonds et poids qu'au premier tour) ;
  2. l'EVALUATION du premier tour remise telle quelle (eval*.jsonl, probe.json) : la NLL reservee de la v7 se compare a
     celle de la v6 et de la base sur les memes exemples ;
  3. les modeles du monde de D1 v2 (analyse/d1_v2.py donnees) ajoutes a l'entrainement selon la regle E97, ecrite avant :
     >= 30 tirages valides sur >= 10 couples (jeu, niveau) : poids 1 ; de 10 a 29 : poids 1 aussi, plus les presque valides
     au poids 0,5 (non fabriques ici : il faut les tirer de verif.jsonl, option --presque) ; sous 10 : aucun ;
  4. les scripts les plus recents (kaggle/lora/train_lora.py, fusion_push.py, audit_cpu.py) et dataset-metadata.json.

    <python de scratchpad/venv_test> analyse/jeu_tour2.py [--d1 data/d1_v2/donnees] [--sans-d1]
"""
import argparse
import collections
import glob
import json
import os
import shutil
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(RACINE, "data", "lora", "donnees_lora_v2")
V3 = os.path.join(RACINE, "data", "lora", "donnees_lora_v3")
MAX_LEN = 12288                                     # --max_len du pilote d'entrainement
EVAL = ("eval.jsonl", "eval_petit.jsonl", "eval_texte.jsonl", "eval_petit_texte.jsonl", "probe.json")
SCRIPTS = [os.path.join(RACINE, "kaggle", "lora", n) for n in ("train_lora.py", "fusion_push.py", "audit_cpu.py")]


def compte(f):
    n, jetons, jeux = 0, 0, collections.Counter()
    for l in open(f, encoding="utf-8"):
        e = json.loads(l)
        n += 1
        jetons += len(e["ids"])
        jeux[e["game"]] += 1
    return n, jetons, jeux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", default=os.path.join(RACINE, "data", "d1_v2", "donnees"))
    ap.add_argument("--sans-d1", action="store_true")
    ap.add_argument("--nouveaux", default="l78-par4m", help="caches a ajouter (fabriques par --phase cache)")
    a = ap.parse_args()
    os.makedirs(os.path.join(V3, "cache"), exist_ok=True)
    for f in glob.glob(os.path.join(V2, "cache", "*")):                 # les 8 bras du premier tour
        shutil.copy(f, os.path.join(V3, "cache"))
    for b in a.nouveaux.split(","):
        assert os.path.exists(os.path.join(V3, "cache", b + ".jsonl.gz")), "cache absent : %s (lancer --phase cache)" % b
    # les plafonds du premier tour (deduits de ses comptes : 60 exemples par jeu = 6 % de 1 000, 300 au niveau 1 = 30 %)
    r = subprocess.run([sys.executable, os.path.join(RACINE, "analyse", "fabrique_donnees.py"), "--phase", "fusion",
                        "--sortie", V3, "--total", "1000", "--part_niveau1", "0.3"], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0, "fusion en echec"
    for n in EVAL:                                                      # l'evaluation du premier tour, a l'identique
        shutil.copy(os.path.join(V2, n), os.path.join(V3, n))
    ajout = 0
    if not a.sans_d1:
        f_d1 = os.path.join(a.d1, "modele_du_monde_train.jsonl")
        tous = [json.loads(l) for l in open(f_d1, encoding="utf-8")] if os.path.exists(f_d1) else []
        exs = [e for e in tous if len(e["ids"]) <= MAX_LEN]            # train_lora saute les plus longs
        print("D1 : %d exemples valides, %d dans la longueur d'entrainement (%d jetons)" % (len(tous), len(exs), MAX_LEN))
        couples = {(e["game"], e["level"]) for e in exs}
        print("D1 : %d exemples valides sur %d couples (jeu, niveau)" % (len(exs), len(couples)))
        if len(exs) >= 10:                                              # E97 : a partir de 10 tirages valides
            for nom in ("train.jsonl", "train_texte.jsonl"):
                with open(os.path.join(V3, nom), "a", encoding="utf-8") as fh:
                    for e in exs:
                        fh.write(json.dumps(e) + "\n")
            ajout = len(exs)
        else:
            print("E97 : moins de 10 tirages valides : pas de donnees D1 au second tour")
    for s in SCRIPTS:
        shutil.copy(s, V3)
    shutil.copy(os.path.join(V2, "dataset-metadata.json"), V3)
    n, jetons, jeux = compte(os.path.join(V3, "train.jsonl"))
    resume = dict(train=n, jetons=jetons, jeux=len(jeux), d1=ajout, perturbes=sum(v for k, v in jeux.items() if k.endswith("m")),
                  eval=compte(os.path.join(V3, "eval.jsonl"))[0])
    json.dump(resume, open(os.path.join(V3, "bilan_tour2.json"), "w", encoding="utf-8"), indent=1)
    print("jeu du second tour :", resume, "->", V3)


if __name__ == "__main__":
    main()
