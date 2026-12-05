#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_kv4.py (29/10) : notebook GOOGLE COLAB (G4 = RTX PRO 6000, la carte de Kaggle) de la SONDE NVFP4 (E111).

POURQUOI. F7 sert le cache KV en NVFP4 par la surcouche de Lesilva (kaggle/kv4/lesilva_253). Elle n'a jamais tourne
chez nous et le quota Kaggle est vide jusqu'au 31/10 00:00 UTC : on la prouve sur Colab avant de l'envoyer. La seance
reprend TELLE QUELLE la sonde Kaggle kaggle/lora/sonde_nll_kv_nvfp4_qsa (cellules 1-2 de S8 : moteur Pennyroyal 2.5.3 et
serveur du modele de base, + la surcouche, --kv-cache-dtype nvfp4, --max-total-tokens ; cellule 3 : la sonde NLL en mode
court : base x2, LoRA v6, debit MTP), avec l'outillage Colab eprouve de genere_bancs.py (garde-fou qui rend la machine,
telechargements, Python 3.12 pour le moteur, publication dans freud-arc-resultats-colab). A la fin : capacite du cache,
memoire libre et lignes cles du journal du serveur.

Regle (E111, ecrite avant) : le serveur demarre et capture ses graphes ; NLL de base a +2 % au plus de la sonde FP8 des
memes donnees (temoin a passer sur Kaggle le 31/10) ; capacite >= 1,6x la FP8 ; acceptation MTP >= 95 % de la FP8.

    python kaggle/colab/genere_kv4.py   ->  kaggle/colab/freud-arc-colab-kv4.ipynb (a ouvrir dans Colab, runtime G4)
"""
import hashlib
import importlib.util
import json
import os
import time

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
NL = chr(10)
SONDE = os.path.join(RACINE, "kaggle", "lora", "sonde_nll_kv_nvfp4_qsa")
NOM = "kv4"
# adapte() de genere_bancs attend la cellule 3 d'un banc (arret du serveur, fin en « pass ») : on lui en donne une
# factice et l'on garde la cellule de la sonde, qui arrete elle-meme son serveur
FAUX_C3 = "try:" + NL + "        os.killpg(serveur.pid, signal.SIGTERM)" + NL + "except Exception:" + NL + "    pass"

RANGEMENT_SONDE = r'''
# 7. RESULTATS DE LA SONDE NVFP4 : sorties de la sonde et journal du serveur, plus un releve des lignes cles ; publies
import re as _re
dest = os.path.join(RES, 'kv4')
os.makedirs(dest, exist_ok=True)
if os.path.isdir('/kaggle/working/sonde_nll'):
    shutil.copytree('/kaggle/working/sonde_nll', os.path.join(dest, 'sonde_nll'), dirs_exist_ok=True)
for _f in ('serveur.log', 'telechargement.log'):
    if os.path.exists('/kaggle/working/' + _f):
        shutil.copy('/kaggle/working/' + _f, os.path.join(dest, _f))
_j = open('/kaggle/working/serveur.log', encoding='utf-8', errors='replace').read() if os.path.exists(
    '/kaggle/working/serveur.log') else ''
_releve = []
for _motif in (r'KV4: QSA NVFP4 KV enabled[^\n]*', r"'kv_cache_dtype': '[^']+'", r'max_total_num_tokens=\d+[^\n]*',
               r'Load weight end[^\n]*', r'Capture[^\n]*end[^\n]*', r'avail mem=[\d.]+ GB[^\n]*',
               r'Traceback[^\n]*', r'Error[^\n]{0,200}', r'Not enough space for mamba[^\n]*'):
    for _m in _re.findall(_motif, _j)[:6]:
        _releve.append(_m[:300])
_acc = [float(x) for x in _re.findall(r'accept len: ([\d.]+)', _j)]
_deb = [float(x) for x in _re.findall(r'gen throughput \(token/s\): ([\d.]+)', _j)]
if _acc:
    _releve.append('accept len : moyenne %.3f sur %d lignes' % (sum(_acc) / len(_acc), len(_acc)))
if _deb:
    _releve.append('gen throughput : max %.0f jetons/s sur %d lignes' % (max(_deb), len(_deb)))
_smi = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv'], capture_output=True,
                      text=True).stdout
_releve.append('nvidia-smi : ' + _smi.replace(NL, ' | '))
open(os.path.join(dest, 'releve.txt'), 'w', encoding='utf-8').write(NL.join(_releve) + NL)
print(NL.join(_releve))
print('fin de la sonde NVFP4 a %.0f s du debut de la seance' % (time.time() - DEBUT_SEANCE), flush=True)
publie('kv4 (' + NOM_SEANCE + ')')
'''


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    B = _module("colab_bancs", os.path.join(ICI, "genere_bancs.py"))
    G = _module("colab_genere", os.path.join(ICI, "genere.py"))
    nb = json.load(open(os.path.join(SONDE, "freud-arc-sonde-nll.ipynb"), encoding="utf-8"))
    meta = json.load(open(os.path.join(SONDE, "kernel-metadata.json"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert len(src) == 4 and src[2].startswith("if SOUMISSION or REPETITION:") and "FREUD-ARC E111" in src[2]
    assert "'--kv-cache-dtype', 'nvfp4'," in src[2] and "SGLANG_QSA_NVFP4_KV" in src[2]
    # S8 ne lance la prechauffe qu'une fois (les bancs : deux) ; une ligne de commentaire satisfait le controle d'adapte(),
    # dont on garde ainsi les transformations eprouvees (Python 3.12 du moteur, prechauffe sur montage reseau seulement)
    factice = NL + "# target=_prechauffe (ligne factice pour adapte)"
    assert src[2].count("target=_prechauffe") == 1
    c1, c2, _ = B.adapte([None, src[1], src[2] + factice, FAUX_C3], dernier=True)
    assert c2.count(factice) == 1
    c2 = c2.replace(factice, "")
    assert "'3.12'" in c2 and "FREUD_PRECHAUFFE" in c2
    c3 = src[3]
    jeux = list(meta["dataset_sources"])
    noyaux = list(meta.get("kernel_sources", []))
    assert noyaux == ["cakpovital/freud-arc-entrainement-lora"], noyaux
    modeles = sorted(x.replace("/Transformers/", "/transformers/") for x in meta["model_sources"])
    assert modeles == sorted(G.MODELES), modeles
    empreinte = hashlib.sha256(open(B.LORA_V6, "rb").read()).hexdigest()
    liste = json.load(open(os.path.join(ICI, "fichiers_modeles.json"), encoding="utf-8"))
    vieux = "for jeu_de_donnees in ('dfranzen/pennyroyal-v253', '@CODE@'):"
    ancre = "# le modele (181 Go) et le drafter (4 Go) : le disque local n'a que ~70 Go. Deux voies, dans l'ordre :"
    assert G.TELECHARGEMENTS.count(vieux) == 1 and G.TELECHARGEMENTS.count(ancre) == 1
    noy = B.NOYAUX.replace("@NOYAUX@", repr([(noyaux[0], r".*lora_retenue\.safetensors$", "lora_retenue.safetensors",
                                              empreinte)]))
    telech = (G.TELECHARGEMENTS.replace(vieux, "for jeu_de_donnees in %r:" % (tuple(jeux),))
              .replace(ancre, noy.strip(NL) + NL + ancre)
              .replace("@FICHIERS@", repr(liste)).replace("@MODELES@", repr(G.MODELES)))
    heures = 1.25
    entete = ["# FREUD-ARC sur Colab : sonde NVFP4 (E111), surcouche de Lesilva sur notre moteur", "",
              "Genere par `kaggle/colab/genere_kv4.py`. Le serveur de S8 (Pennyroyal 2.5.3, modele de base) avec le cache "
              "KV en NVFP4 (surcouche de Lesilva, `kaggle/kv4/lesilva_253`), puis la sonde NLL courte (base x2, LoRA v6, "
              "debit MTP). Regle E111 ecrite avant (JOURNAL_ESSAIS.md).",
              "",
              "**Version du %s UTC** (a verifier : c'est la derniere publiee)." % time.strftime("%d/%m %H:%M", time.gmtime()),
              "",
              "1. *Execution > Modifier le type d'execution* : **G4**.",
              "2. Secrets (icone de cle) : activer l'acces de CE notebook a `KAGGLE_API_TOKEN`.",
              "3. *Execution > Tout executer* ; accepter l'acces au Drive s'il est demande (modele lu depuis le Drive).",
              "4. **Laisser l'onglet ouvert et le PC eveille** pendant ~%.0f h %02.0f (environ %.0f unites a %.2f "
              "unites/h)." % (int(heures), (heures % 1) * 60, heures * B.TAUX_G4, B.TAUX_G4),
              "",
              "Les resultats sont publies a la fin (jeu Kaggle prive `freud-arc-resultats-colab`, dossier `kv4`). Si une "
              "cellule echoue, le garde-fou publie ce qui existe et rend la machine ; la derniere cellule la rend aussi."]
    cellules = [("markdown", entete),
                ("code", B.GARDE_FOU.replace("@NOM@", repr(NOM)).strip(NL).split(NL)),
                ("code", G.SONDE.strip(NL).split(NL) + ["DEBUT_SEANCE = time.time()"]),
                ("code", G.IDENTIFIANTS.strip(NL).split(NL)),
                ("code", B.PUBLICATION.strip(NL).split(NL)),
                ("code", telech.strip(NL).split(NL)),
                ("code", ["# 4. CELLULE 1 DE S8 : reglages de la session, arc-agi"] + c1.split(NL)),
                ("code", ["# 5. CELLULE 2 DE S8 : moteur, surcouche NVFP4 de Lesilva, serveur du modele"] + c2.split(NL)),
                ("code", ["# 6. LA SONDE NLL (mode court : base x2, LoRA v6, debit MTP)"] + c3.split(NL)),
                ("code", RANGEMENT_SONDE.strip(NL).split(NL))]
    G.ecrit(cellules, "freud-arc-colab-%s.ipynb" % NOM)
    print("  jeux de donnees %s ; noyau %s (LoRA v6, sha256 %s...) ; ~%.1f h, ~%.0f unites"
          % (jeux, noyaux[0], empreinte[:12], heures, heures * B.TAUX_G4))


if __name__ == "__main__":
    main()
