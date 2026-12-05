# -*- coding: utf-8 -*-
"""COMPOSITION DU CONTEXTE dans le harnais de Franzen (29/10/2026) : que contient la fenetre de ~118 k jetons ?

POURQUOI. Le plus gros gain mesure en public sur ce harnais vient de l'HISTORIQUE garde (rellik13 : 14,49 -> 22,53, « l'historique
du modele vaut plus que toute consigne »). Trois options deja codees par Franzen, eteintes, liberent de la place pour cet
historique sans changer la fenetre : ARC3_HISTORY_IMAGE_KEEP (images des vieux messages), ARC3_PRUNE_CONTROL_CONTEXT (relances
et rappels repetes), ARC3_STUB_DEAD_REASONING (reflexions mortes). Avant tout essai, on mesure ce qu'elles liberent.

Sources (lecture seule) : les instantanes de la DERNIERE requete de chaque partie (prompts/*.log, 3 passes de Franzen, 75 parties)
et les lignes de calibration des transcriptions (prompt_tokens et jetons d'images comptes par le serveur).

    python analyse/composition_contexte.py
"""
import collections
import glob
import os
import re
import statistics

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = [os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")]
CAR_PAR_JETON = 3.2          # mesure du serveur sur ces textes (calibration des transcriptions : 3,0-3,3)
JETONS_IMAGE = 402           # une image 640x640 (calibration : 402 par image)
SECTION = re.compile(r"^\[(SYSTEM|USER|ASSISTANT|REASONING|ASSISTANT TOOL CALL: [^\]]+|TOOL RESULT: [^\]]+)\]$", re.M)


def genre_utilisateur(t):
    if t.startswith("Your last python snippet executed NO actions"):
        return "relance_sans_action"
    if t.startswith("Your previous exchange this turn produced no tool call"):
        return "relance_sans_appel"
    if t.startswith("Reminder of") or t.startswith("Note:"):
        return "rappel"
    return "message_de_tour"


def instantanes():
    """Par partie : jetons estimes par genre de message dans la derniere requete (fenetre deja videe si elle a deborde)."""
    lignes = []
    for d in PASSES:
        for f in sorted(glob.glob(os.path.join(d, "prompts", "*.log"))):
            t = open(f, encoding="utf-8", errors="replace").read()
            if "[MODEL INPUT]" not in t:
                continue
            t = t[t.index("[MODEL INPUT]"):]
            marques = list(SECTION.finditer(t))
            par = collections.Counter()
            n_img = 0
            for k, m in enumerate(marques):
                fin = marques[k + 1].start() if k + 1 < len(marques) else len(t)
                corps = t[m.end():fin].strip("\n")
                nom = m.group(1)
                if nom == "SYSTEM":
                    g = "consigne"
                elif nom == "USER":
                    g = genre_utilisateur(corps)
                    n_img += corps.count("Current grid image:") + corps.count("Diff image (")
                elif nom == "REASONING":
                    g = "reflexion"
                elif nom.startswith("ASSISTANT TOOL CALL"):
                    g = "code"
                elif nom.startswith("TOOL RESULT"):
                    g = "resultat_outil"
                else:
                    continue
                par[g] += len(corps) / CAR_PAR_JETON
            par["images"] = n_img * JETONS_IMAGE
            lignes.append((os.path.basename(f), par))
    return lignes


def main():
    lignes = instantanes()
    genres = ["consigne", "message_de_tour", "relance_sans_action", "relance_sans_appel", "rappel", "images", "reflexion",
              "code", "resultat_outil"]
    tot = collections.Counter()
    grosses = [(n, p) for n, p in lignes if sum(p.values()) > 60000]
    for _, p in lignes:
        tot.update(p)
    s = sum(tot.values())
    print("instantanes lus : %d (dont %d au-dela de 60 k jetons estimes)" % (len(lignes), len(grosses)))
    print("%-22s %10s %7s   %s" % ("genre", "jetons", "part", "part dans les fenetres > 60 k"))
    tg = collections.Counter()
    for _, p in grosses:
        tg.update(p)
    sg = sum(tg.values()) or 1
    for g in genres:
        print("%-22s %10.0f %6.1f %%   %6.1f %%" % (g, tot[g], 100 * tot[g] / s, 100 * tg[g] / sg))
    taille = [sum(p.values()) for _, p in lignes]
    print("taille estimee de la derniere requete : mediane %.0f, max %.0f jetons" % (statistics.median(taille), max(taille)))
    # controle par le serveur : part des images dans les requetes longues (calibration des transcriptions)
    ratios = []
    for d in PASSES:
        for f in glob.glob(os.path.join(d, "transcripts", "*.txt")):
            for m in re.finditer(r"\[prompt_tokens (\d+), images (\d+), text chars (\d+)\]", open(f, encoding="utf-8", errors="replace").read()):
                p, im = int(m.group(1)), int(m.group(2))
                if p > 60000:
                    ratios.append(im / p)
    if ratios:
        print("serveur : part des jetons d'images dans les requetes > 60 k : mediane %.1f %%, 90e centile %.1f %% (%d requetes)" % (
            100 * statistics.median(ratios), 100 * sorted(ratios)[int(0.9 * len(ratios))], len(ratios)))


if __name__ == "__main__":
    main()
