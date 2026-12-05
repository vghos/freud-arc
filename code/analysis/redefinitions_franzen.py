# -*- coding: utf-8 -*-
"""REDEFINITIONS DANS LE HARNAIS DE FRANZEN (30/10/2026) : combien de jetons le modele passe-t-il a reecrire ses aides ?

POURQUOI. Les harnais a 95-100 % sur ARC-AGI-3 (AVO de NVIDIA, Prime Agent, Continual Harness, VISTA, Tycho) gardent une
memoire qui survit au contexte : bibliotheque de competences executables (Continual Harness : « l'essentiel du gain vient
de la bibliotheque de competences »), variables du REPL hors du contexte (Prime Agent), notes de jeu (VISTA). Chez nous, le
goulot est le cout en jetons de chaque action (E109 : 806 jetons generes par action). Avant tout essai : quelle part des
jetons generes est du CODE, quelle part de ce code REDEFINIT une fonction deja definie dans la meme partie, et ces
redefinitions suivent-elles les vidanges de l'historique (le modele ne voit plus qu'il l'a deja ecrite) ?

Sources (lecture seule) : les transcriptions par etape d'analyse (artifacts/*_events.jsonl) des 3 passes locales de Franzen.

    python analyse/redefinitions_franzen.py
"""
import collections
import glob
import json
import os
import re
import statistics

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = [os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")]
CAR_PAR_JETON = 3.2                                   # calibration du serveur sur ces textes (composition_contexte.py)
CODE = re.compile(r"<parameter=code>\n?(.*?)(?:</parameter>|$)", re.S)
DEF = re.compile(r"^def ([A-Za-z_][A-Za-z0-9_]*)\(", re.M)
HISTO = re.compile(r"^history_messages: (\d+)", re.M)
SECTION = re.compile(r"^\[(THINKING|TOOL CALL: [^\]]+|TOOL RESULT: [^\]]+|MODEL RESPONSE META|ANALYZER STATUS|USER PROMPT|SYSTEM PROMPT)\]$", re.M)


def sections(t):
    """(nom, texte) des sections d'une transcription d'etape."""
    ms = list(SECTION.finditer(t))
    return [(m.group(1), t[m.end():(ms[i + 1].start() if i + 1 < len(ms) else len(t))]) for i, m in enumerate(ms)]


def corps_fonction(code, debut):
    """Le texte d'une definition de premier niveau : de « def » a la prochaine ligne non indentee."""
    lignes = code[debut:].split("\n")
    n = 1
    while n < len(lignes) and (lignes[n].startswith((" ", "\t")) or not lignes[n].strip()):
        n += 1
    return "\n".join(lignes[:n])


def partie(chemin):
    etapes = [json.loads(l) for l in open(chemin, encoding="utf-8")]
    etapes = [e for e in etapes if e.get("type") == "analysis" and e.get("transcript")]
    r = collections.Counter()
    vus = {}                      # nom -> etape de la derniere definition
    histo_prec, vidanges, etape_vidange = None, 0, -10 ** 9
    redef_apres_vidange = redef_sans_vidange = 0
    for k, e in enumerate(etapes):
        t = e["transcript"]
        h = HISTO.search(t)
        if h:
            n = int(h.group(1))
            if histo_prec is not None and n < histo_prec - 4:          # l'historique a fondu : vidange
                vidanges += 1
                etape_vidange = k
            histo_prec = n
        for nom, txt in sections(t):
            if nom == "THINKING":
                r["car_reflexion"] += len(txt)
            elif nom.startswith("TOOL CALL"):
                for code in CODE.findall(txt):
                    r["car_code"] += len(code)
                    r["appels"] += 1
                    for m in DEF.finditer(code):
                        f = m.group(1)
                        corps = corps_fonction(code, m.start())
                        r["defs"] += 1
                        r["car_defs"] += len(corps)
                        if f in vus:
                            r["redefs"] += 1
                            r["car_redefs"] += len(corps)
                            if vus[f] < etape_vidange <= k:
                                redef_apres_vidange += 1
                            else:
                                redef_sans_vidange += 1
                        vus[f] = k
    r["etapes"] = len(etapes)
    r["vidanges"] = vidanges
    r["noms"] = len(vus)
    r["redef_apres_vidange"] = redef_apres_vidange
    r["redef_sans_vidange"] = redef_sans_vidange
    return r


def main():
    tot = collections.Counter()
    par_partie = []
    for p in PASSES:
        for f in sorted(glob.glob(os.path.join(p, "artifacts", "*_events.jsonl"))):
            r = partie(f)
            if r["etapes"]:
                par_partie.append((os.path.basename(f), r))
                tot.update(r)
    n = len(par_partie)
    gen = tot["car_reflexion"] + tot["car_code"]
    print("%d parties, %d etapes d'analyse, %d appels d'outil, %d vidanges de l'historique" % (n, tot["etapes"], tot["appels"], tot["vidanges"]))
    print("jetons generes (estimes, %.1f car./jeton) : reflexion %.2f M, code %.2f M -> CODE = %.1f %% du genere"
          % (CAR_PAR_JETON, tot["car_reflexion"] / CAR_PAR_JETON / 1e6, tot["car_code"] / CAR_PAR_JETON / 1e6, 100 * tot["car_code"] / gen))
    print("definitions de fonctions : %d (%d noms distincts au total des parties) ; REDEFINITIONS : %d (%.0f %% des definitions)"
          % (tot["defs"], tot["noms"], tot["redefs"], 100 * tot["redefs"] / max(1, tot["defs"])))
    print("jetons des definitions : %.1f %% du code, %.1f %% du genere ; des seules REDEFINITIONS : %.1f %% du code, %.1f %% du genere"
          % (100 * tot["car_defs"] / tot["car_code"], 100 * tot["car_defs"] / gen,
             100 * tot["car_redefs"] / tot["car_code"], 100 * tot["car_redefs"] / gen))
    print("redefinitions juste apres une vidange (la precedente definition est passee hors du contexte) : %d ; sans vidange entre les deux : %d"
          % (tot["redef_apres_vidange"], tot["redef_sans_vidange"]))
    parts = sorted(100 * r["car_redefs"] / max(1, r["car_reflexion"] + r["car_code"]) for _, r in par_partie)
    print("part des redefinitions dans le genere, par partie : mediane %.1f %%, quartiles %.1f-%.1f %%, max %.1f %%"
          % (statistics.median(parts), parts[n // 4], parts[3 * n // 4], parts[-1]))
    noms = collections.Counter()
    for p in PASSES:
        for f in glob.glob(os.path.join(p, "artifacts", "*_events.jsonl")):
            for l in open(f, encoding="utf-8"):
                e = json.loads(l)
                if e.get("type") == "analysis":
                    for code in CODE.findall(e.get("transcript", "")):
                        noms.update(DEF.findall(code))
    print("fonctions les plus (re)ecrites :", ", ".join("%s x%d" % kv for kv in noms.most_common(15)))


if __name__ == "__main__":
    main()
