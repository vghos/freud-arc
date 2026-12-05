# -*- coding: utf-8 -*-
"""T0 (relecture n° 11, Sonnet ; convergence des cinq relecteurs) : le PORTAGE DE PROGRAMME d'un niveau au suivant
explique-t-il la vitesse de l'agent public sur les niveaux qui suivent la decouverte des mecaniques ?

Sur ses traces de 2 h (resultats_kaggle/vague_samedi/franzen2h/artifacts/*_events.jsonl : un tour = un appel au modele,
la transcription contient son code) et sur les notres (l74), pour chaque niveau franchi a partir du 2e :
  - nombre d'appels sur le niveau ;
  - le code des appels du niveau appelle-t-il une fonction DEFINIE a un niveau precedent ? (reutilisation)
  - part des lignes du code gagnant deja presentes, mot pour mot, dans le code du niveau precedent.

    python analyse/t0_portage.py
"""
import glob
import json
import os
import re
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(RACINE, "resultats_kaggle", "vague_samedi")
DEF = re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", re.M)


def code_public(transcript):
    """Les programmes python d'un tour de l'agent public (dans sa transcription)."""
    s = transcript if isinstance(transcript, str) else json.dumps(transcript)
    out = []
    for m in re.finditer(r"<parameter=code>\n(.*?)</parameter>", s, re.S):
        out.append(m.group(1))
    return out


def public():
    """Par jeu : liste de (niveau, codes du tour, franchi a ce tour)."""
    jeux = {}
    for f in sorted(glob.glob(os.path.join(R, "franzen2h", "artifacts", "*_events.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        tours = []
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if x.get("type") == "analysis":
                t = x.get("transcript") or ""
                codes = code_public(t)
                fini = "LEVEL COMPLETED" in (t if isinstance(t, str) else json.dumps(t)).split("[TOOL RESULT: python]")[-1]
                tours.append((int(x.get("level") or 0), codes, fini))
        jeux[jeu] = tours
    return jeux


def nous(bras="l74"):
    jeux = {}
    for f in sorted(glob.glob(os.path.join(R, bras, "journal", "*.jsonl"))):
        jeu = os.path.basename(f).split("-")[0]
        tours, cur = [], None
        for l in open(f, encoding="utf-8"):
            x = json.loads(l)
            if "jetons_sortie" in x:
                codes = []
                for a in (x.get("appels") or []):
                    try:
                        codes.append(json.loads(a).get("code", ""))
                    except (ValueError, AttributeError):
                        codes.append(a if isinstance(a, str) else "")
                cur = [int(x.get("niveau") or 0), codes, False]
                tours.append(cur)
            elif "sortie" in x and cur is not None and "LEVEL COMPLETED" in (x.get("sortie") or ""):
                cur[2] = True
        jeux[jeu] = [tuple(t) for t in tours]
    return jeux


def mesure(jeux, nom):
    lignes = []
    for jeu, tours in jeux.items():
        definies = {}                                   # fonction -> niveau ou elle a ete definie la 1re fois
        codes_niveau = {}
        par_niveau = {}
        for niv, codes, fini in tours:
            par_niveau.setdefault(niv, []).append((codes, fini))
            for c in codes:
                for f in DEF.findall(c):
                    definies.setdefault(f, niv)
                codes_niveau.setdefault(niv, []).extend(c.splitlines())
        niveaux = sorted(par_niveau)
        for niv in niveaux:
            appels = par_niveau[niv]
            if not any(fini for _, fini in appels) or niv == niveaux[0]:
                continue                                # niveau non franchi, ou premier niveau du jeu
            texte = "\n".join(c for codes, _ in appels for c in codes)
            anciennes = [f for f, n in definies.items() if n < niv and re.search(r"\b%s\s*\(" % re.escape(f), texte)]
            gagnant = "\n".join(c for codes, fini in appels if fini for c in codes)
            prec = set(l.strip() for l in codes_niveau.get(niv - 1, []) if len(l.strip()) > 8)
            lg = [l.strip() for l in gagnant.splitlines() if len(l.strip()) > 8]
            part = sum(1 for l in lg if l in prec) / max(1, len(lg))
            lignes.append(dict(jeu=jeu, niveau=niv, appels=len(appels), reutilise=len(anciennes) > 0,
                               fonctions=anciennes[:4], part_lignes=part))
    rapides = [l for l in lignes if l["appels"] <= 4]
    lents = [l for l in lignes if l["appels"] > 4]
    print("=== %s : %d niveaux franchis a partir du 2e niveau de chaque jeu" % (nom, len(lignes)))
    for groupe, titre in ((rapides, "franchis en 4 appels ou moins"), (lents, "franchis en plus de 4 appels")):
        if not groupe:
            print("  %s : aucun" % titre)
            continue
        print("  %s : %d niveaux ; appellent une fonction d'un niveau precedent : %d (%.0f %%) ; part mediane des "
              "lignes du code gagnant deja ecrites au niveau precedent : %.0f %%" % (
                  titre, len(groupe), sum(l["reutilise"] for l in groupe),
                  100.0 * sum(l["reutilise"] for l in groupe) / len(groupe),
                  100.0 * statistics.median(l["part_lignes"] for l in groupe)))
    print("  appels par niveau franchi (2e niveau et suivants) : mediane %.0f" % statistics.median(
        l["appels"] for l in lignes))
    return lignes


if __name__ == "__main__":
    lp = mesure(public(), "agent public (banc de 2 h)")
    print()
    ln = mesure(nous(sys.argv[1] if len(sys.argv) > 1 else "l74"), "nous (l74)")
    print()
    print("exemples (agent public, niveaux rapides) :")
    for l in [l for l in lp if l["appels"] <= 4][:8]:
        print("  %s n%d : %d appels, fonctions reprises %s, %.0f %% des lignes" % (
            l["jeu"], l["niveau"], l["appels"], l["fonctions"], 100 * l["part_lignes"]))
