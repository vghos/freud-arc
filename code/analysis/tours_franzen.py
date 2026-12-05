# -*- coding: utf-8 -*-
"""OU PARTENT LES JETONS, TOUR PAR TOUR ? (30/10/2026) Base d'une couche maison « meilleur ThinkingCap ».

POURQUOI. ThinkingCap raccourcit TOUTES les reflexions (x0,70) et le score suit (x0,69) ; effort low et reflexion coupee
aussi (livre, entree 9). Le livre (entree 89) dit que 44 % des tours n'envoient aucune action et portent 55 % de la reflexion.
Une couche utile ne raccourcirait donc pas tout : elle viserait les tours qui ne servent pas. Avant d'ecrire quoi que ce
soit, on mesure sur nos 75 parties :
  - la concentration : quelle part des jetons est dans les 1, 5, 10 % des tours les plus longs ;
  - le partage des jetons entre tours avec action, sans action, sans appel d'outil ;
  - le lien longueur du tour -> suite : le tour long est-il suivi d'un franchissement plus souvent ?
  - la rumination : part de la reflexion d'un tour deja presente mot pour mot plus tot dans le meme tour.

Sources (lecture seule) : artifacts/*_events.jsonl des 3 passes locales de Franzen.

    python analyse/tours_franzen.py
"""
import collections
import glob
import json
import os
import re

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = [os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
          os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
          os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta")]
CAR_PAR_JETON = 3.2
SECTION = re.compile(r"^\[(THINKING|TOOL CALL: [^\]]+)\]$\n(.*?)(?=^\[[A-Z][A-Z :_\-a-z]+\]$|\Z)", re.M | re.S)
NGRAM = 12          # mots : une phrase de 12 mots deja ecrite dans le meme tour compte comme redite
HORIZON = 5         # tours : « franchi peu apres »


def tours(chemin):
    """Les tours d'une partie, dans l'ordre : pensee, code, actions jouees apres ce tour, franchissement dans les HORIZON tours."""
    res = []
    for ligne in open(chemin, encoding="utf-8"):
        e = json.loads(ligne)
        if e.get("type") == "analysis" and e.get("transcript"):
            pensee = code = 0
            texte = []
            appel = False
            for m in SECTION.finditer(e["transcript"]):
                if m.group(1) == "THINKING":
                    pensee += len(m.group(2))
                    texte.append(m.group(2))
                else:
                    appel = True
                    code += len(m.group(2))
            res.append(dict(pensee=pensee / CAR_PAR_JETON, code=code / CAR_PAR_JETON, appel=appel, actions=0, franchi=False,
                            texte="\n".join(texte)))
        elif e.get("type") == "action" and res:
            res[-1]["actions"] += 1
            if str(e.get("level_completed")) == "True" or str(e.get("run_complete")) == "True":
                res[-1]["franchi"] = True
    return res


def redite(texte):
    """Part des mots du tour couverts par une suite de NGRAM mots deja vue plus tot dans le meme tour."""
    mots = texte.split()
    if len(mots) < 2 * NGRAM:
        return 0, len(mots)
    vus = set()
    couverts = 0
    for i in range(len(mots) - NGRAM + 1):
        g = tuple(mots[i:i + NGRAM])
        if g in vus:
            couverts += 1
        vus.add(g)
    return couverts, len(mots)


def main():
    tous = []
    for p in PASSES:
        for f in sorted(glob.glob(os.path.join(p, "artifacts", "*_events.jsonl"))):
            t = tours(f)
            for i, x in enumerate(t):
                x["bientot"] = any(y["franchi"] for y in t[i:i + HORIZON + 1])
            tous += t
    n = len(tous)
    total = sum(x["pensee"] + x["code"] for x in tous)
    print("tours %d, jetons estimes %.2f M, moyenne %.0f par tour" % (n, total / 1e6, total / n))
    print("avec action %.1f %% des tours, %.1f %% des jetons" % (
        100 * sum(1 for x in tous if x["actions"]) / n, 100 * sum(x["pensee"] + x["code"] for x in tous if x["actions"]) / total))
    print("sans action %.1f %% des tours, %.1f %% des jetons" % (
        100 * sum(1 for x in tous if not x["actions"]) / n, 100 * sum(x["pensee"] + x["code"] for x in tous if not x["actions"]) / total))
    print("sans appel d'outil %.1f %% des tours, %.1f %% des jetons" % (
        100 * sum(1 for x in tous if not x["appel"]) / n, 100 * sum(x["pensee"] + x["code"] for x in tous if not x["appel"]) / total))

    tri = sorted(tous, key=lambda x: -(x["pensee"] + x["code"]))
    print("\nconcentration (tours les plus longs)")
    for q in (0.01, 0.05, 0.10, 0.25, 0.50):
        k = int(n * q)
        s = sum(x["pensee"] + x["code"] for x in tri[:k])
        print("  %4.0f %% des tours : %5.1f %% des jetons ; seuil %6.0f jetons" % (100 * q, 100 * s / total, tri[k]["pensee"] + tri[k]["code"]))
    print("\nce que couterait un plafond (jetons au-dela du plafond, part du total)")
    for c in (2000, 4000, 6000, 8000, 12000):
        s = sum(max(0, x["pensee"] + x["code"] - c) for x in tous)
        print("  plafond %6d : %5.1f %% des jetons, %5.1f %% des tours touches" % (c, 100 * s / total, 100 * sum(1 for x in tous if x["pensee"] + x["code"] > c) / n))

    print("\nlongueur du tour -> suite (franchi dans les %d tours suivants ; actions jouees par ce tour)" % HORIZON)
    bornes = [0, 500, 1000, 2000, 4000, 8000, 10 ** 9]
    print("  longueur        tours  jetons%  action%  actions/tour  franchi%  franchis/M jetons")
    for a, b in zip(bornes, bornes[1:]):
        g = [x for x in tous if a <= x["pensee"] + x["code"] < b]
        if not g:
            continue
        j = sum(x["pensee"] + x["code"] for x in g)
        print("  %6d-%-8s %6d  %6.1f  %6.1f  %8.2f  %8.1f  %10.1f" % (
            a, b if b < 10 ** 9 else "+", len(g), 100 * j / total, 100 * sum(1 for x in g if x["actions"]) / len(g),
            sum(x["actions"] for x in g) / len(g), 100 * sum(1 for x in g if x["bientot"]) / len(g),
            sum(1 for x in g if x["franchi"]) / (j / 1e6)))

    print("\nrumination (suite de %d mots deja ecrite dans le meme tour)" % NGRAM)
    for a, b in zip(bornes, bornes[1:]):
        g = [x for x in tous if a <= x["pensee"] + x["code"] < b]
        if not g:
            continue
        c = m = 0
        for x in g:
            u, v = redite(x["texte"])
            c += u
            m += v
        print("  %6d-%-8s %5.1f %% des mots" % (a, b if b < 10 ** 9 else "+", 100 * c / max(m, 1)))


if __name__ == "__main__":
    main()
