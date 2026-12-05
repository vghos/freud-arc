# -*- coding: utf-8 -*-
"""Autopsie des transcriptions de la solution publique de Franzen sur nos 25 jeux (mesure du 17/10, 2 h, 25 parties de front).

BUT (28/10) : l'utilisateur veut « faire mieux » que le notebook public. Avant de toucher au harnais de Franzen, on regarde
OU IL PERD : tours disponibles par jeu, erreurs d'outil, garde-fous, morts, jetons par niveau. Les defauts de plomberie (un
garde-fou qui refuse une action utile, une erreur d'API recurrente) se corrigent et se generalisent ; les defauts de raisonnement
sur un jeu precis ne se generalisent pas (lalalia, Duck Lab : les gains sur jeux publics n'ont pas suivi sur les jeux caches).

    python analyse/autopsie_franzen.py [dossier_des_transcriptions] [summary.txt]

Lecture seule ; n'execute rien du contenu des transcriptions.
"""
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSSIER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h")
TRANSCRIPTS = os.path.join(DOSSIER, "transcripts")

# motifs repérés dans les transcriptions (formats lus dans la consigne et les messages du harnais)
MOTIFS = {
    "tracebacks": re.compile(r"Traceback \(most recent call last\)"),
    "bloque_noop": re.compile(r"known_noop|KnownNoOp"),
    "bloque_mort": re.compile(r"known_death|KnownDeath"),
    "etat_perime": re.compile(r"stale_state|StaleState"),
    "batch_noop": re.compile(r"batch_noop|BatchNoop|no[- ]op guard", re.I),
    "game_over": re.compile(r"GAME OVER occurred"),
    "niveau_fini": re.compile(r"You have completed the previous level"),
    "timeout_outil": re.compile(r"timed out|TimeoutError", re.I),
    "coupe": re.compile(r"finish_reason.{0,20}length|truncated|max_tokens", re.I),
}


def lit_scores(chemin):
    """Scores et niveaux par jeu depuis summary.txt."""
    out = {}
    if not os.path.exists(chemin):
        return out
    for ligne in open(chemin, encoding="utf-8"):
        m = re.match(r"\s*(\w+)-\w+: score=([\d.]+), levels=([\d.]+)/(\d+), actions=(\d+), tokens=(\d+)", ligne)
        if m:
            out[m.group(1)] = dict(score=float(m.group(2)), niveaux=float(m.group(3)), total=int(m.group(4)),
                                   actions=int(m.group(5)), jetons=int(m.group(6)))
    return out


def main():
    scores = lit_scores(os.path.join(DOSSIER, "summary.txt"))
    lignes = []
    for nom in sorted(os.listdir(TRANSCRIPTS)):
        if not nom.endswith(".txt"):
            continue
        jeu = nom.split("-")[0]
        t = open(os.path.join(TRANSCRIPTS, nom), encoding="utf-8", errors="replace").read()
        pas = len(re.findall(r"^--- analysis_step=", t, re.M))
        cpt = {k: len(p.findall(t)) for k, p in MOTIFS.items()}
        s = scores.get(jeu, {})
        lignes.append((s.get("score", -1), jeu, pas, cpt, s))
    lignes.sort()
    titres = ["jeu", "score", "niv", "pas", "jetons/pas", "tb", "noop", "mort", "perime", "batch", "GO", "niv+", "tout"]
    print(" ".join("%-9s" % t for t in titres))
    for score, jeu, pas, cpt, s in lignes:
        jpp = (s.get("jetons", 0) / pas) if pas else 0
        print(" ".join("%-9s" % v for v in [
            jeu, "%.1f" % score, "%g/%d" % (s.get("niveaux", 0), s.get("total", 0)), pas, "%d" % jpp,
            cpt["tracebacks"], cpt["bloque_noop"], cpt["bloque_mort"], cpt["etat_perime"], cpt["batch_noop"],
            cpt["game_over"], cpt["niveau_fini"], cpt["timeout_outil"]]))
    tot = sum(l[2] for l in lignes)
    print("\ntotal des pas : %d ; pas moyen par jeu : %.1f" % (tot, tot / max(1, len(lignes))))


if __name__ == "__main__":
    main()
