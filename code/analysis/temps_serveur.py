# -*- coding: utf-8 -*-
"""OU VA LE TEMPS DU SERVEUR ? (30/10/2026) Lecture de serve.log de la passe de 2 h de Franzen.

POURQUOI. Le livre (entree 74) explique 72-75 % d'un pas par la bande passante memoire. Le reste, et le temps passe a
preremplir (reprise apres vidange, images, contextes evinces), ne sont pas chiffres. Si le preremplissage pese lourd, la
reprise du cache vaut plus qu'un reglage de decodage.

Mesure : lignes « Decode batch » (debit, acceptation, usage du cache, file) et « Prefill batch » (jetons recalcules).

    python analyse/temps_serveur.py [serve.log]
"""
import collections
import os
import re
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAUT = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h", "serve.log")
HEURE = re.compile(r"^\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")


def secondes(ligne):
    m = HEURE.match(ligne)
    return None if not m else int(m.group(4)) * 3600 + int(m.group(5)) * 60 + int(m.group(6))


def main():
    chemin = sys.argv[1] if len(sys.argv) > 1 else DEFAUT
    dec, pre = [], []
    exemples = {}
    for l in open(chemin, encoding="utf-8", errors="replace"):
        if "Decode batch" in l:
            exemples.setdefault("d", l.strip())
            dec.append(l)
        elif "Prefill batch" in l:
            exemples.setdefault("p", l.strip())
            pre.append(l)
    print(exemples.get("d", "")[:400])
    print(exemples.get("p", "")[:400])
    print("lignes Decode %d, Prefill %d" % (len(dec), len(pre)))

    def champ(motif, l, type_=float):
        m = re.search(motif, l)
        return None if not m else type_(m.group(1))

    debit = [champ(r"gen throughput \(token/s\): ([\d.]+)", l) for l in dec]
    accept = [champ(r"accept len: ([\d.]+)", l) for l in dec]
    usage = [champ(r"token usage: ([\d.]+)", l) for l in dec]
    run = [champ(r"#running-req: (\d+)", l, int) for l in dec]
    file_ = [champ(r"#queue-req: (\d+)", l, int) for l in dec]
    for nom, v in (("debit", debit), ("accept", accept), ("usage", usage), ("requetes", run), ("file", file_)):
        v = [x for x in v if x is not None]
        if v:
            print("%-9s moyenne %8.2f  mediane %8.2f  max %8.2f" % (nom, statistics.mean(v), statistics.median(v), max(v)))

    nouveaux = [champ(r"#new-token: (\d+)", l, int) or 0 for l in pre]
    repris = [champ(r"#cached-token: (\d+)", l, int) or 0 for l in pre]
    print("prefill : %.2f M jetons recalcules, %.2f M repris du cache (%.1f %% repris)" % (
        sum(nouveaux) / 1e6, sum(repris) / 1e6, 100 * sum(repris) / max(1, sum(repris) + sum(nouveaux))))
    debit_pre = [champ(r"input throughput \(token/s\): ([\d.]+)", l) for l in pre]
    debit_pre = [x for x in debit_pre if x]
    if debit_pre:
        print("debit de preremplissage : moyenne %.0f, mediane %.0f jetons/s" % (statistics.mean(debit_pre), statistics.median(debit_pre)))
        total = sum(nouveaux)
        tmoy = total / statistics.median(debit_pre)
        print("temps de preremplissage estime : %.0f s (au debit median), soit %.1f %% de 7 200 s" % (tmoy, 100 * tmoy / 7200))
    hist = collections.Counter()
    for n in nouveaux:
        hist[min(n // 2048, 8)] += n
    print("jetons recalcules par taille de lot (2 Ki) :", {k * 2: "%.2f M" % (v / 1e6) for k, v in sorted(hist.items())})


if __name__ == "__main__":
    main()
