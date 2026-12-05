# -*- coding: utf-8 -*-
"""QUE RECALCULE LE SERVEUR A CHAQUE ECHANGE ? (30/10/2026)

POURQUOI. serve.log de la passe de 2 h : 10,8 M de jetons preremplis pour 4,3 M generes. Le preremplissage bloque le
decodage de toutes les parties (pas de mixed chunk sous MTP). On veut trois nombres :
  1. le temps GPU reel du preremplissage : on le lit par les ecarts d'horodatage des lignes « Prefill batch » ;
  2. la cause : vidanges (gros recalculs) contre petits restes de chaque echange ;
  3. le partage par taille de lot ; la reprise de la sortie du modele, requete par requete, est dans analyse/requetes_serveur.py.

Source : serve.log.

    python analyse/cout_prefill.py
"""
import os
import re
import statistics

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSE = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h")
PREFILL = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*input throughput \(token/s\): ([\d.]+)")
DECODE = re.compile(r"Decode batch, #running-req: (\d+).*gen throughput \(token/s\): ([\d.]+)")


def main():
    lots = []
    for l in open(os.path.join(PASSE, "serve.log"), encoding="utf-8", errors="replace"):
        m = PREFILL.search(l)
        if m:
            lots.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))))
    grands = [x for x in lots if x[1] >= 4096]
    print("lots >= 4 Ki : %d, debit %s" % (len(grands), [round(q) for q in statistics.quantiles([x[3] for x in grands], n=10)]))
    # le 9e decile est un artefact (lots tres courts) : le debit soutenu se lit sur la mediane des lots pleins
    plein = statistics.median(x[3] for x in lots if x[1] >= 8192)
    print("debit soutenu (mediane des lots >= 8 Ki) : %.0f jetons/s" % plein)
    total = sum(x[1] for x in lots)
    print("recalcule %.2f M ; a %.0f j/s : %.0f s, %.1f %% de 7 200 s" % (total / 1e6, plein, total / plein, 100 * total / plein / 7200))
    for a, b in ((0, 512), (512, 2048), (2048, 4096), (4096, 8192), (8192, 10 ** 9)):
        g = [x for x in lots if a <= x[1] < b]
        print("  lot %6d-%-10d : %5d lots, %6.2f M jetons (%4.1f %%), repris par lot %7.0f" % (
            a, b, len(g), sum(x[1] for x in g) / 1e6, 100 * sum(x[1] for x in g) / total, statistics.mean(x[2] for x in g) if g else 0))


if __name__ == "__main__":
    main()
