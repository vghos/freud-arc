# -*- coding: utf-8 -*-
"""BANC MOTEUR (30/10, E123) : lecture des journaux de la seance Colab, au-dela des moyennes de banc_moteur.json.

POURQUOI. Sur la premiere lecture, T = 0,3 et le rejet gagnent 6 % d'acceptation sans gagner de debit. Un pas ne devrait pas s'allonger
parce que plus de jetons sont acceptes : il verifie 4 positions par requete quoi qu'il arrive. Avant de conclure, on separe ce qui
se confond dans `gen throughput` : les pas de decodage purs (fenetres de 40 pas sans preremplissage) et le temps pris par le
preremplissage entre deux fenetres. On lit aussi l'etat de la carte, pour ecarter un bridage.

    python analyse/banc_moteur.py [dossier]
"""
import collections
import csv
import datetime
import json
import os
import re
import statistics as st
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAUT = os.path.join(RACINE, "resultats_kaggle", "colab_banc_moteur", "banc_moteur")
LIGNE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (Decode batch|Prefill batch), (.*)$", re.M)
DECODE = re.compile(r"#running-req: (\d+).*?accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PREFILL = re.compile(r"#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
FICHIERS = {"A": "serveur.log", "R": "serveur_R.log", "A2": "serveur_A2.log", "K8": "serveur_K8.log", "K6": "serveur_K6.log",
            "M": "serveur_M.log", "S2": "serveur_S2.log", "G": "serveur_G.log"}
PLEINE = 14


def lit(chemin):
    t = open(chemin, encoding="utf-8", errors="replace").read()
    ev = []
    for quand, genre, reste in LIGNE.findall(t):
        s = datetime.datetime.strptime(quand, "%Y-%m-%d %H:%M:%S").timestamp()
        if genre == "Decode batch":
            m = DECODE.search(reste)
            if m:
                ev.append(("d", s, int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))))
        else:
            m = PREFILL.search(reste)
            if m:
                ev.append(("p", s, int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return ev


def periodes(ev, ecart=8):
    """Decoupe le journal en mesures : un trou de plus de `ecart` secondes sans decodage separe deux mesures."""
    blocs, cur = [], []
    for e in ev:
        if cur and e[1] - cur[-1][1] > ecart:
            blocs.append(cur)
            cur = []
        cur.append(e)
    if cur:
        blocs.append(cur)
    return [b for b in blocs if sum(1 for e in b if e[0] == "d") >= 10]


def analyse(bloc):
    dec = [e for e in bloc if e[0] == "d" and e[2] >= PLEINE]
    if len(dec) < 5:
        return None
    # fenetres de 40 pas sans aucune ligne de preremplissage entre deux decodages consecutifs
    pures, avec = [], []
    for a, b in zip(bloc, bloc[1:]):
        pass
    indices = [i for i, e in enumerate(bloc) if e[0] == "d"]
    for i, j in zip(indices, indices[1:]):
        x, y = bloc[i], bloc[j]
        if y[2] < PLEINE:
            continue
        duree = y[1] - x[1]
        if j == i + 1:
            pures.append((duree, y[2], y[3], y[4]))
        else:
            avec.append((duree, y[2], y[3], y[4]))
    pre = sum(e[3] for e in bloc if e[0] == "p")
    r = dict(fenetres=len(dec), pures=len(pures), avec_pre=len(avec), recalcule=pre, cache=sum(e[4] for e in bloc if e[0] == "p"), duree=bloc[-1][1] - bloc[0][1])
    if pures:
        d = st.mean(p[0] for p in pures)
        a = st.mean(p[2] for p in pures)
        n = st.mean(p[1] for p in pures)
        r.update(ms_pas=1000 * d / 40, accept=a, requetes=n, debit_calcule=n * a * 40 / d, debit_journal=st.mean(p[3] for p in pures))
    if avec:
        r.update(debit_avec_pre=st.mean(p[3] for p in avec))
    return r


def main():
    dossier = sys.argv[1] if len(sys.argv) > 1 else DEFAUT
    print("%-4s %-3s %8s %6s %6s %6s %7s %7s %8s %8s %9s %9s" % ("cfg", "no", "duree", "pures", "+pre", "req", "accept", "ms/pas", "debit", "journal", "avec_pre", "recalcule"))
    for cfg, f in FICHIERS.items():
        p = os.path.join(dossier, f)
        if not os.path.exists(p):
            continue
        for n, bloc in enumerate(periodes(lit(p))):
            r = analyse(bloc)
            if r is None or "ms_pas" not in r:
                continue
            print("%-4s %-3d %8.0f %6d %6d %6.2f %7.3f %7.2f %8.0f %8.0f %9.0f %9d" % (
                cfg, n, r["duree"], r["pures"], r["avec_pre"], r["requetes"], r["accept"], r["ms_pas"], r["debit_calcule"], r["debit_journal"],
                r.get("debit_avec_pre", 0), r["recalcule"]))
    g = collections.defaultdict(list)
    chemin = os.path.join(dossier, "gpu.csv")
    if os.path.exists(chemin):
        for ligne in csv.reader(open(chemin, encoding="utf-8")):
            try:
                g[ligne[1].strip()].append([float(x) for x in ligne[2:]])
            except ValueError:
                pass
        print("\ncarte (charge > 80 %) : utilisation, memoire Mio, puissance W, frequence GPU, frequence memoire, temperature")
        for cfg, v in g.items():
            v = [x for x in v if x[0] > 80]
            if v:
                print("%-10s n %4d  %s" % (cfg, len(v), "  ".join("%8.0f" % st.mean(c) for c in zip(*v))))


if __name__ == "__main__":
    main()
