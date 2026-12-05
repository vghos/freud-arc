# -*- coding: utf-8 -*-
"""cache_regime.py (31/10, E129) : pourquoi le prefixe en cache de F7 tombe a 60 % en regime, contre 94 % chez F5.

Lit serve.log d'un bras : taux de cache, jetons recalcules par tranche de 15 min, usage du cache KV et etats Mamba de la meme tranche,
puis la part du temps du serveur passee a preremplir. Separe trois causes possibles :
  - pression du cache KV : le taux chute quand l'usage approche 1 ;
  - etats Mamba : le taux est bas des le debut, usage KV confortable ;
  - flux en surnombre : file d'attente non nulle.

    python analyse/cache_regime.py banc-temoin banc-f5
"""
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEURE = re.compile(r"^\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")
DECODE = re.compile(r"Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), mamba num: (\d+), mamba usage: ([\d.]+), accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PREFILL = re.compile(r"Prefill batch.*?#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")


def secondes(ligne):
    m = HEURE.match(ligne)
    return None if not m else int(m.group(3)) * 86400 + int(m.group(4)) * 3600 + int(m.group(5)) * 60 + int(m.group(6))


def lit(bras):
    d = {}
    t0 = None
    for ligne in open(os.path.join(RACINE, "resultats_kaggle", "banc_31", bras, "serve.log"), encoding="utf-8", errors="replace"):
        s = secondes(ligne)
        if s is None:
            continue
        p = PREFILL.search(ligne)
        q = DECODE.search(ligne) if not p else None
        if not p and not q:
            continue
        if t0 is None:
            t0 = s
        b = d.setdefault((s - t0) // 900, dict(new=0, cache=0, seq=0, usage=[], mamba=[], queue=[], run=[], debit=[], lignes_p=0))
        if p:
            b["seq"] += int(p.group(1))
            b["new"] += int(p.group(2))
            b["cache"] += int(p.group(3))
            b["lignes_p"] += 1
        else:
            b["run"].append(int(q.group(1)))
            b["usage"].append(float(q.group(3)))
            b["mamba"].append(int(q.group(4)))
            b["queue"].append(int(q.group(8)))
            b["debit"].append(float(q.group(7)))
    return d


def moyenne(v):
    return sum(v) / len(v) if v else 0


def main():
    vitesse = 12349.0   # jetons/s de preremplissage mesures en lots de 8 Ki et plus (analyse/cout_prefill.py)
    for bras in sys.argv[1:] or ("banc-temoin", "banc-f5"):
        d = lit(bras)
        print("\n%s" % bras)
        print("min   cache%%  new(M)  seq  usageKV  mamba  file  en vol  debit")
        for k in sorted(d):
            b = d[k]
            total = b["new"] + b["cache"]
            print("%4d  %5.1f  %6.2f %4d   %.3f  %5.1f %5.2f  %5.1f  %5.0f" % (k * 15, 100 * b["cache"] / max(1, total), b["new"] / 1e6, b["seq"], moyenne(b["usage"]),
                                                                       moyenne(b["mamba"]), moyenne(b["queue"]), moyenne(b["run"]), moyenne(b["debit"])))
        new = sum(b["new"] for b in d.values())
        print("total recalcule %.1f M, soit %.0f s de preremplissage a %d jetons/s (%.0f %% de %d s)" % (new / 1e6, new / vitesse, vitesse, 100 * new / vitesse / max(1, 900 * len(d)), 900 * len(d)))


if __name__ == "__main__":
    main()
