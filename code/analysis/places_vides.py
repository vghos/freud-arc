# Les places sont-elles pleines en regime sature ? Temps par nombre de requetes en cours, file, part du decodage (serve.log).
# Usage : python analyse/places_vides.py [bras...]
import re, sys, datetime as dt
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
R = "E:/arc-agi-3/resultats_kaggle/banc_31/"
D = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), mamba num: (\d+), mamba usage: ([\d.]+), accept len: ([\d.]+), accept rate: ([\d.]+), cuda graph: \w+, gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
P = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), full token usage: ([\d.]+), mamba usage: ([\d.]+), #running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), cuda graph: \w+, input throughput \(token/s\): ([\d.]+)")
T = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
bras = sys.argv[1:] or ["banc-r416n22mem", "banc-r416n22mem-d72e", "banc-r416n24mem"]
for b in bras:
    dec, pre = [], []
    for l in open(R + b + "/serve.log", encoding="utf-8", errors="replace"):
        m = D.match(l)
        if m:
            dec.append((T(m[1]), int(m[2]), float(m[3]) / 1e6, float(m[4]), float(m[7]), float(m[9]), int(m[10])))
            continue
        m = P.match(l)
        if m:
            pre.append((T(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[7]), int(m[8])))
    d, p = np.array(dec), np.array(pre)
    t0 = d[0, 0]
    # fenetre saturee : de +10 min a +60 min (avant que les jeux finis ne liberent des places)
    s = (d[:, 0] >= t0 + 600) & (d[:, 0] <= t0 + 3600)
    x = d[s]
    print("==", b, "lignes decode", len(x), "duree", int(x[-1, 0] - x[0, 0]), "s")
    dtv = np.diff(x[:, 0], prepend=x[0, 0])
    n = x[:, 1]
    vals, cts = np.unique(n, return_counts=True)
    print("  requetes en cours : moy %.2f ; par ligne de journal :" % n.mean(), {int(v): int(c) for v, c in zip(vals, cts) if c >= 8})
    print("  file : moy %.2f, part des lignes a file 0 : %.2f" % (x[:, 6].mean(), (x[:, 6] == 0).mean()))
    # 40 pas par ligne : temps de decodage implicite = 40 * n * acc / debit quand debit est pur ; ici temps total = somme dt
    gen = (40 * x[:, 1] * x[:, 4]).sum()
    tot = x[-1, 0] - x[0, 0]
    pas = 18.5 + 1.35 * n
    tdec = (40 * pas / 1000).sum()
    print("  jetons generes (40 pas par ligne) %.2f M, debit %.0f j/s ; temps de decodage estime %.0f s = %.0f %% du temps" % (gen / 1e6, gen / tot, tdec, 100 * tdec / tot))
    q = (p[:, 0] >= x[0, 0]) & (p[:, 0] <= x[-1, 0])
    y = p[q]
    print("  prefill : %d lots, %.2f M jetons neufs, soit %.0f j/s ; %.0f %% du temps a 12 300 j/s ; par lot : %d jetons" % (len(y), y[:, 2].sum() / 1e6, y[:, 2].sum() / tot, 100 * y[:, 2].sum() / 12300 / tot, y[:, 2].mean()))
    gros = y[:, 2] >= 8192
    print("  lots >= 8 192 jetons : %.0f %% des jetons neufs" % (100 * y[gros, 2].sum() / y[:, 2].sum()))
