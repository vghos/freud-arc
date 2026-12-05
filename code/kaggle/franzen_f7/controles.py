# -*- coding: utf-8 -*-
"""CONTROLES DE LA SAUVEGARDE DE F7 (relectures/n17/SYNTHESE_N17.md, E114) : zero tolerance, lus dans serve.log.

    python kaggle/franzen_f7/controles.py <chemin de serve.log> [--regime]

Sans --regime : seulement ce qui se voit au demarrage. Rend le code 0 si tout passe ; ecrit le verdict en JSON sur la
derniere ligne de la sortie (lu par kaggle/lance_banc.py).
"""
import json
import os
import re
import statistics
import sys

ATTENDU_BS = 16
CAPACITE_MIN = 1500000          # 16 requetes en cours : ~1,2 a 1,4 M jetons ; le moteur plafonne sans erreur a sa valeur profilee
MEM_MIN = 3.5
ATTENDUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendus.json")
if os.path.exists(ATTENDUS):    # ecrit par genere.py : avec REAP, les places et la capacite changent (E125)
    _a = json.load(open(ATTENDUS, encoding="utf-8"))
    ATTENDU_BS, CAPACITE_MIN, MEM_MIN = _a["bs"], _a["capacite"], _a["memoire"]
ACCEPT_MIN = 2.5
USAGE_MAX = 0.92
MAMBA_MAX = 0.9
CACHE_MIN = 0.90
INTERDITS = ("KV cache pool is full", "stash not allocated", "max_running_requests is capped")
DECODE = re.compile(r"Decode batch, #running-req: (\d+), #full token: \d+, full token usage: ([\d.]+), mamba num: \d+, "
                    r"mamba usage: ([\d.]+), accept len: ([\d.]+), .*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PREFILL = re.compile(r"Prefill batch, #new-seq: \d+, #new-token: (\d+), #cached-token: (\d+)")


def centile(xs, q):
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))]


def controle(texte, regime):
    res = []

    def note(nom, ok, valeur):
        res.append({"controle": nom, "ok": bool(ok), "valeur": valeur})

    captures = re.findall(r"Capture target verify CUDA graph begin\. backend=full, num_tokens_per_req=\d+, bs=\[([\d, ]+)\]", texte)
    bs = [int(x) for x in captures[0].split(",")] if captures else []
    note("liste de capture jusqu'a %d" % ATTENDU_BS, bs and max(bs) >= ATTENDU_BS, bs)
    note("surcouche NVFP4 active", "KV4: QSA NVFP4 KV enabled" in texte, "KV4: QSA NVFP4 KV enabled" in texte)
    m = re.search(r"max_total_num_tokens=(\d+)", texte)
    note("capacite du cache >= %d" % CAPACITE_MIN, m is not None and int(m.group(1)) >= CAPACITE_MIN, int(m.group(1)) if m else None)
    mems = [float(x) for x in re.findall(r"Capture draft [a-z]+ CUDA graph end\..*?avail mem=([\d.]+) GB", texte)]
    note("memoire libre >= %.1f Go apres les graphes" % MEM_MIN, mems and mems[-1] >= MEM_MIN, mems[-1] if mems else None)
    for mot in INTERDITS:
        note("absent : %s" % mot, mot not in texte, texte.count(mot))
    if regime:
        d = [(int(a), float(b), float(c), float(e), float(f), int(g)) for a, b, c, e, f, g in DECODE.findall(texte)]
        en_charge = [x for x in d if x[0] >= 8]
        note("regime atteint (lignes de decodage en charge)", len(en_charge) >= 20, len(en_charge))
        if en_charge:
            note("requetes de front : p90 >= %d" % (ATTENDU_BS - 2), centile([x[0] for x in en_charge], 0.9) >= ATTENDU_BS - 2,
                 centile([x[0] for x in en_charge], 0.9))
            note("cache : p95 < %.2f" % USAGE_MAX, centile([x[1] for x in en_charge], 0.95) < USAGE_MAX, centile([x[1] for x in en_charge], 0.95))
            note("Mamba : p95 < %.1f" % MAMBA_MAX, centile([x[2] for x in en_charge], 0.95) < MAMBA_MAX, centile([x[2] for x in en_charge], 0.95))
            note("accept len >= %.1f" % ACCEPT_MIN, statistics.mean(x[3] for x in en_charge) >= ACCEPT_MIN, round(statistics.mean(x[3] for x in en_charge), 3))
            note("debit (information, jetons/s)", True, round(statistics.mean(x[4] for x in en_charge)))
        p = PREFILL.findall(texte)
        neufs, caches = sum(int(a) for a, _ in p), sum(int(b) for _, b in p)
        note("prefixe en cache >= %.0f %%" % (100 * CACHE_MIN), neufs + caches > 0 and caches / (neufs + caches) >= CACHE_MIN,
             round(caches / (neufs + caches), 3) if neufs + caches else None)
    return res


def main():
    texte = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    res = controle(texte, "--regime" in sys.argv)
    for r in res:
        print("%-4s %-52s %s" % ("OK" if r["ok"] else "ECHEC", r["controle"], r["valeur"]))
    ok = all(r["ok"] for r in res)
    print(json.dumps({"ok": ok, "echecs": [r["controle"] for r in res if not r["ok"]]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
