#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sonde_calibrage.py (30/10, E123) : un changement d'echantillonnage laisse-t-il la distribution du modele intacte ?

POURQUOI. L'echantillonnage par rejet doit generer exactement comme la verification « cible seule » : seule l'acceptation change.
Un noyau jamais essaye sur ce modele peut pourtant biaiser les sorties sans rien casser. On compare donc, sur le meme serveur et
les memes invites, la NLL (temperature 1) des jetons generes par les deux configurations : deux echantillons de la meme
distribution donnent la meme NLL moyenne, a l'erreur type pres. Un ecart trop grand signale un biais, quel que soit son sens.

    python sonde_calibrage.py --url http://127.0.0.1:8000 --a sorties_A.jsonl --b sorties_R.jsonl --out calibrage.json [--n 60]

Entree : les fichiers ecrits par sonde_effort.py --sortie_ids (k, r, invite, sortie).
"""
import argparse
import json
import math
import statistics as st
import urllib.request


def nll(url, invite, sortie):
    """NLL moyenne des jetons de sortie, sous le modele a temperature 1, en les repassant en entree."""
    debut = len(invite) - 1
    ids = invite + sortie
    corps = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}, "return_logprob": True,
             "logprob_start_len": debut}
    req = urllib.request.Request(url + "/generate", data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        rep = json.loads(r.read())
    rep = rep[0] if isinstance(rep, list) else rep
    il = rep["meta_info"]["input_token_logprobs"]
    jetons = [x[1] for x in il]
    for d in (debut, debut + 1):       # le serveur commence en k ou en k + 1, comme dans sonde_nll_serveur.py
        if jetons == ids[d:]:
            break
    else:
        raise RuntimeError("jetons rendus differents des jetons envoyes (%d rendus, depuis %d)" % (len(jetons), debut))
    par_pos = {d + i: x[0] for i, x in enumerate(il)}
    v = [-float(par_pos[p]) for p in range(len(invite), len(ids)) if par_pos.get(p) is not None]
    return sum(v) / len(v), len(v)


def charge(chemin):
    return {(d["k"], d["r"]): d for d in map(json.loads, open(chemin, encoding="utf-8")) if d.get("sortie")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    A, B = charge(a.a), charge(a.b)
    communs = sorted(set(A) & set(B))[: a.n]
    ecarts, na, nb, ta, tb = [], [], [], 0, 0
    for c in communs:
        if A[c]["invite"] != B[c]["invite"]:
            raise RuntimeError("invites differentes pour %r : la comparaison ne vaut rien" % (c,))
        x, nx = nll(a.url, A[c]["invite"], A[c]["sortie"])
        y, ny = nll(a.url, B[c]["invite"], B[c]["sortie"])
        na.append(x)
        nb.append(y)
        ta += nx
        tb += ny
        ecarts.append(y - x)
    et = st.stdev(ecarts) / math.sqrt(len(ecarts)) if len(ecarts) > 1 else float("nan")
    res = {"paires": len(ecarts), "jetons_a": ta, "jetons_b": tb, "nll_a": round(st.mean(na), 4), "nll_b": round(st.mean(nb), 4),
           "ecart_apparie": round(st.mean(ecarts), 4), "erreur_type": round(et, 4), "ecart_relatif": round(st.mean(ecarts) / st.mean(na), 4)}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("[calibrage] %s" % json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
