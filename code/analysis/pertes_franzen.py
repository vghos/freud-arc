# -*- coding: utf-8 -*-
"""OU LE HARNAIS DE FRANZEN PERD SES TOURS (29/10/2026) : taxonomie mesuree sur nos 3 passes locales (3 097 tours).

Pour chaque reponse du modele : erreur Python (et son type), arret par un garde-fou, mort (GAME OVER), delai depasse, sortie
d'outil tronquee, reponse coupee (longueur). Plus, sur les plateaux des evenements : les morts REPETEES (meme plateau avant la
meme action fatale) et les actions sans effet REPETEES dans un plateau identique (ce que visent ARC3_DEATH_REPEAT_GUARD et
ARC3_NOOP_REPEAT_GUARD). Les jetons comptes sont ceux des reponses perdues (reflexion + code), estimes a 3,2 car./jeton.

    python analyse/pertes_franzen.py
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import fabrique_franzen as F                                                         # noqa: E402

EXC = re.compile(r"^(\w+(?:Error|Exception|Interrupt|Timeout|Exit))\b[:(]?(.{0,60})", re.M)


def jetons(r):
    return (len(r["reflexion"] or "") + len(r["texte"] or "") + sum(len((a.get("function") or {}).get("arguments", ""))
                                                                     for a in (r["meta"]["appels"] or []))) / 3.2


def main():
    c, tok = collections.Counter(), collections.Counter()
    types_err = collections.Counter()
    exemples = {}
    n_rep = 0
    tok_total = 0.0
    morts_rep = noop_rep = morts = noops = 0
    for passe, d in F.PASSES.items():
        for f in sorted(glob.glob(os.path.join(d, "transcripts", "*.txt"))):
            tours = F.lit_partie(f)
            for t in tours:
                for r in t["reponses"]:
                    n_rep += 1
                    j = jetons(r)
                    tok_total += j
                    res = r["resultat"] or ""
                    cats = []
                    if "Traceback (most recent call last)" in res:
                        cats.append("erreur_python")
                        m = EXC.findall(res)
                        cle = m[-1][0] if m else "?"
                        types_err[cle] += 1
                        exemples.setdefault(cle, (m[-1][1] if m else "")[:60])
                    if "stopped by the no-op guard" in res or "sequence was stopped before" in res:
                        cats.append("arret_garde")
                    if "GAME OVER" in res or "game_over" in res and "True" in res:
                        cats.append("mort")
                    if re.search(r"timed out|TimeoutError|time limit", res, re.I):
                        cats.append("delai")
                    if re.search(r"truncated|output was cut|\[\.\.\. \d+ characters omitted", res, re.I):
                        cats.append("sortie_tronquee")
                    if r["meta"]["finish_reason"] == "length":
                        cats.append("reponse_coupee")
                    if not (r["meta"]["appels"] or []):
                        cats.append("sans_appel")
                    for k in cats:
                        c[k] += 1
                        tok[k] += j
            # morts et actions sans effet repetees, depuis les evenements (plateau avant -> action -> plateau apres)
            ev = os.path.join(d, "artifacts", os.path.basename(f)[:-4] + "_events.jsonl")
            if not os.path.exists(ev):
                continue
            prec = None
            vus_mort, vus_noop = collections.Counter(), collections.Counter()
            for ligne in open(ev, encoding="utf-8"):
                try:
                    e = json.loads(ligne)
                except ValueError:
                    continue
                if e.get("type") != "action":
                    continue
                b = e.get("board")
                h = hashlib.sha1((b if isinstance(b, str) else json.dumps(b)).encode()).hexdigest()
                act = str(e.get("title") or "")
                if prec is not None:
                    hp, ap = prec
                    if str(e.get("state")) == "GAME_OVER":
                        morts += 1
                        vus_mort[(hp, act)] += 1
                    elif h == hp:
                        noops += 1
                        vus_noop[(hp, act)] += 1
                prec = (h, act)
            morts_rep += sum(n - 1 for n in vus_mort.values() if n > 1)
            noop_rep += sum(n - 1 for n in vus_noop.values() if n > 1)
    print("reponses du modele : %d ; jetons de reponse estimes : %.0f k" % (n_rep, tok_total / 1000))
    print("%-18s %7s %7s %10s %7s" % ("genre", "reponses", "part", "jetons (k)", "part"))
    for k in ("erreur_python", "arret_garde", "mort", "delai", "sortie_tronquee", "reponse_coupee", "sans_appel"):
        print("%-18s %7d %6.1f %% %10.0f %6.1f %%" % (k, c[k], 100 * c[k] / n_rep, tok[k] / 1000, 100 * tok[k] / tok_total))
    print("\nerreurs Python par type :")
    for k, n in types_err.most_common(12):
        print("  %5d  %-22s ex. %s" % (n, k, exemples.get(k, "")))
    print("\nevenements : morts %d (dont REPETEES depuis le meme plateau et la meme action : %d) ; actions sans effet %d (dont "
          "REPETEES dans le meme plateau : %d)" % (morts, morts_rep, noops, noop_rep))


if __name__ == "__main__":
    main()
