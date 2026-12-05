#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sonde_effort.py (29/10) : l'effort de reflexion « medium » / « low » contre « xhigh », sur de vraies requetes (E115).

POURQUOI (Sonnet, n° 17) : l'effort « medium » est le seul levier qui puisse depasser +10 % ; il est rentable si le progres
par tour reste au-dessus de ~0,78 de celui de « xhigh ». Avant le banc de jeux, on mesure ici le mecanisme : sur les
exemples reserves (eval_petit_texte.jsonl : invite rendue en « xhigh », puis la reponse reellement jouee), on refait
generer le serveur avec la ligne d'effort du prompt systeme changee, et l'on compte :
  - les jetons generes par appel (et ceux de la reflexion) ;
  - la part de reponses coupees (max_new_tokens atteint) et sans appel d'outil ;
  - l'accord de la PREMIERE ACTION avec celle reellement jouee (exemples dont la reponse jouee appelle action()) ;
  - la longueur d'acceptation du brouillon MTP (jetons / verifications rendues par le serveur), par effort.
Sans images (version texte des exemples) : mesure relative entre efforts, pas absolue.

Avec --temperatures 0.7,0.5 (E118) : memes mesures, a effort xhigh (invite exacte), en changeant la temperature : l'acceptation
du brouillon MTP monte quand l'echantillonnage se resserre, donc le debit, sans memoire en plus.

    python sonde_effort.py --url http://127.0.0.1:8000 --eval eval_petit_texte.jsonl --tokenizer <dossier du modele>
                           --out <dossier> [--efforts xhigh,medium,low] [--n 60] [--fils 10] [--etiquette lancement1]
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import statistics as st
import time
import urllib.request

XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
         "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n")
LIGNES = {
    "xhigh": XHIGH,
    "medium": "",   # le gabarit de Flash-Next n'ajoute aucune consigne en « medium »
    "low": ("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
            "without unnecessary elaboration.\n\n"),
}
ACTION = re.compile(r"""action\(\s*\[?\s*(?:['"]([A-Za-z0-9_]+)['"]|([A-Za-z_][A-Za-z0-9_]*))""")


def premiere_action(texte):
    """Premiere action appelee dans le code de l'appel d'outil (None s'il n'y en a pas)."""
    m = re.search(r"<parameter=code>(.*?)(</parameter>|$)", texte, re.S)
    code = m.group(1) if m else ""
    a = ACTION.search(code)
    if not a:
        return None
    return a.group(1).upper() if a.group(1) else "VAR"   # variable : nom non comparable


def analyse(texte):
    reflexion = texte.split("</think>")[0] if "</think>" in texte else texte
    return {"car_reflexion": len(reflexion), "appel": "<tool_call>" in texte or "<function=" in texte,
            "action": premiere_action(texte)}


def genere(url, ids, max_new, graine, temperature=0.7):
    corps = {"input_ids": ids, "sampling_params": {"temperature": temperature, "top_p": 0.95, "top_k": 20,
                                                   "max_new_tokens": max_new, "sampling_seed": graine}}
    req = urllib.request.Request(url + "/generate", data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        rep = json.loads(r.read())
    meta = rep.get("meta_info", {})
    fin = meta.get("finish_reason")
    coupe = (fin.get("type") if isinstance(fin, dict) else str(fin)) == "length"
    # verifications du brouillon MTP (jetons / verifications = longueur d'acceptation de CETTE requete)
    return (rep.get("text", ""), int(meta.get("completion_tokens", 0)), coupe, time.time() - t,
            int(meta.get("spec_verify_ct") or 0), rep.get("output_ids"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--tokenizer", required=True, help="dossier contenant tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--efforts", default="xhigh,medium,low")
    ap.add_argument("--temperatures", default="", help="liste de temperatures (effort xhigh) ; remplace --efforts")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--fils", type=int, default=10)
    ap.add_argument("--max_new", type=int, default=8192)
    ap.add_argument("--etiquette", default="lancement1")
    ap.add_argument("--repetitions", type=int, default=1, help="E123 : tirages par exemple, pour un regime stable sur toute la mesure")
    ap.add_argument("--graine", type=int, default=1000)
    ap.add_argument("--sortie_ids", default="", help="E123 : ecrit l'invite et les jetons generes, pour sonde_calibrage.py")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
    exemples = [json.loads(l) for l in open(a.eval, encoding="utf-8")][: a.n]
    temperatures = {"T%g" % float(t): float(t) for t in a.temperatures.split(",") if t}
    modes = list(temperatures) or a.efforts.split(",")
    taches, aller_retour = [], 0
    for k, ex in enumerate(exemples):
        invite = ex["ids"][: ex["n_prompt"]]
        reference = analyse(tk.decode(ex["ids"][ex["n_prompt"]:], skip_special_tokens=False))
        texte = tk.decode(invite, skip_special_tokens=False)
        if XHIGH not in texte:
            continue
        for effort in modes:
            if effort == "xhigh" or effort in temperatures:
                ids = invite                                   # l'invite exacte
            else:
                ids = tk.encode(texte.replace(XHIGH, LIGNES[effort], 1), add_special_tokens=False).ids
            for r in range(a.repetitions):
                taches.append((k, effort, ids, reference, r))
        aller_retour += tk.encode(texte, add_special_tokens=False).ids == invite
    print("[effort] %d exemples, %d generations ; aller-retour exact du texte : %d/%d"
          % (len(exemples), len(taches), aller_retour, len(exemples)), flush=True)
    res = []
    t0 = time.time()
    sortie_ids = open(a.sortie_ids, "w", encoding="utf-8") if a.sortie_ids else None
    with cf.ThreadPoolExecutor(a.fils) as ex:
        futurs = {ex.submit(genere, a.url, ids, a.max_new, a.graine + k + 10000 * r, temperatures.get(effort, 0.7)): (k, effort, ref, r, ids)
                  for k, effort, ids, ref, r in taches}
        for f in cf.as_completed(futurs):
            k, effort, ref, r, ids = futurs[f]
            try:
                texte, n_jetons, coupe, sec, verifs, sortie = f.result()
            except Exception as e:
                res.append({"k": k, "r": r, "effort": effort, "erreur": repr(e)[:300]})
                continue
            an = analyse(texte)
            res.append({"k": k, "r": r, "effort": effort, "jetons": n_jetons, "coupe": coupe, "secondes": round(sec, 1), "verifs": verifs,
                        "car_reflexion": an["car_reflexion"], "appel": an["appel"], "action": an["action"],
                        "action_reference": ref["action"], "texte_debut": texte[:300]})
            if sortie_ids:
                # les jetons rendus par le serveur ; a defaut le texte retokenise, moins fidele sur les jetons speciaux
                sortie = sortie or tk.encode(texte, add_special_tokens=False).ids
                sortie_ids.write(json.dumps({"k": k, "r": r, "invite": ids, "sortie": sortie}) + "\n")
    if sortie_ids:
        sortie_ids.close()
    duree = time.time() - t0
    synthese = {}
    for effort in modes:
        r = [x for x in res if x["effort"] == effort and "erreur" not in x]
        if not r:
            continue
        avec_ref = [x for x in r if x["action_reference"] not in (None, "VAR")]
        synthese[effort] = {
            "n": len(r), "erreurs": sum(1 for x in res if x["effort"] == effort and "erreur" in x),
            "jetons_moyen": round(st.mean(x["jetons"] for x in r), 1), "jetons_median": st.median(x["jetons"] for x in r),
            "car_reflexion_moyen": round(st.mean(x["car_reflexion"] for x in r)),
            "coupees": round(sum(x["coupe"] for x in r) / len(r), 3), "avec_appel": round(sum(x["appel"] for x in r) / len(r), 3),
            "accord_premiere_action": (round(sum(x["action"] == x["action_reference"] for x in avec_ref) / len(avec_ref), 3)
                                       if avec_ref else None),
            "n_avec_action_reference": len(avec_ref),
            "acceptation_mtp": (round(sum(x["jetons"] for x in r) / sum(x["verifs"] for x in r), 3)
                                if sum(x["verifs"] for x in r) else None),
        }
    base = synthese.get(modes[0], {}).get("jetons_moyen")
    for effort, s in synthese.items():
        if base:
            s["jetons_vs_xhigh"] = round(s["jetons_moyen"] / base, 3)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"etiquette": a.etiquette, "synthese": synthese, "details": res, "secondes": round(duree),
               "debit_client": round(sum(x.get("jetons", 0) for x in res) / max(duree, 1e-9), 1)},
              open(os.path.join(a.out, "effort_%s.json" % a.etiquette), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[effort] %s en %.0f s :" % (a.etiquette, duree))
    for effort, s in synthese.items():
        print("   %-7s %s" % (effort, json.dumps(s, ensure_ascii=False)), flush=True)


if __name__ == "__main__":
    main()
