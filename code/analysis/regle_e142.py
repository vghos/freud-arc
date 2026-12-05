# -*- coding: utf-8 -*-
"""regle_e142.py (1/11/2026, relecture n23) : applique la regle E142 (JOURNAL_ESSAIS.md, ligne E142) aux resultats du banc de debit Colab de F10.

    python analyse/regle_e142.py [--dossier DIR] [--ancien DIR] [--gain-prevu 0.034] [--sortie PREFIXE]

DIR = resultats_kaggle/colab_banc_debit/banc_debit (le dossier `banc_debit` du jeu `freud-arc-resultats-colab`, telecharge) ; ANCIEN = resultats_kaggle/colab_banc_jeux/banc_jeux (banc du 1/11, F9 a 24 places).

Regle E142 (ecrite avant tout resultat) : F10 = F9 + configuration B (26 places / 28 flux / 134 etats / fraction 0,985 / fenetre (108+12)*1024) si
  (1) demarrage propre sur B (pas de repli), 0 trace, >= 2,5 Go libres apres la capture des graphes, serveur vivant jusqu'au bout, fumee reussie ;
  (2) debit ssature (methode de analyse/sante_banc_jeux.py : lignes Decode batch, hors 10 premieres et 5 dernieres minutes) >= 1 080 j/s x (1 + gain prevu / 2) = 1 098 j/s pour +3,4 % prevu ;
  (3) KV p99 <= 0,92, 0 preemption, pertes de cache <= 0,5 % ;
  (4) si la fenetre change : niveaux a budget egal par jeu >= 0,9 x ceux du banc du 1/11. Precision du coordinateur (1/11, 21:05 UTC) : les DEUX bancs sont tronques au meme budget
      B_g = min(budget moyen par passe de l'ancien banc, budget moyen par passe du nouveau banc) pour chaque jeu (troncature par actions_per_level : fonction `franchissements` de sante_banc_jeux.py) ;
      on additionne sur les 25 jeux ; rapport nouveau / ancien >= 0,90 ; le rapport jeu par jeu et le poids Sigma i sont imprimes.
Sinon F10 = F9 v1.
"""
import argparse
import datetime as dt
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
R = os.path.join(RACINE, "resultats_kaggle")
NOUVEAU = os.path.join(R, "colab_banc_debit", "banc_debit")
ANCIEN = os.path.join(R, "colab_banc_jeux", "banc_jeux")

# --- copie EXACTE des expressions et fonctions de analyse/sante_banc_jeux.py (meme methode que le banc du 1/11)
D = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), mamba num: (\d+), mamba usage: ([\d.]+), accept len: ([\d.]+), accept rate: ([\d.]+), cuda graph: \w+, gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
P = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")


def T(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def serveur(chemin, t0, t1, tranche=900):
    dec, pre = [], []
    for l in open(chemin, encoding="utf-8", errors="replace"):
        m = D.match(l)
        if m:
            t = T(m[1])
            if t0 <= t <= t1:
                dec.append((t, int(m[2]), float(m[4]), float(m[7]), int(m[10])))
            continue
        m = P.match(l)
        if m:
            t = T(m[1])
            if t0 <= t <= t1:
                pre.append((t, int(m[3])))
    d, p = np.array(dec), np.array(pre)
    if len(d) == 0:
        return None
    duree = t1 - t0
    gen = 40 * d[:, 1] * d[:, 3]
    out = dict(duree=duree, lignes=len(d), debit=gen.sum() / duree, places=d[:, 1].mean(), file=d[:, 4].mean(), kv_p99=np.percentile(d[:, 2], 99), kv_max=d[:, 2].max(), kv_moy=d[:, 2].mean(),
               accept=(d[:, 1] * d[:, 3]).sum() / d[:, 1].sum(), neuf=(p[:, 1].sum() / duree) if len(p) else 0.0, rapport=(p[:, 1].sum() / gen.sum()) if len(p) else 0.0)
    tr = []
    for a in np.arange(t0, t1, tranche):
        s = (d[:, 0] >= a) & (d[:, 0] < a + tranche)
        if s.sum():
            tr.append("%.0f" % (gen[s].sum() / min(tranche, t1 - a)))
    out["tranches"] = " ".join(tr)
    return out


def ouvre(f):
    return gzip.open(f, "rt", encoding="utf-8", errors="replace") if f.endswith(".gz") else open(f, encoding="utf-8", errors="replace")


def pertes(fichiers, cle_p="p", cle_c="c"):
    tot = sans = 0
    for f in fichiers:
        prev = None
        for l in ouvre(f):
            try:
                x = json.loads(l)
            except ValueError:
                continue
            p, c = x.get(cle_p), x.get(cle_c) or 0
            if p is None:
                continue
            tot += 1
            if prev is not None and c / max(p, 1) < 0.05 and p > 20000 and prev - p <= 20000:
                sans += 1
            prev = p
    return tot, sans


def franchissements(run):
    cum_t, cum_a, out = 0, 0, []
    seuils = np.cumsum(run.get("actions_per_level") or [])[: run["levels_completed"]]
    k = 0
    for h in run["history"]:
        cum_t += h.get("generated_tokens") or 0
        cum_a += 1
        while k < len(seuils) and cum_a >= seuils[k]:
            out.append(cum_t)
            k += 1
    return out


# --- lecture d'un banc
def fichier_serveur(dossier, res):
    sr = res.get("serveur_retenu") or {}
    if sr.get("nom") and sr.get("places"):
        f = os.path.join(dossier, "serveur_DEBIT_%s_N%d.log" % (sr["nom"], sr["places"]))
        if os.path.exists(f):
            return f
    c = sorted(glob.glob(os.path.join(dossier, "serveur_DEBIT_*.log")) + glob.glob(os.path.join(dossier, "serveur_JEUX_*.log")), key=os.path.getsize)
    return c[-1] if c else None


def bornes(dossier):
    for nom in ("working_banc_summary.txt", "harnais_banc.log"):
        f = os.path.join(dossier, nom)
        if os.path.exists(f):
            s = open(f, encoding="utf-8", errors="replace").read()
            a, b = re.search(r"started:\s+(\S+ \S+)", s), re.search(r"ended:\s+(\S+ \S+)", s)
            if a and b:
                return T(a.group(1)), T(b.group(1))
    bm = json.load(open(os.path.join(dossier, "working_banc_benchmark.json"), encoding="utf-8"))
    return T(str(bm["start_time"])[:19].replace("T", " ")), T(str(bm["end_time"])[:19].replace("T", " "))


def compte(dossier, chaine):
    f = fichier_serveur(dossier, json.load(open(os.path.join(dossier, "resultats.json"), encoding="utf-8")) if os.path.exists(os.path.join(dossier, "resultats.json")) else {})
    return open(f, encoding="utf-8", errors="replace").read().count(chaine) if f else 0


def memoire_gpu(dossier):
    f = os.path.join(dossier, "gpu_mem.csv")
    if not os.path.exists(f):
        return None
    libres = []
    for l in open(f, encoding="utf-8", errors="replace"):
        m = re.findall(r"(\d+) MiB", l)
        if len(m) >= 2:
            libres.append((int(m[1]) - int(m[0])) / 1024.0)
    return (min(libres), float(np.median(libres)), len(libres)) if libres else None


def niveaux_a_budget_egal(nouveau, ancien):
    bn = json.load(open(os.path.join(nouveau, "working_banc_benchmark.json"), encoding="utf-8"))["game_runs"]
    ba = json.load(open(os.path.join(ancien, "working_banc_benchmark.json"), encoding="utf-8"))["game_runs"]

    def par_jeu(runs):
        d = {}
        for g in runs:
            d.setdefault(g["game_id"][:4], []).append(g)
        return d

    pn, pa = par_jeu(bn), par_jeu(ba)
    lignes, tn, ta, wn, wa = [], 0.0, 0.0, 0.0, 0.0
    for j in sorted(set(pn) & set(pa)):
        budget = lambda runs: float(np.mean([sum(h.get("generated_tokens") or 0 for h in r["history"]) for r in runs]))
        bg = min(budget(pn[j]), budget(pa[j]))
        n = pn[j][0]["number_of_levels"]
        wt = n * (n + 1) / 2

        def niv(runs):
            ls = [sum(1 for t in franchissements(r) if t <= bg) for r in runs]
            return float(np.mean(ls)), float(np.mean([sum(range(1, l + 1)) for l in ls])) / wt

        ln, w1 = niv(pn[j])
        la, w0 = niv(pa[j])
        tn, ta, wn, wa = tn + ln, ta + la, wn + w1, wa + w0
        lignes.append(dict(jeu=j, budget_k=bg / 1000, nouveau=ln, ancien=la, rapport=(ln / la if la > 0 else None), poids_nouveau=w1, poids_ancien=w0))
    return dict(lignes=lignes, nouveau=tn, ancien=ta, rapport=(tn / ta if ta > 0 else None), poids_nouveau=wn, poids_ancien=wa, jeux=len(lignes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=NOUVEAU)
    ap.add_argument("--ancien", default=ANCIEN)
    ap.add_argument("--gain-prevu", type=float, default=0.034)
    ap.add_argument("--sortie", default=os.path.join(RACINE, "relectures", "n23", "verdict_e142"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out = []

    def Pr(s=""):
        print(s)
        out.append(s)

    fres = os.path.join(a.dossier, "resultats.json")
    res = json.load(open(fres, encoding="utf-8")) if os.path.exists(fres) else {}
    sr = res.get("serveur_retenu") or {}
    cfg_nom = "DEBIT_%s_N%s" % (sr.get("nom"), sr.get("places"))
    dem = (res.get(cfg_nom) or {}).get("demarrage") or {}
    seuil_debit = 1080.0 * (1.0 + a.gain_prevu / 2.0)
    verdict = {}
    Pr("=== E142 : application a la lettre ===")
    Pr("Configuration jouee : %s (B attendue : 26 places / 28 flux / 134 etats / 0,985 / fenetre 108)" % (sr or "inconnue (resultats.json absent ou sans serveur_retenu)"))
    refus = {k: (v.get("panne") or "")[:160] for k, v in res.items() if isinstance(v, dict) and k.startswith("DEBIT_") and v.get("panne")}
    if refus:
        Pr("Configurations refusees au demarrage : %s" % refus)
    bc = res.get("banc_config") or {}
    Pr("Banc : %s passes, %s copies, %s s de jeu ; fumee %s ; code du harnais %s ; serveur mort : %s" % (bc.get("passes"), bc.get("copies"), bc.get("duree_s"), (res.get("fumee") or {}).get("ok"), (res.get("banc") or {}).get("code"), (res.get("banc") or {}).get("serveur_mort")))

    # (1) demarrage
    libre = min([float(x) for x in (dem.get("libre") or ["nan"])]) if dem.get("libre") else float("nan")
    gpu = memoire_gpu(a.dossier)
    c1 = dict(config_B=(sr.get("nom") == "B"), traces=dem.get("traces"), libre=libre, capacite=(dem.get("capacite") or [None])[0], serveur_vivant=not (res.get("banc") or {}).get("serveur_mort", True) if res.get("banc") else None,
              fumee=(res.get("fumee") or {}).get("ok"))
    ok1 = bool(c1["config_B"] and c1["traces"] == 0 and libre >= 2.5 and c1["serveur_vivant"] and c1["fumee"])
    Pr()
    Pr("(1) DEMARRAGE : configuration B retenue %s ; traces %s ; memoire libre apres capture %.2f Go (>= 2,5) ; capacite %s jetons (calculee 2 586 536) ; serveur vivant jusqu'au bout %s ; fumee %s -> %s" % (
        c1["config_B"], c1["traces"], libre, c1["capacite"], c1["serveur_vivant"], c1["fumee"], "OUI" if ok1 else "NON"))
    if gpu:
        Pr("    memoire GPU libre pendant la fumee et le banc : minimum %.2f Go, mediane %.2f Go (%d echantillons de 30 s)" % (gpu[0], gpu[1], gpu[2]))
    verdict["1"] = dict(ok=ok1, **c1)

    # (2) et (3) : serveur
    f_srv = fichier_serveur(a.dossier, res)
    t0, t1 = bornes(a.dossier) if os.path.exists(os.path.join(a.dossier, "working_banc_benchmark.json")) else (None, None)
    c = serveur(f_srv, t0 + 600, t1 - 300) if (f_srv and t0) else None
    f_old = fichier_serveur(a.ancien, {})
    o0, o1 = bornes(a.ancien)
    anc = serveur(f_old, o0 + 600, o1 - 300) if f_old else None
    if c is None:
        Pr("(2) DEBIT : aucune ligne de decodage exploitable dans %s -> NON" % f_srv)
        verdict["2"] = dict(ok=False)
        ok2 = ok3 = False
    else:
        ok2 = c["debit"] >= seuil_debit
        Pr()
        Pr("(2) DEBIT SATURE (hors 10 premieres et 5 dernieres minutes, %.0f s) : %.0f j/s | seuil %.0f j/s (= 1 080 x (1 + %.3f / 2)) -> %s" % (c["duree"], c["debit"], seuil_debit, a.gain_prevu, "OUI" if ok2 else "NON"))
        Pr("    places %.2f sur %s | file %.2f | acceptation %.3f | preremplissage neuf %.0f j/s, %.2f par jeton genere | par quart d'heure : %s" % (
            c["places"], sr.get("places", "?"), c["file"], c["accept"], c["neuf"], c["rapport"], c["tranches"]))
        if anc:
            Pr("    banc du 1/11 (F9, 24 places), meme methode : %.0f j/s | places %.2f | KV p99 %.2f | rapport nouveau / ancien : x%.3f (prevu x%.3f) ; contre 1 080 : x%.3f" % (
                anc["debit"], anc["places"], anc["kv_p99"], c["debit"] / anc["debit"], 1 + a.gain_prevu, c["debit"] / 1080.0))
        verdict["2"] = dict(ok=bool(ok2), debit=c["debit"], seuil=seuil_debit, ancien=anc and anc["debit"], places=c["places"], file=c["file"], tranches=c["tranches"])
        retraits = compte(a.dossier, "Retract requests")
        pleins = compte(a.dossier, "KV cache pool is full")
        fs = sorted(glob.glob(os.path.join(a.dossier, "working_banc", "*_requests.compact.jsonl*")))
        tot, sans = pertes(fs)
        part = 100.0 * sans / max(tot, 1)
        ok3 = bool(c["kv_p99"] <= 0.92 and retraits == 0 and pleins == 0 and part <= 0.5)
        Pr()
        Pr("(3) KV p99 %.2f (<= 0,92 ; max %.2f, moyenne %.3f) | preemptions : %d « Retract requests », %d « KV cache pool is full » (0 attendu) | pertes de cache sans coupure : %d sur %d requetes = %.2f %% (<= 0,5 %%) -> %s" % (
            c["kv_p99"], c["kv_max"], c["kv_moy"], retraits, pleins, sans, tot, part, "OUI" if ok3 else "NON"))
        verdict["3"] = dict(ok=ok3, kv_p99=c["kv_p99"], kv_max=c["kv_max"], retraits=retraits, pool_plein=pleins, pertes=part, requetes=tot)

    # (4) fenetre
    fenetre_change = bool(sr.get("fenetre") and sr.get("fenetre") != 116)
    Pr()
    if os.path.exists(os.path.join(a.dossier, "working_banc_benchmark.json")):
        nv = niveaux_a_budget_egal(a.dossier, a.ancien)
        ok4 = (nv["rapport"] is not None and nv["rapport"] >= 0.90) if fenetre_change else True
        Pr("(4) NIVEAUX A BUDGET EGAL PAR JEU (les deux bancs tronques a B_g = min des budgets moyens par passe) : nouveau %.1f contre ancien %.1f sur %d jeux -> rapport %.3f (>= 0,90 si la fenetre change : %s) -> %s" % (
            nv["nouveau"], nv["ancien"], nv["jeux"], nv["rapport"] or float("nan"), "elle change" if fenetre_change else "elle ne change pas", "OUI" if ok4 else "NON"))
        Pr("    poids Sigma i (somme sur les jeux de la part du maximum) : nouveau %.2f contre ancien %.2f (sur %d) -> rapport %.3f" % (nv["poids_nouveau"], nv["poids_ancien"], nv["jeux"], nv["poids_nouveau"] / max(nv["poids_ancien"], 1e-9)))
        Pr("    jeu : B_g (k jetons) | nouveau / ancien (rapport)")
        Pr("    " + " | ".join("%s %3.0fk %.1f/%.1f%s" % (l["jeu"], l["budget_k"], l["nouveau"], l["ancien"], (" (%.2f)" % l["rapport"]) if l["rapport"] is not None else "") for l in nv["lignes"]))
        verdict["4"] = dict(ok=bool(ok4), fenetre_change=fenetre_change, rapport=nv["rapport"], nouveau=nv["nouveau"], ancien=nv["ancien"], poids_nouveau=nv["poids_nouveau"], poids_ancien=nv["poids_ancien"], lignes=nv["lignes"])
    else:
        ok4 = False
        Pr("(4) working_banc_benchmark.json absent -> NON")
        verdict["4"] = dict(ok=False)

    tous = bool(ok1 and ok2 and ok3 and ok4)
    Pr()
    Pr("=== VERDICT E142 : %s ===" % ("F10 = F9 + CONFIGURATION B (26 places / 28 flux / 134 etats / 0,985 / fenetre (108+12)*1024)" if tous else "F10 = F9 v1 (la regle n'est pas satisfaite : conditions en echec : %s)" % ", ".join(k for k in ("1", "2", "3", "4") if not verdict.get(k, {}).get("ok"))))
    verdict["f10_B"] = tous
    open(a.sortie + ".txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(verdict, open(a.sortie + ".json", "w", encoding="utf-8"), indent=1, default=float)
    print("\necrit : %s.txt et %s.json" % (a.sortie, a.sortie))


if __name__ == "__main__":
    main()
