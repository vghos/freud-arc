# -*- coding: utf-8 -*-
"""regle_e140.py (1/11/2026, relecture n22) : applique la regle E140 AMENDEE (JOURNAL_ESSAIS.md, ligne E140, amendement n 1) aux resultats du banc factoriel Colab.

    python analyse/regle_e140.py [--dossier DIR] [--base FICHIER] [--kv-p99 X] [--boot N] [--sortie PREFIXE]
    python analyse/regle_e140.py --prealable        # controles et decalage global seulement : aucun resultat par facteur

Unite : la tentative de niveau (partie, passe, niveau). Jetons = somme des jetons GENERES de ses requetes ; evenement = le niveau est franchi (niveau <= levels_completed de la partie, lu dans
benchmark.json). Facteurs lus dans la cle `freud.tirages` de chaque requete (DIFF, T, TOUR ; LIT etait eteint ; BLANKFIX allume partout, donc pas une covariable).

Estimateurs (log HR = k x log jetons, k = 1,96 intra-niveau) :
  A (PRINCIPAL, a la lettre d'E140) : Weibull de forme k = 1,96 ; echelle de base par (jeu, niveau) estimee sur les 11 bras existants et prise comme DECALAGE FIXE ; un coefficient par facteur,
     pas de constante. Erreur type du modele.
  B (controle de robustesse) : comme A avec une CONSTANTE libre (decalage global du banc par rapport aux bras de reference : BLANKFIX, Colab, deux passes concurrentes...).
  C (controle prevu par l'amendement) : Cox stratifie par (jeu, niveau) (Breslow), sans base de reference.
Intervalles a 80 % (z = 1,2816). Un bootstrap par jeu (25 grappes) donne un ecart-type de verification pour A et B.
Regles appliquees (E140 + amendement) :
  DIFF (et LIT) : adopte si HR >= 1,10, borne basse a 80 % > 1,00, RESET par tentative <= +25 %, KV p99 <= 0,90, 0 erreur ; rejete si HR <= 1,00 ; entre les deux : hors de F9, candidat F10.
  T 0,3 et TOUR : test de nocivite seul : rejetes si la borne HAUTE a 80 % < 1,00, sinon adoptes.
  BLANKFIX : adopte si la fumee donne >= 90 % de paires pleines hors vidange, sans erreur.
  Banc invalide : fumee echouee, < 120 tentatives, ou prefixe en cache en baisse de plus de 3 points (ce dernier point et la sante du serveur ne sont pas refaits ici).
"""
import argparse
import glob
import gzip
import json
import math
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
K = 1.96
Z80 = 1.2816
FACTEURS = ["DIFF", "T", "TOUR"]
BASE_DEFAUT = os.path.join(RACINE, "relectures", "n22", "base_e140.json")
PKL_REF = os.path.join(RACINE, "relectures", "n22", "travail", "att11.pkl")
DOSSIER_DEFAUT = os.path.join(RACINE, "resultats_kaggle", "colab_banc_jeux", "banc_jeux")


# ----------------------------------------------------------------------------- base de reference
def construit_base(chemin_pkl):
    """Echelle^k de Weibull par (jeu, niveau) sur les bras existants : sum t^k / D (repli : 3 x la valeur du jeu si le niveau n'a jamais ete franchi)."""
    att = pickle.load(open(chemin_pkl, "rb"))
    sk, D, skj, Dj = defaultdict(float), defaultdict(int), defaultdict(float), defaultdict(int)
    for a in att:
        t = sum(r["g"] for r in a["reqs"])
        if t <= 0:
            continue
        d = 1 if a["franchi"] else 0
        sk[(a["jeu"], a["niveau"])] += t ** K
        D[(a["jeu"], a["niveau"])] += d
        skj[a["jeu"]] += t ** K
        Dj[a["jeu"]] += d
    lam, repli = {}, []
    for key in sk:
        nom = "%s|%d" % key
        if D[key] >= 1:
            lam[nom] = sk[key] / D[key]
        elif Dj[key[0]] >= 1:
            lam[nom] = 3.0 * skj[key[0]] / Dj[key[0]]
            repli.append(nom)
    return dict(k=K, bras=sorted({a["arm"] for a in att}), n_tentatives=len(att), n_franchis=sum(1 for a in att if a["franchi"]), lam=lam, repli=repli,
                source="relectures/n22/travail/att11.pkl (11 bras du banc Kaggle, phase 1)")


def charge_base(chemin):
    if not os.path.exists(chemin):
        base = construit_base(PKL_REF)
        json.dump(base, open(chemin, "w", encoding="utf-8"), indent=1)
        print("base de reference ecrite : %s (%d niveaux)" % (chemin, len(base["lam"])))
        return base
    return json.load(open(chemin, encoding="utf-8"))


# ----------------------------------------------------------------------------- lecture du banc
def ouvre(chemin):
    return gzip.open(chemin, "rt", encoding="utf-8") if chemin.endswith(".gz") else open(chemin, encoding="utf-8")


def lit_bench(dossier):
    bm = json.load(open(os.path.join(dossier, "working_banc_benchmark.json"), encoding="utf-8"))
    runs = {}
    for r in bm["game_runs"]:
        runs[re.sub(r"\.html$", "", os.path.basename(r["solver_analysis_html"]))] = r
    return bm, runs


def resets_par_niveau(run):
    h, apl, i, out = run["history"], run["actions_per_level"], 0, {}
    for k, n in enumerate(apl, start=1):
        out[k] = sum(1 for e in h[i:i + n] if e["action"]["id"] == "RESET")
        i += n
    return out


def tentatives(dossier, runs):
    tent, ctl = {}, dict(sans_journal=[], requetes=0, sans_freud=0, incoherentes=0, niveaux_hors=0, jetons_log=0, jetons_note=0, ecart_note=[], niveau_max={})
    for cle, run in sorted(runs.items()):
        fich = sorted(glob.glob(os.path.join(dossier, "working_banc", cle + "_requests.compact.jsonl*")))
        L = int(run["levels_completed"])
        if not fich:
            ctl["sans_journal"].append(cle)
            continue
        rst = resets_par_niveau(run)
        vus = set()
        tot = 0
        for l in ouvre(fich[0]):
            d = json.loads(l)
            ctl["requetes"] += 1
            f = d.get("freud") or {}
            niv = f.get("niveau")
            if niv is None:
                ctl["sans_freud"] += 1
                continue
            a = tent.get((cle, niv))
            tir = {k: int(v) for k, v in (f.get("tirages") or {}).items()}
            if a is None:
                a = tent[(cle, niv)] = dict(cle=cle, jeu=cle[:4], niveau=niv, jetons=0, nreq=0, tir=tir, temps=set(), franchi=niv <= L, resets=rst.get(niv, 0), nlev=int(run["number_of_levels"]), reqs=[])
            elif a["tir"] != tir:
                ctl["incoherentes"] += 1
            g = d.get("g") or 0
            a["jetons"] += g
            a["nreq"] += 1
            a["temps"].add(f.get("temperature"))
            a["reqs"].append((d.get("p") or 0, g, d.get("act"), d.get("ri")))
            tot += g
            vus.add(niv)
        ctl["jetons_log"] += tot
        m = re.search(r"tokens=(\d+)", run.get("solver_note") or "")
        if m:
            ctl["jetons_note"] += int(m.group(1))
            if abs(tot - int(m.group(1))) > 0.02 * max(tot, 1):
                ctl["ecart_note"].append((cle, tot, int(m.group(1))))
        ctl["niveau_max"][cle] = (max(vus) if vus else None, L)
    return tent, ctl


# ----------------------------------------------------------------------------- modeles
def ajuste_decalage(X, Hc, E, constante):
    """Hasard cumule = (t^k / lam) * exp(b0 + x.b) ; Newton. Renvoie (beta, se)."""
    X = np.asarray(X, dtype=float)
    if constante:
        X = np.hstack([np.ones((len(X), 1)), X])
    p = X.shape[1]
    beta = np.zeros(p)
    for _ in range(80):
        w = Hc * np.exp(X @ beta)
        g = X.T @ (E - w)
        H = (X * w[:, None]).T @ X + 1e-8 * np.eye(p)
        step = np.linalg.solve(H, g)
        beta = np.clip(beta + np.clip(step, -1, 1), -6, 6)
        if np.abs(step).max() < 1e-9:
            break
    w = Hc * np.exp(X @ beta)
    H = (X * w[:, None]).T @ X + 1e-8 * np.eye(p)
    return beta, np.sqrt(np.diag(np.linalg.inv(H)))


def cox_strat(rows, p, iters=40):
    """rows : (strate, T, E, x). Cox stratifie, Breslow. Renvoie (beta, se)."""
    strates = defaultdict(list)
    for s, T, E, x in rows:
        strates[s].append((T, E, x))
    beta = np.zeros(p)
    H = np.eye(p)
    for it in range(iters):
        g = np.zeros(p)
        H = np.zeros((p, p))
        for s, Ls in strates.items():
            if len(Ls) < 2:
                continue
            T = np.array([t for t, e, x in Ls])
            E = np.array([e for t, e, x in Ls])
            X = np.array([x for t, e, x in Ls], dtype=float)
            w = np.exp(X @ beta)
            for i in np.nonzero(E)[0]:
                R = T >= T[i]
                if R.sum() < 2:
                    continue
                wr, xr = w[R], X[R]
                S0 = wr.sum()
                S1 = (wr[:, None] * xr).sum(0)
                S2 = (wr[:, None, None] * xr[:, :, None] * xr[:, None, :]).sum(0)
                g += X[i] - S1 / S0
                H += S2 / S0 - np.outer(S1, S1) / S0 ** 2
        H = H + 1e-6 * np.eye(p)
        step = np.linalg.solve(H, g)
        beta = np.clip(beta + np.clip(step, -1, 1), -6, 6)
        if np.abs(step).max() < 1e-6:
            break
    return beta, np.sqrt(np.diag(np.linalg.inv(H)))


def hr(b, se):
    return math.exp(b), math.exp(b - Z80 * se), math.exp(b + Z80 * se)


# ----------------------------------------------------------------------------- verdicts
def verdict_levier(h, lo, hi, reset_rel, kv, erreurs):
    """DIFF (et LIT) : adopte / rejete / entre les deux."""
    if h <= 1.0:
        return "REJETE (HR <= 1,00)"
    manque = []
    if h < 1.10:
        manque.append("HR < 1,10")
    if not lo > 1.0:
        manque.append("borne basse a 80 %% = %.2f, pas > 1,00" % lo)
    if reset_rel is not None and reset_rel > 0.25:
        manque.append("RESET par tentative %+.0f %% > +25 %%" % (100 * reset_rel))
    if kv is not None and kv > 0.90:
        manque.append("KV p99 %.2f > 0,90" % kv)
    if erreurs:
        manque.append("%d erreur(s)" % erreurs)
    if manque:
        return "ENTRE LES DEUX : hors de F9, candidat F10 (%s)" % " ; ".join(manque)
    return "ADOPTE" if kv is not None else "ADOPTE sous reserve de KV p99 <= 0,90 (non fourni a ce script)"


def verdict_nocivite(hi):
    return "REJETE (borne haute a 80 %% = %.2f < 1,00 : nocif)" % hi if hi < 1.0 else "ADOPTE (pas de nocivite etablie : borne haute a 80 %% = %.2f >= 1,00)" % hi


# ----------------------------------------------------------------------------- programme
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=DOSSIER_DEFAUT)
    ap.add_argument("--base", default=BASE_DEFAUT)
    ap.add_argument("--kv-p99", type=float, default=None, help="KV p99 du banc (mesure du coordinateur) ; sinon le verdict de DIFF reste sous reserve")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--sortie", default=os.path.join(RACINE, "relectures", "n22", "verdicts_e140"))
    ap.add_argument("--prealable", action="store_true")
    ap.add_argument("--graine", type=int, default=140)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out = []

    def P(s=""):
        print(s)
        out.append(s)

    base = charge_base(a.base)
    lam = base["lam"]
    bm, runs = lit_bench(a.dossier)
    res = json.load(open(os.path.join(a.dossier, "resultats.json"), encoding="utf-8"))
    tent, ctl = tentatives(a.dossier, runs)
    T_ = list(tent.values())

    P("=== E140 amende : application a la lettre ===")
    P("Banc : %d copies (%d jeux x %d passes), %d journaux lus, %d requetes, %d tentatives de niveau, %d franchissements, %.2f M jetons generes" % (
        len(runs), len({r['game_id'] for r in runs.values()}), bm["n_passes"], len(runs) - len(ctl["sans_journal"]), ctl["requetes"], len(T_),
        sum(t["franchi"] for t in T_), sum(t["jetons"] for t in T_) / 1e6))
    P("Sans journal : %s (aucune requete : historique vide, 0 jeton, %s s de duree = tout le delai)" % (
        ", ".join(ctl["sans_journal"]) or "aucun", ", ".join("%.0f" % float(runs[c]["final_wallclock_seconds"]) for c in ctl["sans_journal"]) or "-"))
    P("Controles : jetons des journaux %d contre %d (solver_note) ; %d parties a ecart > 2 %% %s ; requetes sans cle freud %d ; tentatives a tirages incoherents %d" % (
        ctl["jetons_log"], ctl["jetons_note"], len(ctl["ecart_note"]), ctl["ecart_note"][:3], ctl["sans_freud"], ctl["incoherentes"]))
    cats = defaultdict(int)
    for cle, (mx, L) in ctl["niveau_max"].items():
        cats["niveau max = levels_completed + 1" if mx == L + 1 else "niveau max = levels_completed" if mx == L else "autre"] += 1
    P("Niveau maximal vu dans les journaux contre levels_completed : %s" % dict(cats))
    # antithetie : les deux passes d'un (jeu, niveau) doivent avoir des valeurs opposees pour chaque facteur
    par_strate = defaultdict(list)
    for t in T_:
        par_strate[(t["jeu"], t["niveau"])].append(t)
    paires = [v for v in par_strate.values() if len(v) == 2 and v[0]["cle"] != v[1]["cle"]]
    ok_anti = sum(1 for v in paires if all(v[0]["tir"].get(f) is not None and v[0]["tir"][f] != v[1]["tir"].get(f) for f in FACTEURS))
    P("Antithetie : %d strates (jeu, niveau) a deux passes, %d avec les trois facteurs opposes" % (len(paires), ok_anti))
    P("BLANKFIX allume dans %d tentatives sur %d" % (sum(1 for t in T_ if t["tir"].get("BLANKFIX") == 1), len(T_)))

    # lignes du modele a decalage fixe
    rows = [t for t in T_ if t["jetons"] > 0 and ("%s|%d" % (t["jeu"], t["niveau"])) in lam]
    exclues = len(T_) - len(rows)
    P("Tentatives avec base de reference : %d (exclues : %d, niveaux absents des bras existants)" % (len(rows), exclues))
    Hc = np.array([(t["jetons"] ** K) / lam["%s|%d" % (t["jeu"], t["niveau"])] for t in rows])
    E = np.array([1.0 if t["franchi"] else 0.0 for t in rows])
    X = np.array([[t["tir"].get(f, 0) for f in FACTEURS] for t in rows], dtype=float)
    # decalage global brut (aucun facteur) : bench contre bras de reference
    delta = math.log(E.sum() / Hc.sum())
    se_delta = 1.0 / math.sqrt(max(E.sum(), 1))
    sig = abs(delta) > Z80 * se_delta
    P("Decalage global du banc contre les bras de reference (facteurs ignores) : HR %.2f [%.2f ; %.2f] a 80 %% (%d franchissements)%s" % (
        math.exp(delta), math.exp(delta - Z80 * se_delta), math.exp(delta + Z80 * se_delta), E.sum(),
        " -> SIGNIFICATIF : l'estimateur A (sans constante) en recoit environ la moitie dans chaque facteur" if sig else " -> non distinguable de 1"))
    valide_tent = len(T_) >= 120
    P("Validite : fumee %s ; tentatives %d %s 120 ; prefixe en cache : a verifier par le coordinateur" % ("ok" if res.get("fumee", {}).get("ok") else "ECHOUEE", len(T_), ">=" if valide_tent else "<"))
    if a.prealable:
        open(a.sortie + "_prealable.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
        return

    # ---------------- controle de manipulation : les facteurs ont-ils agi dans le banc ?
    P()
    P("Controle de manipulation (les facteurs ont-ils agi ?) :")
    lignes = []
    for t in T_:
        r = t["reqs"]
        for i in range(1, len(r)):
            (p0, g0, a0, _), (p1, g1, a1, ri1) = r[i - 1], r[i]
            if ri1 == 1 and a0 is not None and a1 is not None and a1 > a0:
                lignes.append((p1 - p0 - g0, g0, t["tir"].get("DIFF", 0), t["tir"].get("TOUR", 0), t["tir"].get("T", 0)))   # contexte ajoute entre la fin d'un tour agissant et le tour suivant
    M = np.array(lignes, dtype=float)
    M = M[M[:, 0] > -3000]                                      # ecarte les purges de contexte
    Xm, ym, wm = np.column_stack([np.ones(len(M)), M[:, 1:]]), M[:, 0], np.ones(len(M))
    for _ in range(30):                                         # regression robuste de Huber
        sw = np.sqrt(wm)[:, None]
        bm_ = np.linalg.lstsq(Xm * sw, ym * sw[:, 0], rcond=None)[0]
        rm = ym - Xm @ bm_
        sc = 1.4826 * np.median(np.abs(rm - np.median(rm))) + 1e-9
        wm = np.minimum(1.0, 1.345 * sc / np.maximum(np.abs(rm), 1e-9))
    sem = np.sqrt(np.diag(np.linalg.inv((Xm * wm[:, None]).T @ Xm) * (np.sum(wm * rm ** 2) / (len(ym) - Xm.shape[1]))))
    sortie_manip = dict(paires=len(M), mediane=float(np.median(M[:, 0])))
    for nom, j, att in (("DIFF", 2, "+60 a +100 (diff d'objets, rendu moyen 96 en test)"), ("TOUR", 3, "-98 en test (lignes statiques retirees de l'ouverture)"), ("T", 4, "0 (sans effet sur le contexte)")):
        sortie_manip[nom] = dict(jetons=float(bm_[j]), es=float(sem[j]))
        P("  %-5s : contexte ajoute entre deux tours agissants %+.0f jetons (ES %.0f) ; attendu %s" % (nom, bm_[j], sem[j], att))
    P("  (%d paires de tours consecutifs, mediane du contexte ajoute %.0f jetons, regression de Huber sur le nombre de jetons generes du tour precedent)" % (len(M), np.median(M[:, 0])))
    tt = {1: defaultdict(int), 0: defaultdict(int)}
    for t in T_:
        v = t["tir"].get("T")
        if v in (0, 1):
            tt[v][tuple(sorted(x for x in t["temps"] if x is not None))] += 1
    P("  T     : temperatures journalisees par tentative, allume %s ; eteint %s" % (dict(tt[1]), dict(tt[0])))
    sortie_manip["T"]["temperatures"] = dict(allume={str(k): v for k, v in tt[1].items()}, eteint={str(k): v for k, v in tt[0].items()})

    # ---------------- estimations
    bA, sA = ajuste_decalage(X, Hc, E, False)
    bB, sB = ajuste_decalage(X, Hc, E, True)
    rowsC = [(("%s|%d" % (t["jeu"], t["niveau"])), t["jetons"], 1.0 if t["franchi"] else 0.0, [t["tir"].get(f, 0) for f in FACTEURS]) for t in T_ if t["jetons"] > 0]
    bC, sC = cox_strat(rowsC, len(FACTEURS))
    # bootstrap par jeu
    rng = np.random.default_rng(a.graine)
    jeux = sorted({t["jeu"] for t in rows})
    idx = {j: np.array([i for i, t in enumerate(rows) if t["jeu"] == j]) for j in jeux}
    bootA, bootB = [], []
    for _ in range(a.boot):
        ch = rng.choice(len(jeux), len(jeux), replace=True)
        ii = np.concatenate([idx[jeux[c]] for c in ch])
        if E[ii].sum() < 5:
            continue
        bootA.append(ajuste_decalage(X[ii], Hc[ii], E[ii], False)[0])
        bootB.append(ajuste_decalage(X[ii], Hc[ii], E[ii], True)[0][1:])
    sdA, sdB = np.std(bootA, axis=0), np.std(bootB, axis=0)

    # ---------------- RESET par tentative et comptes par bras
    P()
    erreurs_etat = [c for c, r in runs.items() if r["state"] not in ("won", "gave_up")]
    log_h = os.path.join(a.dossier, "harnais_banc.log")
    tracebacks = open(log_h, encoding="utf-8", errors="replace").read().count("Traceback") if os.path.exists(log_h) else 0
    erreurs = len(erreurs_etat) + tracebacks + (0 if res.get("banc", {}).get("code", 1) == 0 else 1)
    P("Erreurs : %d (parties en etat inattendu %d, tracebacks du harnais %d, code de sortie du banc %s)" % (erreurs, len(erreurs_etat), tracebacks, res.get("banc", {}).get("code")))
    P("KV p99 retenu pour la regle de DIFF : %s (mesure du coordinateur, non recalculee ici)" % (a.kv_p99 if a.kv_p99 is not None else "non fourni"))
    sortie = dict(n_tentatives=len(T_), n_franchis=int(sum(t["franchi"] for t in T_)), decalage_global=dict(hr=math.exp(delta), significatif=bool(sig)), facteurs={}, erreurs=erreurs, kv_p99=a.kv_p99)
    P()
    P("%-6s | %-22s | %-22s | %-30s | %s" % ("", "tentatives (franchies)", "jetons M ; franch./M jetons", "RESET : total ; par tentative", ""))
    for j, f in enumerate(FACTEURS):
        fi = {}
        for v in (1, 0):
            ts = [t for t in T_ if t["tir"].get(f) == v]
            tok = sum(t["jetons"] for t in ts)
            fr = sum(t["franchi"] for t in ts)
            rs = sum(t["resets"] for t in ts)
            fi[v] = dict(n=len(ts), franchis=int(fr), jetons=tok, resets=int(rs), par_tentative=rs / max(len(ts), 1), taux=1e6 * fr / max(tok, 1))
            P("%-6s %-3s| %4d (%3d franchies)     | %6.2f ; %5.1f              | %3d ; %.3f" % (f, "ON" if v else "OFF", len(ts), fr, tok / 1e6, 1e6 * fr / max(tok, 1), rs, rs / max(len(ts), 1)))
        reset_rel = (fi[1]["par_tentative"] / fi[0]["par_tentative"] - 1.0) if fi[0]["par_tentative"] > 0 else (0.0 if fi[1]["par_tentative"] == 0 else float("inf"))
        hA, loA, hiA = hr(bA[j], sA[j])
        hB, loB, hiB = hr(bB[1 + j], sB[1 + j])
        hC, loC, hiC = hr(bC[j], sC[j])
        sortie["facteurs"][f] = dict(on=fi[1], off=fi[0], reset_relatif=reset_rel, A=dict(hr=hA, bas=loA, haut=hiA, se=float(sA[j]), se_boot=float(sdA[j])),
                                     B=dict(hr=hB, bas=loB, haut=hiB, se=float(sB[1 + j]), se_boot=float(sdB[j])), C=dict(hr=hC, bas=loC, haut=hiC, se=float(sC[j])))
    P()
    P("Rapports de risque par jeton (HR > 1 : le facteur allume franchit plus par jeton), intervalles a 80 % :")
    P("%-6s | %-26s | %-26s | %-26s | %s" % ("", "A decalage fixe (principal)", "B + constante libre", "C Cox stratifie (controle)", "ES modele / ES bootstrap par jeu (A ; B)"))
    for j, f in enumerate(FACTEURS):
        s = sortie["facteurs"][f]
        P("%-6s | %5.2f [%5.2f ; %5.2f]       | %5.2f [%5.2f ; %5.2f]       | %5.2f [%5.2f ; %5.2f]       | %.2f / %.2f ; %.2f / %.2f" % (
            f, s["A"]["hr"], s["A"]["bas"], s["A"]["haut"], s["B"]["hr"], s["B"]["bas"], s["B"]["haut"], s["C"]["hr"], s["C"]["bas"], s["C"]["haut"],
            s["A"]["se"], s["A"]["se_boot"], s["B"]["se"], s["B"]["se_boot"]))
    P("Constante de B (decalage global, facteurs eteints) : HR %.2f [%.2f ; %.2f]" % hr(bB[0], sB[0]))
    sortie["constante_B"] = dict(zip(("hr", "bas", "haut"), hr(bB[0], sB[0])))

    # ---------------- verdicts
    P()
    P("=== VERDICTS DE LA REGLE (estimateur A, a la lettre) ===")
    for f in FACTEURS:
        s = sortie["facteurs"][f]
        if f == "DIFF":
            v = {m: verdict_levier(s[m]["hr"], s[m]["bas"], s[m]["haut"], s["reset_relatif"], a.kv_p99, erreurs) for m in ("A", "B", "C")}
        else:
            v = {m: verdict_nocivite(s[m]["haut"]) for m in ("A", "B", "C")}
        s["verdict"] = v
        P("%-6s : %s" % (f, v["A"]))
        if v["B"].split(" ")[0] != v["A"].split(" ")[0] or v["C"].split(" ")[0] != v["A"].split(" ")[0]:
            P("         (verification : avec constante libre B -> %s ; Cox stratifie C -> %s)" % (v["B"], v["C"]))
        else:
            P("         (B et C donnent le meme verdict)")
        if f == "DIFF":
            P("         RESET par tentative : allume %.3f, eteint %.3f (rapport %s) ; %d RESET au total dans le banc : trop peu pour un test serre" % (
                s["on"]["par_tentative"], s["off"]["par_tentative"], "%+.0f %%" % (100 * s["reset_relatif"]) if math.isfinite(s["reset_relatif"]) else "infini",
                sum(t["resets"] for t in T_)))
    P("LIT    : non teste (eteint dans le banc)")
    pl, bp = res.get("fumee", {}).get("pleines_allume"), res.get("banc", {}).get("paires", {}).get("allume")
    ok_bf = (pl is not None and pl >= 0.90 and res.get("fumee", {}).get("ok") and erreurs == 0)
    P("BLANKFIX : %s (fumee : %s de paires pleines allume contre %s eteint ; banc : %s / %s = %.1f %%, vidanges comprises)" % (
        "ADOPTE" if ok_bf else "NON ADOPTE", pl, res.get("fumee", {}).get("pleines_eteint"), bp[1] if bp else "?", bp[0] if bp else "?", 100.0 * bp[1] / bp[0] if bp else float("nan")))
    P("Banc valide : %s (fumee %s, %d tentatives >= 120 : %s ; prefixe en cache : a verifier par le coordinateur)" % (
        "oui" if res.get("fumee", {}).get("ok") and valide_tent else "NON", "ok" if res.get("fumee", {}).get("ok") else "echouee", len(T_), valide_tent))
    sortie["manipulation"] = sortie_manip
    sortie["blankfix"] = dict(adopte=bool(ok_bf), pleines_fumee=pl, paires_banc=bp)
    open(a.sortie + ".txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(sortie, open(a.sortie + ".json", "w", encoding="utf-8"), indent=1, default=float)
    print("\necrit : %s.txt et %s.json" % (a.sortie, a.sortie))


if __name__ == "__main__":
    main()
