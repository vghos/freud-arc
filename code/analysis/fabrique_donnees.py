# -*- coding: utf-8 -*-
"""FABRIQUE DU JEU D'ENTRAINEMENT (25/10) : des contextes rejoues (rejoue_contextes.py) aux sequences de train_lora.

Regles (relecture n° 13 : E3 a E6 de Sonnet, avec Kimi et Argon) :
  - QUOI : les appels des niveaux FRANCHIS : l'appel qui franchit, les appels a effet visible (des gestes, pas tous
    « nothing changed »), les 2 premiers appels du niveau (orientation), et au plus 2 inspections juste avant un appel a
    effet (au plus 1/3 du jeu). Les conclusions d'etape (sans appel d'outil, texte non vide) a poids 0,5.
  - EXCLUS : reflexion tronquee non recuperee, code tronque, appel en erreur Python ou refuse, contexte dont le compte
    de jetons reconstruit (rendu exact + jetons manquants des reflexions tronquees) s'ecarte du compte du serveur.
  - POIDS : vitesse du niveau (<= 10 appels x1,5 ; <= 30 x1 ; au-dela x0,5), rang >= 2 x1,3, et l'AVANTAGE RELATIF entre
    bras (GiGPO hors ligne : les 8 bras ont joue les memes niveaux depuis le meme etat ; mediane des appels / appels du
    bras, borne a [0,67 ; 1,5]).
  - PLAFONDS : les 3 bras les plus rapides par niveau ; <= 8 exemples par (bras, jeu, niveau) ; <= 6 % par jeu ;
    <= 15 % au niveau 1. Les 5 jeux reserves (CONCEPTION.md, graine 20261024) ne vont qu'a l'evaluation.
  - SEQUENCE : la consigne, le premier message de l'epoque (debut de partie ou resume de compaction du harnais), puis
    les derniers tours entiers qui tiennent dans --max_len (jamais un message coupe), puis la reponse. Masque : 0
    contexte, 1 reflexion (jusqu'a </think> compris), 2 le reste (texte, appel d'outil, <|im_end|>).
  - IMAGES : gardees (data URL dans "images", dans l'ordre du rendu ; chaque <|image_pad|> deja etendu). Une variante
    texte seul (images remplacees par « [image] », exemples dont la reflexion parle d'image retires) sert de repli.

Le rendu est celui du serveur, verifie au jeton pres le 25/10 (rendu_qwen.py : prompt_tokens et completion_tokens
retrouves exactement sur ls20).

    python analyse/fabrique_donnees.py [--contextes data/lora/contextes] [--sortie data/lora/jeu] [--max_len 12288]
"""
import argparse
import collections
import glob
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import rendu_qwen as R                                                  # noqa: E402
from rejoue_contextes import lit_journal                               # noqa: E402

RESERVES = {"cd82", "ft09", "lp85", "sp80", "vc33"}
BANCS = {"par1": os.path.join(RACINE, "resultats_kaggle", "par_24", "par1"),
         "par2": os.path.join(RACINE, "resultats_kaggle", "par_24", "par2"),
         "par4m": os.path.join(RACINE, "resultats_kaggle", "par4m")}           # 28/10 : jeux perturbes (E95)
FRANCHI = "*** LEVEL COMPLETED"
REFUS = "REFUSED (not executed)"
_RIEN = re.compile(r": nothing changed")
_PARLE_IMAGE = re.compile(r"\b(image|picture)", re.I)


# ------------------------------------------------------------------------------------------------ rendu de la cible
def texte_cible(rep, outils):
    """La reponse telle que le modele l'a generee apres « <think>\\n » : le gabarit du modele, reproduit (verifie
    contre apply_chat_template par verifie_cible)."""
    r = (rep["raisonnement"] or "").strip()
    c = (rep["texte"] or "").strip()
    s = r + "\n</think>\n\n" + c
    for k, arg in enumerate(rep["appels"]):
        try:
            args = json.loads(arg)
        except ValueError:
            args = {"code": arg}
        if not isinstance(args, dict):
            args = {"code": arg}
        nom = R_nom_outil(arg, outils)
        if k == 0:
            s += ("\n\n<tool_call>\n<function=%s>\n" if c else "<tool_call>\n<function=%s>\n") % nom
        else:
            s += "\n<tool_call>\n<function=%s>\n" % nom
        for n_, v in args.items():
            s += "<parameter=%s>\n%s\n</parameter>\n" % (n_, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        s += "</function>\n</tool_call>"
    return s + "<|im_end|>"


def R_nom_outil(arguments, outils):
    from rejoue_contextes import nom_outil
    return nom_outil(arguments, outils)


def verifie_cible(msgs, outils, rep):
    """La cible construite a la main == le suffixe que le gabarit ajoute pour cette reponse."""
    am = {"role": "assistant", "content": rep["texte"], "reasoning_content": rep["raisonnement"],
          "tool_calls": [{"id": "c%d" % j, "type": "function", "function": {"name": R_nom_outil(x, outils), "arguments": x}}
                         for j, x in enumerate(rep["appels"])]}
    p = R.rend(msgs, outils, generation=True)
    full = R.tokenizer().apply_chat_template(R.prepare(msgs + [am]), tools=R.outils_sglang(outils), tokenize=False,
                                             add_generation_prompt=False, **R.KW)
    return full.startswith(p) and full[len(p):].rstrip("\n") == texte_cible(rep, outils)


# ------------------------------------------------------------------------------------------------ niveaux et appels
def structure(journal):
    """Pour chaque appel du journal : niveau, gestes joues, effet visible, franchissement, erreur, refus ; et par niveau
    franchi, le nombre d'appels qu'il a coutes."""
    appels, *_ = lit_journal(journal)
    infos = []
    for a in appels:
        g = sum(len(x) for x in a["gestes"] if x)
        sorties = "\n".join(a["sorties"])
        infos.append(dict(niveau=a["niveau"], gestes=g, effet=g > 0 and len(_RIEN.findall(sorties)) < g,
                          franchit=FRANCHI in sorties, erreur=("\nERROR: " in sorties or sorties.startswith("ERROR: ")),
                          refus=REFUS in sorties, outil=bool(a["appels"]), texte=bool((a["texte"] or "").strip())))
    par_niveau = collections.defaultdict(list)
    for i, x in enumerate(infos):
        par_niveau[x["niveau"]].append(i)
    franchis = {l: len(ix) for l, ix in par_niveau.items() if any(infos[i]["franchit"] for i in ix)}
    return infos, par_niveau, franchis


def candidats(infos, par_niveau, franchis):
    """Indices d'appels candidats, avec leur role (franchit, effet, orientation, inspection, conclusion)."""
    out = {}
    for l, ix in par_niveau.items():
        if l not in franchis:
            continue
        for k, i in enumerate(ix):
            x = infos[i]
            if x["franchit"]:
                out[i] = "franchit"
            elif x["effet"]:
                out[i] = "effet"
            elif k < 2:
                out[i] = "orientation"
            elif not x["outil"] and x["texte"]:
                out[i] = "conclusion"
        for k, i in enumerate(ix):
            if infos[i]["effet"] or infos[i]["franchit"]:
                for j in ix[max(0, k - 2):k]:
                    out.setdefault(j, "inspection")
    return out


# ------------------------------------------------------------------------------------------------ fenetre et jetons
def blocs(messages):
    """messages[2:] en blocs insecables : un message assistant avec ses reponses d'outil ; un message utilisateur."""
    bl, cur = [], None
    for m in messages[2:]:
        if m["role"] == "tool" and cur is not None:
            cur.append(m)
        else:
            cur = [m]
            bl.append(cur)
    return bl


def ids_prompt(msgs, outils, texte_seul=False):
    if texte_seul:
        msgs = [dict(m, content=[p if p.get("type") != "image_url" else {"type": "text", "text": "[image]"}
                                 for p in m["content"]]) if isinstance(m.get("content"), list) else m for m in msgs]
    texte = R.rend(msgs, outils)
    urls = [] if texte_seul else R.images_de(msgs)
    ids, _ = R.ids_avec_images(texte, urls)
    return ids, urls


def fenetre(messages, outils, budget, texte_seul=False):
    """La consigne, le premier message de l'epoque, puis le plus de derniers blocs entiers qui tiennent dans le budget.
    25/10 : recherche exponentielle depuis la fin (1, 2, 4... blocs), puis dichotomie : on ne rend que des contextes de la
    taille du budget, jamais la moitie d'une conversation de 100 k jetons (le premier essai prenait ~4 min par jeu)."""
    tete, bl = messages[:2], blocs(messages)

    def essai(k):
        msgs = tete + [m for b in (bl[len(bl) - k:] if k else []) for m in b]
        ids, urls = ids_prompt(msgs, outils, texte_seul)
        return (ids, urls, k, msgs) if len(ids) <= budget else None

    if not bl:
        return essai(0)
    best, k = None, 1
    while k <= len(bl):
        r = essai(k)
        if r is None:
            break
        best, k = r, k * 2
    if best is None:
        return None                      # le dernier bloc (la sortie d'outil ou le plateau qui appellent la reponse) ne tient pas
    lo, hi = best[2] + 1, min(k, len(bl) + 1) - 1
    while lo <= hi:
        m = (lo + hi) // 2
        r = essai(m)
        if r is not None:
            best, lo = r, m + 1
        else:
            hi = m - 1
    return best


# ------------------------------------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contextes", default=os.path.join(RACINE, "data", "lora", "contextes"))
    ap.add_argument("--sortie", default=os.path.join(RACINE, "data", "lora", "donnees_lora"))
    ap.add_argument("--bras", default="", help="bras a prendre, separes par des virgules (defaut : tous les dossiers rejoues)")
    ap.add_argument("--phase", choices=["tout", "cache", "fusion"], default="tout",
                    help="cache : traite --bras et ecrit sortie/cache/<bras>.jsonl.gz (plusieurs processus en parallele) ; "
                         "fusion : relit tous les caches, applique les plafonds et ecrit le jeu")
    ap.add_argument("--tous_bras", default="", help="bras qui comptent pour la vitesse relative (defaut : tous les dossiers)")
    ap.add_argument("--jeux", default="", help="jeux a prendre (essais), separes par des virgules")
    ap.add_argument("--max_len", type=int, default=12288)
    ap.add_argument("--cible_max", type=int, default=6000, help="jetons de reponse au plus (sinon l'exemple est saute)")
    ap.add_argument("--total", type=int, default=800, help="exemples d'entrainement vises au plus")
    ap.add_argument("--par_niveau", type=int, default=8)
    ap.add_argument("--bras_par_niveau", type=int, default=3)
    ap.add_argument("--part_jeu", type=float, default=0.06)
    ap.add_argument("--part_niveau1", type=float, default=0.15)
    ap.add_argument("--eval_max", type=int, default=200, help="exemples d'evaluation au plus (pris a pas reguliers)")
    ap.add_argument("--tolerance", type=int, default=3, help="ecart toleré (jetons) au compte du serveur, + 2 par reponse tronquee")
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    tok = R.tokenizer()
    fin_pensee = tok.convert_tokens_to_ids("</think>")
    fin_gabarit = len(tok(chr(10) + "</think>" + chr(10) * 2 + "<|im_end|>", add_special_tokens=False)["input_ids"])
    bilan = collections.Counter()
    verif_faite = 0
    integrite = []

    if a.phase == "fusion":
        return fusion(a)
    # 1. les candidats, bras par bras, jeu par jeu
    cands = []                     # dict(bras, jeu, partie, niveau, i, role, n_niveau, fichier)
    vitesse = collections.defaultdict(dict)            # (jeu, niveau) -> {bras: appels pour franchir}
    tous = a.tous_bras.split(",") if a.tous_bras else None
    for dossier in sorted(glob.glob(os.path.join(a.contextes, "par*_*"))):
        banc, bras_j = os.path.basename(dossier).split("_", 1)
        # 28/10 : le l78 de par4m n'est pas celui de par2 (autres parties, cache distinct) : l78-par4m
        bras = bras_j if banc in ("par1", "par2") else bras_j + "-" + banc
        if tous is not None and bras not in tous:
            continue
        traite = not a.bras or bras in a.bras.split(",")
        if tous is None and not traite:
            continue
        jeux_ok = a.jeux.split(",") if a.jeux else None
        for f in sorted(glob.glob(os.path.join(dossier, "*.json.gz"))):
            partie = os.path.basename(f)[: -len(".json.gz")]
            jeu = partie.split("-")[0]
            if jeux_ok and jeu not in jeux_ok:
                continue
            infos, par_niveau, franchis = structure(os.path.join(BANCS[banc], bras_j, "journal", partie + ".jsonl"))
            for l, n in franchis.items():
                vitesse[(jeu, l)][bras] = n
            if not traite:
                continue
            for i, role in candidats(infos, par_niveau, franchis).items():
                cands.append(dict(bras=bras, banc=banc, jeu=jeu, partie=partie, niveau=infos[i]["niveau"], i=i, role=role,
                                  n_niveau=franchis[infos[i]["niveau"]], fichier=f, info=infos[i]))
    bilan["candidats"] = len(cands)

    # 2. poids : vitesse, rang, avantage relatif entre bras ; les bras les plus rapides par niveau
    garde_bras = {}
    for (jeu, l), v in vitesse.items():
        med = statistics.median(v.values())
        garde_bras[(jeu, l)] = (med, set(sorted(v, key=lambda b: (v[b], b))[:a.bras_par_niveau]))
    for c in cands:
        n = c["n_niveau"]
        med, rapides = garde_bras[(c["jeu"], c["niveau"])]
        w = 1.5 if n <= 10 else (1.0 if n <= 30 else 0.5)
        w *= 1.3 if c["niveau"] >= 1 else 1.0
        if len(vitesse[(c["jeu"], c["niveau"])]) >= 2:
            w *= min(1.5, max(0.67, med / n))
        w *= 0.5 if c["role"] == "conclusion" else 1.0
        c["w"], c["rapide"] = round(w, 3), c["bras"] in rapides

    # 3. chargement des contextes et filtres, fichier par fichier
    exemples = {"train": [], "eval": []}
    vus = set()
    par_fichier = collections.defaultdict(list)
    for c in cands:
        par_fichier[c["fichier"]].append(c)
    for f, cs in sorted(par_fichier.items()):
        d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        captures = {x["i"]: x for x in d["appels"]}
        # jetons manquants des reponses tronquees (pour le controle d'integrite des contextes qui les contiennent)
        manque, cle_appel = {}, {}
        for x in d["appels"]:
            rep = x["reponse"]
            cle_appel[(rep["raisonnement"] or "", tuple(rep["appels"]))] = x["i"]
            if not x["pensee_complete"]:
                o = d["outils"][x["outils"]]
                manque[x["i"]] = (x["jetons_sortie"] or 0) - len(tok(texte_cible(rep, o), add_special_tokens=False)["input_ids"])
                if x["fin"] == "length" and not rep["appels"]:
                    manque[x["i"]] += fin_gabarit     # coupee par la limite : le gabarit ajoute </think> et <|im_end|>
        # l'ecart propre a chaque epoque : le resume de compaction cite « la fin de la derniere reflexion » ; quand elle
        # etait tronquee au journal, notre resume en cite un autre passage (meme longueur en caracteres, pas en jetons).
        # Mesure au premier appel de l'epoque (contexte = consigne + resume), puis retranche aux appels qui suivent.
        delta_epoque = {}
        for x in sorted(d["appels"], key=lambda y: y["i"]):
            if len(x["msgs"]) == 2 and x["msgs"][1] not in delta_epoque:
                m2 = [d["pool"][h] for h in x["msgs"]]
                n2, _ = ids_prompt(m2, d["outils"][x["outils"]])
                delta_epoque[x["msgs"][1]] = len(n2) - (x["jetons_entree"] or 0)
        for c in cs:
            x = captures.get(c["i"])
            # 28/10 : la copie perturbee d'un jeu reserve (cd82m...) reste aussi hors entrainement (memes mecanismes)
            jeu_eval = (c["jeu"][:-1] if c["jeu"].endswith("m") else c["jeu"]) in RESERVES
            if x is None:
                bilan["exclu_non_rejoue"] += 1
                continue
            if not jeu_eval and not c["rapide"]:
                bilan["exclu_bras_lent"] += 1
                continue
            if not x["pensee_complete"]:
                bilan["exclu_pensee_tronquee"] += 1
                continue
            if not x["code_complet"]:
                bilan["exclu_code_tronque"] += 1
                continue
            if c["info"]["erreur"] or c["info"]["refus"]:
                bilan["exclu_erreur_ou_refus"] += 1
                continue
            msgs = [d["pool"][h] for h in x["msgs"]]
            outils = d["outils"][x["outils"]]
            rep = x["reponse"]
            if verif_faite < 20:
                if not verifie_cible(msgs, outils, rep):
                    raise SystemExit("la cible construite ne suit pas le gabarit (%s/%d)" % (c["partie"], c["i"]))
                verif_faite += 1
            cible = tok(texte_cible(rep, outils), add_special_tokens=False)["input_ids"]
            if len(cible) > a.cible_max:
                bilan["exclu_cible_longue"] += 1
                continue
            if abs(len(cible) - (x["jetons_sortie"] or 0)) > 2:
                bilan["exclu_cible_ne_suit_pas"] += 1
                continue
            # integrite du contexte complet : rendu + jetons manquants des reponses tronquees == compte du serveur
            tronq = [cle_appel.get((m.get("reasoning_content") or "", tuple(tc["function"]["arguments"] for tc in m.get("tool_calls") or [])))
                     for m in msgs if m["role"] == "assistant"]
            tronq = [j for j in tronq if j in manque]
            n_full, _ = ids_prompt(msgs, outils)
            d_ep = delta_epoque.get(x["msgs"][1], 0) if len(x["msgs"]) > 1 else 0
            ecart = len(n_full) + sum(manque[j] for j in tronq) - (x["jetons_entree"] or 0) - d_ep
            if abs(ecart) > a.tolerance + 2 * len(tronq):
                bilan["exclu_integrite"] += 1
                integrite.append(dict(id="%s/%s/%d" % (c["bras"], c["partie"], c["i"]), ecart=ecart, tronquees=len(tronq),
                                      substitutions=x.get("substitutions_avant"), exact=x.get("contexte_exact")))
                continue
            fen = fenetre(msgs, outils, a.max_len - len(cible))
            if fen is None:
                bilan["exclu_fenetre"] += 1
                continue
            ids_p, urls, k_blocs, msgs_f = fen
            # la fenetre contient-elle des reflexions passees tronquees ?
            tronq_f = [cle_appel.get((m.get("reasoning_content") or "", tuple(tc["function"]["arguments"] for tc in m.get("tool_calls") or [])))
                       for m in msgs_f if m["role"] == "assistant"]
            n_tronq_f = sum(1 for j in tronq_f if j in manque)
            ids = ids_p + cible
            mask = [0] * len(ids_p) + [0] * len(cible)
            p_fin = next((k for k, t in enumerate(cible) if t == fin_pensee), -1)
            for k in range(len(cible)):
                mask[len(ids_p) + k] = 1 if k <= p_fin else 2
            h = hashlib.sha1(json.dumps(ids).encode()).hexdigest()
            if h in vus:
                bilan["exclu_doublon"] += 1
                continue
            vus.add(h)
            parle = bool(_PARLE_IMAGE.search(rep["raisonnement"] or ""))
            ids_t = None if parle else ids_prompt(msgs_f, outils, texte_seul=True)[0]
            ex = dict(ids=ids, mask=mask, w=round(c["w"] * (0.7 if d_ep else 1.0), 3), game=c["jeu"], level=c["niveau"] + 1,
                      id="%s/%s/%d" % (c["bras"], c["partie"], c["i"]), images=urls, role=c["role"], bras=c["bras"],
                      n_prompt=len(ids_p), n_cible=len(cible), blocs=k_blocs, tronquees_fenetre=n_tronq_f,
                      contexte_complet_exact=x.get("contexte_exact"), recuperee=x.get("pensee_recuperee"),
                      parle_image=parle, ids_texte=ids_t, resume_inexact=bool(d_ep), eval=jeu_eval)
            exemples["eval" if jeu_eval else "train"].append(ex)
            bilan["gardes_" + ("eval" if jeu_eval else "train")] += 1
        print("%s : %d candidats ; bilan %s" % (os.path.basename(f), len(cs), dict(bilan)), flush=True)
    if a.phase == "cache":
        dc = os.path.join(a.sortie, "cache")
        os.makedirs(dc, exist_ok=True)
        nom = (a.bras or "tous").replace(",", "+")
        with gzip.open(os.path.join(dc, nom + ".jsonl.gz"), "wt", encoding="utf-8") as fh:
            for e in exemples["train"] + exemples["eval"]:
                fh.write(json.dumps(e) + chr(10))
        json.dump({"bilan": dict(bilan), "integrite_echecs": integrite[:200]},
                  open(os.path.join(dc, nom + ".bilan.json"), "w", encoding="utf-8"), indent=1)
        print("cache %s : %d exemples" % (nom, len(exemples["train"]) + len(exemples["eval"])), flush=True)
        return
    return ecrit_jeu(a, exemples, bilan, integrite)


def fusion(a):
    """Relit les caches de tous les bras (phase cache), dedoublonne, puis plafonne et ecrit comme en une passe."""
    exemples, bilan, integrite, vus = {"train": [], "eval": []}, collections.Counter(), [], set()
    for f in sorted(glob.glob(os.path.join(a.sortie, "cache", "*.jsonl.gz"))):
        b = json.load(open(f[: -len(".jsonl.gz")] + ".bilan.json", encoding="utf-8"))
        bilan.update(b["bilan"])
        integrite += b["integrite_echecs"]
        for l in gzip.open(f, "rt", encoding="utf-8"):
            e = json.loads(l)
            h = hashlib.sha1(json.dumps(e["ids"]).encode()).hexdigest()
            if h in vus:
                bilan["exclu_doublon"] += 1
                continue
            vus.add(h)
            exemples["eval" if e["eval"] else "train"].append(e)
    return ecrit_jeu(a, exemples, bilan, integrite)


def ecrit_jeu(a, exemples, bilan, integrite):
    # 4. plafonds : par (bras, jeu, niveau), par jeu, au niveau 1 ; ordre : poids, puis role
    priorite = {"franchit": 0, "effet": 1, "orientation": 2, "inspection": 3, "conclusion": 4}
    tr = sorted(exemples["train"], key=lambda e: (-e["w"], priorite[e["role"]], e["id"]))
    n_bjn, n_jeu, n_insp, garde = collections.Counter(), collections.Counter(), 0, []
    total = min(a.total, len(tr))
    for e in tr:
        if len(garde) >= total:
            break
        cle = (e["bras"], e["game"], e["level"])
        if n_bjn[cle] >= a.par_niveau:
            bilan["plafond_niveau"] += 1
            continue
        if n_jeu[e["game"]] >= math.ceil(a.part_jeu * total):
            bilan["plafond_jeu"] += 1
            continue
        if e["level"] == 1 and sum(1 for g in garde if g["level"] == 1) >= math.ceil(a.part_niveau1 * total):
            bilan["plafond_niveau1"] += 1
            continue
        if e["role"] == "inspection" and n_insp >= total / 3:
            bilan["plafond_inspections"] += 1
            continue
        garde.append(e)
        n_bjn[cle] += 1
        n_jeu[e["game"]] += 1
        n_insp += e["role"] == "inspection"
    exemples["train"] = garde
    ev = sorted(exemples["eval"], key=lambda e: e["id"])
    if len(ev) > a.eval_max:
        pas = len(ev) / a.eval_max
        ev = [ev[int(k * pas)] for k in range(a.eval_max)]
    exemples["eval"] = ev

    # 5. ecriture : avec images, et la variante texte seul
    for nom, exs in exemples.items():
        with open(os.path.join(a.sortie, nom + ".jsonl"), "w", encoding="utf-8") as fh, \
                open(os.path.join(a.sortie, nom + "_texte.jsonl"), "w", encoding="utf-8") as ft:
            for e in exs:
                pub = {k: e[k] for k in ("ids", "mask", "w", "game", "level", "id", "images", "role", "n_prompt", "n_cible",
                                         "tronquees_fenetre", "recuperee")}
                fh.write(json.dumps(pub) + "\n")
                if e["parle_image"] or e.get("ids_texte") is None:
                    continue
                ids_t = e["ids_texte"]
                cible = e["ids"][e["n_prompt"]:]
                pub_t = dict(pub, ids=ids_t + cible, mask=[0] * len(ids_t) + e["mask"][e["n_prompt"]:], images=[],
                             n_prompt=len(ids_t))
                ft.write(json.dumps(pub_t) + "\n")
    # l'evaluation periodique de l'entrainement (60 exemples : ~6 min par evaluation) et la sonde du test a trois voies
    # de fusion_push.py (4 sequences texte seul de 2 048 jetons au plus : SGLang les relit sans images)
    for suffixe in ("", "_texte"):
        lignes = [l for l in open(os.path.join(a.sortie, "eval" + suffixe + ".jsonl"), encoding="utf-8") if l.strip()]
        pas = max(1.0, len(lignes) / 60.0)
        petit = [lignes[int(k * pas)] for k in range(min(60, len(lignes)))]
        open(os.path.join(a.sortie, "eval_petit" + suffixe + ".jsonl"), "w", encoding="utf-8").writelines(petit)
        if suffixe == "_texte":
            sondes = [json.loads(l)["ids"][:2048] for l in petit[:: max(1, len(petit) // 4)][:4]]
            json.dump(sondes, open(os.path.join(a.sortie, "probe.json"), "w"))
    st = {}
    for nom, exs in exemples.items():
        st[nom] = dict(n=len(exs), jetons=sum(len(e["ids"]) for e in exs), cibles=sum(e["n_cible"] for e in exs),
                       images=sum(len(e["images"]) for e in exs), par_jeu=dict(collections.Counter(e["game"] for e in exs)),
                       par_niveau=dict(collections.Counter(e["level"] for e in exs)),
                       par_role=dict(collections.Counter(e["role"] for e in exs)),
                       par_bras=dict(collections.Counter(e["bras"] for e in exs)),
                       fenetres_avec_tronquees=sum(1 for e in exs if e["tronquees_fenetre"]),
                       resumes_inexacts=sum(1 for e in exs if e["resume_inexact"]),
                       recuperees=sum(1 for e in exs if e["recuperee"]),
                       parlent_image=sum(1 for e in exs if e["parle_image"]),
                       cible_mediane=statistics.median([e["n_cible"] for e in exs]) if exs else 0)
    st["bilan"] = dict(bilan)
    st["integrite_echecs"] = integrite[:200]
    json.dump(st, open(os.path.join(a.sortie, "bilan.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
