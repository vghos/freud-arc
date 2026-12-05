# -*- coding: utf-8 -*-
"""D1 v2 (27/10) : LE CERCLE VERTUEUX DU MODELE DU MONDE -- le « saut » de l'entrainement (demande de l'utilisateur,
27/10 : « le saut en plus pour l'entrainement, il faut le chercher des maintenant »).

L'idee (VAGEN, NeurIPS 2025, arXiv 2510.16907 : un agent visuel de 3 G de parametres entraine a estimer l'etat et a
predire l'effet de ses actions passe de 0,21 a 0,82 sur cinq taches multi-tours, GPT-5 0,75) : notre modele ecrit des
MODELES DU MONDE en code -- abstract(grid) -> etat, step(etat, action, row, col) -> etat suivant, l'API meme du chef
d'orchestre (v5.0) --, le CODE garde ceux qui sont exacts sur TOUTES les transitions du niveau, dont les 2 dernieres que
l'invite ne montre pas, et non triviaux ; on entraine le modele sur ses propres reussites. Aucune IA fermee : c'est le
jeu qui juge (consigne : jamais d'entrainement sur des sorties d'IA fermees).

Pourquoi maintenant : D1 (E80, 19/10) avait ete fausse par la limite de longueur (194 reponses sur 227 coupees avant la
fin du bloc de code) ; une des deux seules reponses completes expliquait deja 56 transitions sur 60 (dc22, niveau 2).
Le test propre n'avait jamais ete relance.

    python analyse/d1_v2.py invites [--bras-par-niveau 3]   local : rejoue les journaux des 8 bras du 24/10 (par1, par2)
                                                            -> data/d1_v2/invites.json (pour le GPU) et niveaux.json
                                                            (transitions, pour la verification) ; les 5 jeux reserves de
                                                            la LoRA (cd82, ft09, lp85, sp80, vc33) forment l'evaluation
    python analyse/d1_v2.py tire --serveur URL --invites F --sortie S [--n 4] [--fils 5] [--budget-min 70]
                                                            GPU : tirages bruts, ecrits au fil de l'eau ; l'evaluation
                                                            d'abord (c'est la mesure), puis l'entrainement
    python analyse/d1_v2.py verifie --tirages S --niveaux F [--fils 8]   chaque modele contre toutes les transitions
                                                            (sous-processus a delai ; a faire sur la machine jetable)
    python analyse/d1_v2.py corrige --serveur URL --tirages S --verif V --tour 1 [--parents 2] [--n 2]
                                                            GPU : pour chaque niveau sans modele valide, le modele recoit
                                                            ses erreurs sur les transitions MONTREES (jamais les 2 cachees)
                                                            et se corrige ; ajoute a S (k = 100 x tour + ...), puis verifie
    python analyse/d1_v2.py bilan --verif V                 le rendement, par partie (evaluation / entrainement) et par tour
    python analyse/d1_v2.py donnees --tirages S --verif V   exemples d'entrainement (format de fabrique_donnees.py) ; une
                                                            correction garde sa conversation (essai, retour) dans l'invite
"""
import argparse
import collections
import gzip
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, RACINE)
sys.path.insert(0, ICI)
try:
    from freud_arc.d1 import GARDEES, code_de, invite, message_retour, verifie_code      # noqa: E402
except ImportError:                                             # jeu de donnees Kaggle : d1.py a cote de ce script
    from d1 import GARDEES, code_de, invite, message_retour, verifie_code                # noqa: E402

EVAL = ("cd82", "ft09", "lp85", "sp80", "vc33")             # les jeux reserves de la LoRA (jamais vus a l'entrainement)
BRAS = (("par1", ("l74r", "l80", "l81p", "l83o")), ("par2", ("l75s", "l76", "l78", "l79")))
SOURCES = [os.path.join(RACINE, "resultats_kaggle", "par_24", p, b, "journal") for p, bs in BRAS for b in bs]
SORTIE = os.path.join(RACINE, "data", "d1_v2")
NOMS = {1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT", 5: "SPACE", 6: "CLICK", 7: "UNDO"}
CODES = {"ACTION%d" % i: i for i in range(1, 8)}
HEX = "0123456789abcdef"


def grille_txt(g):
    return ["".join(HEX[int(v) % 16] for v in ligne) for ligne in g]


def transitions(arc, f, niveau):
    """Les transitions jouees sur un niveau d'un journal (apprenant_bloquants.transitions_du_niveau, pour tout journal)."""
    import numpy as np
    from rejoue_journal import joue, lit, prefixe
    appels = lit(f)
    p = prefixe(appels, niveau)
    if p is None:
        return []
    gestes, i = p
    env = arc.make(os.path.basename(f).split("-")[0])
    fd = env.reset()
    for g in gestes:
        fd = joue(env, g)
    T = []
    for a in appels[i:]:
        if a["niveau"] != niveau:
            break
        for g in a["gestes"]:
            g0 = np.asarray(fd.frame[-1], dtype=np.int16)
            fd = joue(env, g)
            if g[0] == "RESET":
                continue
            g1 = np.asarray(fd.frame[-1], dtype=np.int16)
            fini = fd.state.name in ("GAME_OVER", "WIN") or int(fd.levels_completed or 0) > niveau
            T.append(dict(g0=g0, a=CODES[g[0]], x=int(g[1]) if g[0] == "ACTION6" else -1,
                          y=int(g[2]) if g[0] == "ACTION6" else -1, g1=g1, fin=fini))
            if int(fd.levels_completed or 0) > niveau:
                return T
    return T


def invites(a):
    from rejoue_journal import arcade, lit
    from freud_arc.repl import travailleur as T
    arc = arcade()
    cands = []
    for src in SOURCES:
        if not os.path.isdir(src):
            print("absent :", src)
            continue
        bras = os.path.basename(os.path.dirname(src))
        for nomf in sorted(os.listdir(src)):
            f = os.path.join(src, nomf)
            for niveau in sorted({x["niveau"] for x in lit(f)}):
                cands.append((nomf.split("-")[0], niveau, bras, f))
    random.Random(0).shuffle(cands)
    vus, out, ecartes = collections.Counter(), [], collections.Counter()
    for jeu, niveau, bras, f in cands:
        if vus[(jeu, niveau)] >= a.bras_par_niveau:
            continue
        try:
            tr = [t for t in transitions(arc, f, niveau) if not t["fin"]][:a.max_transitions]
        except Exception as e:
            ecartes["rejeu : " + type(e).__name__] += 1
            continue
        if len(tr) < a.min_transitions:
            ecartes["moins de %d transitions" % a.min_transitions] += 1
            continue
        if sum(1 for t in tr if (t["g0"] != t["g1"]).sum() > 2) < 2:
            ecartes["moins de 2 vrais changements"] += 1
            continue
        lignes = []
        for i, t in enumerate(tr):
            try:
                ph = T.changes(t["g0"], t["g1"], limit=4)
            except Exception:
                ph = []
            nom = NOMS[t["a"]]
            nom = "%s(row %d, col %d)" % (nom, t["y"], t["x"]) if nom == "CLICK" else nom
            lignes.append("%d. %s: %s" % (i, nom, "; ".join(ph) if ph else "nothing changed"))
        out.append(dict(id="%s/%s/n%d" % (bras, jeu, niveau + 1), jeu=jeu, niveau=niveau, bras=bras,
                        split="eval" if jeu in EVAL else "train", depart=grille_txt(tr[0]["g0"]), resumes=lignes,
                        transitions=[dict(g0=grille_txt(t["g0"]), g1=grille_txt(t["g1"]), action=NOMS[t["a"]],
                                          row=(t["y"] if t["a"] == 6 else None), col=(t["x"] if t["a"] == 6 else None))
                                     for t in tr]))
        vus[(jeu, niveau)] += 1
    out.sort(key=lambda n: (n["split"] != "eval", n["jeu"], n["niveau"], n["bras"]))
    os.makedirs(SORTIE, exist_ok=True)
    json.dump(out, open(os.path.join(SORTIE, "niveaux.json"), "w", encoding="utf-8"))
    json.dump([dict(id=n["id"], jeu=n["jeu"], niveau=n["niveau"], bras=n["bras"], split=n["split"], invite=invite(n))
               for n in out], open(os.path.join(SORTIE, "invites.json"), "w", encoding="utf-8"), ensure_ascii=False)
    par = collections.Counter(n["split"] for n in out)
    print("%d niveaux (%s) ; %d (jeu, niveau) distincts ; ecartes %s" % (len(out), dict(par), len(vus), dict(ecartes)))
    print("ecrit :", SORTIE, "| invites %.1f Mo, niveaux %.1f Mo" % (
        os.path.getsize(os.path.join(SORTIE, "invites.json")) / 1e6, os.path.getsize(os.path.join(SORTIE, "niveaux.json")) / 1e6))


def _modele(serveur):
    try:
        d = json.loads(urllib.request.urlopen(serveur.rstrip("/") + "/models", timeout=30).read())
        return d["data"][0]["id"]
    except Exception:
        return "freud"


def _demande(serveur, modele, messages, n, max_jetons):
    corps = {"model": modele, "messages": messages, "n": n, "temperature": 0.8,
             "top_p": 0.95, "max_tokens": max_jetons, "chat_template_kwargs": {"enable_thinking": True}}
    req = urllib.request.Request(serveur.rstrip("/") + "/chat/completions", data=json.dumps(corps).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())


def tire(a):
    invs = json.load(open(a.invites, encoding="utf-8"))
    ev = [x for x in invs if x["split"] == "eval"]
    tr = [x for x in invs if x["split"] != "eval"]
    random.Random(1).shuffle(tr)
    deja = set()
    if os.path.exists(a.sortie):
        deja = {json.loads(l)["id"] for l in open(a.sortie, encoding="utf-8") if l.strip()}
    file = [x for x in ev + tr if x["id"] not in deja]
    modele = _modele(a.serveur)
    t0, fin = time.time(), time.time() + 60 * a.budget_min
    stats = collections.Counter()
    verrou = __import__("threading").Lock()
    print("tirages : %d invites (%d d'evaluation), n=%d, %d en vol, %d min ; modele %s" % (
        len(file), len(ev), a.n, a.fils, a.budget_min, modele), flush=True)

    def un(x):
        if time.time() > fin:
            return
        t1 = time.time()
        try:
            # 28/10 : 4 tirages par niveau d'evaluation (la mesure p6 de E97), --n-train par niveau d'entrainement (les
            # donnees n'en gardent que 2 par niveau)
            n = a.n if x["split"] == "eval" or not a.n_train else a.n_train
            r = _demande(a.serveur, modele, [{"role": "user", "content": x["invite"]}], n, a.max_jetons)
        except Exception as e:
            with verrou:
                stats["erreurs"] += 1
            print("  %s : erreur %r" % (x["id"], e), flush=True)
            return
        lignes = []
        for k, c in enumerate(r.get("choices") or []):
            m = c.get("message") or {}
            lignes.append(dict(id=x["id"], k=k, split=x["split"], raisonnement=m.get("reasoning_content") or "",
                               texte=m.get("content") or "", fin=c.get("finish_reason"),
                               secondes=round(time.time() - t1, 1)))
        u = r.get("usage") or {}
        with verrou:
            with open(a.sortie, "a", encoding="utf-8") as fh:
                for l in lignes:
                    fh.write(json.dumps(l, ensure_ascii=False) + "\n")
            stats["invites"] += 1
            stats["tirages"] += len(lignes)
            stats["coupes"] += sum(1 for l in lignes if l["fin"] == "length")
            stats["jetons"] += int(u.get("completion_tokens") or 0)
            if stats["invites"] % 10 == 0:
                print("  %d invites, %d tirages (%d coupes), %.1f M jetons, %.0f s" % (
                    stats["invites"], stats["tirages"], stats["coupes"], stats["jetons"] / 1e6, time.time() - t0), flush=True)

    with ThreadPoolExecutor(a.fils) as ex:
        list(ex.map(un, file))
    print("tirages finis : %s en %.0f s" % (dict(stats), time.time() - t0), flush=True)


def _ouvre(p):
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")


# le retour d'une correction : les transitions MONTREES seulement (les GARDEES dernieres restent cachees : la validite
# est toujours jugee sur toutes) ; meme bac a sable que verifie_code (sous-processus -I a delai)
RETOUR = r'''
import json, sys, traceback
import numpy as np
code = open(sys.argv[1], encoding="utf-8").read()
niv = json.load(open(sys.argv[2], encoding="utf-8"))
vues = int(sys.argv[3])
HEX = "0123456789abcdef"
def g(t):
    return np.array([[HEX.index(ch) for ch in ligne] for ligne in t], dtype=np.int16)
def egal(a, b):
    try:
        r = a == b
        return bool(r.all()) if hasattr(r, "all") else bool(r)
    except Exception:
        return False
def court(x):
    s = repr(x)
    return s if len(s) <= 300 else s[:300] + "..."
def nom(t):
    return "CLICK(row %s, col %s)" % (t["row"], t["col"]) if t["action"] == "CLICK" else t["action"]
out = dict(erreur=None, vues=vues, exactes=0, types=None, plantages=[], fausses=[], invisibles=[])
try:
    espace = {"np": np}
    exec(compile(code, "<modele>", "exec"), espace)
    abstract, step = espace["abstract"], espace["step"]
except BaseException:
    out["erreur"] = traceback.format_exc(limit=2)[-1200:]
    print(json.dumps(out))
    sys.exit()
for i, t in enumerate(niv["transitions"][:vues]):
    try:
        g0, g1 = g(t["g0"]), g(t["g1"])
        s0, s1 = abstract(g0), abstract(g1)
        if out["types"] is None and not isinstance(s0, (tuple, int, str, frozenset)):
            out["types"] = type(s0).__name__
        p = step(s0, t["action"], t["row"], t["col"])
    except Exception as e:
        out["plantages"].append("transition %d (%s): %s: %s" % (i, nom(t), type(e).__name__, str(e)[:200]))
        continue
    if egal(p, s1):
        out["exactes"] += 1
    else:
        out["fausses"].append("transition %d (%s): abstract(before) = %s ; your step gives %s ; but abstract(after) = %s"
                              % (i, nom(t), court(s0), court(p), court(s1)))
    if (g0 != g1).sum() > 2 and egal(s0, s1):
        out["invisibles"].append("transition %d (%s): the grid changed, but abstract(before) == abstract(after) = %s"
                                 % (i, nom(t), court(s0)))
print(json.dumps(out))
'''


def retour_code(code, niv, delai=20):
    """Le detail des erreurs du modele sur les transitions montrees ; None s'il ne finit pas dans le delai."""
    import shutil
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="d1r_")
    fc, fn, fr = os.path.join(d, "m.py"), os.path.join(d, "n.json"), os.path.join(d, "r.py")
    open(fc, "w", encoding="utf-8").write(code)
    json.dump(niv, open(fn, "w", encoding="utf-8"))
    open(fr, "w", encoding="utf-8").write(RETOUR)
    vues = len(niv["transitions"]) - GARDEES
    try:
        r = subprocess.run([sys.executable, "-I", fr, fc, fn, str(vues)], capture_output=True, text=True, timeout=delai)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def corrige(a):
    """Un tour de correction : chaque niveau encore sans modele valide renvoie ses meilleurs essais (des tours
    precedents, avec code) au modele, avec le detail de leurs erreurs sur les transitions montrees ; les reponses
    s'ajoutent aux tirages (k = 100 x tour + 10 x parent + j ; historique = la conversation envoyee)."""
    assert a.parents <= 9 and a.n <= 10
    niveaux = {n["id"]: n for n in json.load(_ouvre(a.niveaux))}
    invs = {x["id"]: x for x in json.load(open(a.invites, encoding="utf-8"))}
    tirs = [json.loads(l) for l in open(a.tirages, encoding="utf-8") if l.strip()]
    vs = {(v["id"], v["k"]): v for v in (json.loads(l) for l in open(a.verif, encoding="utf-8") if l.strip())}
    valides = {i for (i, _k), v in vs.items() if v["bilan"] and v["bilan"]["valide"]}
    utilises = {(t["id"], t["parent"]) for t in tirs if "parent" in t}
    deja = collections.Counter()                      # parents deja servis a ce tour (reprise)
    for nid, _p in {(t["id"], t["parent"]) for t in tirs if t.get("tour") == a.tour}:
        deja[nid] += 1
    cands = collections.defaultdict(list)
    for t in tirs:
        v = vs.get((t["id"], t["k"]))
        if t["k"] // 100 >= a.tour or t["id"] in valides or not v or not v["code"] or (t["id"], t["k"]) in utilises:
            continue
        b = v["bilan"]                                # non triviaux d'abord (un modele constant est « exact »)
        cands[t["id"]].append(((1 if b["non_trivial"] else 0, b["exactes"] / max(1, b["total"])) if b else (-1, 0.0),
                               t["k"], t))
    taches = []
    for nid, cs in cands.items():
        cs.sort(key=lambda c: (-c[0][0], -c[0][1], -c[1]))
        for m, (_s, _k, t) in enumerate(cs[:max(0, a.parents - deja[nid])], start=deja[nid]):
            taches.append((invs[nid]["split"] != "eval", -cs[0][0][0], -cs[0][0][1], nid, m, t))
    taches.sort(key=lambda x: x[:5])                  # l'evaluation d'abord, puis les plus proches du but
    modele = _modele(a.serveur)
    t0, fin = time.time(), time.time() + 60 * a.budget_min
    stats = collections.Counter()
    verrou = __import__("threading").Lock()
    print("correction, tour %d : %d parents sur %d niveaux sans modele valide (%d d'evaluation), n=%d, %d min ; "
          "modele %s" % (a.tour, len(taches), len({x[3] for x in taches}), sum(1 for x in taches if not x[0]), a.n,
                         a.budget_min, modele), flush=True)

    def un(x):
        nid, m, t = x[3:]
        if time.time() > fin:
            return
        code = code_de(t["texte"]) or code_de(t["raisonnement"])
        hist = (t.get("historique") or [{"role": "user", "content": invs[nid]["invite"]}]) + [
            {"role": "assistant", "content": "```python\n" + code.rstrip("\n") + "\n```"},
            {"role": "user", "content": message_retour(retour_code(code, niveaux[nid], delai=a.delai), a.delai)}]
        t1 = time.time()
        try:
            r = _demande(a.serveur, modele, hist, a.n, a.max_jetons)
        except Exception as e:
            with verrou:
                stats["erreurs"] += 1
            print("  %s : erreur %r" % (nid, e), flush=True)
            return
        lignes = []
        for j, c in enumerate((r.get("choices") or [])[:a.n]):
            mm = c.get("message") or {}
            lignes.append(dict(id=nid, k=100 * a.tour + 10 * m + j, split=invs[nid]["split"],
                               raisonnement=mm.get("reasoning_content") or "", texte=mm.get("content") or "",
                               fin=c.get("finish_reason"), secondes=round(time.time() - t1, 1), tour=a.tour,
                               parent=t["k"], historique=hist))
        u = r.get("usage") or {}
        with verrou:
            with open(a.tirages, "a", encoding="utf-8") as fh:
                for l in lignes:
                    fh.write(json.dumps(l, ensure_ascii=False) + "\n")
            stats["parents"] += 1
            stats["tirages"] += len(lignes)
            stats["coupes"] += sum(1 for l in lignes if l["fin"] == "length")
            stats["jetons"] += int(u.get("completion_tokens") or 0)
            if stats["parents"] % 10 == 0:
                print("  %d parents, %d tirages (%d coupes), %.1f M jetons, %.0f s" % (
                    stats["parents"], stats["tirages"], stats["coupes"], stats["jetons"] / 1e6, time.time() - t0),
                      flush=True)

    with ThreadPoolExecutor(a.fils) as ex:
        list(ex.map(un, taches))
    print("correction, tour %d, finie : %s en %.0f s" % (a.tour, dict(stats), time.time() - t0), flush=True)


def verifie(a):
    niveaux = {n["id"]: n for n in json.load(_ouvre(a.niveaux))}
    tirs = [json.loads(l) for l in open(a.tirages, encoding="utf-8") if l.strip()]
    faits = set()
    if os.path.exists(a.verif):
        faits = {(v["id"], v["k"]) for v in (json.loads(l) for l in open(a.verif, encoding="utf-8") if l.strip())}
    tirs = [t for t in tirs if (t["id"], t["k"]) not in faits]
    verrou = __import__("threading").Lock()
    t0 = time.time()

    def un(t):
        code = code_de(t["texte"]) or code_de(t["raisonnement"])
        b = verifie_code(code, niveaux[t["id"]], delai=a.delai) if code else None
        v = dict(id=t["id"], k=t["k"], split=t["split"], code=bool(code), fin=t["fin"], bilan=b)
        with verrou:
            with open(a.verif, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(v) + "\n")

    with ThreadPoolExecutor(a.fils) as ex:
        list(ex.map(un, tirs))
    print("verification : %d tirages en %.0f s" % (len(tirs), time.time() - t0), flush=True)
    bilan(a)


def bilan(a):
    """Le tour 0 (premier jet : la mesure p6 de E97), puis chaque tour de correction et le cumul."""
    vs = [json.loads(l) for l in open(a.verif, encoding="utf-8") if l.strip()]
    for split in ("eval", "train"):
        v = [x for x in vs if x["split"] == split and x["k"] < 100]
        if not v:
            continue
        par = collections.defaultdict(list)
        for x in v:
            par[x["id"]].append(x)
        ok = [i for i, xs in par.items() if any(x["bilan"] and x["bilan"]["valide"] for x in xs)]
        exe = sum(1 for x in v if x["bilan"])
        meil = [max([x["bilan"]["exactes"] / max(1, x["bilan"]["total"]) for x in xs
                     if x["bilan"] and x["bilan"]["non_trivial"]] or [0]) for xs in par.values()]
        print("%-5s : %d niveaux, %d tirages ; coupes %d ; executables %d ; valides %d ; niveaux avec >= 1 modele "
              "valide : %d (%.0f %%) ; meilleur taux d'exactitude moyen (non triviaux) %.0f %%" % (
                  split, len(par), len(v), sum(1 for x in v if x["fin"] == "length"), exe,
                  sum(1 for x in v if x["bilan"] and x["bilan"]["valide"]), len(ok), 100.0 * len(ok) / max(1, len(par)),
                  100.0 * sum(meil) / max(1, len(meil))), flush=True)
        cumul = set(ok)
        for tour in sorted({x["k"] // 100 for x in vs if x["split"] == split} - {0}):
            vt = [x for x in vs if x["split"] == split and x["k"] // 100 == tour]
            neufs = {x["id"] for x in vt if x["bilan"] and x["bilan"]["valide"]} - cumul
            cumul |= neufs
            print("%-5s : correction %d : %d niveaux, %d tirages ; coupes %d ; executables %d ; valides %d ; niveaux "
                  "rattrapes %d ; cumul : %d niveaux sur %d (%.0f %%)" % (
                      split, tour, len({x["id"] for x in vt}), len(vt), sum(1 for x in vt if x["fin"] == "length"),
                      sum(1 for x in vt if x["bilan"]), sum(1 for x in vt if x["bilan"] and x["bilan"]["valide"]),
                      len(neufs), len(cumul), len(par), 100.0 * len(cumul) / max(1, len(par))), flush=True)


def donnees(a):
    """Les modeles VALIDES (exacts sur toutes les transitions, dont les 2 cachees, et non triviaux) deviennent des
    exemples d'entrainement : l'invite, puis la reponse telle que le modele l'a ecrite (reflexion, puis code). Une
    correction garde dans l'invite la conversation envoyee (essai, retour d'erreurs) : le modele apprend a se corriger,
    comme le chef d'orchestre le lui demande en partie. Les premiers jets passent avant les corrections."""
    import rendu_qwen as R
    tok = R.tokenizer()
    tirs = {(t["id"], t["k"]): t for t in (json.loads(l) for l in open(a.tirages, encoding="utf-8") if l.strip())}
    invs = {x["id"]: x for x in json.load(open(a.invites, encoding="utf-8"))}
    fin_pensee = tok.convert_tokens_to_ids("</think>")
    out, par_niveau = {"train": [], "eval": []}, collections.Counter()
    vs = sorted((json.loads(l) for l in open(a.verif, encoding="utf-8") if l.strip()), key=lambda v: (v["k"] // 100, v["k"]))
    for v in vs:
        if not (v["bilan"] and v["bilan"]["valide"]) or v["fin"] == "length":
            continue
        if par_niveau[v["id"]] >= a.max_par_niveau:
            continue
        t, x = tirs[(v["id"], v["k"])], invs[v["id"]]
        ids_p = tok(R.rend(t.get("historique") or [{"role": "user", "content": x["invite"]}], [], generation=True),
                    add_special_tokens=False)["input_ids"]
        cible_txt = (t["raisonnement"] or "").strip() + "\n</think>\n\n" + (t["texte"] or "").strip() + "<|im_end|>"
        cible = tok(cible_txt, add_special_tokens=False)["input_ids"]
        p_fin = next((k for k, c in enumerate(cible) if c == fin_pensee), -1)
        mask = [0] * len(ids_p) + [1 if k <= p_fin else 2 for k in range(len(cible))]
        out[v["split"]].append(dict(ids=ids_p + cible, mask=mask, w=1.0, game=x["jeu"], level=x["niveau"] + 1,
                                    id="d1v2/%s/%d" % (v["id"], v["k"]), images=[],
                                    role="modele_du_monde" if v["k"] < 100 else "modele_du_monde_correction",
                                    tour=v["k"] // 100, n_prompt=len(ids_p), n_cible=len(cible), tronquees_fenetre=0,
                                    recuperee=False))
        par_niveau[v["id"]] += 1
    os.makedirs(a.sortie_donnees, exist_ok=True)
    for nom, exs in out.items():
        with open(os.path.join(a.sortie_donnees, "modele_du_monde_%s.jsonl" % nom), "w", encoding="utf-8") as fh:
            for e in exs:
                fh.write(json.dumps(e) + "\n")
    print("exemples : %s (dont corrections %d) ; %d niveaux distincts ; jetons cibles moyens %.0f" % (
        {k: len(v) for k, v in out.items()}, sum(1 for e in out["train"] + out["eval"] if e["tour"]), len(par_niveau),
        sum(e["n_cible"] for e in out["train"] + out["eval"]) / max(1, len(out["train"]) + len(out["eval"]))))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="etape", required=True)
    p = sp.add_parser("invites")
    p.add_argument("--bras-par-niveau", type=int, default=3)
    p.add_argument("--min-transitions", type=int, default=5)
    p.add_argument("--max-transitions", type=int, default=40)
    p = sp.add_parser("tire")
    p.add_argument("--serveur", required=True)
    p.add_argument("--invites", default=os.path.join(SORTIE, "invites.json"))
    p.add_argument("--sortie", required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--n-train", type=int, default=0, help="tirages par niveau d'entrainement (0 : comme --n)")
    p.add_argument("--fils", type=int, default=5)
    p.add_argument("--max-jetons", type=int, default=16000)
    p.add_argument("--budget-min", type=float, default=70)
    p = sp.add_parser("verifie")
    p.add_argument("--tirages", required=True)
    p.add_argument("--niveaux", default=os.path.join(SORTIE, "niveaux.json"))
    p.add_argument("--verif", required=True)
    p.add_argument("--fils", type=int, default=8)
    p.add_argument("--delai", type=int, default=20)
    p = sp.add_parser("corrige")
    p.add_argument("--serveur", required=True)
    p.add_argument("--tirages", required=True)
    p.add_argument("--verif", required=True)
    p.add_argument("--invites", default=os.path.join(SORTIE, "invites.json"))
    p.add_argument("--niveaux", default=os.path.join(SORTIE, "niveaux.json"))
    p.add_argument("--tour", type=int, required=True)
    p.add_argument("--parents", type=int, default=2)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--fils", type=int, default=5)
    p.add_argument("--max-jetons", type=int, default=16000)
    p.add_argument("--budget-min", type=float, default=30)
    p.add_argument("--delai", type=int, default=20)
    p = sp.add_parser("bilan")
    p.add_argument("--verif", required=True)
    p = sp.add_parser("donnees")
    p.add_argument("--tirages", required=True)
    p.add_argument("--verif", required=True)
    p.add_argument("--invites", default=os.path.join(SORTIE, "invites.json"))
    p.add_argument("--sortie-donnees", default=os.path.join(SORTIE, "donnees"))
    p.add_argument("--max-par-niveau", type=int, default=2)
    a = ap.parse_args()
    dict(invites=invites, tire=tire, verifie=verifie, corrige=corrige, bilan=bilan, donnees=donnees)[a.etape](a)


if __name__ == "__main__":
    main()
