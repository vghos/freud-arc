# -*- coding: utf-8 -*-
"""BANC DIFFERENTIEL DES NIVEAUX BLOQUANTS (banc D ; 18/10, relecture n° 8 : Sonnet et Argon).

Construit le fichier de banc lu par le harnais (FREUD_BANC). Pour chaque niveau vise (jeu, indice du niveau), K copies
du jeu (noms <jeu>d<k> pour un niveau bloquant, <jeu>t<k> pour un temoin), chacune avec :
  - le PREFIXE : les gestes du journal d'un essai qui amenent au debut du niveau (rejeu exact verifie,
    analyse/rejoue_journal.py) ;
  - les NOTES reconstituees du code des appels precedents (affectations litterales de notes : notes[k] = ...,
    notes.update({...}), del notes[k]) ; le journal ne garde pas les notes elles-memes ;
  - les FONCTIONS reconstituees de la meme facon que le REPL les retient (imports, constantes litterales, fonctions de
    premier niveau ; les 14 plus recentes) ;
  - le niveau CIBLE : la partie s'arrete des qu'il est franchi, ou au plafond d'appels (FREUD_LLM_APPELS).
Limites (dites dans le protocole) : la conversation des niveaux precedents n'est pas reconstituee (depart a neuf, comme
apres une compaction) ; 15 appels de l74 ont un code coupe a 3 000 caracteres, ignore.

    python analyse/banc_d.py --essai l74 --k 3 --kt 2 --sortie kaggle/banc_d/banc.json
"""
import argparse
import ast
import json
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, ICI)
from rejoue_journal import arcade, joue, lit, prefixe              # noqa: E402

# les 14 niveaux que l'agent public franchit et l74 non (2 h, 25 jeux ; indice = niveaux franchis par l74)
BLOQUANTS = [("bp35", 0), ("cn04", 1), ("dc22", 1), ("g50t", 1), ("ls20", 1), ("r11l", 1), ("s5i5", 2), ("sb26", 4),
             ("sk48", 0), ("sp80", 3), ("tn36", 1), ("tr87", 1), ("tu93", 5), ("wa30", 2)]
# dont les traces ont ete lues (dossier n° 8) : niveaux de DEVELOPPEMENT ; les autres sont RETENUS (jamais lus)
DEVELOPPEMENT = {"cn04", "r11l", "s5i5", "sb26", "tr87"}
# temoins : des niveaux que l74 ET l'agent public franchissent, en 8 a 40 appels pour l74 (choisis par temoins())
FONCTIONS_MAX = 14
FONCTION_SRC_MAX = 3500


def _litteral(n):
    try:
        ast.literal_eval(n)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def etat_repl(appels):
    """Notes (dict) et fonctions (format du REPL) reconstituees du code des appels donnes, dans l'ordre."""
    notes, fonctions, ordre, imports, constantes = {}, {}, {}, {}, {}
    k = 0
    for a in appels:
        for brut in a.get("codes") or []:
            try:
                code = json.loads(brut).get("code", "")
                arbre = ast.parse(code)
            except (ValueError, SyntaxError, AttributeError):
                continue                                   # code coupe a 3 000 caracteres, ou appel `play`
            for n in arbre.body:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    src = ast.get_source_segment(code, n) or ""
                    if src:
                        imports.setdefault(src, len(imports))
                elif isinstance(n, ast.Assign) and len(n.targets) == 1:
                    t = n.targets[0]
                    if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "notes"
                            and _litteral(t.slice) and _litteral(n.value)):
                        notes[ast.literal_eval(t.slice)] = ast.literal_eval(n.value)
                    elif isinstance(t, ast.Name) and _litteral(n.value):
                        src = ast.get_source_segment(code, n) or ""
                        if src and len(src) <= 4000:
                            constantes[t.id] = src
                elif (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                      and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name)
                      and n.value.func.value.id == "notes" and n.value.func.attr == "update"
                      and len(n.value.args) == 1 and _litteral(n.value.args[0])):
                    d = ast.literal_eval(n.value.args[0])
                    if isinstance(d, dict):
                        notes.update(d)
                elif isinstance(n, ast.Delete):
                    for t in n.targets:
                        if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "notes"
                                and _litteral(t.slice)):
                            notes.pop(ast.literal_eval(t.slice), None)
                elif isinstance(n, ast.FunctionDef):
                    src = ast.get_source_segment(code, n) or ""
                    if src and len(src) <= FONCTION_SRC_MAX:
                        k += 1
                        fonctions[n.name] = src
                        ordre[n.name] = k
    garde = sorted(fonctions, key=lambda nom: ordre[nom])[-FONCTIONS_MAX:]
    src = {nom: fonctions[nom] for nom in garde}
    src["__imports__"] = sorted(imports, key=imports.get)
    src["__constantes__"] = [constantes[nom] for nom in sorted(constantes) if nom not in src]
    return notes, src


def lit_avec_code(f):
    """Les appels du journal (niveau, gestes) avec le code brut de chaque appel."""
    appels = lit(f)
    codes, i = [], -1
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            i += 1
            codes.append(x.get("appels") or [])
    for a, c in zip(appels, codes):
        a["codes"] = c
    return appels


SOURCE = [None]                                  # --dossier : un dossier de journaux (sinon vague_samedi/<essai>)


def journal(essai, jeu):
    d = SOURCE[0] or os.path.join(RACINE, "resultats_kaggle", "vague_samedi", essai, "journal")
    return os.path.join(d, [x for x in os.listdir(d) if x.startswith(jeu + "-")][0])


def instantanes(f, niveau):
    """v2 (FREUD_JOURNAL_CONTEXTE, FREUD_JOURNAL_CODE) : la conversation du premier appel du niveau, et l'etat exact du
    REPL a l'entree du niveau (notes, fonctions) ; None quand le journal ne les a pas."""
    ctx = notes = fonctions = None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "contexte" in x and int(x.get("niveau") or 0) == niveau and ctx is None:
            ctx = x["contexte"]
        if "notes_niveau" in x and int(x.get("niveau") or 0) == niveau:
            notes, fonctions = x.get("notes_niveau") or "{}", x.get("fonctions_src") or {}
    return ctx, notes, fonctions


def cible(essai, jeu, niveau, arc):
    """L'entree de banc d'un niveau : prefixe, notes, fonctions ; le rejeu du prefixe doit amener au niveau."""
    appels = lit_avec_code(journal(essai, jeu))
    p = prefixe(appels, niveau)
    if p is None:
        raise ValueError("%s : le journal n'atteint pas le niveau d'indice %d" % (jeu, niveau))
    gestes, i = p
    env = arc.make(jeu)
    fd = env.reset()
    for g in gestes:
        fd = joue(env, g)
    atteint = int(fd.levels_completed or 0)
    assert atteint == niveau, "%s : le rejeu amene au niveau %d, pas %d" % (jeu, atteint, niveau)
    notes, fonctions = etat_repl(appels[:i])
    e = dict(jeu=jeu, cible=niveau, prefixe=gestes, notes=json.dumps(notes, default=str), fonctions_src=fonctions,
             appels_avant=i, appels_l74=sum(1 for a in appels if a["niveau"] == niveau), etat="reconstitue")
    ctx, notes_ex, fonctions_ex = instantanes(journal(essai, jeu), niveau)
    if notes_ex is not None:
        e.update(notes=notes_ex, fonctions_src=fonctions_ex, etat="exact")
    if ctx:
        e["contexte"] = ctx
    return e


def temoins(essai, n, exclus):
    """n niveaux que l'essai et l'agent public franchissent tous deux, en 8 a 40 appels pour l'essai, un par jeu."""
    pub = {g["game_id"][:4]: g["levels_completed"] for g in json.load(open(os.path.join(
        RACINE, "resultats_kaggle", "vague_samedi", "franzen2h", "benchmark.json"), encoding="utf-8"))["game_runs"]}
    cands = []
    for f in sorted(os.listdir(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", essai, "journal"))):
        jeu = f.split("-")[0]
        if jeu in exclus:
            continue
        appels = lit(journal(essai, jeu))
        par = {}
        for a in appels:
            par[a["niveau"]] = par.get(a["niveau"], 0) + 1
        franchis = max(par) if par else 0                  # le dernier niveau joue est peut-etre en cours
        for niv in range(1, min(franchis, pub.get(jeu, 0))):
            if 8 <= par.get(niv, 0) <= 40:
                cands.append((abs(par[niv] - 20), jeu, niv, par[niv]))
    cands.sort()
    choisis, vus = [], set()
    for _, jeu, niv, nb in cands:
        if jeu not in vus:
            vus.add(jeu)
            choisis.append((jeu, niv))
        if len(choisis) >= n:
            break
    return choisis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essai", default="l74")
    ap.add_argument("--k", type=int, default=3, help="tentatives par niveau bloquant")
    ap.add_argument("--kt", type=int, default=2, help="tentatives par niveau temoin")
    ap.add_argument("--temoins", type=int, default=4)
    ap.add_argument("--sortie", default=os.path.join(RACINE, "kaggle", "banc_d", "banc.json"))
    ap.add_argument("--dossier", default="", help="v2 : dossier des journaux de l'essai source (instantanes)")
    a = ap.parse_args()
    SOURCE[0] = a.dossier or None
    arc = arcade()
    banc, resume = {}, []
    tem = temoins(a.essai, a.temoins, {j for j, _ in BLOQUANTS})
    for (jeu, niv), sorte, k in [(b, "d", a.k) for b in BLOQUANTS] + [(t, "t", a.kt) for t in tem]:
        e = cible(a.essai, jeu, niv, arc)
        e["sorte"] = "bloquant" if sorte == "d" else "temoin"
        e["lot"] = ("developpement" if jeu in DEVELOPPEMENT else "retenu") if sorte == "d" else "temoin"
        for i in range(1, k + 1):
            banc["%s%s%d" % (jeu, sorte, i)] = e
        resume.append("%s n%d (%s, %s) : prefixe %d gestes, %d notes, %d fonctions (%s), conversation %s ; source : %d appels"
                      " sur ce niveau" % (
            jeu, niv + 1, e["sorte"], e["lot"], len(e["prefixe"]), len(json.loads(e["notes"])),
            len([n for n in e["fonctions_src"] if not n.startswith("__")]), e["etat"],
            "%d messages" % len(e["contexte"]) if e.get("contexte") else "absente", e["appels_l74"]))
    os.makedirs(os.path.dirname(a.sortie), exist_ok=True)
    if any(e.get("contexte") for e in banc.values()):
        # v2 : chaque niveau une seule fois ; les copies y renvoient (la conversation restauree pese lourd)
        niveaux, copies = {}, {}
        for copie, e in banc.items():
            cle = "%s-%d" % (e["jeu"], e["cible"])
            niveaux[cle] = e
            copies[copie] = cle
        banc = {"_format": 2, "copies": copies, "niveaux": niveaux}
    json.dump(banc, open(a.sortie, "w", encoding="utf-8"))
    print("\n".join(resume))
    n = len(banc["copies"]) if banc.get("_format") == 2 else len(banc)
    print("%d copies -> %s (%d Ko)" % (n, a.sortie, os.path.getsize(a.sortie) // 1024))


if __name__ == "__main__":
    main()
