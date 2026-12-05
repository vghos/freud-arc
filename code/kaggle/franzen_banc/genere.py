# -*- coding: utf-8 -*-
"""BANC DU 31/10 (E120) : F7 et ses variantes jouent nos 25 jeux perturbes pendant 2 h, 2 tirages chacune.

LES BRAS (le livre de leoprovorov, « The Book of Ideas », a change le plan du 30/10 ; plan factoriel d'E118 abandonne) :
  temoin   F7 tel quel (NVFP4, 16 places, 18 flux) : le banc joue 25 jeux, donc remplit les places et le cache, ce que le test de
           30 min sur 10 jeux du livre ne pouvait pas faire. C'est lui qui autorise l'envoi de F7 ;
  f5       F5 (FP8, 10 places) : la reference qui manquait ;
  mem      F7 + la memoire des niveaux resolus, version sans rupture du cache (lalalia9) : la seule famille de changements de
           texte avec des resultats positifs independants ;
  tp       F7 + la temperature T* du pre-vol E118, si une temperature le passe ;
  pin      F7 + le debut du niveau garde a la vidange (E122, 1 tirage : il cherche la panne ou la catastrophe) ;
  k8, k6   F7 + 8 ou 6 experts par jeton : en reserve, la boucle ne pousse que ceux de K* (E122).
  experts8, experts6 : sondes NLL, pas des parties. Le temoin FP8 de la nuit, seul le nombre d'experts change (E122).

Un bras ne differe de sa source (F7, ou F5 pour f5) que par le crochet (25 jeux, 1 passage, 2 h, celui de
kaggle/franzen_donnees/genere.py : 18 x 2 h / 25 = 1,44 h de flux par jeu, contre 18 x 8,3 h / 110 = 1,36 h au concours), les jeux
perturbes (le modele ne peut pas reconnaitre le plateau) et, s'il le faut, quelques variables, la memoire, le debut de niveau ou
les experts.

    python kaggle/franzen_banc/genere.py --temperature 0.3
    python kaggle/franzen_banc/genere.py --sans-temperature
"""
import argparse
import copy
import importlib.util
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F7 = os.path.join(RACINE, "kaggle", "franzen_f7", "notebook")
F5 = os.path.join(RACINE, "kaggle", "franzen_f5", "notebook")
SORTIE = os.path.join(RACINE, "kaggle", "franzen_banc")
MEMOIRE = os.path.join(SORTIE, "memoire_niveaux.py")
PIN = os.path.join(SORTIE, "garde_debut_niveau.py")
SONDE_TEMOIN = os.path.join(RACINE, "kaggle", "lora", "sonde_nll_kv_fp8_temoin")
EXPERTS = (8, 6)                    # E122 : experts par jeton essayes contre les 10 du modele
VARIANTES = ("ebv", "r448n22ebv", "r416n22ebv", "r416n22mem", "r416n24mem")   # E130, E131, E134 : extra_buffer sans saut de verrou, seule ou elaguee, generees a part par franzen_f7/genere.py --variante
BASE = "r448n22ebv"                # E131 : la base retenue au banc du 31/10 ; mem, tp, pin et le second tirage partent d'elle, plus de F7
ANCRE_SONDE = "'--model-path', MODELE,"
ANCRE_SERVEUR = '"--model-path", MODEL_DIR,'
JEUX_META = "cakpovital/freud-arc-jeux-meta"
ANCRE_ENV = "os.environ.update({k: str(v) for k,v in setup_env.items()})"
JEUX_VIEUX = "bm.games = _offline_games(competition_env_files)"
JEUX_NEUFS = ("bm.games = _offline_games(os.path.dirname(os.path.dirname(os.path.dirname(sorted(__import__('glob')"
              ".glob('/kaggle/input/**/ar25m/*/metadata.json', recursive=True))[0]))))  # FREUD-ARC : jeux perturbes")
MARQUE_CORRECTIONS = "#FREUD_CORRECTIONS"


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bras(temperature):
    """[(nom, source, reglages, options)] dans l'ordre de depart : la premiere vague (temoin, f5) decide de l'envoi de F7.
    F5 ne sert de reference qu'a cette vague : pas de second tirage (E122)."""
    tete = [("temoin", "f7", {}, {}), ("f5", "f5", {}, {})] + [(v, v, {}, {}) for v in VARIANTES]
    suite = [("mem", BASE, {}, dict(memoire=True))]
    if temperature is not None:
        suite.append(("tp", BASE, {"LOCAL_ANALYZER_TEMPERATURE": str(temperature)}, {}))
    reprises = [(n + "-b", s, r, o) for n, s, r, o in [(BASE, BASE, {}, {})] + suite]
    return tete, suite + reprises + [("pin", BASE, {}, dict(pin=True))]


def reserve():
    """Les bras d'experts : la boucle ne pousse que ceux de K*, une fois les sondes lues (E122)."""
    return [("k%d%s" % (k, s), "f7", {}, dict(experts=k)) for k in EXPERTS for s in ("", "-b")]


def surcharge(k, q):
    """Les arguments du serveur, entre guillemets q. Le drafter garde ses experts : sans le second drapeau, il heriterait du premier."""
    return "%s--json-model-override-args%s, %r, %s--speculative-draft-model-override-args%s, %s{}%s," % (
        q, q, json.dumps({"text_config": {"num_experts_per_tok": k}}), q, q, q, q)


def fabrique_sonde(k, F2, P):
    """E122 : le temoin FP8 de la nuit, seul le nombre d'experts change ; sans LoRA, comme le pre-vol."""
    fichier = "freud-arc-sonde-nll.ipynb"
    nb = json.load(open(os.path.join(SONDE_TEMOIN, fichier), encoding="utf-8"))
    meta = json.load(open(os.path.join(SONDE_TEMOIN, "kernel-metadata.json"), encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    if len(cells) != 4:
        sys.exit("ECHEC : sonde temoin a %d cellules" % len(cells))
    cells[2] = F2.cellule_code(F2.remplace_une_fois(F2.source(cells[2]), ANCRE_SONDE, "%s %s" % (ANCRE_SONDE, surcharge(k, "'")), "experts"))
    cells[3] = F2.cellule_code(P.sans_lora(F2.source(cells[3])))
    cells[0] = F2.cellule_md("# FREUD-ARC banc du 31/10 : sonde a %d experts par jeton\n\nTemoin FP8 (`sonde_nll_kv_fp8_temoin`), sans LoRA, "
                             "`num_experts_per_tok` = %d pour le modele principal, drafter inchange. NLL de base contre K = 10 (E122)." % (k, k))
    slug = "freud-arc-banc-experts%d" % k
    meta.update(id="cakpovital/" + slug, title="FREUD-ARC banc experts%d" % k, code_file=slug + ".ipynb")
    dossier = os.path.join(SORTIE, "experts%d" % k)
    os.makedirs(dossier, exist_ok=True)
    nb["cells"] = cells
    with open(os.path.join(dossier, slug + ".ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def fabrique(nom, source, reglages, options, duree, D, F2):
    dossier_source, fichier = ((F7, "freud-arc-franzen-f7.ipynb") if source == "f7" else (F5, "freud-arc-franzen-f5.ipynb")
                               if source == "f5" else (F7 + "_" + source, "freud-arc-franzen-f7-%s.ipynb" % source))
    nb = json.load(open(os.path.join(dossier_source, fichier), encoding="utf-8"))
    meta = json.load(open(os.path.join(dossier_source, "kernel-metadata.json"), encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    crochet = [i for i in code if "Make one-off changes to `bm`" in F2.source(cells[i])]
    env = [i for i in code if ANCRE_ENV in F2.source(cells[i])]
    jeux = [i for i in code if JEUX_VIEUX in F2.source(cells[i])]
    if len(crochet) != 1 or len(env) != 1 or len(jeux) != 1:
        sys.exit("ECHEC : cellules introuvables dans %s (%r %r %r)" % (fichier, crochet, env, jeux))
    cells[crochet[0]] = F2.cellule_code(D.CROCHET % dict(duree=duree))
    for option, chemin in (("memoire", MEMOIRE), ("pin", PIN)):
        if options.get(option):
            # E131 : apres les corrections de texte, qui balayent les methodes de ToolAgent : une methode deja enveloppee cache ses textes (mem : [2, 2, 2, 2, 0])
            corrections = [i for i in code if MARQUE_CORRECTIONS in F2.source(cells[i])]
            if len(corrections) != 1:
                sys.exit("ECHEC : cellule des corrections introuvable dans %s (%r)" % (fichier, corrections))
            cells[corrections[0]] = F2.cellule_code(F2.source(cells[corrections[0]]).rstrip("\n") + "\n\n" + open(chemin, encoding="utf-8").read())
    if options.get("experts"):
        serveur = [i for i in code if ANCRE_SERVEUR in F2.source(cells[i])]
        if len(serveur) != 1:
            sys.exit("ECHEC : lancement du serveur introuvable dans %s (%r)" % (fichier, serveur))
        cells[serveur[0]] = F2.cellule_code(F2.remplace_une_fois(
            F2.source(cells[serveur[0]]), ANCRE_SERVEUR, "%s %s" % (ANCRE_SERVEUR, surcharge(options["experts"], '"')), "experts"))
    if reglages:
        t = F2.remplace_une_fois(F2.source(cells[env[0]]), ANCRE_ENV,
                                 "setup_env.update(%r)   # FREUD-ARC : bras %s du banc (E120)\n%s" % (reglages, nom, ANCRE_ENV),
                                 "reglages du bras")
        cells[env[0]] = F2.cellule_code(t)
    cells[jeux[0]] = F2.cellule_code(F2.remplace_une_fois(F2.source(cells[jeux[0]]), JEUX_VIEUX, JEUX_NEUFS, "jeux perturbes"))
    cells[0] = F2.cellule_md("# FREUD-ARC banc du 31/10 : bras %s\n\nSource %s, 25 jeux perturbes, 2 h. Reglages ajoutes : %r ; "
                             "options : %r (E120, E122).\n\n---\n\n%s" % (nom, source.upper(), reglages, options, F2.source(cells[0])))
    slug = "freud-arc-banc-" + nom
    meta.update(id="cakpovital/" + slug, title="FREUD-ARC banc " + nom, code_file=slug + ".ipynb",
                dataset_sources=list(meta["dataset_sources"]) + [JEUX_META])
    dossier = os.path.join(SORTIE, nom)
    os.makedirs(dossier, exist_ok=True)
    nb["cells"] = cells
    with open(os.path.join(dossier, slug + ".ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--temperature", type=float, help="T* retenue par le pre-vol (E118)")
    g.add_argument("--sans-temperature", action="store_true")
    ap.add_argument("--sans-experts", action="store_true", help="E124 : K8 a NLL +4,2 % au banc moteur, ni sondes ni bras d'experts")
    ap.add_argument("--duree", type=int, default=7200)
    a = ap.parse_args()
    F2 = _module("f2", os.path.join(RACINE, "kaggle", "franzen_f2", "genere.py"))
    D = _module("donnees", os.path.join(RACINE, "kaggle", "franzen_donnees", "genere.py"))
    P = _module("preflight", os.path.join(RACINE, "kaggle", "colab", "genere_preflight.py"))
    tete, suite = bras(None if a.sans_temperature else a.temperature)
    experts = () if a.sans_experts else EXPERTS
    en_reserve = [] if a.sans_experts else reserve()
    for nom, source, reglages, options in tete + suite + en_reserve:
        fabrique(nom, source, reglages, options, a.duree, D, F2)
    for k in experts:
        fabrique_sonde(k, F2, P)
    file_attente = [x[0] for x in tete] + ["experts%d" % k for k in experts] + [x[0] for x in suite]
    json.dump(file_attente, open(os.path.join(SORTIE, "bras.json"), "w", encoding="utf-8"), indent=1)
    print("%d entrees dans %s : %s ; en reserve : %s" % (len(file_attente), SORTIE, ", ".join(file_attente), ", ".join(x[0] for x in en_reserve)))


if __name__ == "__main__":
    main()
