# -*- coding: utf-8 -*-
"""UNE VARIANTE DE BRAS EN UNE LIGNE (15/10, consigne « iterer sans relache ») : un notebook de repetition Kaggle
derive d'un bras existant par transformation MINIMALE (les reglages de l'agent ajoutes, le jeu de code remplace) ; tout
le reste (serveur, cadre, passerelle a 8 min, 25 jeux, 50 min) est celui du bras de base, au caractere pres.

    python kaggle/soumission_v5/rep_variante.py --base rep-v58b --nom v60 --code cakpovital/freud-arc-code-h3 \
        --reglages FREUD_SANS_ETAT=1,FREUD_FONCTIONS=1,FREUD_NOUVEAU=1,FREUD_SURPRISE=1 --note "H1 + H3 + H4"
    ->  kaggle/soumission_v5/rep-v60/ (a pousser quand le quota le permet ; protocole dans CONCEPTION.md AVANT)
"""
import argparse
import ast
import glob
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
MOTIF = r"env\.update\((\{'FREUD_AGENT'.*?\})\)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dossier du bras de base (ex. rep-v58b)")
    ap.add_argument("--nom", required=True, help="nom du nouveau bras (ex. v60)")
    ap.add_argument("--code", required=True, help="jeu de donnees du code (ex. cakpovital/freud-arc-code-h3)")
    ap.add_argument("--reglages", default="", help="CLE=VALEUR,... ajoutes aux reglages de l'agent")
    ap.add_argument("--note", default="")
    ap.add_argument("--duree", type=int, default=0,
                    help="secondes de jeu (defaut : celles du bras de base) ; 7200 = l'endurance de la competition")
    ap.add_argument("--serveur", default="",
                    help="17/10 : MAXREQ,MAMBA du serveur du modele (ex. 10,60 : la memoire de la solution publique)")
    ap.add_argument("--meta", action="store_true",
                    help="17/10 : jouer les copies PERTURBEES des 25 jeux (banc metamorphique, jeu de donnees "
                         "cakpovital/freud-arc-jeux-meta, analyse/jeux_perturbes.py) au lieu des originaux")
    a = ap.parse_args()
    base = os.path.join(ICI, a.base)
    nb = json.load(open(glob.glob(os.path.join(base, "*.ipynb"))[0], encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if re.search(MOTIF, "".join(c["source"]) if isinstance(c["source"], list)
                                                                 else c["source"], re.S))
    src = nb["cells"][i]["source"]
    src = "".join(src) if isinstance(src, list) else src
    vieux = re.search(MOTIF, src, re.S).group(1)
    reglages = ast.literal_eval(vieux)
    ajouts = dict(kv.split("=", 1) for kv in a.reglages.split(",") if kv)
    reglages.update(ajouts)
    src = src.replace(vieux, repr(reglages))
    if a.duree:
        # 16/10 : l'essoufflement ne se voit qu'a la duree de jeu par jeu de la competition (~2 h pour 25 jeux)
        m = re.search(r"echeance = time\.time\(\) \+ 2700 \+ (\d+)", src)
        assert m and src.count("env['FREUD_DUREE_APRES_SERVEUR'] = str(%s)" % m.group(1)) == 1
        src = src.replace(m.group(0), "echeance = time.time() + 2700 + %d" % a.duree)
        src = src.replace("env['FREUD_DUREE_APRES_SERVEUR'] = str(%s)" % m.group(1),
                          "env['FREUD_DUREE_APRES_SERVEUR'] = str(%d)" % a.duree)
    if a.meta:
        # la passerelle sert les copies perturbees (memes jeux, vus autrement) ; le cadre les joue par leur nom
        vieux_dossier = "COMP + '/environment_files'"
        assert src.count(vieux_dossier) == 1, "dossier des jeux introuvable dans le bras de base"
        src = src.replace(vieux_dossier, "os.path.dirname(os.path.dirname(os.path.dirname(sorted(__import__('glob')"
                                         ".glob('/kaggle/input/**/ar25m/*/metadata.json', recursive=True))[0])))")
        m = re.search(r"jeux = (\['[^\]]*\])", src)         # la liste des 25 (la branche soumission a [])
        noms = ast.literal_eval(m.group(1))
        assert len(noms) == 25 and src.count(m.group(0)) == 1
        src = src.replace(m.group(0), "jeux = %r" % [n + "m" for n in noms])
    nb["cells"][i]["source"] = src
    if a.serveur:
        # 17/10 : moins de requetes de front, plus de memoire par jeu (la solution publique : 10 requetes, 60 etats
        # Mamba, cache KV de 1,01 M jetons ; nous : 20, 110, 803 k)
        maxreq, mamba = [int(v) for v in a.serveur.split(",")]
        k = next(j for j, c in enumerate(nb["cells"]) if "MAXREQ, CTX, GDN, MAMBA, LECTEURS = " in
                 ("".join(c["source"]) if isinstance(c["source"], list) else c["source"]))
        s2 = "".join(nb["cells"][k]["source"]) if isinstance(nb["cells"][k]["source"], list) else nb["cells"][k]["source"]
        m = re.search(r"MAXREQ, CTX, GDN, MAMBA, LECTEURS = (\d+), (\d+), ('[a-z]+'), (\d+), (\d+)", s2)
        assert m and s2.count(m.group(0)) == 1
        s2 = s2.replace(m.group(0), "MAXREQ, CTX, GDN, MAMBA, LECTEURS = %d, %s, %s, %d, %s" % (
            maxreq, m.group(2), m.group(3), mamba, m.group(5)))
        nb["cells"][k]["source"] = s2
    md = nb["cells"][0]["source"]
    md = "".join(md) if isinstance(md, list) else md
    nb["cells"][0]["source"] = md + "\n\n%s : %s (base %s ; %s ; code %s)." % (a.nom, a.note or "variante", a.base,
                                                                             ajouts, a.code)
    for k, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile(c["source"] if isinstance(c["source"], str) else "".join(c["source"]), "cellule %d" % k, "exec")
    dossier = os.path.join(ICI, "rep-" + a.nom)
    os.makedirs(dossier, exist_ok=True)
    nom_nb = "freud-arc-rep-%s.ipynb" % a.nom
    json.dump(nb, open(os.path.join(dossier, nom_nb), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    meta = json.load(open(os.path.join(base, "kernel-metadata.json"), encoding="utf-8"))
    meta.update(id="cakpovital/freud-arc-rep-%s" % a.nom, title="FREUD-ARC rep %s" % a.nom, code_file=nom_nb)
    meta["dataset_sources"] = [a.code if d.startswith("cakpovital/freud-arc-code") else d
                               for d in meta["dataset_sources"]]
    if a.meta and "cakpovital/freud-arc-jeux-meta" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("cakpovital/freud-arc-jeux-meta")
    json.dump(meta, open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("rep-%s ecrit : reglages ajoutes %s ; jeux de donnees %s" % (a.nom, ajouts, meta["dataset_sources"]))


if __name__ == "__main__":
    main()
