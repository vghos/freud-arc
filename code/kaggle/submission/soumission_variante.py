# -*- coding: utf-8 -*-
"""UNE SOUMISSION = LA SOUMISSION S1 (notebook version 4, validee) + LES REGLAGES D'UN BRAS TESTE (16/10).

Transformation MINIMALE du notebook de S1 : seul le dictionnaire des reglages de l'agent est remplace par celui du bras
(tel quel, tire de son notebook de repetition), et le jeu de code par celui du bras. Tout le reste (serveur, cadre,
veille, echeance, ordonnanceur) reste celui de S1 au caractere pres. Le script verifie que seules des cles attendues
changent par rapport a S1.

    python kaggle/soumission_v5/soumission_variante.py --bras rep-l67a --sortie soumission_s3 \
        --attendues FREUD_BAC_A_SABLE,FREUD_TOLERANT,FREUD_UN_APPEL,FREUD_IMAGE_MORT,FREUD_RELANCE,FREUD_JAUGE_MINCE,FREUD_ANALYSE
"""
import argparse
import ast
import glob
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
MOTIF = r"env\.update\((\{'FREUD_AGENT'.*?\})\)"


def source(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bras", required=True, help="dossier du notebook de repetition du bras (ex. rep-l67a)")
    ap.add_argument("--sortie", required=True, help="dossier du notebook de soumission a ecrire (ex. soumission_s3)")
    ap.add_argument("--attendues", required=True, help="les seules cles qui peuvent differer de S1")
    ap.add_argument("--note", default="")
    ap.add_argument("--serveur", action="store_true",
                    help="17/10 : reprendre aussi la ligne du serveur du bras (MAXREQ, CTX, GDN, MAMBA, LECTEURS) ; "
                         "sans cette option, elle doit etre identique a celle de S1")
    a = ap.parse_args()
    s1 = json.load(open(os.path.join(ICI, "soumission", "freud-arc-soumission.ipynb"), encoding="utf-8"))
    bras = json.load(open(glob.glob(os.path.join(ICI, a.bras, "*.ipynb"))[0], encoding="utf-8"))
    reglages = ast.literal_eval(re.search(MOTIF, source(bras["cells"][3]), re.S).group(1))
    c3 = source(s1["cells"][3])
    vieux = re.search(MOTIF, c3, re.S).group(1)
    anciens = ast.literal_eval(vieux)
    changes = {k for k in set(anciens) | set(reglages) if anciens.get(k) != reglages.get(k)}
    attendues = set(a.attendues.split(","))
    assert changes <= attendues, "cles inattendues : %s" % sorted(changes - attendues)
    assert c3.count(vieux) == 1
    s1["cells"][3]["source"] = c3.replace(vieux, repr(reglages))
    motif_srv = r"MAXREQ, CTX, GDN, MAMBA, LECTEURS = [^\n]+"
    srv_s1 = re.search(motif_srv, source(s1["cells"][2])).group(0)
    srv_bras = re.search(motif_srv, "".join(source(c) for c in bras["cells"])).group(0)
    if srv_bras != srv_s1:
        assert a.serveur, "la ligne du serveur du bras differe de S1 (%s / %s) : --serveur pour la reprendre" % (
            srv_bras, srv_s1)
        s1["cells"][2]["source"] = source(s1["cells"][2]).replace(srv_s1, srv_bras)
        print("serveur : %s -> %s" % (srv_s1, srv_bras))
    meta_bras = json.load(open(os.path.join(ICI, a.bras, "kernel-metadata.json"), encoding="utf-8"))
    code = [d for d in meta_bras["dataset_sources"] if d.startswith("cakpovital/freud-arc-code")][0]
    s1["cells"][0]["source"] = source(s1["cells"][0]) + "\n\n%s : reglages du bras %s%s ; code %s." % (
        a.sortie, a.bras, (" (" + a.note + ")") if a.note else "", code)
    for i, c in enumerate(s1["cells"]):
        if c["cell_type"] == "code":
            compile(source(c), "cellule %d" % i, "exec")
    dossier = os.path.join(ICI, a.sortie)
    os.makedirs(dossier, exist_ok=True)
    json.dump(s1, open(os.path.join(dossier, "freud-arc-soumission.ipynb"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    meta = json.load(open(os.path.join(ICI, "soumission", "kernel-metadata.json"), encoding="utf-8"))
    assert meta["id"] == "cakpovital/freud-arc-soumission"
    meta["dataset_sources"] = [code if d.startswith("cakpovital/freud-arc-code") else d for d in meta["dataset_sources"]]
    json.dump(meta, open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    json.dump(reglages, open(os.path.join(dossier, "reglages_agent.json"), "w", encoding="utf-8"), indent=1)
    print("%s ecrit ; reglages changes par rapport a S1 : %s ; code %s" % (
        dossier, {k: (anciens.get(k), reglages.get(k)) for k in sorted(changes)}, code))


if __name__ == "__main__":
    main()
