# -*- coding: utf-8 -*-
"""SOUMISSION S2 (go de l'utilisateur le 15/10) = la soumission S1 (notebook version 4) + les reglages du bras v58b.

Transformation MINIMALE du notebook valide de S1, pour que S2 ne differe de S1 que par ce que v58b a teste :
  - le dictionnaire des reglages de l'agent : celui de rep-v58b (image x10, image de difference, image de la mort, bac a
    sable ; interface tolerante et un-appel coupes) ;
  - le code : cakpovital/freud-arc-code-dev (686eede, celui des bras Colab), au lieu de freud-arc-code (82dd904, que la
    relance de S1 utilise : on n'y touche pas).
Tout le reste (serveur, cadre, veille, echeance, ordonnanceur) est celui de S1, au caractere pres.

    python kaggle/soumission_v5/s2_v58b.py   ->  kaggle/soumission_v5/soumission_s2/ (a pousser : version 5)
"""
import ast
import json
import os
import re

ICI = os.path.dirname(os.path.abspath(__file__))
MOTIF = r"env\.update\((\{'FREUD_AGENT'.*?\})\)"


def charge(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    s1 = charge(os.path.join(ICI, "soumission", "freud-arc-soumission.ipynb"))
    v58b = charge(os.path.join(ICI, "rep-v58b", "freud-arc-rep-v58b.ipynb"))
    src_v58b = "".join(v58b["cells"][3]["source"]) if isinstance(v58b["cells"][3]["source"], list) else v58b["cells"][3]["source"]
    reglages = ast.literal_eval(re.search(MOTIF, src_v58b, re.S).group(1))
    c3 = s1["cells"][3]["source"]
    c3 = "".join(c3) if isinstance(c3, list) else c3
    vieux = re.search(MOTIF, c3, re.S).group(1)
    anciens = ast.literal_eval(vieux)
    # garde-fou : seuls les reglages testes par v58b changent
    changes = {k for k in set(anciens) | set(reglages) if anciens.get(k) != reglages.get(k)}
    attendus = {"FREUD_AGRANDI", "FREUD_IMAGE_DIFF", "FREUD_IMAGE_MORT", "FREUD_BAC_A_SABLE", "FREUD_TOLERANT",
                "FREUD_UN_APPEL"}
    assert changes <= attendus, changes - attendus
    assert c3.count(vieux) == 1
    s1["cells"][3]["source"] = c3.replace(vieux, repr(reglages))
    md = s1["cells"][0]["source"]
    md = "".join(md) if isinstance(md, list) else md
    s1["cells"][0]["source"] = md + ("\n\nS2 (15/10) : reglages du bras v58b (image x10, image de difference, image de la "
                                     "mort, bac a sable) ; code cakpovital/freud-arc-code-dev (686eede).")
    for i, c in enumerate(s1["cells"]):
        if c["cell_type"] == "code":
            compile(c["source"] if isinstance(c["source"], str) else "".join(c["source"]), "cellule %d" % i, "exec")
    dossier = os.path.join(ICI, "soumission_s2")
    os.makedirs(dossier, exist_ok=True)
    json.dump(s1, open(os.path.join(dossier, "freud-arc-soumission.ipynb"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    meta = charge(os.path.join(ICI, "soumission", "kernel-metadata.json"))
    assert meta["id"] == "cakpovital/freud-arc-soumission"
    meta["dataset_sources"] = ["cakpovital/freud-arc-code-dev" if d == "cakpovital/freud-arc-code" else d
                               for d in meta["dataset_sources"]]
    json.dump(meta, open(os.path.join(dossier, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("S2 ecrit dans %s ; reglages changes : %s ; jeux de donnees : %s" % (
        dossier, {k: (anciens.get(k), reglages.get(k)) for k in sorted(changes)}, meta["dataset_sources"]))
    json.dump(reglages, open(os.path.join(dossier, "reglages_agent.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
