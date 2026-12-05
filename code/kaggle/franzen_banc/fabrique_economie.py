# -*- coding: utf-8 -*-
"""fabrique_economie.py (31/10, E137) : la reecriture du prompt selon l'economie reelle du concours, sur une variante -d72 deja generee.

Le prompt demande de minimiser les actions et de ne pas compter la reflexion. Or les jetons sont la ressource rare et les actions ne coutent rien jusqu'a
a/h = 1 (a/h global 0,64 ; 49 % des requetes sans action). Six remplacements, sans ajout de consigne : Kimi R1, R4, R6, R7 raccourcis, plus la phrase
sur la plus courte sequence. Rien d'autre ne change : memes cellules, memes reglages. Ecrit <bras>-d72e dans kaggle/franzen_banc et kaggle/franzen_f7.

    python kaggle/franzen_banc/fabrique_economie.py
"""
import copy
import json
import os
import shutil

ICI = os.path.dirname(os.path.abspath(__file__))
F7 = os.path.join(os.path.dirname(ICI), "franzen_f7")
ANCRE = "]\nimport inference.agent.prompts as _c_p"
ECONOMIE = [
    ("Optimize for as few in-game actions as possible while still being reliable.",
     "In-game actions are cheap and your thinking budget is scarce: when a quick in-game test can settle a question, run it instead of reasoning at length."),
    ("Optimize for the shortest reliable sequence that advances the current goal. If confidence is low, program a discriminating probe and revise your approach from the result.",
     "Pick a reliable sequence that advances the current goal. If confidence is low, run a discriminating probe in the game and revise your approach from the result."),
    ("You can call the `python` tool as many times as you want per step. Investigate until your code has a clear probe or plan.",
     "You can call the `python` tool several times per step, but each call should bring you closer to an executed action."),
    ("Do not ration tool calls when the state is unclear. Spend extra tool calls to confirm what changed between frames and whether the last action affected gameplay state or only HUD elements such as countdown bars.",
     "When the state is unclear, confirm what changed between frames and whether the last action affected gameplay state or only HUD elements such as countdown bars, then act."),
    ("(it only computed or inspected state - that is fine)", "(it only computed or inspected state)"),
    ("Once your code has selected a reliable sequence, it is often useful to batch it.", "Once your code has selected a reliable sequence, batch it rather than re-inspecting after each step."),
]


def source(c):
    s = c["source"]
    return "".join(s) if isinstance(s, list) else s


def ajoute(cells):
    cibles = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "#FREUD_CORRECTIONS" in source(c)]
    assert len(cibles) == 1, cibles
    t = source(cells[cibles[0]])
    assert t.count(ANCRE) == 1
    bloc = "    # E137 : l'economie reelle du concours, remplacements sans ajout\n" + "".join("    (%r,\n     %r),\n" % p for p in ECONOMIE)
    cells[cibles[0]]["source"] = t.replace(ANCRE, bloc + ANCRE).splitlines(True)


def fabrique(dossier, fichier, nom_vieux, nom_neuf, sortie):
    nb = json.load(open(os.path.join(dossier, fichier), encoding="utf-8"))
    meta = json.load(open(os.path.join(dossier, "kernel-metadata.json"), encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    ajoute(cells)
    cells[0]["source"] = ("# VARIANTE E137 : %s = %s + six remplacements de texte (economie reelle du concours)\n\n" % (nom_neuf, nom_vieux) + source(cells[0])).splitlines(True)
    nb["cells"] = cells
    fichier2 = fichier.replace(nom_vieux, nom_neuf)
    meta.update(id=meta["id"].replace(nom_vieux, nom_neuf), title=meta["title"].replace(nom_vieux, nom_neuf), code_file=fichier2)
    os.makedirs(sortie, exist_ok=True)
    json.dump(nb, open(os.path.join(sortie, fichier2), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(meta, open(os.path.join(sortie, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)


def main():
    for v in ("r416n22mem", "r416n24mem"):
        vieux, neuf = v + "-d72", v + "-d72e"
        fabrique(os.path.join(ICI, vieux), "freud-arc-banc-%s.ipynb" % vieux, vieux, neuf, os.path.join(ICI, neuf))
        fabrique(os.path.join(F7, "notebook_" + vieux), "freud-arc-franzen-f7-%s.ipynb" % vieux, vieux, neuf, os.path.join(F7, "notebook_" + neuf))
        shutil.copy(os.path.join(F7, "attendus_%s.json" % vieux), os.path.join(F7, "attendus_%s.json" % neuf))
        print("ecrit", neuf)


if __name__ == "__main__":
    main()
