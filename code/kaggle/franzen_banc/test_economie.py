# -*- coding: utf-8 -*-
"""test_economie.py (31/10, E137) : les six remplacements de fabrique_economie.py, avant tout GPU.

  (1) chaque AVANT figure mot pour mot dans le prompt reellement envoye au modele (journal du banc `mem`) ;
  (2) la vraie cellule des corrections, executee sur un faux harnais portant ce texte reel, remplace tout, sans texte manquant, memoire comprise ;
  (3) le texte rendu contient chaque APRES et plus aucun AVANT, et il n'est pas plus long qu'avant de plus de 2 % ;
  (4) entre <bras>-d72 et <bras>-d72e, seules les cellules 0 et 28 changent, et les quatre notebooks portent les six paires ;
  (5) aucune consigne d'action minimale ne subsiste dans le prompt.

    python kaggle/franzen_banc/test_economie.py
"""
import glob
import importlib.util
import json
import os
import sys
import types

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
sys.stdout.reconfigure(encoding="utf-8")
S = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def faux_harnais(texte, tour):
    """Les textes reels : le systeme en constante de module, le message de tour dans ToolAgent._build_user_prompt, comme dans le vrai harnais."""
    for n in [m for m in sys.modules if m.startswith("inference")]:
        del sys.modules[n]
    racine, agent = types.ModuleType("inference"), types.ModuleType("inference.agent")
    prompts, outil, etat = (types.ModuleType("inference.agent." + n) for n in ("prompts", "tool_agent", "runtime_state"))
    racine.agent, agent.prompts, agent.tool_agent, agent.runtime_state = agent, prompts, outil, etat
    prompts.SYSTEME = texte
    etat.load_runtime_state = lambda chemin: ({}, [])
    code = ("class ToolAgent:\n"
            "    def analyze(self, chemin):\n        return 'analyse'\n"
            "    def _build_user_prompt(self):\n        return %r\n"
            "    def _note_history_evicted(self):\n        return None\n"
            "    def _trim_messages_for_context(self, messages):\n        return messages\n" % tour)
    exec(code, outil.__dict__)
    outil.ToolAgent.__module__ = "inference.agent.tool_agent"
    for n, m in (("inference", racine), ("inference.agent", agent), ("inference.agent.prompts", prompts), ("inference.agent.tool_agent", outil), ("inference.agent.runtime_state", etat)):
        sys.modules[n] = m
    return prompts, outil


def main():
    E = module("eco", os.path.join(ICI, "fabrique_economie.py")).ECONOMIE
    assert len(E) == 6
    f = sorted(glob.glob(os.path.join(RACINE, "resultats_kaggle", "banc_31", "banc-mem", "prompts", "lf52*_p0.log")))[0]
    log = open(f, encoding="utf-8", errors="replace").read()
    i = log.index("[SYSTEM]") + len("[SYSTEM]\n")
    j = log.index("=== SOLVED LEVELS")
    systeme = log[i:j]
    u = log.index("[USER]", j)
    tour = log[u + len("[USER]\n"):log.index("[ASSISTANT]", u)]
    for a, b in E:
        n = (log[:log.index("[ASSISTANT]", u)]).count(a)
        assert n >= 1, ("AVANT absent du prompt reel", a[:60])
    print("1 PASSE : les six AVANT figurent mot pour mot dans le prompt reel")

    for v in ("r416n22mem", "r416n24mem"):
        for dossier, fichier in ((os.path.join(ICI, v + "-d72e"), "freud-arc-banc-%s-d72e.ipynb" % v), (os.path.join(RACINE, "kaggle", "franzen_f7", "notebook_%s-d72e" % v), "freud-arc-franzen-f7-%s-d72e.ipynb" % v)):
            nb = json.load(open(os.path.join(dossier, fichier), encoding="utf-8"))
            cellule = next(S(c) for c in nb["cells"] if c["cell_type"] == "code" and "#FREUD_CORRECTIONS" in S(c))
            prompts, outil = faux_harnais(systeme, tour)
            ns = {"__name__": "__main__"}
            # les corrections d'origine portent sur d'autres fonctions du vrai harnais : le faux n'en a qu'une partie, on neutralise le garde pour celles-la et on controle ici
            exec(cellule.replace('if min(_c_compte) == 0:', 'if min(_c_compte[-6:]) == 0:'), ns)
            assert min(ns["_c_compte"][-6:]) > 0, ns["_c_compte"]
            rendu = prompts.SYSTEME + outil.ToolAgent()._build_user_prompt()
            for a, b in E:
                assert a not in rendu, a[:50]
                assert b in rendu, b[:50]
            assert len(rendu) <= 1.02 * len(systeme + tour), (len(rendu), len(systeme + tour))
            assert "as few in-game actions" not in rendu and "as many times as you want" not in rendu and "that is fine" not in rendu
            assert outil.ToolAgent._build_user_prompt.__name__.startswith("_slm_"), "memoire absente"
            s = open(os.path.join(dossier, "kernel-metadata.json"), encoding="utf-8").read()
            assert "d72e" in s
            vieux = fichier.replace("-d72e", "-d72")
            nv = json.load(open(os.path.join(dossier.replace("-d72e", "-d72"), vieux), encoding="utf-8"))
            diff = [k for k, (x, y) in enumerate(zip(nv["cells"], nb["cells"])) if S(x) != S(y)]
            assert diff == [0, 28], diff
    print("2-5 PASSENT : quatre notebooks, cellule reelle executee, memoire presente, cellules 0 et 28 seulement, texte non allonge de plus de 2 %%, aucune consigne d'economie d'actions restante (%d -> %d caracteres)" % (len(systeme + tour), len(rendu)))
    print("TEST ECONOMIE : PASSE")


if __name__ == "__main__":
    main()
