# -*- coding: utf-8 -*-
"""test_mem_ordre.py (31/10, E131) : les corrections de texte et la memoire des niveaux, dans l'ordre du notebook genere.

Le 31/10, banc-mem a plante sur `[2, 2, 2, 2, 0]` : la memoire enveloppait `ToolAgent._build_user_prompt` avant la cellule des
corrections, qui ne voyait plus la methode d'origine ni sa 5e phrase. Ce test execute les vraies cellules du bras sur un faux harnais :
  (1) l'ancien ordre reproduit la panne, sinon le test ne prouve rien ;
  (2) le notebook genere passe : aucun texte manquant, la memoire enveloppe bien les quatre methodes ;
  (3) la 5e phrase est corrigee dans la methode d'origine, et le prompt rendu par l'enveloppe la contient ;
  (4) le crochet du bras ne contient plus la memoire ; pin est lui aussi apres les corrections.

    python kaggle/franzen_banc/test_mem_ordre.py
"""
import json
import os
import sys
import types

ICI = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8")
S = lambda c: "".join(c["source"])


def cellules(nom):
    nb = json.load(open(os.path.join(ICI, nom, "freud-arc-banc-%s.ipynb" % nom), encoding="utf-8"))
    return [S(c) for c in nb["cells"] if c["cell_type"] == "code"]


def corrections(code):
    return [c for c in code if "#FREUD_CORRECTIONS" in c][0]


def faux_harnais(textes):
    """Les textes 1 a 4 en constantes de module ; le 5e seulement dans ToolAgent._build_user_prompt, comme dans le vrai harnais."""
    for n in [m for m in sys.modules if m.startswith("inference")]:
        del sys.modules[n]
    racine, agent = types.ModuleType("inference"), types.ModuleType("inference.agent")
    prompts, outil, etat = (types.ModuleType("inference.agent." + n) for n in ("prompts", "tool_agent", "runtime_state"))
    racine.agent, agent.prompts, agent.tool_agent, agent.runtime_state = agent, prompts, outil, etat
    prompts.SYSTEME = "\n".join(textes[:4])
    outil.COPIE = "\n".join(textes[:4])
    etat.load_runtime_state = lambda chemin: ({}, [])
    code = ("class ToolAgent:\n"
            "    def analyze(self, chemin):\n        return 'analyse'\n"
            "    def _build_user_prompt(self):\n        return %r\n"
            "    def _note_history_evicted(self):\n        return None\n"
            "    def _trim_messages_for_context(self, messages):\n        return messages\n" % textes[4])
    exec(code, outil.__dict__)
    outil.ToolAgent.__module__ = "inference.agent.tool_agent"
    for n, m in (("inference", racine), ("inference.agent", agent), ("inference.agent.prompts", prompts), ("inference.agent.tool_agent", outil), ("inference.agent.runtime_state", etat)):
        sys.modules[n] = m
    return outil


def textes_de(cellule):
    ns = {}
    debut = cellule.index("_CORRECTIONS = [")
    exec(cellule[debut:cellule.index("]\n", debut) + 2], ns)
    return ns["_CORRECTIONS"]


def main():
    ok = 0
    code = cellules("mem")
    cellule = corrections(code)
    paires = textes_de(cellule)
    assert len(paires) == 5
    anciens = [a for a, _ in paires]
    memoire = open(os.path.join(ICI, "memoire_niveaux.py"), encoding="utf-8").read()
    seules = cellule[:cellule.index(memoire)].rstrip("\n") if memoire in cellule else None
    assert seules is not None, "la memoire n'est pas dans la cellule des corrections"

    # 1. ancien ordre : memoire d'abord, corrections ensuite
    faux_harnais(anciens)
    ns = {"__name__": "__main__"}
    exec(memoire, ns)
    try:
        exec(seules, ns)
        sys.exit("ECHEC 1 : l'ancien ordre aurait du planter : le test ne voit pas la panne")
    except RuntimeError as e:
        assert "[2, 2, 2, 2, 0]" in str(e) or ", 0]" in str(e), e
        print("1 PASSE : l'ancien ordre reproduit la panne :", str(e)[-24:])
        ok += 1

    # 2. notebook genere
    outil = faux_harnais(anciens)
    ns = {"__name__": "__main__"}
    origine = outil.ToolAgent._build_user_prompt
    exec(cellule, ns)
    assert min(ns["_c_compte"]) > 0, ns["_c_compte"]
    for m in ("analyze", "_build_user_prompt", "_note_history_evicted", "_trim_messages_for_context"):
        assert getattr(outil.ToolAgent, m).__name__.startswith("_slm_"), m
    print("2 PASSE : notebook genere, remplacements", ns["_c_compte"], ", quatre methodes enveloppees")
    ok += 1

    # 3. le texte corrige arrive au modele
    assert ns["_slm_original_user_prompt"] is origine
    rendu = outil.ToolAgent()._build_user_prompt()
    assert paires[4][1] in rendu and paires[4][0] not in rendu, rendu
    print("3 PASSE : la 5e phrase corrigee sort de l'enveloppe")
    ok += 1

    # 4. plus rien dans le crochet ; pin suit le meme chemin
    assert not any("Make one-off changes" in c and "SOLVED_LEVEL_MEMORY" in c for c in code)
    pin = corrections(cellules("pin"))
    assert open(os.path.join(ICI, "garde_debut_niveau.py"), encoding="utf-8").read() in pin
    print("4 PASSE : memoire hors du crochet, pin apres les corrections")
    ok += 1
    print("TEST ORDRE MEM : %d/4 PASSENT" % ok)


if __name__ == "__main__":
    main()
