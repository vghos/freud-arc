# -*- coding: utf-8 -*-
"""test_garde_debut.py (30/10, E122) : kaggle/franzen_banc/garde_debut_niveau.py sur un faux harnais, puis sur de vraies conversations.

Le faux ToolAgent reprend la vidange de Franzen : elle retire le plus ancien jusqu'a la cible, puis jusqu'au premier message user.

Scenarios : (1) rien de retire : la liste rendue est celle du harnais ; (2) debut du niveau encore la : rien n'est ajoute ; (3) debut
retire : echanges complets, ordre garde, un message user apres le bloc, aucune reponse d'outil orpheline ; (4) vidanges suivantes :
meme bloc, sans doublon ; (5) nouveau niveau : le bloc change ; (6) premier echange trop long : vidange inchangee ; (7) erreur
interne : vidange inchangee ; (8) avec la memoire des niveaux : consigne remplacee conservee ; (9) vraies requetes de la passe de
2 h, vidangees a 60 000 jetons : structure valide et taille du bloc bornee.

    python kaggle/franzen_banc/test_garde_debut.py
"""
import glob
import os
import re
import sys
import types

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
CAR_PAR_JETON = 3.2


class FauxAgent:
    budget = 118000
    cible = 60000

    def _estimate_request_input_tokens(self, messages, *, tools=None):
        return int(sum(len(str(m.get("content", ""))) + len(str(m.get("reasoning_content", ""))) for m in messages) / CAR_PAR_JETON)

    def _trim_messages_for_context(self, messages, *, tools=None, preserve_recent=1, extra_safety_tokens=0, force_drain=False):
        systeme, histoire = messages[0], list(messages[1:])
        if self._estimate_request_input_tokens(messages) <= self.budget:
            return [systeme, *histoire]
        while len(histoire) > preserve_recent and self._estimate_request_input_tokens([systeme, *histoire]) > self.cible:
            histoire.pop(0)
        while histoire and histoire[0].get("role") != "user":
            histoire.pop(0)
        return [systeme, *histoire]


def charge(fichiers=("garde_debut_niveau.py",)):
    """Charge le correctif sur un harnais neuf, comme la cellule de personnalisation du notebook."""
    faux = types.ModuleType("inference.agent.tool_agent")
    faux.ToolAgent = type("ToolAgent", (FauxAgent,), {})
    for nom, mod in (("inference", types.ModuleType("inference")), ("inference.agent", types.ModuleType("inference.agent"))):
        sys.modules[nom] = mod
    sys.modules["inference"].agent = sys.modules["inference.agent"]
    sys.modules["inference.agent"].tool_agent = faux
    sys.modules["inference.agent.tool_agent"] = faux
    espace = {}
    sortie = sys.stdout
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    try:
        for f in fichiers:
            exec(compile(open(os.path.join(ICI, f), encoding="utf-8").read(), f, "exec"), espace)
    finally:
        sys.stdout.close()
        sys.stdout = sortie
    return faux.ToolAgent(), espace


def echange(niveau, pas, jetons=2000):
    """Un tour : message user, deux reponses du modele, chacune avec son resultat d'outil."""
    texte = "x" * int(jetons * CAR_PAR_JETON / 4)
    return [{"role": "user", "content": "The code executed 1 action. Current state: step %d, level %d. %s" % (pas, niveau, texte)},
            {"role": "assistant", "content": "", "reasoning_content": texte},
            {"role": "tool", "content": texte},
            {"role": "assistant", "content": "", "reasoning_content": texte},
            {"role": "tool", "content": "fin"}]


def conversation(tours):
    """tours : liste de (niveau, jetons)."""
    m = [{"role": "system", "content": "consigne"}]
    for pas, (niveau, jetons) in enumerate(tours):
        m += echange(niveau, pas, jetons)
    return m


def valide(liste):
    assert liste[0]["role"] == "system" and liste[1]["role"] == "user" and liste[-1]["role"] in ("tool", "user", "assistant")
    for a, b in zip(liste[1:], liste[2:]):
        if b["role"] == "tool":     # une reponse a plusieurs appels donne plusieurs resultats d'outil de suite
            assert a["role"] in ("assistant", "tool"), "reponse d'outil orpheline"


def orphelins(liste):
    return sum(1 for a, b in zip(liste, liste[1:]) if a["role"] == "user" and b["role"] == "tool")


def main():
    # 1. rien de retire
    ag, _ = charge()
    m = conversation([(1, 2000)] * 10)
    r = ag._trim_messages_for_context(m)
    assert len(r) == len(m) and all(a is b for a, b in zip(r, m))
    print("1. rien de retire : liste du harnais")

    # 2. le debut du niveau est encore dans la partie gardee
    m = conversation([(1, 3000)] * 45 + [(2, 3000)] * 3)
    r = ag._trim_messages_for_context(m)
    r0 = FauxAgent._trim_messages_for_context(ag, m)
    assert len(r) == len(r0) and all(a is b for a, b in zip(r, r0))
    print("2. debut du niveau present : %d messages, rien d'ajoute" % len(r))

    # 3. debut retire : le bloc revient, complet et dans l'ordre
    m = conversation([(1, 2000)] * 5 + [(2, 3000)] * 40)
    r0 = FauxAgent._trim_messages_for_context(ag, m)
    r = ag._trim_messages_for_context(m)
    bloc = r[1:len(r) - len(r0) + 1]
    assert r[len(r) - len(r0) + 1:] == r0[1:] and bloc and "level 2" in bloc[0]["content"] and bloc[0]["role"] == "user"
    assert all(bloc[i] is m[1 + 5 * 5 + i] for i in range(len(bloc)))
    assert len(bloc) % 5 == 0 and ag._estimate_request_input_tokens(bloc) <= 10000
    valide(r)
    print("3. debut retire : %d messages repris (%d jetons), structure valide" % (len(bloc), ag._estimate_request_input_tokens(bloc)))

    # 4. vidanges suivantes : meme bloc, sans doublon
    suite = r
    for tour in range(3):
        suite = list(suite)
        for k in range(25):
            suite += echange(2, 1000 + 100 * tour + k, 3000)
        suite = ag._trim_messages_for_context(suite)
        valide(suite)
        assert suite[1:1 + len(bloc)] == bloc
        assert sum(1 for x in suite if x is bloc[0]) == 1
    print("4. trois vidanges de plus : meme bloc, une seule fois")

    # 5. nouveau niveau : le bloc suit
    for k in range(45):
        suite = suite + echange(3, 2000 + k, 3000)
    suite = ag._trim_messages_for_context(suite)
    valide(suite)
    assert "level 3" in suite[1]["content"] and not any("level 2" in str(x.get("content")) for x in suite)
    print("5. nouveau niveau : le bloc passe au niveau 3, l'ancien disparait")

    # 6. premier echange trop long
    m = conversation([(1, 2000)] * 2 + [(2, 12000)] + [(2, 3000)] * 45)
    r0 = FauxAgent._trim_messages_for_context(ag, m)
    r = ag._trim_messages_for_context(m)
    assert len(r) == len(r0) and all(a is b for a, b in zip(r, r0))
    print("6. premier echange de 12 000 jetons : vidange inchangee")

    # 7. erreur interne
    ag2, esp = charge()
    esp["_pin_bloc"] = lambda *a: 1 / 0
    m = conversation([(1, 2000)] * 5 + [(2, 3000)] * 40)
    r0 = FauxAgent._trim_messages_for_context(ag2, m)
    sortie = sys.stdout
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    try:
        r = ag2._trim_messages_for_context(m)
    finally:
        sys.stdout.close()
        sys.stdout = sortie
    assert len(r) == len(r0) and all(a is b for a, b in zip(r, r0))
    print("7. erreur interne : vidange inchangee")

    # 8. avec la memoire des niveaux, chargee d'abord comme dans une soumission qui garderait les deux
    ag3, _ = charge()
    origine = type(ag3)._trim_messages_for_context

    def memoire(self, messages, *a, **k):
        r = origine(self, messages, *a, **k)
        return [{**r[0], "content": "consigne + memoire"}, *r[1:]] if len(r) < len(messages) else r

    type(ag3)._trim_messages_for_context = memoire
    m = conversation([(1, 2000)] * 5 + [(2, 3000)] * 40)
    r = ag3._trim_messages_for_context(m)
    assert r[0]["content"] == "consigne + memoire" and "level 2" in r[1]["content"]
    print("8. consigne remplacee par la memoire : conservee")

    # 9. vraies requetes
    SECTION = re.compile(r"^\[(SYSTEM|USER|ASSISTANT|REASONING|ASSISTANT TOOL CALL: [^\]]+|TOOL RESULT: [^\]]+)\]$", re.M)
    ag4, _ = charge()
    traites = repris = 0
    tailles = []
    for f in sorted(glob.glob(os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h", "prompts", "*.log"))):
        t = open(f, encoding="utf-8", errors="replace").read()
        t = t[[x.start() for x in re.finditer(r"^\[SYSTEM\]$", t, re.M)][-1]:]
        ms = list(SECTION.finditer(t))
        reel = []
        for i, x in enumerate(ms):
            corps = t[x.end():(ms[i + 1].start() if i + 1 < len(ms) else len(t))]
            nom = x.group(1)
            if nom == "SYSTEM":
                reel.append({"role": "system", "content": corps})
            elif nom == "USER":
                reel.append({"role": "user", "content": corps})
            elif nom == "ASSISTANT":
                reel.append({"role": "assistant", "content": corps})
            elif nom == "REASONING" or nom.startswith("ASSISTANT TOOL CALL"):
                reel[-1]["reasoning_content"] = reel[-1].get("reasoning_content", "") + corps
            else:
                reel.append({"role": "tool", "content": corps})
        if len(reel) < 6 or reel[1]["role"] != "user":
            continue
        ag4.budget, ag4.cible = 60000, 30000      # les instantanes ont deja ete vidanges : on rejoue une vidange plus basse
        r0 = FauxAgent._trim_messages_for_context(ag4, reel)
        r = ag4._trim_messages_for_context(reel)
        traites += 1
        if len(r) != len(r0):
            repris += 1
            bloc = r[1:len(r) - len(r0) + 1]
            tailles.append(ag4._estimate_request_input_tokens(bloc))
            assert bloc[0]["role"] == "user" and r[len(r) - len(r0) + 1]["role"] == "user"
            assert ag4._estimate_request_input_tokens(bloc) <= 10000
        # le harnais laisse parfois un resultat d'outil juste apres un message user, en tete apres une vidange (requetes acceptees
        # par le serveur) : on verifie seulement que le correctif n'en cree pas de nouveau
        assert orphelins(r) <= orphelins(reel)
    assert traites >= 20
    print("9. vraies requetes : %d conversations, bloc repris dans %d, %s jetons" % (traites, repris, (min(tailles), max(tailles)) if tailles else "-"))
    print("TEST GARDE DU DEBUT DE NIVEAU : 9/9 PASSENT")


if __name__ == "__main__":
    main()
