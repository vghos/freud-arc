# -*- coding: utf-8 -*-
"""TEST v4.40 : les correctifs tires de la relecture n° 10 (19/10), chacun derriere une option, sur des situations
REELLES rejouees depuis les journaux de l74 (analyse/rejoue_journal.py), et quelques cas fabriques :

1. FREUD_RAPPORT2 (sk48, premier UP) : la tete monte sur un rail fixe ; les tirets qu'elle couvre et decouvre sont dits
   « covered » et « uncovered », plus aucun tiret « moved by (+6,+0) » ; la tete et son bras font UNE phrase.
2. FREUD_RAPPORT2 (sk48, premier RIGHT) : le bras qui s'allonge est UN objet qui apparait, pas sept.
3. FREUD_RAPPORT2 (bp35, premier LEFT) : la barre du bas resumee (« bar at row 63 »), la poche noire visible par ses
   cases, l'animation comparee au plateau d'AVANT l'action, et dans le bon sens.
4. FREUD_RAPPORT2 (bp35, second LEFT, contre le mur) : seule la barre a bouge -> « only the INTERFACE changed ».
5. FREUD_RAPPORT2 (dc22, niveau 2, clic en (19, 47)) : la cible du clic est nommee ; seule la barre a bouge.
6. FREUD_RAPPORT2 (wa30, niveau 3 : SPACE, RIGHT x5, SPACE) : aucune ligne coupee au milieu d'une phrase.
7. FREUD_RAPPORT2 + FREUD_H_MORT (lp85, mort au 19e geste) : ce que le coup fatal a fait, et ou le retrouver dans H.
8. FREUD_RAPPORT2 + FREUD_BUDGET_JEU (tu93, niveau 6, appel 99 de l74) : plus de « bar of 3 cells ... 0 left ».
9. FREUD_RAPPORT2 : plan() sans chemin le dit.
10. FREUD_ASCII : letters() rend 64 chaines de 64 lettres ; un code qui colle des chiffres recoit la note.
11. FREUD_AGIR_AVERTIR (ls20, FREUD_AGIR=3) : le 3e appel sans action est execute ET previent ; le 4e est refuse.
12. FREUD_JOUER=0 : l'outil play n'est plus offert ; le refus parle de python.
13. FREUD_BANNIERE (cn04, niveau 1 franchi) : le premier message du niveau 2 commence par le bandeau.
14. Sans les options : les rapports d'avant (« compared with the final image », lignes coupees a 170 caracteres).

    python analyse/test_v440.py
"""
import json
import logging
import os
import re
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
os.environ["FREUD_GARDES"] = "0"            # les sequences rejouees ne s'arretent pas sur un geste sans effet
os.environ["FREUD_QUOTA_EXEC"] = "500"
os.environ["FREUD_ANIMATIONS"] = "1"
os.environ["FREUD_TIMELINE"] = "1"
os.environ["FREUD_ROTATIONS"] = "1"
os.environ["FREUD_SEG2"] = "1"
os.environ["FREUD_TOLERANT"] = "1"
os.environ["FREUD_MONDE"] = "0"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade, joue as joue_geste, lit             # noqa: E402

arc = arcade()
JOURNAUX = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE", "ACTION7": "UNDO"}
OPTIONS = ("FREUD_RAPPORT2", "FREUD_ASCII", "FREUD_AGIR", "FREUD_AGIR_AVERTIR", "FREUD_AGIR_ERREURS", "FREUD_JOUER",
           "FREUD_BANNIERE", "FREUD_H_MORT", "FREUD_BUDGET_JEU", "FREUD_CLIGNOTE", "FREUD_TOUR_FERME")
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-78s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:240]))
    if not condition:
        echecs.append(nom)


def journal(jeu):
    return os.path.join(JOURNAUX, [x for x in os.listdir(JOURNAUX) if x.startswith(jeu + "-")][0])


def appels_joues(jeu, jusqua=None):
    """Les appels du journal qui ont joue (les gestes d'un appel = un act()), sans les RESET automatiques ; s'arrete
    avant l'appel d'indice `jusqua` (compte sur TOUS les appels du journal, a partir de 0)."""
    env = arc.make(jeu)
    fd = env.reset()
    out = []
    for k, a in enumerate(lit(journal(jeu))):
        if jusqua is not None and k >= jusqua:
            break
        elems = []
        for g in a["gestes"]:
            mort = fd is not None and fd.state.name == "GAME_OVER"
            if g[0] == "RESET":
                from arcengine import GameAction
                fd = env.step(GameAction.RESET)
                if not mort:
                    elems.append("RESET")
                continue
            fd = joue_geste(env, g)
            elems.append(dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]])
        if elems:
            out.append((a["niveau"], elems))
    return out


def gestes_plats(jeu, n):
    """Les n premiers gestes du journal (sans RESET), en elements pour act()."""
    tous = [g for a in lit(journal(jeu)) for g in a["gestes"] if g[0] != "RESET"][:n]
    return [dict(action="CLICK", row=int(g[2]), col=int(g[1])) if g[0] == "ACTION6" else NOMS[g[0]] for g in tous]


from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402


class Script(object):
    """Rejoue une liste de programmes python ; garde les outils offerts et les messages vus."""
    def __init__(self, pas):
        self.pas, self.n, self.vus, self.outils = pas, 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        self.outils.append([o["function"]["name"] for o in (outils or [])])
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def partie(jeu, pas, env):
    for k in OPTIONS:
        os.environ.pop(k, None)
    os.environ.update(env)
    m = Script(pas)
    p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=1800,
                 images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
    p.joue()
    sorties = {}
    for vus in m.vus:
        for x in vus:
            if x.get("role") == "tool":
                sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    for x in p.messages:
        if x.get("role") == "tool":
            sorties.setdefault(x.get("tool_call_id"), x.get("content") or "")
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, [sorties.get("c%d" % (i + 1), "") for i in range(len(pas))], m


def act_code(elems):
    return "print(act(%r))" % (elems,)


R2 = {"FREUD_RAPPORT2": "1"}

print("1-2. sk48 : le rail fixe sous la tete, le bras qui s'allonge")
g = gestes_plats("sk48", 2)                                       # RIGHT, UP
p, s, _ = partie("sk48", [act_code(g[:1]), act_code(g[1:2])], R2)
verifie("RIGHT : le bras est UN objet qui apparait (pieces collees reunies)",
        re.search(r"appeared: \w+\+\w+ object \(12 cells, \d+ pieces\)", s[0]) is not None and s[0].count("appeared:") == 1,
        s[0][:200])
verifie("RIGHT : la salle est « partly covered », pas « shrank »", "partly covered by" in s[0] and "shrank" not in s[0],
        s[0][:300])
verifie("UP : la tete et son bras montent ensemble, en une phrase", re.search(r"moved by \(-6,\+0\) \[rows, cols\]: \S+ "
        r"object \(\d+ cells, \d+ pieces\)", s[1]) is not None, s[1][:200])
verifie("UP : les tirets couverts et decouverts sont dits tels", "covered by" in s[1] and "uncovered (was under" in s[1],
        s[1][:400])
verifie("UP : plus aucun tiret « moved by (+6,+0) » ni « ambiguous »", "(+6,+0)" not in s[1] and "ambiguous" not in s[1])
p, s0, _ = partie("sk48", [act_code(g[:1]), act_code(g[1:2])], {})
verifie("sans l'option : le faux deplacement du rail (le defaut d'origine)", "moved by (+6,+0)" in s0[1] or
        "ambiguous" in s0[1], s0[1][:200])

print("3-4. bp35 : la barre, la poche noire, l'animation dans l'ordre du temps ; le LEFT contre le mur")
g = gestes_plats("bp35", 2)
p, s, _ = partie("bp35", [act_code(g[:1]), act_code(g[1:2])], R2)
verifie("LEFT : la barre du bas resumee (blanc qui recule, violet qui avance), plus decrite comme un objet",
        "bar at row 63: white 64 -> 63 cells, purple 0 -> 1 cells" in s[0] and "shrank white" not in s[0],
        s[0][s[0].find("bar at"):][:160])
verifie("LEFT : la barre n'est comptee qu'une fois (pas de fausse barre verticale au coin)", "bar at col" not in s[0],
        s[0][s[0].find("bar at"):][:160])
verifie("LEFT : la poche noire se voit (cases bleu clair -> noir, et noir -> bleu clair)",
        "cells changed besides the objects above" in s[0] and "lightblue->black" in s[0] and "black->lightblue" in s[0],
        s[0][s[0].find("cells changed"):][:200])
verifie("LEFT : l'animation est comparee au plateau d'AVANT l'action",
        "compared with the board BEFORE the action" in s[0] and "compared with the final image" not in s[0])
moments = s[0][s[0].find("ANIMATION"):]
cols = [int(x) for x in re.findall(r"-> rows 37-40 cols (\d+)-\d+", moments)]
verifie("LEFT : dans l'animation, l'objet va a gauche (colonnes decroissantes depuis 20)", cols and all(c < 20 for c in cols)
        and cols == sorted(cols, reverse=True), cols)
verifie("LEFT : la barre n'est pas repetee dans les moments de l'animation", "bar at" not in moments)
verifie("2e LEFT (contre le mur) : seule la barre a bouge -> sans effet durable",
        "only the INTERFACE changed (bar at row 63: white 63 -> 62 cells, purple 1 -> 2 cells" in s[1]
        and "no LASTING effect" in s[1], s[1][:200])
p, s0, _ = partie("bp35", [act_code(g[:1]), act_code(g[1:2])], {})
verifie("sans l'option : « compared with the final image » et « shrank white 1x64 » (le defaut d'origine)",
        "compared with the final image" in s0[0] and "shrank white 1x64" in s0[0])

print("5. dc22 niveau 2 : le clic a cote du bouton")
A = appels_joues("dc22")
k = next(i for i, (niv, a) in enumerate(A) if niv == 1 and any(isinstance(e, dict) and e["row"] == 19 and e["col"] == 47
                                                               for e in a))
pos = [i for i, e in enumerate(A[k][1]) if isinstance(e, dict) and e["row"] == 19 and e["col"] == 47][0]
pas = [act_code(a) for _, a in A[:k]] + ([act_code(A[k][1][:pos])] if pos else []) + [act_code([A[k][1][pos]])]
p, s, _ = partie("dc22", pas, R2)
verifie("le niveau 2 est atteint avant le clic", any("LEVEL COMPLETED" in x for x in s[:-1]) and p.niveau >= 1, p.niveau)
verifie("CLICK(19, 47) : la cible est nommee et seule la barre a bouge",
        re.search(r"CLICK\(row 19, col 47\) on [^:]+: only the INTERFACE changed \(bar at row 63", s[-1]) is not None,
        s[-1][:220])
verifie("CLICK(19, 47) : le panneau gris n'est pas pris pour une barre verticale", "bar at col 0" not in s[-1], s[-1][:220])

print("6. wa30 niveau 3 : la sequence SPACE, RIGHT x5, SPACE")
A = appels_joues("wa30")
k = next(i for i, (_, a) in enumerate(A) if a == ["SPACE", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "SPACE"])
for opt in ("1", "0"):
    p, s, _ = partie("wa30", [act_code(a) for _, a in A[:k + 1]], {"FREUD_RAPPORT2": opt})
    lignes = [l for l in s[-1].splitlines() if re.match(r"(UP|DOWN|LEFT|RIGHT|SPACE|CLICK)", l)]
    if opt == "1":
        verifie("7 lignes, aucune coupee au milieu d'une phrase", len(lignes) == 7 and not any(l.endswith("...") for l in
                lignes), [len(l) for l in lignes])
        verifie("chaque ligne garde au moins un deplacement entier", all("moved by" in l and " -> rows " in l for l in lignes),
                lignes[0][:200])
    else:
        verifie("sans l'option : des lignes coupees a 170 caracteres (le defaut d'origine)",
                any(len(l) == 170 and l.endswith("...") for l in lignes), [len(l) for l in lignes])

print("7. lp85 : la mort (19e geste)")
g = gestes_plats("lp85", 19)
p, s, _ = partie("lp85", [act_code(g[:18]), act_code(g[18:19]),
                          "print(H[-1]['action'], H[-2]['action'], len(H))"], dict(R2, FREUD_H_MORT="1"))
verifie("le rapport de mort dit ce que le coup fatal a fait, et ou le retrouver",
        "GAME OVER. On the death frame, your action did:" in s[1] and "H[-2]['g1'] the death frame" in s[1], s[1][:300])
verifie("H[-1] est le RESET automatique, H[-2] le coup fatal", s[2].startswith("RESET ") and "CLICK" in s[2], s[2][:80])
p, s, _ = partie("lp85", [act_code(g[:15]), act_code(g[15:19])], dict(R2, FREUD_H_MORT="1"))
mort = [l for l in s[1].splitlines() if "GAME OVER" in l]
verifie("dans une sequence de 4 gestes, la ligne de la mort reste entiere", mort and "H[-2]['g1'] the death frame" in mort[0]
        and len(s[1].splitlines()) >= 4, mort[0][-160:] if mort else s[1][-200:])

print("8. tu93 niveau 6 : la fausse ligne de budget (appel 99 de l74)")
A = appels_joues("tu93", jusqua=98)
code_budget = "import sys\nT = sys.modules.get('__main__')\nprint('BUDGET[' + T._budget_jeu() + ']')"
for opt in ("1", "0"):
    p, s, _ = partie("tu93", [act_code(a) for _, a in A] + [code_budget],
                     {"FREUD_RAPPORT2": opt, "FREUD_BUDGET_JEU": "1"})
    if opt == "1":
        verifie("avec l'option : plus de budget invente", "BUDGET[]" in s[-1] and "a bar of 3 cells" not in s[-1],
                (p.niveau, p.actions, s[-1][:160]))
    else:
        verifie("sans l'option : la ligne fausse d'origine (a bar of 3 cells ... 0 left)",
                "a bar of 3 cells" in s[-1] and "0 left" in s[-1], (p.niveau, p.actions, s[-1][:200]))

print("9. plan() sans chemin")
p, s, _ = partie("ls20", ["r = plan(lambda g, a, x, y: g, lambda g: False, max_depth=3)\nprint('R', r)"], R2)
verifie("plan() dit pourquoi il rend None", "plan: no path" in s[0] and "R None" in s[0], s[0][:160])

print("10. letters() et la note sur les chiffres colles")
p, s, _ = partie("ls20", ["L = letters()\nprint(len(L), set(len(x) for x in L), L[0][:8])",
                          "g = G()\nr = 0\nprint(''.join(str(g[r, c]) for c in range(6)))",
                          "print(''.join(str(int(v) % 10) for v in G()[0, :6]))",
                          "print(show(G(), 0, 2, 0, 8))"], {"FREUD_ASCII": "1"})
verifie("letters() : 64 chaines de 64 lettres", s[0].startswith("64 {64}"), s[0][:60])
verifie("str(g[r, c]) colle : la note", "NOTE: this code turns grid values into digits" in s[1], s[1][-200:])
verifie("% 10 : la note", "NOTE: this code turns grid values into digits" in s[2])
verifie("show() : pas de note", "NOTE:" not in s[3])
p, s, m = partie("ls20", ["g = G()\nr = 0\nprint(''.join(str(g[r, c]) for c in range(6)))"], {})
verifie("sans l'option : pas de note, pas de letters()", "NOTE:" not in s[0])

print("11. exécuter puis prévenir (ls20, FREUD_AGIR=3)")
pas = ["print('look %d')" % i for i in (1, 2, 3, 4, 5)]
p, s, _ = partie("ls20", pas, {"FREUD_AGIR": "3", "FREUD_AGIR_AVERTIR": "1"})
verifie("avec l'option : le 3e appel est execute ET previent", "look 3" in s[2] and "WARNING: 3 calls in a row" in s[2],
        s[2][:200])
verifie("avec l'option : le 4e est refuse (le seuil ne bouge pas)", "REFUSED" in s[3] and "look 4" not in s[3], s[3][:80])
p, s, _ = partie("ls20", pas, {"FREUD_AGIR": "3"})
verifie("sans l'option : pas d'avertissement, le 4e est refuse", "look 3" in s[2] and "WARNING" not in s[2] and
        "REFUSED" in s[3])

print("12. sans l'outil play (FREUD_JOUER=0)")
p, s, m = partie("ls20", pas, {"FREUD_AGIR": "3", "FREUD_JOUER": "0"})
verifie("l'outil play n'est pas offert", all(o == ["python"] for o in m.outils), m.outils[:2])
verifie("le refus parle de python, plus de play", "REFUSED" in s[3] and "play tool" not in s[3] and "python code" in s[3],
        s[3][:200])
p, s, m = partie("ls20", pas, {"FREUD_AGIR": "3"})
verifie("par defaut : play reste offert", all("play" in o for o in m.outils), m.outils[:2])

print("13. le bandeau du niveau neuf (cn04, niveau 1)")
g = gestes_plats("cn04", 200)                     # act() s'arrete de lui-meme au niveau franchi
p, s, m = partie("cn04", [act_code(g), "print('apres')"], {"FREUD_BANNIERE": "1"})
niveau_franchi = "LEVEL COMPLETED (now level 2)" in s[0]
bandeaux = [x["content"] for vus in m.vus for x in vus if x.get("role") == "user" and "=== LEVEL 2 STARTED" in
            (x.get("content") or "")]
verifie("le niveau 1 est franchi", niveau_franchi, s[0][-160:])
verifie("le premier message du niveau 2 commence par le bandeau", bandeaux and bandeaux[0].startswith("=== LEVEL 2 STARTED: "
        "level 1 is SOLVED"), (bandeaux[0][:160] if bandeaux else None))
p, s, m = partie("cn04", [act_code(g), "print('apres')"], {})
verifie("sans l'option : pas de bandeau", not any("=== LEVEL" in (x.get("content") or "") for vus in m.vus for x in vus))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
