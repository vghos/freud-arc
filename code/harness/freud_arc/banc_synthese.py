# -*- coding: utf-8 -*-
"""
BANC DE SYNTHESE DE REGLES — NOTRE MODELE ECRIT-IL UN MODELE DU JEU QUI SE GENERALISE ? (levier 4, 14/10/2026)

POURQUOI : la relecture « Intelligence fluide » place ici la porte de sortie de la phase B. Avec des modeles fermes,
l'agent qui ecrit le jeu en programme, le verifie par rejeu exact et planifie dedans atteint 93 a 100 % des jeux
publics ; avec un modele ouvert ce n'est pas demontre (AWS : 6,8-8,4 % pour Qwen3.8-27B ; Franzen : le modele du
monde en texte a nui). Nos journaux disent pourquoi on ne le sait pas encore : en ~4 000 appels (v55, v56), check()
est appele 3 fois, plan() 2 fois, predict ecrit 6 fois. On mesure donc la synthese A PART, hors partie :
  - un REPL sans jeu (bac a sable), charge avec l'HISTORIQUE d'un niveau (40 transitions du vrai moteur) ;
  - le modele ecrit predict(grille, action, ligne, colonne) et le verifie avec check(predict), en APPELS_MAX appels ;
  - le juge recharge le REPL avec les transitions RETENUES (jamais montrees) et rejoue predict : part exacte,
    cases d'interface (jauge) ignorees comme dans check().
Plancher (sans modele) : identite + memoire exacte = 33/500 transitions retenues (6,6 %).

    donnees : genere_donnees(dossier_jeux, sortie) ; banc : banc_jeu(chemin_npz, raisonneur) -> dict
"""
import json
import logging
import os
import random
import time

import numpy as np

from .repl.harnais import Travailleur
from .repl.image import url_png

APPELS_MAX = 8
NOMS = {1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT", 5: "SPACE", 6: "CLICK", 7: "UNDO"}

CONSIGNE_SYNTHESE = """You study an unknown grid game from a recording. There is NO game to play here: act() is unavailable.
In the Python REPL, H holds the recorded transitions of ONE level: dicts with g0 (grid before: numpy 64x64, values 0-15),
action ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "CLICK", "UNDO"), row and col (clicks only, otherwise None), g1 (grid
after) and changed.
Your task: write predict(grid, action, row, col) -> the next grid (numpy 64x64), as a GENERAL rule of this level
(objects, movement, walls and collisions, what a click or SPACE does, counters). It will be judged on transitions of
the same level that you have NOT seen, starting from other board states: a lookup of the recorded grids scores zero.
check(predict) replays H through your predict and prints (exact, total, first mismatches); cells of a timer or
energy bar (interface()) are ignored. Also available: segmentation(g), changes(a, b), diff(a, b),
show(g, r0, r1, c0, c1), interface(), np.
Work in a few calls: inspect H, write predict, run check(predict), fix the first mismatch, repeat. When every
transition is exact, or when you cannot improve it, reply in one sentence (no tool call) with the rule you found."""

OUTIL = {"type": "function", "function": {
    "name": "python",
    "description": ("Run Python code in your persistent REPL. Preloaded: H (recorded transitions), check(predict), "
                    "segmentation(g), changes(a, b), diff(a, b), show(g, r0, r1, c0, c1), interface(), np. "
                    "Print only compact summaries. Variables persist between calls."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                   "required": ["code"]}}}


# ------------------------------------------------------------------ les donnees (vrai moteur, graine fixe)
def genere_donnees(dossier_jeux, sortie, n=60, part_retenue=0.33):
    """Niveau 1 des jeux : n transitions (actions valides au hasard, remise a zero a chaque GAME OVER), dont une part
    RETENUE pour le juge, tiree au sort une fois. Meme graines que analyse/banc_synthese_donnees.py."""
    logging.disable(logging.WARNING)
    from arc_agi import Arcade, OperationMode
    from arcengine import ActionInput
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=dossier_jeux)
    os.makedirs(sortie, exist_ok=True)
    index = []
    for k, info in enumerate(sorted(arc.available_environments, key=lambda e: e.game_id)):
        env = arc.make(info.game_id)
        fr = env.reset()
        game = env._game
        rnd = random.Random(20261014 + k)
        g = np.asarray(fr.frame[-1], dtype=np.uint8)
        trans = []
        essais = 0
        while len(trans) < n and essais < 20 * n:
            essais += 1
            va = game._get_valid_actions()
            if not va:
                break
            a = rnd.choice(va)
            data = dict(a.data or {})
            fr = game.perform_action(ActionInput(id=a.id, data=data), raw=True)
            if game._current_level_index > 0 or game._state.name == "WIN":
                trans.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1),
                              np.asarray(fr.frame[-1], dtype=np.uint8)))
                env = arc.make(info.game_id)
                fr = env.reset()
                game = env._game
                g = np.asarray(fr.frame[-1], dtype=np.uint8)
                continue
            g1 = np.asarray(fr.frame[-1], dtype=np.uint8) if fr.frame else g
            trans.append((g, int(a.id.value), data.get("x", -1), data.get("y", -1), g1))
            if game._state.name == "GAME_OVER":
                game.level_reset()
                fr = game.perform_action(ActionInput(id=0, data={}), raw=True) \
                    if game._state.name == "GAME_OVER" else fr
                g = np.asarray(fr.frame[-1], dtype=np.uint8) if fr is not None and fr.frame else g1
            else:
                g = g1
        if not trans:
            continue
        juge = set(random.Random(1000 + k).sample(range(len(trans)), max(1, int(round(part_retenue * len(trans))))))
        nom = info.game_id.split("-")[0]
        np.savez_compressed(os.path.join(sortie, nom + "_n1.npz"),
                            g0=np.stack([t[0] for t in trans]),
                            g1=np.stack([t[4] if t[4].shape == t[0].shape else np.zeros_like(t[0]) for t in trans]),
                            action=np.array([[t[1], t[2], t[3]] for t in trans], dtype=np.int16),
                            retenue=np.array([i in juge for i in range(len(trans))]))
        index.append(dict(jeu=nom, transitions=len(trans), retenues=len(juge)))
    json.dump(index, open(os.path.join(sortie, "index.json"), "w", encoding="utf-8"), indent=1)
    return index


def _charge(chemin):
    d = np.load(chemin)
    tout = []
    for i in range(len(d["g0"])):
        a, x, y = (int(v) for v in d["action"][i])
        tout.append(dict(g0=d["g0"][i].astype(int).tolist(), action="ACTION%d" % a, x=(x if x >= 0 else None),
                         y=(y if y >= 0 else None), g1=d["g1"][i].astype(int).tolist(),
                         changed=bool((d["g1"][i] != d["g0"][i]).any()), retenue=bool(d["retenue"][i])))
    return [t for t in tout if not t["retenue"]], [t for t in tout if t["retenue"]]


# ------------------------------------------------------------------ le REPL sans jeu
def _charge_repl(repl, transitions):
    grille = transitions[-1]["g1"] if transitions else [[0] * 64 for _ in range(64)]
    repl.envoie(dict(type="etat", grille=grille, niveau=0, disponibles=[], H=transitions, notes="{}",
                     fonctions_src={}))
    return repl.recoit(60)


def _execute(repl, code, echeance=90):
    repl.envoie(dict(type="code", code=code))
    t0 = time.time()
    while True:
        msg = repl.recoit(echeance - (time.time() - t0))
        if msg == "echeance" or msg is None:
            return "", "your code was stopped after %d s (too slow or an endless loop)" % echeance, True
        if msg["type"] == "fin":
            return msg.get("sortie", ""), msg.get("erreur"), False
        if msg["type"] == "action":
            repl.envoie(dict(type="resultat_action", erreur="there is no game in this exercise: study H instead"))


def _juge(repl, transitions):
    """(exactes, total) de predict sur ces transitions, cases d'interface ignorees (comme check)."""
    _charge_repl(repl, transitions)
    s, err, _ = _execute(repl, "try:\n    _r = check(predict)\n    print('JUGE', _r[0], _r[1])\n"
                               "except Exception as _e:\n    print('JUGE ERREUR', repr(_e)[:200])\n", echeance=120)
    for ligne in (s or "").splitlines():
        if ligne.startswith("JUGE ") and "ERREUR" not in ligne:
            a, b = ligne.split()[1:3]
            return int(a), int(b)
    return 0, len(transitions)


def banc_jeu(chemin, raisonneur, appels_max=APPELS_MAX, sortie_max=8192, journal=None):
    """Une session de synthese sur un niveau enregistre ; rend le bilan (historique et retenues rejoues)."""
    os.environ["FREUD_NOMS_PARLANTS"] = "1"
    os.environ["FREUD_BAC_A_SABLE"] = "1"
    histoire, retenues = _charge(chemin)
    nom = os.path.basename(chemin).split("_")[0]
    actions = sorted(set(NOMS.get(int(t["action"][6:]), t["action"]) for t in histoire))
    repl = Travailleur()
    t0 = time.time()
    bilan = dict(jeu=nom, historique=len(histoire), retenues=len(retenues), appels=0, conclu=False)
    try:
        _charge_repl(repl, histoire)
        premier = np.array(histoire[0]["g0"])
        messages = [{"role": "system", "content": CONSIGNE_SYNTHESE},
                    {"role": "user", "content": [
                        {"type": "text", "text": "H holds %d transitions of this level; actions seen: %s. The image is "
                                                 "the first recorded board." % (len(histoire), ", ".join(actions))},
                        {"type": "image_url", "image_url": {"url": url_png(premier, 4)}}]}]
        for _ in range(appels_max):
            r = raisonneur.message(messages, outils=[OUTIL], max_jetons=sortie_max)
            if r is None:
                bilan["erreur"] = "modele muet"
                break
            bilan["appels"] += 1
            msg = {"role": "assistant", "content": r["texte"] or ""}
            if r["appels"]:
                msg["tool_calls"] = r["appels"]
            if r.get("raisonnement"):
                msg["reasoning_content"] = r["raisonnement"]
            messages.append(msg)
            if journal:
                with open(journal, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(jeu=nom, texte=(r["texte"] or "")[:1500], fin=r["fin"],
                                            appels=[a.get("function", {}).get("arguments", "")[:3000]
                                                    for a in r["appels"]], usage=r.get("usage"))) + chr(10))
            if not r["appels"]:
                bilan["conclu"] = True
                bilan["regle"] = (r["texte"] or "")[:600]
                break
            for a in r["appels"]:
                try:
                    code = json.loads(a["function"]["arguments"]).get("code", "")
                except (ValueError, KeyError, TypeError, AttributeError):
                    code = ""
                s, err, tue = (_execute(repl, code) if code else
                               ("", "the python tool needs a JSON argument {\"code\": \"...\"}", False))
                if tue:
                    repl.tue()
                    repl = Travailleur()
                    _charge_repl(repl, histoire)
                sortie = (s or "(no output)") + ((chr(10) + "ERROR: " + err) if err else "")
                messages.append({"role": "tool", "tool_call_id": a.get("id", ""), "content": sortie[:6000]})
                if journal:
                    with open(journal, "a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(jeu=nom, sortie=sortie[:3000])) + chr(10))
        # le juge : l'historique d'abord (ce que check montrait au modele), puis les transitions RETENUES
        bilan["historique_exact"], _ = _juge(repl, histoire)
        bilan["retenues_exactes"], _ = _juge(repl, retenues)
    finally:
        repl.tue()
    bilan["secondes"] = round(time.time() - t0, 1)
    return bilan
