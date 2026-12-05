# -*- coding: utf-8 -*-
"""TEST v4.27 : apres un GAME OVER, le message d'etape suivant montre la derniere position AVANT le geste fatal et ce que
ce geste a change (FREUD_IMAGE_MORT) ; une seule fois ; sans l'option, rien ne change.

On cherche d'abord au hasard (graine fixe), sur le moteur nu, une suite d'actions qui tue ; puis on la rejoue a travers
le harnais.

    python analyse/test_image_mort.py
"""
import copy
import logging
import os
import random
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.WARNING)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from arcengine import ActionInput, GameAction                     # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-66s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def cherche_mort():
    """(jeu, [(GameAction, data)]) : une suite d'actions valides qui finit en GAME OVER."""
    rnd = random.Random(7)
    for jeu in ("tu93", "sc25", "sb26", "tn36", "sp80", "vc33", "r11l", "su15"):
        for essai in range(30):
            env = arc.make(jeu)
            env.reset()
            g = env._game
            suite = []
            for _ in range(150):
                va = g._get_valid_actions()
                if not va:
                    break
                a = rnd.choice(va)
                suite.append((a.id, dict(a.data or {})))
                g.perform_action(ActionInput(id=a.id, data=dict(a.data or {})), raw=True)
                if g._state.name == "GAME_OVER":
                    return jeu, suite
                if g._state.name == "WIN" or g._current_level_index > 0:
                    break
    return None, None


jeu, suite = cherche_mort()
print("suite mortelle trouvee :", jeu, len(suite) if suite else None, "actions")
verifie("une suite qui tue existe", suite is not None)
if suite:
    for option in (True, False):
        os.environ["FREUD_IMAGE_MORT"] = "1" if option else "0"
        print("AVEC l'option" if option else "SANS l'option")
        p = PartieV4(arc.make(jeu), jeu, raisonneur=None, actions_max=400, tours_max=10, echeance_jeu_s=120,
                     images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
        p.frame = p.env.reset()
        p.niveau = 0
        for ident, data in suite:
            a = ident if isinstance(ident, GameAction) else GameAction.from_id(int(ident))
            p._pas(a, data.get("x"), data.get("y"))
        if option:
            verifie("le harnais a garde la position d'avant la mort", getattr(p, "mort", None) is not None,
                    str(getattr(p, "mort", {}) and p.mort.get("geste")))
        c = p._message_etape()["content"]
        textes = " ".join(x.get("text", "") for x in c if x.get("type") == "text")
        images = sum(1 for x in c if x.get("type") == "image_url")
        if option:
            verifie("le message suivant le dit et montre 2 images de plus (3 en tout)",
                    "GAME OVER since the previous step" in textes and images == 3, "%d images" % images)
            c2 = p._message_etape()["content"]
            verifie("...une seule fois : le message d'apres n'en parle plus",
                    "GAME OVER since" not in " ".join(x.get("text", "") for x in c2 if x.get("type") == "text")
                    and sum(1 for x in c2 if x.get("type") == "image_url") == 1)
        else:
            verifie("sans l'option : une seule image, pas de texte de mort",
                    "GAME OVER since" not in textes and images == 1, "%d images" % images)
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
