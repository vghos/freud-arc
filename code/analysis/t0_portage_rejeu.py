# -*- coding: utf-8 -*-
"""T0, LE TEST DECISIF DU PORTAGE (relecture n° 11, Sonnet A6 ; 20/10). Pour chaque passage d'un niveau k au niveau k+1
dans les journaux de l74 (S4d) :
  1. on rejoue les gestes du journal jusqu'au debut du niveau k+1 (moteur local, rejeu exact) ;
  2. on reconstitue le REPL du modele : on execute, A BLANC, le code de tous ses appels jusqu'a l'appel gagnant du
     niveau k (act, click, goto, undo, explore remplaces par un enregistreur ; G() et segmentation() lisent le plateau
     du niveau k+1), puis on purge les variables comme au changement de niveau (fonctions et constantes gardees) ;
  3. on rejoue a blanc le PROGRAMME GAGNANT du niveau k sur le plateau du niveau k+1 : il « propose » une liste
     d'actions ;
  4. on joue cette liste dans le vrai moteur, depuis le debut du niveau k+1 : franchit-elle le niveau ?
Seuils ecrits avant (Sonnet) : portage reussi dans >= 12 % des passages : go complet ; 5 a 12 % : portage partiel
(annonce seulement) ; < 5 % : abandon du portage automatique.

    python analyse/t0_portage_rejeu.py [jeu ...]
"""
import contextlib
import io
import json
import logging
import os
import sys
import time

os.environ.update(FREUD_NOMS_PARLANTS="1", FREUD_TOLERANT="1", FREUD_SEG2="1", FREUD_ROTATIONS="1",
                  FREUD_VUE_LETTRES="1", FREUD_MONDE="0", FREUD_GARDES="0")
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
import numpy as np                                                      # noqa: E402
from rejoue_journal import arcade, joue as joue_geste                  # noqa: E402
from freud_arc.repl import travailleur as T                            # noqa: E402
from arcengine import GameAction                                        # noqa: E402


def _interdit(*a, **k):
    raise RuntimeError("dry-run : aucune vraie action")


T.envoie, T.recoit = _interdit, _interdit      # aucun chemin interne ne peut jouer pour de vrai (ni bloquer)

JOURNAUX = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
NOM_CODE = {"UP": "ACTION1", "DOWN": "ACTION2", "LEFT": "ACTION3", "RIGHT": "ACTION4", "SPACE": "ACTION5",
            "UNDO": "ACTION7", "RESET": "RESET"}
BUDGET_LIGNES = 3000000


class Arret(Exception):
    pass


def appels(f):
    out, cur = [], None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            codes = []
            for a in (x.get("appels") or []):
                try:
                    d = json.loads(a)
                    codes.append(d.get("code") if "code" in d else None)       # None : un appel `play`
                except (ValueError, AttributeError):
                    codes.append(None)
            cur = dict(niveau=int(x.get("niveau") or 0), codes=codes, gestes=[], gagne=False)
            out.append(cur)
        elif "sortie" in x and cur is not None:
            cur["gestes"] += [list(g) for g in (x.get("gestes") or [])]
            if "LEVEL COMPLETED" in (x.get("sortie") or ""):
                cur["gagne"] = True
    return out


class Enregistreur(object):
    """Remplace les vraies actions : enregistre ce que le programme jouerait."""
    def __init__(self):
        self.plan = []

    def _un(self, e):
        try:
            code, x, y = T._une(e)
        except Exception:
            code, x, y = str(e), None, None
        self.plan.append((code, x, y))

    def act(self, action, x=None, y=None, row=None, col=None, force=False, **k):
        if T._sequence(action):
            for e in action:
                self._un(e)
        elif isinstance(action, (tuple, dict)) or T._clic_texte(action) is not None:
            self._un(action)
        else:
            a = T._code_action(action)
            if a == "ACTION6" and (row is not None or col is not None):
                x, y = col, row
            self.plan.append((a, x, y))
        return T.Rapport("dry-run", played=1, changed=True, level_completed=False, game_over=False, level=T.M.niveau)

    def click(self, row, col):
        self.plan.append(("ACTION6", col, row))
        return T.Rapport("dry-run", played=1, changed=True, level_completed=False, game_over=False, level=T.M.niveau)

    def goto(self, *a, **k):
        self.plan.append(("GOTO", None, None))
        return T.Rapport("dry-run", played=0, changed=False, level_completed=False, game_over=False, level=T.M.niveau)

    def undo(self, *a, **k):
        self.plan.append(("ACTION7", None, None))
        return T.Rapport("dry-run", played=1, changed=True, level_completed=False, game_over=False, level=T.M.niveau)

    def explore(self, n=20, *a, **k):
        self.plan.append(("EXPLORE", n, None))
        return "dry-run"


def execute(code, espace):
    """Execute un code du modele a blanc, sous un budget de lignes ; rend (erreur ou None)."""
    compte = [0]

    def trace(frame, event, arg):
        compte[0] += 1
        if compte[0] > BUDGET_LIGNES:
            raise Arret("budget de lignes")
        return trace
    tampon = io.StringIO()
    sys.settrace(trace)
    try:
        with contextlib.redirect_stdout(tampon):
            exec(compile(code, "<code>", "exec"), espace)
        return None
    except Arret as e:
        return "Arret: %s" % e
    except BaseException as e:                       # noqa: B036 (le code du modele peut lever n'importe quoi)
        return "%s: %s" % (type(e).__name__, str(e)[:120])
    finally:
        sys.settrace(None)


def purge(espace, base):
    """Comme au changement de niveau : on garde les fonctions, les modules, les constantes litterales, notes."""
    import types
    for k in list(espace):
        if k in base or k.startswith("__"):
            continue
        v = espace[k]
        if isinstance(v, (types.FunctionType, types.ModuleType, type)) or k == "notes":
            continue
        if isinstance(v, (int, float, str, bool)) and len(str(v)) < 200:
            continue
        del espace[k]


def joue_plan(env, fd, plan, niv0, maxi=80):
    """Joue le plan depuis le debut du niveau k+1 ; rend (franchi, actions jouees, mort)."""
    from arcengine import GameAction
    n = 0
    for code, x, y in plan[:maxi]:
        if code in ("GOTO", "EXPLORE") or code not in GameAction.__members__:
            break
        if code == "ACTION6" and (x is None or y is None):
            break
        fd = joue_geste(env, [code, x, y] if code == "ACTION6" else [code])
        n += 1
        if (fd.levels_completed or 0) > niv0:
            return True, n, False
        if fd.state.name == "GAME_OVER":
            return False, n, True
    return False, n, False


def main():
    arc = arcade()
    jeux = sys.argv[1:] or sorted(set(f.split("-")[0] for f in os.listdir(JOURNAUX) if f.endswith(".jsonl")))
    lignes = []
    for jeu in jeux:
        f = os.path.join(JOURNAUX, [x for x in os.listdir(JOURNAUX) if x.startswith(jeu + "-")][0])
        A = appels(f)
        gagnants = [i for i, a in enumerate(A) if a["gagne"]]
        rec = Enregistreur()
        espace = dict(T.ESPACE)
        espace.update(act=rec.act, click=rec.click, goto=rec.goto, undo=rec.undo, explore=rec.explore, H=[])
        base = set(espace)
        deja = 0                                          # appels deja executes a blanc (le REPL se reconstitue)
        for w in gagnants:
            k = A[w]["niveau"]
            if not any(a["niveau"] > k for a in A[w + 1:]):
                continue                                  # le jeu s'arrete apres : rien a porter
            code_gagnant = "\n".join(c for c in A[w]["codes"] if c)
            if not code_gagnant.strip():
                lignes.append(dict(jeu=jeu, k=k, statut="gagne par play (pas de programme)"))
                continue
            # 1. etat du jeu au debut du niveau k+1
            env = arc.make(jeu)
            fd = env.reset()
            for a in A[:w + 1]:
                for g in a["gestes"]:
                    if g[0] == "RESET":
                        fd = env.step(GameAction.RESET)
                    else:
                        fd = joue_geste(env, g)
            niv0 = fd.levels_completed or 0
            if niv0 != k + 1:
                lignes.append(dict(jeu=jeu, k=k, statut="rejeu diverge (%d)" % niv0))
                continue
            grille = np.asarray(fd.frame[-1], dtype=np.int16)
            # 2. le REPL reconstitue, a blanc (on reprend ou le passage precedent s'est arrete)
            T.M.grille, T.M.H, T.M.niveau = grille, [], niv0
            T.M.disponibles = [GameAction.from_id(int(v)).name for v in (fd.available_actions or [])]
            t0 = time.time()
            for a in A[deja:w]:
                for c in a["codes"]:
                    if c:
                        execute(c, espace)
            deja = w
            purge(espace, base)
            # 3. le programme gagnant, a blanc, sur le plateau du niveau k+1
            rec.plan = []
            err = execute(code_gagnant, espace)
            plan = list(rec.plan)
            litteral = [tuple(g) if g[0] != "ACTION6" else ("ACTION6", g[1], g[2]) for g in A[w]["gestes"]
                        if g[0] != "RESET"]
            meme = [(c, x, y) for c, x, y in plan] == [(g[0], g[1] if len(g) > 1 else None, g[2] if len(g) > 2 else None)
                                                      for g in litteral]
            # 4. le plan, joue pour de vrai depuis le debut du niveau k+1
            franchi, n_act, mort = joue_plan(env, fd, plan, niv0) if plan else (False, 0, False)
            lignes.append(dict(jeu=jeu, k=k, statut="ok", erreur=err, n_plan=len(plan), meme_que_gagnant=meme,
                               franchi=franchi, joue=n_act, mort=mort, duree=round(time.time() - t0, 1)))
            print("%-5s n%d -> n%d : plan %3d actions%s%s ; %s%s" % (
                jeu, k + 1, k + 2, len(plan), " (identique au niveau d'avant)" if meme and plan else "",
                (" ; erreur : " + err) if err else "", "FRANCHIT le niveau suivant" if franchi else "ne franchit pas",
                (" (mort apres %d actions)" % n_act) if mort else ""), flush=True)
    ok = [l for l in lignes if l["statut"] == "ok"]
    print()
    print("%d passages de niveau ; %d avec un programme gagnant rejouable" % (len(lignes), len(ok)))
    if ok:
        print("  le programme propose une liste non vide : %d (%.0f %%)" % (
            sum(1 for l in ok if l["n_plan"]), 100.0 * sum(1 for l in ok if l["n_plan"]) / len(ok)))
        print("  liste identique a celle du niveau d'avant (programme litteral) : %d" % sum(1 for l in ok if l["meme_que_gagnant"]))
        print("  erreur a l'execution sur le nouveau plateau : %d" % sum(1 for l in ok if l["erreur"]))
        f = sum(1 for l in ok if l["franchi"])
        print("  **le plan seul franchit le niveau suivant : %d sur %d (%.0f %%)**" % (f, len(ok), 100.0 * f / len(ok)))
    autres = [l for l in lignes if l["statut"] != "ok"]
    for l in autres:
        print("  %s n%d : %s" % (l["jeu"], l["k"] + 1, l["statut"]))


if __name__ == "__main__":
    main()
