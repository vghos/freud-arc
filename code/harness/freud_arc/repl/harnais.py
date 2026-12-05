# -*- coding: utf-8 -*-
"""
LE HARNAIS DE L'AGENT v3 — LE RAISONNEUR ECRIT DU CODE, LE REPL L'EXECUTE, LE JEU REPOND

POURQUOI CETTE ARCHITECTURE (12/10/2026)
  Nos v1/v2 faisaient rendre au raisonneur un plan en JSON, execute a l'aveugle :
  0,07-0,08 % sur les jeux publics, pire que l'explorateur seul. Les meilleures
  equipes (The Duck de Tufa Labs, les « modeles du monde executables ») font l'inverse :
  le modele ecrit du Python dans un REPL vivant, regarde ce que son code affiche, agit
  une action a la fois, et peut ecrire un predicteur `predict` qu'il VERIFIE contre
  toute son experience avant de planifier dedans. Les relecteurs externes (Kimi, GPT)
  ont nomme le vrai defaut des v1/v2 : pas de boucle fermee agir -> observer -> reviser
  contre un signal de verite. Ce harnais est cette boucle.

CE QUE LE HARNAIS GARANTIT
  - une seule source de verite : le jeu. Le REPL (freud_arc/repl/travailleur.py) ne
    touche le jeu qu'en demandant une action, que le harnais execute et rend ;
  - une ECHEANCE par execution de code : un code qui boucle est coupe, le REPL relance
    et l'etat (image, historique du niveau) re-injecte ;
  - des BUDGETS : actions, tours de parole, temps ; et le score officiel tenu a jour ;
  - un journal de chaque tour (code, sortie, actions) pour comprendre apres coup.
"""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

import numpy as np
from arcengine.enums import GameAction, GameState

from ..raisonneur.client import Raisonneur

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEX = "0123456789abcdef"
TOURS_GARDES = 10                 # echanges complets gardes dans le contexte (les plus recents)

CONSIGNE = """You are playing an unknown turn-based puzzle game through a Python REPL. Nobody tells you the rules or the goal:
you discover them by experimenting. A game has several levels; completing a level loads the next board.

SCORE: per level, (human actions / your actions)^2, capped at 1.15, weighted by the level number. An unsolved level scores 0.
Only REAL actions count (act, undo, resets). Thinking, code, prints and simulations are free. So think and simulate as
much as you like, and spend real actions deliberately.

The REPL keeps its variables between turns. Preloaded:
  G()                          current grid: numpy int array (usually 64x64), colors 0-15
  H                            list of this level's transitions: dicts g0, action, x, y, g1, changed
  show(g=None, r0, r1, c0, c1) print a grid (or a crop) in hex with coordinates
  diff(a, b)                   list of (row, col, before, after)
  objects(g=None)              4-connected components: color, size, bbox (r0, c0, r1, c1), center (r, c)
  interface()                  rows/cols that change at almost every action (a counter, timer or energy bar)
  act(action, x=None, y=None)  ONE real action ("ACTION1".."ACTION7"; ACTION6 is a click at column x, row y);
                               returns a short report; at most 6 real actions per turn
  undo()                       ACTION7 (undo), when available
  explore(n=20)                let a systematic explorer spend n REAL actions (at most 30) on untried actions in new
                               states: the cheapest way to fill H with evidence when you do not know what to try
  check(predict)               replays H with your predict(grid, action, x, y) -> next grid; prints mismatches
  plan(predict, goal, actions=None, max_depth=30)
                               shortest action list, searched INSIDE your model, from the current grid to a grid
                               where goal(grid) is True (no real action is spent)
  notes                        a dict that survives from level to level AND a REPL restart (keep it JSON-friendly:
                               store important code as source text, e.g. notes["model"] = source_string), write what
                               you learn there

HOW TO PLAY WELL
  1. Look before acting (show, objects). Then test hypotheses with as few real actions as possible.
  2. Write predict(grid, action, x, y) for the mechanics you understand; run check(predict) and fix it until it
     reproduces what you saw. Keep it general: rules, not memorized steps.
  3. The goal is unknown: form hypotheses (reach an object, match a pattern, fill, align...). Completing a level is the
     ONLY proof of a goal. When it happens, write in notes exactly what achieved it.
  4. Use plan(predict, goal) to find a short path, then execute it with act() and compare each result with your
     prediction; stop and revise at the first surprise.
  5. Never repeat an action that did nothing in the same situation. Watch counters or energy bars: running out may end
     the level (GAME OVER), and the reset costs actions.
  6. THE COUNTER TRAP: cells that change at EVERY action, whatever you do, are an interface (counter, timer, energy),
     not the effect of your action. act() reports them separately; interface() lists them. Never try to "fill" them.

Answer EVERY turn with at most ~15 short lines of reasoning, then exactly ONE ```python block. Long analyses that
never reach the code waste the turn: think in code (print what you need) rather than in prose.
Its printed output comes back to you."""


# v4.17 : une action peut rendre une ANIMATION (plusieurs images). Le harnais ne gardait que la derniere ; or, dans
# sp80 joue a la main (13/10), SPACE fait couler un liquide 22 images durant, puis la derniere image l'efface : le
# modele n'a jamais vu ou il tombait, et jouait a l'aveugle (636 actions pour un niveau, l'humain 39).
# (lu a chaque action, pas a l'import : le joueur du banc pose l'option apres avoir importe ce module — en vague 2,
# l'option n'etait donc pas active)
def _animations_actives():
    return os.environ.get("FREUD_ANIMATIONS", "0") == "1"


def animation(avant, apres):
    """Au plus deux MOMENTS de l'animation ou l'effet PASSAGER (cases differentes du debut ET de la fin) est grand,
    et differents l'un de l'autre (dans sp80 : le liquide qui coule, puis l'eclair d'echec) ; None sans animation."""
    images = getattr(apres, "frame", None) or []
    if len(images) < 3:
        return None
    fin = np.asarray(images[-1], dtype=np.int16)
    passagers = []
    for k, im in enumerate(images[:-1]):
        g = np.asarray(im, dtype=np.int16)
        if g.shape != fin.shape or g.shape != avant.shape:
            continue
        t = (g != fin) & (g != avant)
        if int(t.sum()) >= 4:
            passagers.append((int(t.sum()), k, t))
    if not passagers:
        return None
    passagers.sort(key=lambda p: -p[0])
    choisis = [passagers[0]]
    for n, k, t in passagers[1:]:
        t0 = choisis[0][2]
        if (t & t0).sum() < 0.5 * (t | t0).sum():              # un autre moment, pas le meme effet un peu plus petit
            choisis.append((n, k, t))
            break
    choisis.sort(key=lambda p: p[1])
    # tn36 joue a la main : le bouton execute un petit programme, l'objet avance d'un pas par image, puis revient ;
    # deux « moments » ne disent pas la suite des pas. On envoie aussi la suite des images (40 au plus).
    indices = None
    if len(images) <= 40:
        suite = [avant.tolist()] + [np.asarray(im, dtype=np.int16).tolist() for im in images]
    elif os.environ.get("FREUD_ANIM_LONGUE", "0") == "1":
        suite, indices = _suite_compacte(avant, images)          # v4.36 : plus jamais d'animation perdue
    else:
        suite = []
    clignote = _clignotements(avant, images) if os.environ.get("FREUD_CLIGNOTE", "0") == "1" else []
    return dict(images=len(images), suite=suite, indices=indices, clignote=clignote,
                moments=[dict(image=k + 1, cases=n, grille=np.asarray(images[k], dtype=np.int16).tolist())
                         for n, k, _ in choisis])


def _suite_compacte(avant, images, plafond=60):
    """v4.36 (relecture n° 8, Argon) : une animation de plus de 40 images n'etait pas gardee du tout, et frames()
    rendait alors en silence l'animation PRECEDENTE (sb26 : SPACE de 159 images ; frames() montrait les 8 images d'un
    clic). On garde chaque image qui differe de la precedente gardee ; s'il en reste trop, la premiere, la derniere et
    des images regulierement espacees. Rend (suite, indices d'origine ; 0 = le plateau d'avant)."""
    gs = [np.asarray(avant, dtype=np.int16)] + [np.asarray(im, dtype=np.int16) for im in images]
    garde = [0]
    for k in range(1, len(gs)):
        p = gs[garde[-1]]
        if gs[k].shape != p.shape or bool((gs[k] != p).any()):
            garde.append(k)
    if len(garde) > plafond:
        pas = (len(garde) - 1) / float(plafond - 1)
        garde = sorted(set(garde[int(round(i * pas))] for i in range(plafond)) | {garde[0], garde[-1]})
    return [gs[k].tolist() for k in garde], garde


def _clignotements(avant, images, k=2):
    """v4.36 (relecture n° 8, Argon, r11l) : les cases qui changent au moins 4 fois pendant l'animation et finissent
    comme avant ont CLIGNOTE : c'est souvent le jeu qui refuse un coup. Rend au plus k zones (8-connexes), de la plus
    grande a la plus petite : dict(r0, r1, c0, c1, cases, couleurs, debut, fin), images comptees depuis 1."""
    gs = [np.asarray(avant, dtype=np.int16)] + [np.asarray(im, dtype=np.int16) for im in images]
    gs = [g for g in gs if g.shape == gs[0].shape]
    if len(gs) < 5:
        return []
    F = np.stack(gs)
    ch = F[1:] != F[:-1]
    masque = (ch.sum(0) >= 4) & (F[-1] == F[0])
    if int(masque.sum()) < 2:
        return []
    vus = np.zeros(masque.shape, dtype=bool)
    zones = []
    for r0, c0 in zip(*np.nonzero(masque)):
        if vus[r0, c0]:
            continue
        pile, cases = [(int(r0), int(c0))], []
        vus[r0, c0] = True
        while pile:
            r, c = pile.pop()
            cases.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < masque.shape[0] and 0 <= cc < masque.shape[1] and masque[rr, cc] and not vus[rr, cc]:
                        vus[rr, cc] = True
                        pile.append((rr, cc))
        if len(cases) < 2:
            continue
        rs = [r for r, _ in cases]
        cs = [c for _, c in cases]
        valeurs = {}
        for r, c in cases:
            for v in F[:, r, c].tolist():
                valeurs[int(v) % 16] = valeurs.get(int(v) % 16, 0) + 1
        quand = np.nonzero(ch[:, rs, cs].any(1))[0]
        zones.append(dict(r0=min(rs), r1=max(rs), c0=min(cs), c1=max(cs), cases=len(cases),
                          couleurs=[v for v, _ in sorted(valeurs.items(), key=lambda kv: -kv[1])[:3]],
                          debut=int(quand.min()) + 1, fin=int(quand.max()) + 1))
    zones.sort(key=lambda z: -z["cases"])
    return zones[:k]


def _fin_de_niveau(avant, apres):
    """v4.36 (relecture n° 8, Argon, cn04) : la derniere image de l'ANCIEN niveau dans l'animation du coup gagnant
    (la toute derniere est deja le nouveau niveau) ; None s'il n'y en a pas."""
    images = [np.asarray(im, dtype=np.int16) for im in (getattr(apres, "frame", None) or [])]
    if len(images) < 2:
        return None
    fin = images[-1]
    for im in reversed(images[:-1]):
        if im.shape == avant.shape == fin.shape and int((im != avant).sum()) < int((im != fin).sum()):
            return im.tolist()
    return None


def grille_de(frame):
    g = getattr(frame, "frame", None)
    if g is None or len(g) == 0:
        return np.zeros((1, 1), dtype=np.int16)
    return np.asarray(g[-1], dtype=np.int16)


def en_hex(g, entete=True):
    lignes = []
    if entete:
        lignes.append("    " + "".join(str((c // 10) % 10) for c in range(g.shape[1])))
        lignes.append("    " + "".join(str(c % 10) for c in range(g.shape[1])))
    for r in range(g.shape[0]):
        lignes.append("%3d " % r + "".join(HEX[int(v) % 16] for v in g[r]))
    return chr(10).join(lignes)


def extrait_code(texte):
    if not texte:
        return None
    blocs = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", texte, flags=re.S)
    return blocs[-1] if blocs else None


class Travailleur(object):
    """Le processus REPL, avec lecture de sa sortie dans un fil (echeances fiables sous Windows comme Linux)."""

    def __init__(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = RACINE + os.pathsep + env.get("PYTHONPATH", "")
        # v4.38 (relecture n° 9, Sonnet C8) : un programme du modele qui ferait exploser la memoire (un BFS d'etats trop
        # large) ne doit pas faire tomber la machine, ni le serveur du modele. Sous Linux, plafond de l'espace d'adresses
        # du REPL (FREUD_REPL_MEMOIRE_GO, 0 = sans) : le programme recoit une MemoryError, le reste continue.
        try:
            limite = int(os.environ.get("FREUD_REPL_MEMOIRE_GO", "0") or 0)
        except ValueError:
            limite = 0
        pre = None
        if limite > 0 and sys.platform.startswith("linux"):
            def pre():
                import resource
                octets = limite * 1024 ** 3
                resource.setrlimit(resource.RLIMIT_AS, (octets, octets))
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "freud_arc.repl.travailleur"], cwd=RACINE, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1, encoding="utf-8", preexec_fn=pre)
        self.file = queue.Queue()
        threading.Thread(target=self._lit, daemon=True).start()

    def _lit(self):
        for ligne in self.proc.stdout:
            try:
                self.file.put(json.loads(ligne))
            except ValueError:
                pass
        self.file.put(None)

    def envoie(self, msg):
        self.proc.stdin.write(json.dumps(msg) + chr(10))
        self.proc.stdin.flush()

    def recoit(self, echeance):
        try:
            return self.file.get(timeout=max(0.1, echeance))
        except queue.Empty:
            return "echeance"

    def tue(self):
        try:
            self.proc.kill()
        except Exception:
            pass


class PartieREPL(object):
    def __init__(self, env, game_id, raisonneur=None, actions_max=400, tours_max=80, echeance_jeu_s=2400,
                 echeance_code_s=90, journal=None, faux=None):
        self.env, self.jeu = env, game_id
        self.raisonneur = raisonneur
        self.faux = faux                  # fonction (messages) -> texte, pour tester sans GPU
        self.actions_max, self.tours_max = actions_max, tours_max
        self.echeance_jeu = time.time() + echeance_jeu_s
        self.echeance_code_s = echeance_code_s
        self.journal = journal
        self.actions, self.compte_niveau, self.par_niveau = 0, 0, []
        self.niveau, self.frame = 0, None
        self.H = []                       # copie de l'historique du niveau (re-injection du REPL)
        self.notes = "{}"                 # copie des notes du raisonneur (JSON), re-injectee a chaque relance
        self.messages = []
        self.fini = False
        self.raison_fin = None

    # ------------------------------------------------------------- le jeu
    def _pas(self, action, x=None, y=None):
        """Execute une vraie action ; tient les comptes ; RESET automatique apres un GAME_OVER."""
        try:
            a = GameAction[action] if isinstance(action, str) else action
        except KeyError:
            return None, "unknown action %r" % action
        dispo = [GameAction.from_id(int(v)).name for v in (self.frame.available_actions or [])]
        if a.name not in dispo and a is not GameAction.RESET:
            return None, "action %s is not available (available: %s)" % (a.name, ", ".join(dispo))
        if a is GameAction.ACTION6:
            try:                          # le modele passe parfois du texte ou des flottants (plantage sur lp85, v3.1)
                x, y = int(float(x)), int(float(y))
            except (TypeError, ValueError):
                return None, "ACTION6 needs integer x (column) and y (row), got x=%r, y=%r" % (x, y)
            apres = self.env.step(a, data={"x": max(0, min(63, x)), "y": max(0, min(63, y))})
        else:
            apres = self.env.step(a)
        if apres is None:
            return None, "the game returned no frame"
        self.actions += 1
        self.compte_niveau += 1
        # 17/10 : chaque geste joue est journalise avec l'appel qui l'a demande (relecture n° 6, Sonnet : rejouer
        # exactement l'etat d'un jeu bloque pour y ramifier d'autres strategies)
        if not hasattr(self, "gestes_appel"):
            self.gestes_appel = []
        self.gestes_appel.append([a.name, x, y] if a is GameAction.ACTION6 else [a.name])
        g0, g1 = grille_de(self.frame), grille_de(apres)
        n1 = apres.levels_completed or 0
        if n1 > self.niveau:
            self.par_niveau.append(self.compte_niveau)
            self.compte_niveau, self.niveau, self.H = 0, n1, []
        else:
            self.H.append(dict(g0=g0.tolist(), action=a.name, x=x, y=y, g1=g1.tolist(),
                               changed=bool(g0.shape != g1.shape or (g0 != g1).any())))
        self.frame = apres
        if apres.state is GameState.WIN:
            self.fini, self.raison_fin = True, "victoire"
        elif apres.state is GameState.GAME_OVER:
            # v4.27 : le plateau juste AVANT le geste fatal, et celui de la mort, pour l'image du prochain message
            # (solution publique : « image de la derniere position avant la mort », parmi ses apports utiles)
            self.mort = dict(avant=g0, mort=g1, geste=a.name, x=x, y=y)
            r = self.env.step(GameAction.RESET)       # seule issue ; l'action est comptee
            self.actions += 1
            self.compte_niveau += 1
            self.gestes_appel.append(["RESET"])
            if r is not None:
                self.frame = r
                if os.environ.get("FREUD_H_MORT", "0") == "1":
                    # v4.36 (relecture n° 8) : le RESET automatique entre dans H ; sans lui, la chaine g1 -> g0 se
                    # rompait a chaque mort et le modele a conclu que « H n'est pas chronologique » (lp85)
                    self.H.append(dict(g0=g1.tolist(), action="RESET", x=None, y=None, g1=grille_de(r).tolist(),
                                       changed=True, auto=True))
        return apres, None

    # ------------------------------------------------------------- le REPL
    def _demarre_repl(self):
        self.repl = Travailleur()
        self.repl.envoie(dict(type="etat", grille=grille_de(self.frame).tolist(), niveau=self.niveau,
                              disponibles=[GameAction.from_id(int(v)).name for v in (self.frame.available_actions or [])],
                              H=self.H, notes=self.notes, fonctions_src=getattr(self, "fonctions_src", {})))
        self.repl.recoit(30)

    def _execute(self, code):
        """Envoie le code ; sert les actions demandees ; rend (sortie, erreur, actions jouees)."""
        self.repl.envoie(dict(type="code", code=code))
        debut = time.time()
        temps_jeu = 0.0
        while True:
            reste = self.echeance_code_s - (time.time() - debut - temps_jeu)
            msg = self.repl.recoit(reste)
            if msg == "echeance" or msg is None:
                self.repl.tue()
                self._demarre_repl()
                return "", "your code was stopped after %d s (too slow or an endless loop); the REPL was restarted: " \
                           "variables are lost, but G(), H and notes are restored" % self.echeance_code_s, None
            if msg["type"] == "fin":
                self.notes = msg.get("notes") or self.notes      # copie de survie des notes
                self.registre = msg.get("registre", getattr(self, "registre", ""))            # v4.3
                self.registre_prec = msg.get("registre_prec", getattr(self, "registre_prec", ""))
                self.stats_repl = msg.get("stats", getattr(self, "stats_repl", None))          # v4.4
                self.monde = msg.get("monde", getattr(self, "monde", ""))                        # v4.5
                self.propositions = msg.get("propositions", getattr(self, "propositions", ""))  # v4.10
                self.carnet_resume = msg.get("carnet", getattr(self, "carnet_resume", ""))        # v4.19
                self.fonctions = msg.get("fonctions", getattr(self, "fonctions", []))              # v4.21
                self.fonctions_src = msg.get("fonctions_src", getattr(self, "fonctions_src", {}))  # v4.21
                # v4.29 : H3 (ce qui est nouveau au niveau neuf, garde jusqu'a l'etape qui le montre) et H4 (la
                # verification du predict du modele sur ses dernieres actions)
                self.nouveau = msg.get("nouveau") or getattr(self, "nouveau", "")
                self.surprise = msg.get("surprise", getattr(self, "surprise", ""))
                self.analyse = msg.get("analyse", getattr(self, "analyse", ""))                  # v4.31 (H7b)
                self.budget_jeu = msg.get("budget", getattr(self, "budget_jeu", ""))           # v4.34
                return msg.get("sortie", ""), msg.get("erreur"), msg.get("actions", 0)
            if msg["type"] == "action":
                t0 = time.time()
                avant = grille_de(self.frame)
                niv_av = self.niveau
                if self.actions >= self.actions_max:
                    apres, err = None, "the action budget of this game is exhausted"
                else:
                    apres, err = self._pas(msg["action"], msg.get("x"), msg.get("y"))
                temps_jeu += time.time() - t0
                f = self.frame
                # apres un GAME_OVER, la transition montre l'image du GAME_OVER ; l'etat courant, celui d'apres le RESET
                transition = grille_de(apres) if apres is not None else grille_de(f)
                try:
                    anim = animation(avant, apres) if (_animations_actives() and apres is not None) else None
                except Exception:
                    anim = None
                fin_niveau = None
                if (apres is not None and self.niveau > niv_av
                        and os.environ.get("FREUD_COUP_GAGNANT", "0") == "1"):
                    try:
                        fin_niveau = _fin_de_niveau(avant, apres)          # v4.36 : ce qu'a fait le coup gagnant
                    except Exception:
                        fin_niveau = None
                self.repl.envoie(dict(type="resultat_action", grille=grille_de(f).tolist(), grille_fin_niveau=fin_niveau,
                                      grille_transition=transition.tolist(), niveau=self.niveau, animation=anim,
                                      etat=("GAME_OVER" if (apres is not None and apres.state is GameState.GAME_OVER)
                                            else f.state.name),
                                      disponibles=[GameAction.from_id(int(v)).name for v in (f.available_actions or [])],
                                      erreur=err))

    # ------------------------------------------------------------- la conversation
    def _statut(self):
        dispo = [GameAction.from_id(int(v)).name for v in (self.frame.available_actions or [])]
        win = getattr(self.frame, "win_levels", None)
        return ("STATUS: level %d%s | real actions spent: %d on this level, %d in total (budget %d) | state %s | "
                "available: %s" % (self.niveau + 1, (" of %d" % win) if win else "", self.compte_niveau, self.actions,
                                   self.actions_max, self.frame.state.name, ", ".join(dispo)))

    def _contexte(self):
        """Consigne + premiere observation + les TOURS_GARDES derniers echanges (eviction des plus anciens)."""
        tete = self.messages[:2]
        queue_ = self.messages[2:]
        if len(queue_) > 2 * TOURS_GARDES:
            queue_ = queue_[-2 * TOURS_GARDES:]
            if queue_ and queue_[0]["role"] != "assistant":
                queue_ = queue_[1:]
        return tete + queue_

    def _parle(self):
        msgs = self._contexte()
        if self.faux is not None:
            return self.faux(msgs)
        return self.raisonneur.demande(msgs)

    def _note(self, **k):
        if self.journal:
            with open(self.journal, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(k, ensure_ascii=False) + chr(10))

    def joue(self):
        self.frame = self.env.reset()
        self.niveau = self.frame.levels_completed or 0
        self._demarre_repl()
        g = grille_de(self.frame)
        self.messages = [{"role": "system", "content": CONSIGNE},
                         {"role": "user", "content": self._statut() + chr(10) + chr(10) + "CURRENT GRID:" + chr(10)
                          + en_hex(g)}]
        tours = 0
        self.dernier_check = 0
        try:
            while not self.fini:
                if self.actions >= self.actions_max:
                    self.raison_fin = "budget d'actions"; break
                if tours >= self.tours_max:
                    self.raison_fin = "budget de tours"; break
                if time.time() > self.echeance_jeu:
                    self.raison_fin = "echeance"; break
                tours += 1
                texte = self._parle()
                code = extrait_code(texte)
                self.messages.append({"role": "assistant", "content": texte or ""})
                if code is None:
                    obs = ("No ```python block found (your answer was probably too long and was cut, or had no code). "
                           "Be brief: a few lines of reasoning, then exactly one python code block.")
                    sortie, erreur, n = "", None, 0
                else:
                    niveau_avant = self.niveau
                    sortie, erreur, n = self._execute(code)
                    obs = (sortie or "(no output)") + ((chr(10) + "ERROR: " + erreur) if erreur else "")
                    if self.niveau > niveau_avant:
                        obs += (chr(10) + "*** LEVEL COMPLETED. Record in notes what achieved it. New board:" + chr(10)
                                + en_hex(grille_de(self.frame)))
                if code and "check(" in code:
                    self.dernier_check = tours
                if len(self.H) >= 6 and tours - self.dernier_check >= 8:
                    obs += (chr(10) + "REMINDER: you have %d transitions on this level and no recent check(). Write or "
                            "update predict(grid, action, x, y) for what you understand, run check(predict), and use "
                            "plan() before spending more real actions." % len(self.H))
                    self.dernier_check = tours
                self.messages.append({"role": "user", "content": obs + chr(10) + chr(10) + self._statut()})
                self._note(tour=tours, niveau=self.niveau, actions=self.actions, code=code, sortie=sortie[:3000],
                           erreur=erreur, actions_tour=n, reponse=(texte or "")[:4000])
        finally:
            self.repl.tue()
        if self.raison_fin is None:
            self.raison_fin = "fin"
        return dict(actions_par_niveau=self.par_niveau, actions=self.actions, niveau=self.niveau, tours=tours,
                    raison_fin=self.raison_fin)
