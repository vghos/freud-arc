# -*- coding: utf-8 -*-
"""
LE HARNAIS v4 — APPEL D'OUTILS NATIF, REFLEXION, IMAGE ET VUE PAR OBJETS

CE QUE NOUS AVONS APPRIS (12/10/2026)
  v3 (un bloc de code par message, reflexion coupee) : 0 a 0,32 % sur les jeux de
  developpement, sous l'explorateur seul (0,55 %). En etudiant le harnais public de
  Tufa Labs (lu, jamais recopie : aucune licence), quatre differences ressortent :
  1. APPEL D'OUTILS NATIF avec reflexion : le modele reflechit, appelle `python` autant
     de fois qu'il veut dans une meme etape, lit le resultat, reflechit encore, agit ;
  2. une VUE PAR OBJETS d'abord (segmentation : signatures de forme, contacts, contenance),
     pas la grille brute ;
  3. une IMAGE du plateau a chaque etape ;
  4. des sorties d'outil courtes (~1 000 jetons), jamais de grille entiere imprimee.
  Ce harnais applique ces principes avec NOTRE REPL (freud_arc/repl/travailleur.py :
  act, explore, check, plan, segmentation, interface, notes).

v4.1 — CE QUI MANQUAIT ENCORE (meme jour)
  5. LA REFLEXION RENDUE AU MODELE. En v4.0 le message assistant ne gardait que le texte
     et l'appel d'outil : a chaque appel, le modele avait oublie POURQUOI il avait lance le
     precedent, et reflechissait de zero. Le gabarit de Qwen3 reinsere la reflexion des
     messages qui suivent la derniere question (l'etape en cours) si on la lui renvoie
     (reasoning_content) ; la config publique de Tufa va plus loin (preserve_thinking).
     pensee = 0 : rien ; 1 : l'etape en cours ; 2 : tout l'historique (preserve_thinking).
  6. UN CONTEXTE GERE EN JETONS, pas en nombre de messages : avec la reflexion, 40
     messages peuvent depasser la fenetre. On garde le plus recent qui tient, et la
     reflexion des 4 derniers appels de l'etape seulement.
  7. DES NOMS PARLANTS (UP, DOWN, LEFT, RIGHT, SPACE, CLICK(row, col), UNDO) et des
     SEQUENCES (act([...])) : voir travailleur.py.
  8. LA TAILLE DES REPONSES s'adapte a la place restante (une reflexion coupee par
     max_tokens ne rend ni appel d'outil ni conclusion).
  9. UNE PANNE PASSAGERE du serveur ne termine plus la partie (3 echecs de suite, oui).

LA BOUCLE
  etape : message utilisateur (statut + image) -> le modele appelle `python` 0..N fois
  (chaque appel execute dans le REPL, sortie rendue) -> il finit par repondre sans appel
  d'outil (fin d'etape) -> nouvelle etape. Budgets : actions, appels au modele, temps.
"""

import contextlib
import json
import os
import re
import time

from arcengine.enums import GameAction

from .harnais import PartieREPL, grille_de
from .image import texte_plateau, url_png, url_png_diff
from .ordonnanceur import ordonnanceur


@contextlib.contextmanager
def _sans_place():
    yield

APPELS_PAR_ETAPE = 14
# v4.36 (relecture n° 8) : BANC DIFFERENTIEL DES NIVEAUX BLOQUANTS. FREUD_BANC = un fichier JSON {copie: {jeu, cible,
# prefixe, notes, fonctions_src}} : la copie d'un jeu rejoue d'abord les gestes du prefixe (journal d'un essai, rejeu
# exact verifie), reprend les notes et fonctions de ce moment, puis joue le niveau cible jusqu'a le franchir (arret) ou
# jusqu'au plafond d'appels (FREUD_LLM_APPELS). Construit par analyse/banc_d.py.
_BANC = {}
BANC_DEBUT = ("You are now at level %d of this game. The earlier levels were solved: what you learned on them is in "
              "notes, and your functions are kept. Read notes first, then inspect the board with segmentation().")
# v4.36 : le journal garde le code ENTIER (coupe a 3 000 caracteres avant : 15 appels illisibles dans l74)
JOURNAL_CODE_MAX = int(os.environ.get("FREUD_JOURNAL_CODE", "3000") or 3000)


# v4.37 (banc D v2) : la conversation telle que le modele la voit au PREMIER appel de chaque niveau, journalisee
# (images remplacees par une marque) ; le banc la restaure : un depart a neuf sans elle echoue (banc D v1, 18/10)
JOURNAL_CONTEXTE = os.environ.get("FREUD_JOURNAL_CONTEXTE", "0") == "1"


def _sans_images(messages):
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = [p if p.get("type") != "image_url" else {"type": "text", "text": "[IMAGE]"}
                            for p in m["content"]]
        out.append(m)
    return out


def _banc_pour(jeu):
    chemin = os.environ.get("FREUD_BANC", "")
    if not chemin:
        return None
    if chemin not in _BANC:
        try:
            _BANC[chemin] = json.load(open(chemin, encoding="utf-8"))
        except (OSError, ValueError):
            _BANC[chemin] = {}
    banc = _BANC[chemin]
    court = str(jeu).split("-")[0]
    if banc.get("_format") == 2:
        # v2 : chaque niveau une seule fois (la conversation restauree pese lourd) ; les copies y renvoient
        cle = (banc.get("copies") or {}).get(court)
        return (banc.get("niveaux") or {}).get(cle) if cle else None
    return banc.get(court)
SORTIE_OUTIL_MAX = 4000            # caracteres (~1 000 jetons)
PENSEES_GARDEES = 4                # reflexions des derniers appels de l'etape rendues au modele (pensee = 1)
MARGE_JETONS = 2500                # schema de l'outil, gabarit, erreur d'estimation
SORTIE_MIN, SORTIE_MAX_DEFAUT = 3000, 16384
APPELS_JEUNE = 40                  # v4.11 : un jeu est « jeune » tant qu'il a recu moins de 40 appels au modele
K_JETONS_A_PRIORI = 1.28          # v4.12 : jetons du serveur / notre estimation (mediane 1/0,78 sur 3 essais v5)
BLOQUE_APPELS = 60                 # v4.13 : un niveau sans issue apres 60 appels (mesure : la chance de le franchir
                                   # reste ~25 % par 15 appels jusque-la, puis s'effondre)
# v4.43 (FREUD_ORDO=voiN) : chance de franchir le niveau au PROCHAIN appel, mesuree sur l71-l74 (3 107 a 2 346 appels
# par essai), selon les appels deja passes sur le niveau (tranches) ; [0] niveau 1, [1] niveaux suivants
VOI_TRANCHES = (0, 10, 20, 30, 45, 60, 10 ** 9)
VOI_CHANCE = {0: (0.0113, 0.0492, 0.0679, 0.0370, 0.0147, 0.0100),
              1: (0.0195, 0.0377, 0.0376, 0.0263, 0.0148, 0.0102)}
MARGE_ETAPE = 12000                # v4.13 : croissance du contexte pendant une etape (poids d'une place)
# v4.7 : EPOQUES. Mesure du 13/10 : le serveur ne reutilisait que 43-46 % des jetons d'entree (cache de prefixe),
# et recalculait ~1 800 jetons de prompt par seconde pour 320 generes. La cause est chez nous : a chaque etape, on
# retirait l'image et la reflexion des messages precedents et on faisait glisser la fenetre — le debut de la
# conversation changeait sans cesse, et tout ce qui suivait etait recalcule. En epoque, on n'ajoute qu'a la fin ;
# quand la fenetre se remplit, le modele range ses notes, puis le code recompose une epoque neuve a partir de NOS
# resumes (registre, avatar, notes, derniers rapports) : un seul prefixe neuf par epoque.
EPOQUE_RANGER = 0.62               # part de la fenetre ou l'on demande au modele de ranger ses notes
EPOQUE_COUPER = 0.80               # part de la fenetre ou l'on compacte, rangement fait ou non
# v4.22 : a chaque niveau franchi, le modele ecrit un MANUEL, puis le contexte repart a zero (epoque neuve) : les
# tatonnements du niveau precedent ne polluent plus la suite, et le contexte reste court (debit a 110 jeux).
MANUEL = ("LEVEL COMPLETED. Before going on, write a short MANUAL of this game in notes['manual']: how the controls "
          "and the avatar work, what exactly completed the level, the role of each kind of object, which of YOUR "
          "FUNCTIONS solved it, and the traps to avoid. Right after your next python call the conversation will be "
          "compacted: the next levels start from this manual and your functions. Levels usually reuse the previous "
          "mechanics and add one: check on the new board that the manual still applies before relying on it.")
# v4.25 — UN APPEL = OBSERVER + DECIDER + AGIR (FREUD_UN_APPEL, lue a chaque appel). Mesure du 14/10
# (analyse/appels_sans_action.py, v55 + v56) : 60 % de nos appels ne jouent aucune action (inspection pure 39 %,
# definitions sans jouer 12 %), contre 14 % pour la solution publique, dont le prompt dit « Treat each turn as one
# observe-plan-act cycle ». Notre consigne disait l'inverse (« Python is free: use it a lot ») : faux pour l'horloge,
# chaque appel coute ~25 s d'un temps partage par ~110 jeux. Ces deux textes ne bloquent rien.
UN_APPEL_SCORE = ("Thinking is free, but every python call costs about 25 s of a LIMITED clock shared with other "
                  "games: make each call count.")
UN_APPEL_METHODE = ("EACH PYTHON CALL IS ONE OBSERVE-DECIDE-ACT CYCLE: in the same program, read what you need "
                    "(segmentation(), a crop with show()), compute the decision, then call act(...). The report act() "
                    "returns also has .played, .changed, .level_completed and .game_over: the same program can check "
                    "the result and go on (act, look, act again). A call that only looks costs as much time as one "
                    "that plays. Define a function and use it in the SAME call. Only a call right after a level "
                    "completion or a game over should be pure observation.")
UN_APPEL_RAPPEL = ("[clock: %d python calls in a row without a real action (~25 s each). In your next call, inspect, "
                   "decide AND act() in the same program.]")
# v4.28 — H1, L'ETAPE SANS ETAT (FREUD_SANS_ETAT, lue a chaque etape). Diagnostic du 15/10 (CONCEPTION.md) : nous
# depensons 49 appels par niveau franchi, la solution publique 21 ; chez elle les niveaux suivants coutent moins cher
# (14 puis 9 appels), chez nous non (26, 17, 28, 53) ; nos niveaux qui derapent (>= 40 appels) portent 2,1 compactions
# et 58 % d'appels sans action. Son architecture (transcripts lus, code non repris) : chaque tour repart d'un contexte
# NEUF et la memoire vit dans le code. Ici, avec NOS outils : a chaque etape, la conversation est remplacee par la
# consigne et un message compose par le code (statut, registre des effets, notes, fonctions, derniers rapports, fin de
# la derniere reflexion, dernier programme, images) ; l'etape finit des que des actions reelles ont ete jouees.
APPELS_PAR_ETAPE_SANS_ETAT = 6
SANS_ETAT_SCORE = ("Thinking is free, but every python call costs about 25 s of a LIMITED clock shared with other "
                   "games: make each call count.")
SANS_ETAT_METHODE = ("STEPS: you are called step after step, and EACH STEP STARTS FRESH: the conversation is NOT kept. "
                     "Each step shows you the board (image, and what changed), the effects of your actions on this "
                     "level, your notes, YOUR FUNCTIONS, your last program and the last reports. Your python variables, "
                     "functions and notes survive; your reasoning does not. So write what you learn into notes (rules, "
                     "goal hypotheses and their status, the current plan) and every reusable procedure into a function: "
                     "they are your memory. A step is ONE observe-decide-act cycle: inspect what you need, decide, and "
                     "play real actions (act, click, goto, a planned sequence) in the same step. The step ends as soon "
                     "as real actions have been played; a step that only looks is wasted.")
SANS_ETAT_RAPPEL = ("[step: %d python calls without a real action. Act now (act, click, goto): the step ends when "
                    "actions are played.]")
SANS_ETAT_NIVEAU = ("LEVEL %d COMPLETED by your last actions (see the last reports). First write in notes what "
                    "achieved it and which of your functions did it; then read the new board: levels usually reuse the "
                    "previous mechanics and add one.")
# v4.30 — H6, LA RELANCE AU POINT MORT (FREUD_RELANCE = N appels, lue a chaque etape). Mesure du 15/10
# (analyse/essoufflement.py, v57a + v58a + v58b) : niveaux franchis pour 100 appels selon l'anciennete sur le niveau :
# 2,3 avant 40 appels, 1,5 de 40 a 79, 0 au-dela de 80 ; et 2,7 sans compaction, 1,3 apres deux. La solution publique
# garde un rendement constant (50 % de ses niveaux en 2e moitie, nous 25 a 38 %). Le CODE (pas la consigne) arrete
# l'enlisement : apres N appels sur un niveau sans le franchir, puis tous les RELANCE_PERIODE, un inventaire ecrit
# dans les notes, puis une epoque neuve qui repart de lui.
RELANCE_PERIODE = 30
RELANCE = ("STALL: %d model calls on this level without completing it - continuing the same way is unlikely to work. "
           "Before acting again, write notes['inventory']: (1) the facts you have CONFIRMED, each with the action that "
           "showed it; (2) what you tried that did NOT work; (3) THREE different hypotheses about the goal or the "
           "mechanics that fit ALL the evidence, at least one you have not considered before (look again at static "
           "panels, at what never changes, at what the gauge costs); (4) for each, the cheapest action that would test "
           "it. Right after your next python call the conversation will be compacted and continue from your notes: "
           "then test the most promising untested hypothesis first.")
FIN_D_ETAPE_41 = ("When you finish a step, reply in one or two sentences with what" + chr(10) + "you learned and what "
                  "you will do next (no tool call): the next step brings a fresh image.")
# v4.32 — H8, LA FENETRE GLISSANTE (FREUD_FENETRE = K appels, lue a chaque appel). Relecture n° 6 (Argon et Sonnet,
# 16/10, convergents) : ne plus tenir une conversation de 64 k compactee par epoques, mais reconstruire A CHAQUE APPEL
# un contexte de taille quasi fixe : la consigne, un message de REGISTRES compose par le code (statut, plateau, effets
# des actions, analyse, notes du modele, ses fonctions, ses conclusions d'etape), puis seulement les K derniers appels
# du modele (reflexion, programme, sortie). Rien a compacter, rien a reconstruire : le modele reprend toujours au
# milieu de sa tache (H1 repartait d'un resume et lui faisait tout re-deduire : 4 549 jetons au 1er appel d'etape).
# Le prix : le contexte change apres la consigne a chaque appel (~10 000 jetons recalcules, ~0,7 s sur ~25 s).
# v4.34 — L'ANTI-PARALYSIE PAR LE CODE (FREUD_AGIR = K). Autopsie du 18/10 : sur cn04, notre agent a enchaine 72
# appels sans une seule action (98 appels, 24 actions en tout, niveau jamais franchi) ; sur tu93 n5, 89 % d'appels
# sans action. L'agent public, lui, finit chaque tour par des actions. Une consigne ne change pas le comportement (trois
# fois mesure) : ici c'est le CODE qui contraint. Un second outil, `play`, joue directement une liste d'actions ; apres K
# appels de suite sans action, un appel `python` qui ne joue rien (ni act, ni click, ni goto, ni explore, ni undo) est
# REFUSE sans etre execute. Les deux outils sont toujours offerts : le prefixe du contexte ne change pas (cache).
OUTIL_JOUER = {"type": "function", "function": {
    "name": "play",
    "description": ("Play REAL game actions now, in order: a list of strings among UP, DOWN, LEFT, RIGHT, SPACE, UNDO, "
                    "and \"CLICK row col\" (e.g. [\"UP\", \"UP\", \"CLICK 12 30\"]). It stops at a level completion "
                    "or a game over. Use it when your analysis is done and you know what to try."),
    "parameters": {"type": "object", "properties": {"actions": {"type": "array", "items": {"type": "string"},
                                                                "description": "the actions, in order"}},
                   "required": ["actions"]}}}
AGIR_REFUS = ("REFUSED (not executed): %d calls in a row without a single game action. Act now on your best current "
              "hypothesis: use the play tool, or python code that calls act / click / goto. A wrong guess teaches more "
              "than another inspection.")
_JOUE = re.compile(r"\b(act|click|goto|explore|undo|rerun|run_plan)\s*\(")   # v4.42/v5.0 : rerun() et run_plan() jouent
_MODELE_JEU = re.compile(r"^\s*def\s+(abstract|step|goal|moves)\s*\(", re.M)   # v5.2 : le modele du jeu, en code
# v4.40 (relecture n° 10, 19/10). Mesures sur les 2 346 appels de S4d : 155 appels REFUSES (6,6 %, 24 jeux), dont le
# code etait jete sans etre lu ; et un appel `play` est suivi d'un appel sans action 50 fois sur 100, contre 34 pour un
# appel python qui joue (hors refus) : `play` ne peut pas regarder le plateau apres ses actions (wa30 : cinq fois sur
# cinq, l'appel suivant est un releve des objets).
#   FREUD_AGIR_AVERTIR=1 : l'appel qui atteint le seuil est EXECUTE, et sa sortie previent que le suivant devra jouer ;
#     le refus tombe comme avant (au suivant), mais le modele le sait et n'a plus a jouer a l'aveugle (dc22, appel 4 :
#     la vue du panneau droit refusee, puis un clic rate) ;
#   FREUD_JOUER=0 : pas d'outil `play` ; on joue en python (act, click), et on peut imprimer le plateau dans le meme
#     appel ;
#   FREUD_BANNIERE=1 : le premier message d'un niveau neuf le dit en tete (dc22 : le modele a lu les rapports du niveau
#     precedent comme courants, « the sequence already executed partially! »).
AGIR_REFUS_PYTHON = ("REFUSED (not executed): %d calls in a row without a single game action. Act now on your best "
                     "current hypothesis: python code that calls act / click / goto (you can print what you need after "
                     "acting, in the same call). A wrong guess teaches more than another inspection.")
AGIR_AVERTIT = ("WARNING: %d calls in a row without a single game action. Your NEXT call must play (act / click / goto in "
                "python%s), or it will be refused without being executed.")
# v4.41 (20/10, carte des ecarts avec l'agent public sur notre banc) : il franchit les niveaux qui suivent la
# decouverte des mecaniques en 2 a 9 appels (sb26 n3-n7 : 2 chacun), nous en 16 a 50 ; il joue 3,9 actions par appel sur
# sb26, nous 1,3 en moyenne. Sa consigne d'action revient A CHAQUE TOUR, a la fin du message ; la notre n'est dite qu'une
# fois, au debut de la conversation (nos essais de consigne, qui n'ont rien change, etaient de ce type). FREUD_PIED=1 :
# une consigne d'action courte, en dernier dans chaque message d'etape, apres les images.
PIED = ("YOUR NEXT CALL: let your code decide. From the board and H, compute the action or the sequence that best "
        "moves toward the goal as you now understand it, and play it with act([...]) in that same call (the whole "
        "sequence when your code finds a reliable one). If a mechanic is still unknown, test it with 1-2 actions in "
        "this call. Print only what your next decision needs.")
BANNIERE = ("=== LEVEL %d STARTED: level %d is SOLVED (your last action completed it). This is a NEW board: the reports "
            "and plans before this message are about the previous level. Your functions and notes are kept: check that "
            "they fit this board before trusting their output. ===")


def _jouer():
    """v4.40 : l'outil `play` est offert (defaut), ou non (FREUD_JOUER=0)."""
    return os.environ.get("FREUD_JOUER", "1") == "1"


def _code_jouer(arguments):
    """Les actions de l'outil `play`, traduites en programme pour le REPL (memes rapports qu'un act())."""
    try:
        acts = json.loads(arguments or "{}").get("actions") or []
    except (ValueError, AttributeError):
        return ""
    if isinstance(acts, str):
        acts = [acts]
    lignes, seq = [], []
    for x in acts:
        s = str(x).strip().upper()
        m = re.match(r"(?:CLICK|MOUSE)\D*?(\d+)\D+(\d+)", s)
        if m:
            if seq:
                lignes.append("print(act(%r))" % seq)
                seq = []
            lignes.append("print(click(%d, %d))" % (int(m.group(1)), int(m.group(2))))
        elif s in ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "UNDO"):
            seq.append(s)
    if seq:
        lignes.append("print(act(%r))" % seq)
    return chr(10).join(lignes)


EFFACE_CONSIGNE = ("YOUR TOOL `python` runs a REPL where your VARIABLES ARE CLEARED before each call: what you define "
                   "with def" + chr(10) + "(and import), literal constants and `notes` survive. Keep your understanding "
                   "of the game in" + chr(10) + "FUNCTIONS (your world model, your solvers) and call them. Preloaded:")
EFFACE_NIVEAU_CONSIGNE = ("YOUR TOOL `python` runs a REPL where your variables SURVIVE BETWEEN CALLS DURING A LEVEL and are "
                          "cleared at each" + chr(10) + "new level (functions, imports, literal constants and `notes` "
                          "survive levels). Before each call, `g` is" + chr(10) + "refreshed to the current grid. "
                          "Preloaded:")
# v4.39 (relecture n° 9, Sonnet B6) : le vrai budget est le nombre d'APPELS ; a 25 appels sur un niveau, un audit des
# croyances dans la MEME conversation (pas un redemarrage : H1, H6, H8 et le banc D v1 l'ont condamne)
AUDIT = ("AUDIT (25 calls on this level without solving it): before acting again, write in a few lines (a) three facts "
         "you have been assuming but never tested directly, (b) two other goals that fit everything you have seen, "
         "(c) the cheapest action that tells them apart. Then act.")
FENETRE_JETONS = 24000             # plafond des K derniers appels (estimes) ; les plus anciens partent d'abord
FENETRE_PENSEE = 6000              # caracteres de reflexion gardes par appel de la fenetre (la fin : la decision)
FENETRE_MESSAGES = 160             # messages gardes en memoire ; la fenetre n'en lit que la fin
FENETRE_METHODE = ("MEMORY: you always see the board and what the code tracks for you (status, effects of your "
                   "actions," + chr(10) + "its analysis, your notes, your functions, your step conclusions), then "
                   "only your last %d python calls" + chr(10) + "with their results. Anything older that you will "
                   "need must be in notes or in a function. When you" + chr(10) + "finish a step, reply in one or two "
                   "sentences with what you learned and what you will do next (no tool" + chr(10) + "call): the code "
                   "keeps these conclusions and shows them to you.")
RANGER = ("CONTEXT LIMIT: this conversation will be compacted right after your next python call. Store in notes "
          "EVERYTHING you will need (rules and mechanics learned, goal hypotheses and their status, the current plan, "
          "useful code as source strings). Python variables survive; the conversation does not.")
# v4.4 : une reflexion coupee par le plafond ne rend ni appel d'outil ni conclusion ; on redemande alors, une
# fois, SANS reflexion, avec la fin de la reflexion coupee sous les yeux : la reponse est forcee, pas perdue.
FORCE = ("TIME LIMIT: your reasoning above was cut. Based on what you already know, make ONE python tool call now "
         "(a probe, an action or a short computation). Do not restart the analysis.")
# v4.39 (relecture n° 9) : la reflexion s'est mise a tourner en rond et le client l'a coupee (FREUD_FLUX)
FORCE_BOUCLE = ("LOOP: your reasoning above started repeating itself and was cut. Do not restart the analysis: in one "
                "line, name the hypotheses still open; then make ONE python tool call that tells them apart (a probe, "
                "an action or a short computation).")

NOMS = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE",
        "ACTION6": "CLICK", "ACTION7": "UNDO"}

OUTIL_PYTHON = {"type": "function", "function": {
    "name": "python",
    "description": ("Run Python code in your persistent game REPL. Preloaded: segmentation(), objects(), G(), H, "
                    "show(g, r0, r1, c0, c1), diff(a, b), interface(), act(action, x=None, y=None), explore(n), "
                    "undo(), check(predict), plan(predict, goal, actions, max_depth), notes, np. "
                    "Print only compact summaries. Variables persist between calls."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                   "required": ["code"]}}}

OUTIL_PYTHON_41 = {"type": "function", "function": {
    "name": "python",
    "description": ("Run Python code in your persistent game REPL. Preloaded: segmentation(), G(), H, show(g, r0, r1, "
                    "c0, c1), coarse(), goto(row, col), avatar(), changes(a, b), diff(a, b), interface(), "
                    "act(action or [actions]), click(row, col), "
                    "explore(n), undo(), check(predict), plan(predict, goal, actions, max_depth), available(), notes, "
                    "np. Print only compact summaries. Variables persist between calls."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                   "required": ["code"]}}}

CONSIGNE = """You are an expert puzzle solver playing an unknown multi-level grid game through a Python tool.
Nobody tells you the rules or the goal: you discover them by experimenting, then you solve every level.

SCORE: per level, (human actions / your actions)^2, capped at 1.15, weighted by the level number; an unsolved level
scores 0. Only REAL game actions count (act, explore, undo, resets). Thinking and Python calls are free: use them a lot.

YOUR TOOL `python` runs in a persistent REPL (variables survive between calls). Preloaded:
  segmentation()   PRIMARY VIEW. Objects (4-connected, one color): id, color (name), size, bbox (r0,c0,r1,c1),
                   center (r,c), shape (position-free signature: equal shape = same object, possibly moved),
                   inside (id of the enclosing object); adjacency = pairs of touching objects.
  G()              current grid (numpy, values 0-15). Do NOT print it whole: use crops with show(g, r0, r1, c0, c1).
  H                this level's transitions (dicts g0, action, x, y, g1, changed); diff(a, b) -> changed cells
  interface()      rows/cols that change at almost every action: a timer/energy bar, NOT gameplay
  act(a, x, y)     ONE real action: "ACTION1".."ACTION5", "ACTION7" (undo), "ACTION6" = click at column x, row y.
                   Returns a short report that separates gameplay changes from interface changes.
  explore(n)       a systematic explorer spends n real actions (<= 30) on untried actions: cheap evidence gathering
  check(predict)   replays H with your predict(grid, action, x, y) -> next grid, prints mismatches
  plan(predict, goal, actions=None, max_depth=30)   BFS INSIDE your model to a grid where goal(grid) is True
  notes            dict that survives levels and restarts (store learned rules and code as strings)
Colors: 0 white, 1 lightgray, 2 gray, 3 darkgray, 4 charcoal, 5 black, 6 magenta, 7 pink, 8 red, 9 blue,
10 lightblue, 11 yellow, 12 orange, 13 maroon, 14 green, 15 purple. An image of the board comes with each step.

METHOD (observe -> model -> plan -> act):
  1. Summarize the board with segmentation() and the image: entities, walls, targets, unique objects, symmetries.
  2. Probe deliberately: one or a few actions whose result discriminates between hypotheses. Read the report.
  3. A long edge bar that shrinks at every action is a TIMER/HUD. Never treat it as clickable pieces or as the goal.
  4. Write predict(grid, action, x, y) for what you understand; check(predict) until it explains what you saw.
  5. Form goal hypotheses (reach, collect, match, align, fill, sort...). A level completion is the only proof:
     when it happens, write in notes what achieved it, and re-ground on the new board.
  6. When the goal is understood, search (BFS/plan) for the SHORTEST action sequence and execute it, checking results.
  7. Never repeat an action that did nothing in the same state. Stop acting as soon as a report says level completed
     or game over, and re-inspect.
Keep each tool output short and decision-oriented. When you finish a step, reply in one or two sentences with what
you learned and what you will do next (no tool call): the next step brings a fresh image."""

CONSIGNE_41 = """You are an expert puzzle solver playing an unknown multi-level grid game through a Python tool.
Nobody tells you the rules or the goal: you discover them by experimenting, then you solve every level.

SCORE: per level, (human actions / your actions)^2, capped at 1.15, weighted by the level number; an unsolved level
scores 0. Only REAL game actions count (act, click, explore, undo, resets). Thinking and Python are free: use them a lot.

ACTIONS (the status line lists those this game accepts): UP, DOWN, LEFT, RIGHT, SPACE (the game's own action:
interact, select, rotate, fire...), CLICK on a cell (row, col), UNDO. What each one does is game-specific: discover it.

YOUR TOOL `python` runs in a persistent REPL (variables survive between calls). Preloaded:
  segmentation()   PRIMARY VIEW. Objects (4-connected, one color): id, color (name), size, bbox (r0,c0,r1,c1),
                   center (r,c), shape (position-free signature: equal shape = same object, possibly moved),
                   inside (id of the enclosing object); adjacency = pairs of touching objects.
  coarse()         THE WHOLE BOARD AT A GLANCE: one character per tile when the game is drawn in k x k tiles
                   (prints the tile size and how tile (i, j) maps to cells). Use it before show().
  goto(row, col)   once the code has learned your avatar (the step message then shows an AVATAR line), plays the
                   SHORTEST known path for the avatar to cover that cell (touch=True: stop next to it; dry=True: only
                   print the plan). Prefer it to typing arrow sequences by hand. avatar() prints what is known.
  G()              current grid (numpy 64x64, values 0-15). Never print it whole: crop with show(g, r0, r1, c0, c1).
  act(a)           REAL actions: act("UP"); act(["UP", "UP", "LEFT"]) plays a sequence (it stops by itself at a level
                   completion, a game over, or the first action with no visible effect); click(row, col) clicks a
                   cell. Returns one report line per action that says what changed OBJECT BY OBJECT ("moved by
                   (-1,+0)", "appeared", "recolored"...), with the timer/interface apart. Reports you do not print
                   are still shown to you. An action already seen to do nothing in this exact board state is SKIPPED
                   for free. Each step message also lists the EFFECTS OF YOUR ACTIONS on this level so far.
  H                this level's transitions: dicts g0, action, row, col (clicks only), g1, changed
  changes(a, b)    object-level differences between two grids (default: the last transition); diff(a, b) for cells
  interface()      rows/cols of a timer or energy bar (changes at every action, near an edge): NOT gameplay
  explore(n)       a systematic explorer spends n real actions (<= 30) on untried actions: cheap evidence
  check(predict)   replays H through your predict(grid, action, row, col) -> next grid; prints mismatches
  plan(predict, goal, actions=None, max_depth=30)   BFS INSIDE your model to a grid where goal(grid) is True; the
                   returned list can be played directly: act(path)
  available()      the actions this game accepts
  notes            dict that survives levels and restarts (store learned rules and code as strings)
Colors: 0 white, 1 lightgray, 2 gray, 3 darkgray, 4 charcoal, 5 black, 6 magenta, 7 pink, 8 red, 9 blue,
10 lightblue, 11 yellow, 12 orange, 13 maroon, 14 green, 15 purple. An image of the board comes with each step.

CONVENTIONS OF SUCH GAMES (hypotheses to test, not rules):
  - A small framed panel, often near an edge, frequently shows a TARGET: the pattern to reproduce, the key to
    match, the color or shape the main board must end with.
  - Whatever moves when you press directions is your avatar or cursor; it usually moves by a fixed step (its size).
  - Two objects with the same shape signature (one movable, one fixed) often mean "bring this onto that".
  - Things that change when clicked or touched are interactive; inert decoration does not react.
  - A level ends when the board satisfies its goal: avatar on the exit, pattern equal to the target, all items
    collected, everything matched or sorted. Later levels reuse the mechanics of earlier ones, harder.

METHOD (observe -> model -> plan -> act):
  1. Summarize the board with segmentation() and the image: entities, walls, targets, unique objects, symmetries.
     There may be no avatar at all: the state can be a cursor, a selection or the whole board.
  2. Probe deliberately: one or a few actions whose result discriminates between hypotheses. Read the reports.
  3. A long edge bar that shrinks at every action is a TIMER/HUD. Never treat it as clickable pieces or as the goal.
  4. Write predict(grid, action, row, col) for what you understand; check(predict) until it explains what you saw.
  5. Form goal hypotheses (reach, collect, match, align, fill, sort...). A level completion is the only proof:
     when it happens, write in notes what achieved it, and re-ground on the new board (mechanics may change).
  6. Once the goal is understood, search (plan, or your own BFS) for the SHORTEST action sequence and play it in one
     act([...]) call; compare the reports with what you expected, and stop at the first surprise.
  7. Never repeat an action that did nothing in the same state. After a level completion or a game over, the REPL
     refuses further actions in the same call: look at the new board first.
Keep each tool output short and decision-oriented. When you finish a step, reply in one or two sentences with what
you learned and what you will do next (no tool call): the next step brings a fresh image."""


def _texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


def _jetons(m, avec_pensee=True):
    """Estimation grossiere : ~3,2 caracteres par jeton (code, anglais) ; une image 256x256 ~ 300 jetons."""
    n = 10 + len(_texte(m)) / 3.2
    if isinstance(m.get("content"), list):
        n += 300 * sum(1 for p in m["content"] if p.get("type") == "image_url")
    for a in m.get("tool_calls") or []:
        n += 12 + len(a.get("function", {}).get("arguments", "")) / 3.2
    if avec_pensee and m.get("reasoning_content"):
        n += len(m["reasoning_content"]) / 3.6
    return n


class PartieV4(PartieREPL):
    def __init__(self, *a, images=True, noms=False, pensee=0, contexte_max=32768, sortie_max=SORTIE_MAX_DEFAUT,
                 plafond=0, registre=True, conventions=True, coarse=True, monde=True, priorite=False, epoques=False,
                 agrandi=4, image_diff=False, ranger=EPOQUE_RANGER, couper=EPOQUE_COUPER, propositions=False,
                 jetons_reels=False, ordo="classes", bibliotheque=False, reset_niveau=False, **k):
        super().__init__(*a, **k)
        self.plafond = plafond            # v4.4 : jetons de sortie au plus par appel (0 = sans plafond)
        self.avec_registre, self.conventions, self.avec_coarse = registre, conventions, coarse   # ablations
        self.avec_monde = monde
        self.priorite = priorite          # v4.6 : le serveur sert d'abord les jeux qui progressent
        self.epoques = epoques            # v4.7 : contexte en epoques (ajout seul, compaction rare)
        self.dernier_service = 0.0        # v4.8 : pour le tourniquet de l'ordonnanceur
        # v4.12 : la fenetre se compte en jetons du SERVEUR. Notre estimation (caracteres / 3,2) sous-comptait de
        # 22 % : une fenetre de 98 304 « estimes » faisait ~126 000 jetons reels, et 12 contextes pareils ne
        # tiennent pas dans le cache KV (795 000 jetons) : le serveur evincait puis recalculait des contextes
        # entiers (88 a 93 % de tout le pre-remplissage). Le rapport reel / estime est appris a chaque appel.
        self.jetons_reels = jetons_reels
        self.ordo = ordo                  # v4.13 : « classes » (classes + bloques) ou « gain » (gain attendu par appel)
        self.bibliotheque = bibliotheque  # v4.14 : lecons partagees entre les jeux de la session (bibliotheque.py)
        self.reset_niveau = reset_niveau  # v4.22 : manuel puis epoque neuve a chaque niveau franchi
        self.sans_action = 0              # v4.25 : appels de suite sans action reelle (rappel non bloquant a 2)
        # v4.28 (H1) : ce que l'etape suivante, repartie de zero, doit savoir de la precedente
        self.rapports_recents = []        # sorties d'outil (les 6 dernieres)
        self.derniere_pensee, self.dernier_code, self.n_etapes_neuves = "", "", 0
        self.seuils_relance, self.relances = {}, 0          # v4.30 (H6) : prochain seuil d'appels par niveau
        # v4.32 (H8) : la consigne de l'etape en cours (relance, manuel...), les conclusions d'etape du modele, la
        # taille du dernier contexte reconstruit
        self.texte_etape, self.conclusions, self._taille_fenetre = "", [], 12000.0
        self.lecons_vues = []
        self._niveau_lecons = None
        self.k_jetons = K_JETONS_A_PRIORI if jetons_reels else 1.0
        # v4.10 : image du plateau AGRANDIE (a 4, un jeton visuel du modele couvre ~8x8 cases : il ne voit pas les
        # cases une a une) ; image des DIFFERENCES (cases inchangees estompees) ; seuils d'epoque reglables (avec un
        # grand contexte, la compaction devient rare) ; plans proposes par le code
        self.agrandi, self.image_diff = int(agrandi), bool(image_diff)
        self.seuil_ranger, self.seuil_couper = float(ranger), float(couper)
        self.avec_propositions = bool(propositions)
        self._grille_precedente = None
        self.n_epoques, self.range_demande = 0, False
        self.debut = time.time()
        self.forcees = 0
        self.images = images
        self.noms = noms                  # v4.1 : noms parlants (le REPL doit avoir FREUD_NOMS_PARLANTS=1)
        self.pensee = pensee              # v4.1 : 0 rien, 1 l'etape en cours, 2 tout l'historique
        self.contexte_max = contexte_max
        self.sortie_max = sortie_max
        self.facteur = 1.0                # retreci si le serveur refuse un contexte trop long
        self.appels_modele = 0
        self.muets = 0

    # ------------------------------------------------------------- ce que lit le modele
    def _statut(self):
        if not self.noms:
            return super()._statut()
        dispo = [GameAction.from_id(int(v)).name for v in (self.frame.available_actions or [])]
        noms = [NOMS.get(a, a) for a in dispo if a != "RESET"]
        win = getattr(self.frame, "win_levels", None)
        if os.environ.get("FREUD_BUDGET_JEU", "0") == "1":
            # v4.34 : plus de « budget 3000 » (notre plafond technique, lu comme « plenty » par le modele) ; le vrai
            # budget, celui de la barre du jeu, suit la ligne de statut quand le code l'a appris
            statut = ("STATUS: level %d%s | real actions spent: %d on this level, %d in total | state %s | available: %s"
                      % (self.niveau + 1, (" of %d" % win) if win else "", self.compte_niveau, self.actions,
                         self.frame.state.name, ", ".join(noms)))
            if os.environ.get("FREUD_HORLOGE", "0") == "1":
                statut += (chr(10) + "CALLS: %d on this level, %d in this game (a solved level takes about 14 in the "
                           "median; the number of calls is the real budget)" % (
                               (self._appels_au_niveau() + 1) if getattr(self, "_appels_niveau", (None,))[0] == self.niveau
                               else 0, self.appels_modele))
            budget = getattr(self, "budget_jeu", "") or ""
            return statut + ((chr(10) + budget) if budget else "")
        return ("STATUS: level %d%s | real actions spent: %d on this level, %d in total (budget %d) | state %s | "
                "available: %s" % (self.niveau + 1, (" of %d" % win) if win else "", self.compte_niveau, self.actions,
                                   self.actions_max, self.frame.state.name, ", ".join(noms)))

    def _lecons(self):
        """v4.14 : au debut d'un jeu et de chaque niveau, les lecons d'autres jeux pas encore montrees (vide sinon)."""
        if not self.bibliotheque or self._niveau_lecons == self.niveau:
            return ""
        self._niveau_lecons = self.niveau
        from .bibliotheque import extrait
        lecons = extrait(self.jeu, self.lecons_vues)
        if not lecons:
            return ""
        self.lecons_vues += lecons
        return ("LESSONS FROM OTHER GAMES IN THIS SESSION (hypotheses that solved levels elsewhere; they may not apply "
                "here - test before relying on them):" + chr(10) + chr(10).join("- " + l for l in lecons))

    def _depose_lecon(self):
        """v4.14 : la lecon generale que le modele a ecrite dans notes['lesson'] rejoint la bibliotheque."""
        if not self.bibliotheque:
            return
        try:
            lecon = (json.loads(self.notes or "{}") or {}).get("lesson")
        except (ValueError, AttributeError):
            lecon = None
        if lecon and self.niveau >= 1:
            from .bibliotheque import depose
            depose(self.jeu, self.niveau, lecon if isinstance(lecon, str) else json.dumps(lecon))

    def _agir_k(self):
        """v4.34 : apres combien d'appels de suite sans action un appel python qui ne joue rien est refuse (0 : jamais)."""
        try:
            return max(0, int(os.environ.get("FREUD_AGIR", "0") or 0))
        except ValueError:
            return 0

    def _fenetre_k(self):
        """v4.32 (H8) : nombre d'appels gardes dans la fenetre glissante (0 = conversation en epoques)."""
        try:
            return max(0, int(os.environ.get("FREUD_FENETRE", "0") or 0))
        except ValueError:
            return 0

    def _registres_en_plus(self):
        """v4.32 (H8) : ce que la conversation portait et que la fenetre ne porte plus : les notes du modele et ses
        conclusions d'etape (les 6 dernieres du niveau ; sinon les 2 dernieres du niveau precedent)."""
        lignes = []
        try:
            notes = json.loads(self.notes or "{}")
        except ValueError:
            notes = {}
        if notes:
            lignes.append("YOUR NOTES: " + json.dumps(notes, ensure_ascii=False)[:3500])
        else:
            lignes.append("YOUR NOTES: (empty)")
        ici = [t for n, t in self.conclusions if n == self.niveau][-6:]
        if ici:
            lignes.append("YOUR STEP CONCLUSIONS ON THIS LEVEL (oldest first):")
            lignes += ["- " + t for t in ici]
        else:
            avant = [t for n, t in self.conclusions if n == self.niveau - 1][-2:]
            if avant:
                lignes.append("YOUR LAST CONCLUSIONS ON THE PREVIOUS LEVEL:")
                lignes += ["- " + t for t in avant]
        return chr(10).join(lignes)

    def _message_etape(self, texte_en_plus="", registres=False):
        if self._fenetre_k() and not registres:
            # v4.32 (H8) : en fenetre, le message d'etape n'est jamais montre tel quel (le code reconstruit les
            # registres a chaque appel) : on garde seulement la consigne de l'etape, sans consommer l'avatar, la
            # mort ou les nouveautes, que les registres montreront
            self.texte_etape = texte_en_plus or ""
            return {"role": "user", "content": texte_en_plus or "(new step)"}
        g = grille_de(self.frame)
        lecons = self._lecons()
        texte_en_plus = (texte_en_plus + chr(10) + lecons) if (texte_en_plus and lecons) else (texte_en_plus or lecons)
        txt = self._statut() + (chr(10) + texte_en_plus if texte_en_plus else "")
        if os.environ.get("FREUD_BANNIERE", "0") == "1" and self.niveau > getattr(self, "_niveau_banniere", 0):
            self._niveau_banniere = self.niveau                         # v4.40 : une fois par niveau neuf
            txt = BANNIERE % (self.niveau + 1, self.niveau) + chr(10) + txt
        if self.noms and self.avec_registre:
            # v4.3 : le registre des effets, tenu par le code, contre l'oubli (le contexte glisse, le modele
            # recommencait des gestes deja essayes)
            reg = getattr(self, "registre", "") or ""
            prec = getattr(self, "registre_prec", "") or ""
            if reg:
                txt += chr(10) + "EFFECTS OF YOUR ACTIONS ON THIS LEVEL (most recent first):" + chr(10) + reg[:1800]
            if prec and self.niveau > 0:
                txt += chr(10) + "ON THE PREVIOUS LEVEL:" + chr(10) + prec[:900]
        analyse = getattr(self, "analyse", "") or ""
        if analyse:
            txt += chr(10) + analyse[:1800]                         # v4.31 (H7b) : la comptabilite des raisonneurs
        carnet = getattr(self, "carnet_resume", "") or ""
        if carnet:
            txt += chr(10) + carnet[:2200]
        fonctions = getattr(self, "fonctions", None) or []
        if fonctions:
            # v4.21 : les fonctions que LE MODELE a ecrites, annoncees a chaque etape (donc aussi dans une epoque neuve)
            lignes = ["  %s%s%s" % (f["nom"], f["sig"], (" - " + f["doc"]) if f.get("doc") else "")
                      for f in fonctions[:10]]
            txt += (chr(10) + "YOUR FUNCTIONS (you defined them in earlier calls; they are still callable. Their "
                    "presence does not mean they are correct: revise them if new evidence contradicts them):"
                    + chr(10) + chr(10).join(lignes))
        if registres:
            txt += chr(10) + self._registres_en_plus()               # v4.32 (H8)
        nouveau = getattr(self, "nouveau", "") or ""
        if nouveau and registres:
            # v4.32 (H8) : en fenetre, montre tant que dure le niveau ou il est apparu
            vu = getattr(self, "_nouveau_vu", None)
            if vu is None or vu[1] != nouveau:
                self._nouveau_vu = (self.niveau, nouveau)
            elif vu[0] != self.niveau:
                self.nouveau = nouveau = ""
        if nouveau:
            # v4.29 (H3) : montre une fois, au debut du niveau neuf
            txt += chr(10) + nouveau[:900]
            if not registres:
                self.nouveau = ""
        surprise = getattr(self, "surprise", "") or ""
        if surprise:
            txt += chr(10) + surprise[:900]                         # v4.29 (H4)
        monde = getattr(self, "monde", "") or ""
        if self.noms and monde and self.avec_monde:
            # v4.5 : ce que le CODE a appris de l'avatar, pousse a chaque etape (le modele n'a rien a demander)
            txt += chr(10) + monde[:700]
        props = getattr(self, "propositions", "") or ""
        if self.noms and self.avec_propositions and props:
            txt += (chr(10) + "PLANS READY (computed by the code from the learned avatar model; call one with goto, "
                    "or ignore them):" + chr(10) + props)
        if self.images:
            contenu = [{"type": "text", "text": txt},
                       {"type": "image_url", "image_url": {"url": url_png(g, self.agrandi)}}]
            avant = self._grille_precedente
            if self.image_diff and avant is not None and avant.shape == g.shape and (avant != g).any():
                contenu.append({"type": "text", "text": "SECOND IMAGE: what changed since the previous step (unchanged "
                                                        "cells faded)."})
                contenu.append({"type": "image_url", "image_url": {"url": url_png_diff(avant, g, self.agrandi)}})
            mort = getattr(self, "mort", None)
            if os.environ.get("FREUD_IMAGE_MORT", "0") == "1" and mort is not None:
                # v4.27 : la derniere position AVANT le geste fatal, puis ce que ce geste a change (le plateau courant,
                # lui, est deja celui d'apres le RESET automatique : la mort n'y est plus visible)
                geste = {"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT", "ACTION5": "SPACE",
                         "ACTION6": "CLICK", "ACTION7": "UNDO"}.get(mort["geste"], mort["geste"]) if self.noms \
                    else mort["geste"]
                if mort["geste"] == "ACTION6":
                    geste += "(row %s, col %s)" % (mort["y"], mort["x"])
                contenu.append({"type": "text", "text": "GAME OVER since the previous step: the board was reset. "
                                "IMAGE: the last position just BEFORE the fatal action %s; then what that action changed "
                                "(unchanged cells faded). Find what killed you before trying again." % geste})
                contenu.append({"type": "image_url", "image_url": {"url": url_png(mort["avant"], self.agrandi)}})
                if mort["mort"] is not None and mort["mort"].shape == mort["avant"].shape:
                    contenu.append({"type": "image_url",
                                    "image_url": {"url": url_png_diff(mort["avant"], mort["mort"], self.agrandi)}})
                self.mort = None
            self._grille_precedente = g.copy()
            if os.environ.get("FREUD_PIED", "0") == "1":
                contenu.append({"type": "text", "text": PIED})              # v4.41 : lu en dernier
            return {"role": "user", "content": contenu}
        # v4.9 : un modele sans vision (gpt-oss) recoit le plateau en texte compact a la place de l'image
        return {"role": "user", "content": txt + chr(10) + texte_plateau(g)
                + ((chr(10) + PIED) if os.environ.get("FREUD_PIED", "0") == "1" else "")}

    def _contexte(self):
        """Consigne + premier message + le plus recent qui tient dans le budget de jetons ; une seule image (la
        plus recente) ; la reflexion selon self.pensee. Rend (messages, jetons estimes).
        En EPOQUES (v4.7) : la conversation telle quelle, sans rien retirer ni deplacer (le prefixe ne change
        jamais au sein d'une epoque) ; c'est _peut_etre_compacter() qui garde la taille sous la fenetre.
        En FENETRE (v4.32, H8) : la consigne, les registres reconstruits maintenant, les K derniers appels."""
        k = self._fenetre_k()
        if k:
            return self._contexte_fenetre(k)
        if self.epoques:
            out = []
            for m in self.messages:
                m = dict(m)
                p = m.pop("reasoning_content", None)
                m.pop("reasoning", None)
                if p:
                    m["reasoning_content"] = p
                    m["reasoning"] = p
                out.append(m)
            return out, sum(_jetons(m) for m in out)
        budget = self.facteur * (self.contexte_max - SORTIE_MIN - MARGE_JETONS) / self.k_jetons
        tete, queue_ = self.messages[:2], self.messages[2:]
        derniere_q = max([i for i, m in enumerate(queue_) if m["role"] == "user"] or [-1])
        assist_etape = [i for i, m in enumerate(queue_) if m["role"] == "assistant" and i > derniere_q]
        pensees_ok = set(assist_etape[-PENSEES_GARDEES:]) if self.pensee == 1 else set()
        image_ok = max([i for i, m in enumerate(queue_) if isinstance(m.get("content"), list)] or [-1])

        def prepare(i, m):
            m = dict(m)
            if isinstance(m.get("content"), list) and i != image_ok:
                m["content"] = _texte(m)
            p = m.pop("reasoning_content", None)
            m.pop("reasoning", None)
            if p and (self.pensee == 2 or i in pensees_ok):
                m["reasoning_content"] = p
                m["reasoning"] = p
            return m

        if len(tete) > 1 and image_ok >= 0 and isinstance(tete[1].get("content"), list):
            tete = [tete[0], dict(tete[1], content=_texte(tete[1]))]      # une image plus recente existe
        total = sum(_jetons(m) for m in tete)
        garde = []
        for i in range(len(queue_) - 1, -1, -1):
            m = prepare(i, queue_[i])
            n = _jetons(m)
            if total + n > budget and garde:
                break
            garde.append(m)
            total += n
        garde.reverse()
        while garde and garde[0]["role"] == "tool":       # jamais une reponse d'outil orpheline en tete
            total -= _jetons(garde.pop(0))
        return tete + garde, total

    def _contexte_fenetre(self, k):
        """v4.32 (H8) : [consigne, registres composes par le code maintenant (plateau courant), K derniers appels].
        Un appel = un message assistant avec appel d'outil et toutes ses reponses ; les conclusions d'etape (reponses
        sans appel) vont dans les registres, les messages d'etape ne sont plus montres."""
        blocs, cur = [], None
        for m in self.messages[1:]:
            if m["role"] == "assistant" and m.get("tool_calls"):
                cur = [m]
                blocs.append(cur)
            elif m["role"] == "tool" and cur is not None:
                cur.append(m)
            else:
                cur = None
        blocs = [b for b in blocs if len(b) == 1 + len(b[0]["tool_calls"])]   # jamais un appel sans sa reponse

        def prepare(m):
            m = dict(m)
            p = m.pop("reasoning_content", None)
            m.pop("reasoning", None)
            if p and self.pensee:
                p = p[-FENETRE_PENSEE:]
                m["reasoning_content"] = p
                m["reasoning"] = p
            if isinstance(m.get("content"), list):
                m["content"] = _texte(m)
            return m

        garde, total = [], 0.0
        for b in reversed(blocs[-k:]):
            bb = [prepare(m) for m in b]
            n = sum(_jetons(m) for m in bb)
            if garde and total + n > FENETRE_JETONS / self.k_jetons:
                break
            garde.insert(0, bb)
            total += n
        # la relance (H6) et le manuel (v4.22) annoncent une compaction qui n'a pas lieu en fenetre
        texte = (self.texte_etape
                 .replace("Right after your next python call the conversation will be compacted and continue from "
                          "your notes: then test", "Then test")
                 .replace("Right after your next python call the conversation will be compacted: the next levels "
                          "start from this manual and your functions.", "The next levels will show you this manual "
                          "(in your notes) and your functions."))
        out = [{"role": "system", "content": self._consigne()}, self._message_etape(texte, registres=True)]
        out += [m for bb in garde for m in bb]
        n = sum(_jetons(m) for m in out)
        self._taille_fenetre = n
        return out, n

    def _appelle(self):
        """Un appel au modele, avec la taille de reponse adaptee a la place restante ; replis : sans image si le
        modele n'en prend pas ; contexte retreci si le serveur le juge trop long."""
        self.appels_modele += 1
        prec = getattr(self, "_appels_niveau", (None, 0))
        self._appels_niveau = (self.niveau, (prec[1] + 1) if prec[0] == self.niveau else 0)
        if prec[0] is not None and prec[0] < self.niveau:
            self._vitesses = getattr(self, "_vitesses", []) + [prec[1] + 1]     # v4.43 : appels du niveau franchi
        if self.priorite and hasattr(self.raisonneur, "extra"):
            self.raisonneur.extra["priority"] = self._priorite()
        if hasattr(self.raisonneur, "echeance_s"):        # un appel ne deborde jamais l'echeance du jeu de plus d'1 min
            self._echeance_base = getattr(self, "_echeance_base", None) or self.raisonneur.echeance_s
            self.raisonneur.echeance_s = max(30.0, min(self._echeance_base, self.echeance_jeu - time.time() + 60.0))
        for essai in range(3):
            ctx, n_brut = self._contexte()
            if JOURNAL_CONTEXTE and essai == 0 and getattr(self, "_instantane", None) != self.niveau:
                self._instantane = self.niveau
                self._note(contexte=_sans_images(ctx), niveau=self.niveau, appel=self.appels_modele)
            n = n_brut * self.k_jetons
            sortie = int(max(SORTIE_MIN, min(self.sortie_max, self.contexte_max - n - MARGE_JETONS)))
            if self.plafond:
                # les deux premiers appels d'un niveau decouvrent le plateau : trois fois le plafond ; ensuite, la
                # routine (relire un rapport, jouer un coup) n'a pas besoin de 10 000 jetons de reflexion
                niveau_neuf = getattr(self, "_appels_niveau", (None, 0))
                n_niv = niveau_neuf[1] if niveau_neuf[0] == self.niveau else 0
                sortie = min(sortie, int(self.plafond) * (3 if n_niv < 2 else 1))
            t0 = time.time()
            outil = [self._outil()] + ([OUTIL_JOUER] if (self._agir_k() and _jouer()) else [])  # v4.34 : `play`
            r = self.raisonneur.message(ctx, outils=outil, max_jetons=sortie)
            if r is not None:
                self.muets = 0
                if (((self.plafond and r.get("fin") == "length") or r.get("fin") == "boucle") and not r.get("appels")
                        and hasattr(self.raisonneur, "message")):
                    coupee = (r.get("raisonnement") or r.get("texte") or "")[-2500:]
                    boucle_ = r.get("fin") == "boucle"
                    if boucle_:
                        self.boucles = getattr(self, "boucles", 0) + 1
                    ctx2 = ctx + [{"role": "assistant", "content": ("(my reasoning so far, cut: it was looping) " if boucle_
                                                                    else "(my reasoning so far, cut by the time limit) ")
                                   + coupee},
                                  {"role": "user", "content": FORCE_BOUCLE if boucle_ else FORCE}]
                    try:
                        r2 = self.raisonneur.message(ctx2, outils=outil, max_jetons=1500, sans_reflexion=True)
                    except TypeError:
                        r2 = None
                    if r2 is not None and r2.get("appels"):
                        self.forcees += 1
                        r2["raisonnement"] = (r.get("raisonnement") or "") + chr(10) + "[cut by the limit; forced answer]"
                        r2["force"] = True
                        r = r2
                r["jetons_estimes"], r["sortie_permise"], r["duree_s"] = int(n), sortie, round(time.time() - t0, 1)
                r["jetons_bruts"] = int(n_brut)
                return r
            err = (getattr(self.raisonneur, "derniere_erreur", "") or "").lower()
            if self.images and "image" in err:
                self.images = False                               # le modele ne prend pas d'images : texte seul
            elif "context" in err or "too long" in err or "maximum" in err:
                self.facteur *= 0.75                              # notre estimation des jetons etait trop optimiste
            elif self.pensee and "reasoning" in err:
                self.pensee = 0                                   # le serveur refuse la reflexion renvoyee
            else:
                break
        self.muets += 1
        return None

    # ------------------------------------------------------------- la partie
    def _prefixe_banc(self, banc):
        """v4.36 : le banc differentiel ; rejoue les gestes du prefixe (sans le modele), reprend notes et fonctions."""
        for g in banc.get("prefixe") or []:
            a = GameAction[g[0]]
            f = (self.env.step(a, data={"x": int(g[1]), "y": int(g[2])}) if a is GameAction.ACTION6 else self.env.step(a))
            if f is not None:
                self.frame = f
        self.notes = banc.get("notes") or "{}"
        self.fonctions_src = banc.get("fonctions_src") or {}
        self.banc_cible = int(banc["cible"])
        self._note(banc=self.jeu, cible=self.banc_cible, prefixe=len(banc.get("prefixe") or []),
                   niveau=int(self.frame.levels_completed or 0))

    def joue(self):
        self.frame = self.env.reset()
        banc = _banc_pour(self.jeu)
        self.banc_cible = None
        if banc:
            self._prefixe_banc(banc)
        self.niveau = self.frame.levels_completed or 0
        self._demarre_repl()
        self.messages = [{"role": "system", "content": self._consigne()},
                         self._message_etape(BANC_DEBUT % (self.niveau + 1) if banc else
                                             "A new game starts. Begin by inspecting the board with segmentation().")]
        if banc and banc.get("contexte"):
            # banc D v2 : la conversation du premier appel de ce niveau dans l'essai source ; la consigne est celle du
            # bras teste ; le dernier message (le plateau) est refait sur le plateau rejoue, avec ses vraies images
            msgs = [dict(m) for m in banc["contexte"]]
            if msgs and msgs[0].get("role") == "system":
                msgs[0] = {"role": "system", "content": self._consigne()}
            if msgs and msgs[-1].get("role") == "user":
                msgs = msgs[:-1]
            self.messages = msgs + [self._message_etape("(the board after your last actions)")]
            self._instantane = self.niveau
        if JOURNAL_CODE_MAX > 3000:
            self._note(notes_debut=self.notes, niveau=self.niveau)
        etapes = 0
        self.dernier_check = 0
        try:
            while not self.fini:
                if self.banc_cible is not None and self.niveau > self.banc_cible:
                    self.raison_fin = "banc : niveau franchi"; break
                if self.actions >= self.actions_max:
                    self.raison_fin = "budget d'actions"; break
                if self.appels_modele >= self.tours_max:
                    self.raison_fin = "budget d'appels"; break
                if time.time() > self.echeance_jeu:
                    self.raison_fin = "echeance"; break
                if self.muets >= 3:
                    self.raison_fin = "raisonneur muet"; break
                etapes += 1
                niveau_etape = self.niveau
                sans_etat = os.environ.get("FREUD_SANS_ETAT", "0") == "1"      # v4.28 (H1)
                sans_action_etape = 0
                # v4.8 : une PLACE de calcul pour toute l'etape (ordonnanceur partage entre les jeux ;
                # sans effet si FREUD_PLACES vaut 0) : le contexte du jeu reste chaud dans le cache du serveur
                ordo = ordonnanceur()
                with (ordo.place(self._cle_ordo(), self.dernier_service, poids=int(self._taille()) + MARGE_ETAPE)
                      if ordo else _sans_place()):
                    self.dernier_service = time.time()
                    if time.time() > self.echeance_jeu:
                        self.raison_fin = "echeance"
                        break
                    for _ in range(APPELS_PAR_ETAPE_SANS_ETAT if sans_etat else APPELS_PAR_ETAPE):
                        if self.appels_modele >= self.tours_max:
                            break                                   # v4.36 : le plafond d'appels tient a l'appel pres
                        if self.epoques and self._taille() > self.seuil_couper * self._fenetre():
                            if not (self._elague_k() and self._elaguer() <= self.seuil_couper * self._fenetre()):
                                self._compacter()                   # garde-fou dur : jamais au-dela de la fenetre
                        r = self._appelle()
                        if r is None:
                            time.sleep(10)
                            break
                        appels = r["appels"]
                        actions_reponse = self.actions
                        if r.get("raisonnement") or r.get("texte"):
                            self.derniere_pensee = (r.get("raisonnement") or r.get("texte") or "")[-1500:]
                        msg = {"role": "assistant", "content": r["texte"] or ""}
                        if appels:
                            msg["tool_calls"] = appels
                        if r.get("raisonnement"):
                            msg["reasoning_content"] = r["raisonnement"]
                        self.messages.append(msg)
                        u = r.get("usage") or {}
                        if self.jetons_reels and u.get("prompt_tokens") and r.get("jetons_bruts"):
                            k_obs = float(u["prompt_tokens"]) / max(1.0, float(r["jetons_bruts"]))
                            self.k_jetons = min(2.0, max(0.8, 0.5 * self.k_jetons + 0.5 * k_obs))
                        self._note(etape=etapes, niveau=self.niveau, actions=self.actions, texte=(r["texte"] or "")[:2000],
                                   raisonnement=(r["raisonnement"] or "")[:3000],
                                   appels=[a.get("function", {}).get("arguments", "")[:JOURNAL_CODE_MAX] for a in appels], fin=r["fin"],
                                   jetons_entree=u.get("prompt_tokens"), jetons_sortie=u.get("completion_tokens"),
                                   jetons_estimes=r.get("jetons_estimes"), sortie_permise=r.get("sortie_permise"),
                                   jetons_repris=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                   duree_s=r.get("duree_s"),
                                   surprise=(getattr(self, "surprise", "") or "")[:160] or None)   # v4.29 (H4)
                        if not appels:
                            if (r.get("texte") or "").strip():
                                # v4.32 (H8) : la conclusion d'etape du modele, gardee pour les registres
                                self.conclusions = (self.conclusions
                                                    + [(self.niveau, " ".join(r["texte"].split())[:400])])[-40:]
                            break                                     # fin d'etape : le modele a conclu
                        agir = self._agir_k()
                        for a in appels:
                            nom_outil = (a.get("function") or {}).get("name", "python")
                            if nom_outil == "play" and agir and _jouer():
                                code = _code_jouer((a.get("function") or {}).get("arguments"))   # v4.34
                            else:
                                try:
                                    code = json.loads(a["function"]["arguments"]).get("code", "")
                                except (ValueError, KeyError, TypeError, AttributeError):
                                    code = ""
                            if not code:
                                sortie = ("ERROR: the play tool needs {\"actions\": [\"UP\", \"CLICK 12 30\", ...]}"
                                          if nom_outil == "play" else
                                          "ERROR: the python tool needs a JSON argument {\"code\": \"...\"}")
                            elif (agir and self.sans_action >= agir and nom_outil != "play" and not _JOUE.search(code)
                                  and not (os.environ.get("FREUD_ORCHESTRE", "0") == "1" and _MODELE_JEU.search(code))):
                                # v5.2 : sous le chef d'orchestre, ecrire ou corriger le modele du jeu n'est jamais
                                # refuse (il ne joue pas, mais c'est le travail demande)
                                # v4.34 : paralysie -> refuse, sans executer ; le compte continue jusqu'a une action
                                sortie = (AGIR_REFUS if _jouer() else AGIR_REFUS_PYTHON) % self.sans_action
                                self.sans_action += 1
                                self.refus_agir = getattr(self, "refus_agir", 0) + 1
                            else:
                                niveau_avant = self.niveau
                                actions_avant = self.actions
                                s, err, n = self._execute(code)
                                self.dernier_code = code
                                sortie = (s or "(no output)") + ((chr(10) + "ERROR: " + err) if err else "")
                                self._depose_lecon()
                                # v4.25 : compte des appels de suite sans action ; rappel non bloquant a 2 (le
                                # compte repart a zero a chaque niveau franchi : regarder le nouveau plateau est voulu)
                                if self.actions > actions_avant or self.niveau > niveau_avant:
                                    self.sans_action = 0
                                else:
                                    if not (err and os.environ.get("FREUD_AGIR_ERREURS", "1") == "0"):
                                        # v4.36 (relecture n° 8) : avec FREUD_AGIR_ERREURS=0, un appel en erreur ne
                                        # compte pas dans la paralysie (64 des 155 refus de l74 suivaient une erreur)
                                        self.sans_action += 1
                                    sans_action_etape += 1
                                    if (agir and self.sans_action >= agir
                                            and os.environ.get("FREUD_AGIR_AVERTIR", "0") == "1"):
                                        # v4.40 : le code a tourne ; le prochain appel sans action sera refuse
                                        sortie += chr(10) + AGIR_AVERTIT % (self.sans_action,
                                                                            ", or the play tool" if _jouer() else "")
                                    if os.environ.get("FREUD_UN_APPEL", "0") == "1" and self.sans_action >= 2:
                                        sortie += chr(10) + UN_APPEL_RAPPEL % self.sans_action
                                    elif sans_etat and sans_action_etape >= 3:
                                        sortie += chr(10) + SANS_ETAT_RAPPEL % sans_action_etape
                                if self.niveau > niveau_avant and JOURNAL_CODE_MAX > 3000:
                                    # v4.36 : l'etat du REPL au debut de chaque niveau, pour des rejeux exacts (banc D)
                                    self._note(notes_niveau=self.notes, fonctions_src=getattr(self, "fonctions_src", {}),
                                               niveau=self.niveau)
                                if self.niveau > niveau_avant and os.environ.get("FREUD_DEBRIEF", "0") == "1":
                                    # v4.42 : la consigne est le DEBRIEF du REPL (ecrire solve_level), pas des notes
                                    sortie += chr(10) + "*** LEVEL COMPLETED: stop acting; do the DEBRIEF above first. ***"
                                elif self.niveau > niveau_avant:
                                    sortie += chr(10) + "*** LEVEL COMPLETED: stop acting, record what worked in notes. ***"
                                    if self.bibliotheque:
                                        sortie += (" Also write ONE general lesson for OTHER puzzle games in "
                                                   "notes['lesson'] (a rule or a method that solved this level, "
                                                   "no coordinates).")
                            if len(sortie) > SORTIE_OUTIL_MAX:
                                sortie = sortie[:SORTIE_OUTIL_MAX // 2] + chr(10) + "...[cut]..." + chr(10) + sortie[-SORTIE_OUTIL_MAX // 2:]
                            self.messages.append({"role": "tool", "tool_call_id": a.get("id", ""), "content": sortie})
                            self.rapports_recents = (self.rapports_recents + [sortie])[-6:]
                            gestes, self.gestes_appel = getattr(self, "gestes_appel", []), []
                            self._note(etape=etapes, sortie=sortie[:3000], gestes=gestes or None)
                        if self._fenetre_k() and len(self.messages) > FENETRE_MESSAGES:
                            # v4.32 (H8) : la memoire de la conversation reste bornee (la fenetre n'en lit que la fin)
                            self.messages = self.messages[:1] + self.messages[-(FENETRE_MESSAGES - 1):]
                        if self.fini or self.actions >= self.actions_max or self.niveau > niveau_etape:
                            break
                        if sans_etat and self.actions > actions_reponse:
                            break                                     # v4.28 (H1) : des actions jouees = fin d'etape
                        if (os.environ.get("FREUD_TOUR_FERME", "0") == "1" and self.actions > actions_reponse
                                and not self.fini):
                            # v4.35 : le tour se ferme a la premiere action (relecture n° 7, Argon et Sonnet) : le
                            # plateau frais (image, et image de difference si FREUD_IMAGE_DIFF), le statut et le
                            # budget sont redonnes tout de suite, dans la meme place de calcul ; avant, une etape de
                            # 14 appels gardait la meme image (cn04 : 15 actions sans image fraiche)
                            self.messages.append(self._message_etape("(the board after your last actions)"))
                            self.tours_fermes = getattr(self, "tours_fermes", 0) + 1
                        seuil_audit = int(os.environ.get("FREUD_AUDIT_APPELS", "24") or 24)     # v4.41 : reglable
                        if (os.environ.get("FREUD_HORLOGE", "0") == "1" and self._appels_au_niveau() >= seuil_audit
                                and getattr(self, "_audit_niveau", None) != self.niveau and not self.fini):
                            self._audit_niveau = self.niveau            # v4.39 (B6) : un audit par niveau, a 25 appels
                            self.messages.append({"role": "user", "content": AUDIT.replace(
                                "(25 calls on this level", "(%d calls on this level" % (seuil_audit + 1))})
                            self.audits = getattr(self, "audits", 0) + 1
                if sans_etat and not self.fini:
                    # v4.28 (H1) : l'etape suivante repart d'un contexte neuf, compose par le code
                    self._etape_neuve(SANS_ETAT_NIVEAU % self.niveau if self.niveau > niveau_etape else "")
                    continue
                relance = int(os.environ.get("FREUD_RELANCE", "0") or 0)
                if (relance > 0 and self.epoques and not self.fini and self.niveau == niveau_etape
                        and not self.range_demande):
                    # v4.30 (H6) : enlise sur ce niveau -> inventaire dans les notes, puis epoque neuve (la meme
                    # mecanique que le rangement des notes : compaction a la fin de l'etape qui vient)
                    seuil = self.seuils_relance.get(self.niveau, relance)
                    if self._appels_au_niveau() >= seuil:
                        self.seuils_relance[self.niveau] = seuil + RELANCE_PERIODE
                        self.range_demande = True
                        self.relances += 1
                        self.messages.append(self._message_etape(RELANCE % self._appels_au_niveau()))
                        self._note(relance=self._appels_au_niveau(), niveau=self.niveau)
                        continue
                if (self.reset_niveau and self.epoques and self.niveau > niveau_etape and not self.fini
                        and not self.range_demande):
                    # v4.22 : manuel au prochain appel, compaction a la fin de l'etape qui vient (meme mecanique
                    # que le rangement des notes avant une compaction)
                    self.range_demande = True
                    self.messages.append(self._message_etape(MANUEL))
                    self._note(manuel_demande=self.niveau)
                    continue
                if self._peut_etre_compacter(fin_etape=True):
                    continue                                    # le modele range ses notes a l'etape qui vient
                if self.messages[-1]["role"] != "user":
                    self.messages.append(self._message_etape())
        finally:
            self.repl.tue()
        if self.raison_fin is None:
            self.raison_fin = "fin"
        self._note(bilan=dict(raison_fin=self.raison_fin, appels=self.appels_modele, niveau=self.niveau,
                              epoques=self.n_epoques, elagages=getattr(self, "n_elagages", 0),
                              boucles=getattr(self, "boucles", 0), replis_flux=getattr(self.raisonneur, "replis_flux", 0),
                              audits=getattr(self, "audits", 0), refus_agir=getattr(self, "refus_agir", 0),
                              forcees=self.forcees))
        return dict(actions_par_niveau=self.par_niveau, actions=self.actions, niveau=self.niveau, tours=self.appels_modele,
                    raison_fin=self.raison_fin, stats=dict(getattr(self, "stats_repl", None) or {}, forcees=self.forcees,
                                                           epoques=self.n_epoques, relances=self.relances,
                                                           tours_fermes=getattr(self, "tours_fermes", 0),
                                                           refus_agir=getattr(self, "refus_agir", 0),
                                                           # v4.38-v4.39 : les nouveaux mecanismes, comptes
                                                           elagages=getattr(self, "n_elagages", 0),
                                                           boucles=getattr(self, "boucles", 0),
                                                           replis_flux=getattr(self.raisonneur, "replis_flux", 0),
                                                           audits=getattr(self, "audits", 0)))

    # ------------------------------------------------------------- epoques (v4.7)
    def _taille(self):
        if self._fenetre_k():
            return self.k_jetons * self._taille_fenetre                # v4.32 (H8) : le dernier contexte reconstruit
        return self.k_jetons * sum(_jetons(m) for m in self.messages)

    def _fenetre(self):
        return self.facteur * (self.contexte_max - SORTIE_MIN - MARGE_JETONS)

    def _peut_etre_compacter(self, fin_etape=False):
        """Au-dela de EPOQUE_RANGER de la fenetre, en fin d'etape : demander au modele de ranger ses notes (une fois
        par epoque). Au-dela de EPOQUE_COUPER, ou une etape apres le rangement : compacter. Rend True si une
        demande de rangement vient d'etre ajoutee (l'etape suivante la traitera)."""
        if not self.epoques:
            return False
        if self._fenetre_k():
            # v4.32 (H8) : rien a compacter ; une demande (relance, manuel) vaut pour une etape
            if fin_etape:
                self.range_demande = False
            return False
        t, w = self._taille(), self._fenetre()
        if (self._elague_k() and t > self.seuil_ranger * w
                and t > getattr(self, "_elague_apres", 0) + 0.15 * w):
            t = self._elaguer()                     # v4.38 : elaguer d'abord ; resumer seulement si ca ne suffit pas
        if t > self.seuil_couper * w or (self.range_demande and fin_etape):
            self._compacter()
            return False
        if fin_etape and t > self.seuil_ranger * w and not self.range_demande:
            self.range_demande = True
            self.messages.append({"role": "user", "content": RANGER})
            return True
        return False

    def _elague_k(self):
        """v4.38 : nombre d'appels recents dont la reflexion est gardee a l'elagage (0 : pas d'elagage)."""
        try:
            return max(0, int(os.environ.get("FREUD_ELAGUE", "0") or 0))
        except ValueError:
            return 0

    def _elaguer(self, garder_images=3):
        """v4.38 (relecture n° 9, Argon L1, Sonnet B4-B5) : au lieu de RESUMER la conversation (68 compactions dans
        l74, chacune un depart a neuf partiel), retirer ce qui pese sans porter la comprehension : la reflexion des
        appels anciens (les sorties passees du modele font 60 % de l'entree, mediane l74) et les images anciennes. Le
        code des appels, les sorties d'outil et les messages du harnais restent MOT POUR MOT. Rend la taille d'apres."""
        avant = self._taille()
        k = self._elague_k()
        idx_a = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"]
        for i in (idx_a[:-k] if k else idx_a):
            m = self.messages[i]
            if m.get("reasoning_content") or m.get("reasoning"):
                m = dict(m)
                m.pop("reasoning_content", None)
                m.pop("reasoning", None)
                self.messages[i] = m
        idx_i = [i for i, m in enumerate(self.messages) if m["role"] == "user" and isinstance(m.get("content"), list)
                 and any(p.get("type") == "image_url" for p in m["content"])]
        for i in (idx_i[:-garder_images] if garder_images else idx_i):
            m = dict(self.messages[i])
            m["content"] = [p if p.get("type") != "image_url" else {"type": "text", "text": "[old image removed]"}
                            for p in m["content"]]
            self.messages[i] = m
        apres = self._taille()
        self.n_elagages = getattr(self, "n_elagages", 0) + 1
        self._elague_apres = apres
        self._note(elagage=self.n_elagages, avant=int(avant), apres=int(apres))
        return apres

    def _compacter(self):
        """Une epoque neuve : la consigne, puis un resume compose par le CODE (statut, notes du modele, registre,
        avatar, derniers rapports, derniere reflexion) et l'image courante."""
        self.n_epoques += 1
        self.range_demande = False
        rapports = [m["content"] for m in self.messages if m["role"] == "tool"][-8:]
        pensee = ""
        for m in reversed(self.messages):
            if m["role"] == "assistant" and (m.get("reasoning_content") or m.get("content")):
                pensee = (m.get("reasoning_content") or m.get("content") or "")[-1500:]
                break
        try:
            notes = json.loads(self.notes or "{}")
        except ValueError:
            notes = {}
        manuel = notes.get("manual") if isinstance(notes, dict) else None
        if manuel:
            notes = dict(notes)
            notes.pop("manual", None)
        notes_txt = json.dumps(notes, ensure_ascii=False)[:4000]
        resume = [("CONTEXT COMPACTED (epoch %d): the earlier conversation was replaced by this summary, written by "
                   "the harness. Your python variables and notes are intact." % self.n_epoques),
                  *(["YOUR MANUAL OF THIS GAME (written by you at the last completed level): "
                     + (manuel if isinstance(manuel, str) else json.dumps(manuel, ensure_ascii=False))[:3000]]
                    if manuel else []),
                  "YOUR NOTES: " + (notes_txt if notes else "(empty)"),
                  "LAST REPORTS OF YOUR TOOL CALLS (oldest first):"]
        resume += ["- " + r[:400].replace(chr(10), " / ") for r in rapports]
        if pensee:
            resume.append("YOUR LAST REASONING (end): " + pensee.replace(chr(10), " "))
        self.messages = [{"role": "system", "content": self._consigne()},
                         self._message_etape(chr(10).join(resume))]
        self._note(compaction=self.n_epoques, notes=len(notes_txt))

    def _etape_neuve(self, texte_en_plus=""):
        """v4.28 (H1) : la conversation est REMPLACEE par la consigne et un message compose par le code : ce qui vient
        de se passer (derniers rapports, fin de la derniere reflexion, dernier programme), les notes du modele, et le
        message d'etape habituel (statut, registre des effets, carnet, fonctions, avatar, images)."""
        self.n_etapes_neuves += 1
        try:
            notes = json.loads(self.notes or "{}")
        except ValueError:
            notes = {}
        manuel = notes.get("manual") if isinstance(notes, dict) else None
        if manuel:
            notes = dict(notes)
            notes.pop("manual", None)
        notes_txt = json.dumps(notes, ensure_ascii=False)[:3500]
        resume = ["FRESH STEP %d: the conversation is not kept between steps; your python variables, functions and "
                  "notes are intact." % self.n_etapes_neuves]
        if texte_en_plus:
            resume.append(texte_en_plus)
        if manuel:
            resume.append("YOUR MANUAL OF THIS GAME: "
                          + (manuel if isinstance(manuel, str) else json.dumps(manuel, ensure_ascii=False))[:2500])
        resume.append("YOUR NOTES: " + (notes_txt if notes else "(empty: write what you learn into notes)"))
        if self.rapports_recents:
            resume.append("LAST REPORTS OF YOUR TOOL CALLS (oldest first):")
            resume += ["- " + r[:600].replace(chr(10), " / ") for r in self.rapports_recents[-4:]]
        if self.dernier_code:
            resume.append("YOUR LAST PROGRAM (end):" + chr(10) + self.dernier_code[-900:])
        if self.derniere_pensee:
            resume.append("END OF YOUR PREVIOUS REASONING: " + self.derniere_pensee[-1200:].replace(chr(10), " "))
        self.messages = [{"role": "system", "content": self._consigne()}, self._message_etape(chr(10).join(resume))]
        self._note(etape_neuve=self.n_etapes_neuves, notes=len(notes_txt))

    # ------------------------------------------------------------- repartition du calcul (v4.6)
    def _classe(self):
        """0 : au moins un niveau franchi (il a compris des mecaniques ; les niveaux suivants pesent plus) ;
        1 : jeu JEUNE, moins de APPELS_JEUNE appels au modele (v4.11 : compte en calcul recu, plus en temps
        d'horloge — en soumission un jeu peut attendre longtemps sa place sans avoir joue) ; 2 : jeu qui pietine."""
        if self.niveau >= 1:
            return 2 if self._appels_au_niveau() >= BLOQUE_APPELS else 0      # v4.13 : bloque sur son niveau
        if self.appels_modele < APPELS_JEUNE:
            return 1
        return 2

    def _priorite(self):
        """Pour le serveur (champ priority, entier ; plus petit = servi plus tot)."""
        return self._classe()

    def _appels_au_niveau(self):
        prec = getattr(self, "_appels_niveau", (None, 0))
        return prec[1] if prec[0] == self.niveau else 0

    def _cle_ordo(self):
        """Pour notre ordonnanceur (plus petit = servi d'abord).
        « classes » (v4.11, v4.13) : la classe, puis le jeu le plus avance en niveaux.
        « gain » (v4.13) : le GAIN ATTENDU d'un appel = la chance de franchir le niveau (estimee sur ce jeu, avec un
        a priori de ~2 % par appel, celui de nos essais) x le poids du prochain niveau dans le score du jeu. Un jeu
        jamais servi passe d'abord. En simulation (analyse/simule_ordonnanceur.py, 110 jeux, 12 places, 8 h) :
        +2 points sur « classes » a l'aptitude de nos jeux, +2 points (+19 %) quand les jeux sont 4 fois plus durs."""
        if self.ordo.startswith("gain"):
            # « gainN » (v4.18) : chaque jeu recoit d'abord N appels, le moins servi d'abord. Vague 2 (26 parties,
            # 12 places) : avec « gain » seul, lf52 et wa30 n'ont eu que 14 appels (une etape) et sont restes a 0,
            # alors que leur premier niveau en demandait 22 a 38 dans les essais precedents. Simulation : gain40
            # 39,0 % contre 38,6 % pour gain.
            mini = int(self.ordo[4:] or 1)
            if self.appels_modele < mini:
                return (0, self.appels_modele)
            n = getattr(self.frame, "win_levels", None) or 7
            poids = (self.niveau + 1) / (n * (n + 1) / 2.0) if self.niveau < n else 0.0
            chance = (self.niveau + 0.5) / (self.appels_modele + 25.0)
            return (1, -chance * poids)
        if self.ordo.startswith("voi"):
            # « voiN » (v4.43, relecture n° 11, GPT L9 ; analyse/ordonnanceur_banc.py) : N appels pour chacun, puis la
            # chance MESUREE de franchir au prochain appel (l71-l74, selon niveau 1 ou suivants et appels deja passes
            # sur le niveau : elle monte jusqu'a 20-30 appels puis retombe) x le poids du niveau x l'elan (les deux
            # derniers niveaux franchis en 15 appels ou moins). Simule sur nos trajectoires : +0,9 point de banc.
            mini = int(self.ordo[3:] or 40)
            if self.appels_modele < mini:
                return (0, self.appels_modele)
            n = getattr(self.frame, "win_levels", None) or 7
            poids = (self.niveau + 1) / (n * (n + 1) / 2.0) if self.niveau < n else 0.0
            c = self._appels_au_niveau()
            t = next(i for i, b in enumerate(VOI_TRANCHES[1:]) if c < b)
            chance = VOI_CHANCE[min(self.niveau, 1)][t]
            v = getattr(self, "_vitesses", [])
            elan = 1.5 if v and min(v[-2:]) <= 15 else 1.0
            return (1, -chance * poids * elan)
        return (self._classe(), -self.niveau)

    # ------------------------------------------------------------- ablations (v4.4)
    def _consigne(self):
        if not self.noms:
            return CONSIGNE
        c = CONSIGNE_41
        if os.environ.get("FREUD_OUTILS9", "0") == "1":
            # v4.38 (relecture n° 9) : la sonde groupee, le solveur sur etats abstraits, la verification, canon()
            c = c.replace("  H                this level's transitions", "  probe()          plays EACH available command once (directions, SPACE, one click per kind of object) and prints\n                   command -> effect, in ONE call (real actions, about 10); probe(orbit=True) also gives cycle\n                   lengths. Use it at the first contact with a mechanic, instead of trying commands one per call.\n  solve(start, moves, goal)   shortest path on YOUR ABSTRACT STATE (a tuple: positions, lengths, colors...):\n                   moves = {name: f(state) -> next state or None}; name moves after actions ('UP', ('CLICK', r, c))\n                   and act(path) plays the result. Describe the game with a few numbers, not the whole grid.\n  check_model(abstract, step)   checks abstract(grid) -> state and step(state, action, row, col) on EVERY\n                   transition of this level (H): exact rate and first mismatches.\n  canon(a)         canonical form of a pattern under rotations and mirrors: equal canon = same shape, turned or\n                   flipped.\n  H                this level's transitions")
            c = c.replace("  2. Probe deliberately: one or a few actions whose result discriminates between hypotheses.",
                          "  2. Probe deliberately: probe() learns every command in ONE call; then one or a few actions whose\n"
                          "     result discriminates between hypotheses.")
        if os.environ.get("FREUD_ASCII", "0") == "1":
            # v4.40 (relecture n° 10) : 61 appels de S4d (2,6 %, 17 jeux) imprimaient G() en chiffres colles ; les
            # couleurs 10 a 15 prennent deux caracteres et decalent les colonnes (bp35, appels 9-10 ; sk48 : % 10)
            c = c.replace("  G()              current grid (numpy 64x64, values 0-15). Never print it whole: crop with "
                          "show(g, r0, r1, c0, c1).",
                          "  G()              current grid (numpy 64x64, values 0-15). Never print it whole: crop with "
                          "show(g, r0, r1, c0, c1)." + chr(10) +
                          "  letters(g, r0, r1, c0, c1)   the grid as text, ONE letter per cell (the letters of show()): "
                          "a list of" + chr(10) + "                   strings, letters()[r][c]. Use it for your own prints "
                          "and slices; never ''.join(str(v))" + chr(10) + "                   over G() values (colors "
                          "10-15 have two digits and shift the columns).")
        if os.environ.get("FREUD_ORCHESTRE", "0") == "1":
            # v5.0 (chef d'orchestre) : le modele tient un modele du jeu EN CODE ; le code verifie, cherche et execute
            c += (chr(10) + "THE SCIENCE LOOP (the code does the mechanical work for you):" + chr(10) +
                  "  Keep in your REPL a model of the game as code: abstract(g) -> a compact hashable state (a tuple:"
                  " positions," + chr(10) + "  colors, counts), step(state, action, row, col) -> the state you predict"
                  " after that action," + chr(10) + "  goal(state) -> True when the level is won, and moves(state) ->"
                  " the actions worth trying (needed for" + chr(10) + "  clicks: ('CLICK', row, col)). After EVERY call"
                  " the code checks step on ALL transitions of this level" + chr(10) + "  and shows the first"
                  " mismatches (SCIENCE line). When your model is exact and goal is written, it searches" + chr(10) +
                  "  the shortest plan; run_plan() plays it and checks every step against your model. Fix the model"
                  " where" + chr(10) + "  it is wrong. On a new level the same functions are re-checked and re-planned:"
                  " a model that holds" + chr(10) + "  solves the next level in one call." + chr(10))
            if os.environ.get("FREUD_EFFACE", "0") in ("1", "2"):
                # v5.2 : les variables sont effacees (a chaque appel, ou a chaque niveau) : le modele doit tout lire de g
                c += ("  Compute everything from g INSIDE abstract(g) (walls, targets, positions): variables are cleared"
                      + (" before each call," if os.environ.get("FREUD_EFFACE") == "1" else " at each new level,") +
                      " only functions persist." + chr(10))
        if os.environ.get("FREUD_CONSIGNE_APPELS", "0") == "1":
            # v4.40 (relecture n° 10, Sonnet) : « Thinking and Python are free » contredisait l'horloge d'appels
            c = c.replace("Thinking and Python are free: use them a lot.",
                          "Thinking costs no score, but every call costs time: when you inspect, act in the same call "
                          "if you can.")
        if os.environ.get("FREUD_H_MORT", "0") == "1":
            # v4.36 : la mort ne rompt plus la chaine de H (le RESET automatique y entre)
            c = c.replace("g1, changed", "g1, changed (after a GAME OVER, an entry with action RESET and auto=True "
                          "links the death image to the restarted board)", 1)
        if os.environ.get("FREUD_RELATIONS", "0") == "1":
            # v4.15 : avec les relations de forme, deux conventions apprises sur ls20 joue a la main
            ancienne = "  - Things that change when clicked or touched are interactive; inert decoration does not react."
            c = c.replace(ancienne + chr(10), ancienne + chr(10) +
                          "  - An item you carry is often drawn in a corner panel; when segmentation() reports it has"
                          " the shape" + chr(10) + "    of a target rotated, mirrored or recolored, look for tiles that"
                          " transform it, then bring it there." + chr(10) +
                          "  - If a direction does nothing, try the others before concluding: the avatar may be against"
                          " a wall." + chr(10))
        if os.environ.get("FREUD_FONCTIONS", "0") == "1":
            c = c.replace("  H                this level's transitions",
                          "  your own functions   anything you define with `def` stays available for the rest of the game,"
                          " across LEVELS, and each step message lists it. Put every reusable procedure in a function (the"
                          " solver of a mechanic, a helper that reads the board) and CALL it on the next levels instead of"
                          " rewriting it; check first that it still applies." + chr(10) +
                          "  H                this level's transitions")
        if os.environ.get("FREUD_THEORIE", "0") == "1":
            # v4.19 : le carnet de theorie, tenu par le code ; il survit a la compaction, et le code force une
            # revision quand le jeu stagne. On le decrit, et on remplace la vieille methode predict/check/plan
            # (jamais appelee) par une methode hypothese -> experience -> revision.
            bloc = ("  carnet           THEORY NOTEBOOK kept by the code; it SURVIVES context compaction, so put"
                    " what matters here, not only in prose." + chr(10) +
                    "                   carnet.jeu('key-lock'|'navigation'|'program'|'time-loop'|'coloring'|"
                    "'physics'|...) names the game family (a working guess)." + chr(10) +
                    "                   carnet.hypothese('clicking the tile opens the far door', test='click it"
                    " once and watch the door') -> 'H1'. carnet.confirme('H1') / carnet.refute('H1') /"
                    " carnet.pour('H1', evidence) / carnet.contre('H1', evidence)." + chr(10) +
                    "                   carnet.regle('on SPACE', 'liquid flows down'), carnet.but('reach green'),"
                    " carnet.inconnue('what does the yellow bar do?'). The notebook is shown to you each step." +
                    chr(10))
            c = c.replace("  H                this level's transitions", bloc + "  H                this level's transitions")
            c = c.replace(
                "  4. Write predict(grid, action, row, col) for what you understand; check(predict) until it explains what you saw.",
                "  4. Keep a running theory in the carnet: name the game family, write hypotheses WITH the experiment that"
                + chr(10) + "     would settle each one, run that experiment, then confirme/refute. If an action does nothing,"
                + chr(10) + "     do NOT repeat it -- change hypothesis. (The code forces a revision if you stall.)")
        if os.environ.get("FREUD_UN_APPEL", "0") == "1":
            # v4.25 : un appel = observer + decider + agir (voir UN_APPEL_METHODE)
            c = c.replace("Thinking and Python are free: use them a lot.", UN_APPEL_SCORE)
            c = c.replace("Keep each tool output short and decision-oriented.",
                          UN_APPEL_METHODE + chr(10) + "Keep each tool output short and decision-oriented.")
        if os.environ.get("FREUD_SURPRISE", "0") == "1":
            # v4.29 (H4) : le predict du modele devient SON MODELE DU MONDE, verifie par le code a chaque appel
            c = c.replace("  4. Write predict(grid, action, row, col) for what you understand; check(predict) until it "
                          "explains what you saw.",
                          "  4. Keep a function predict(grid, action, row, col) -> next grid: YOUR WORLD MODEL, the rules"
                          " as you" + chr(10) + "     understand them. After each call the code checks it for free on"
                          " your last actions and" + chr(10) + "     shows you the SURPRISES: each one is a rule you do"
                          " not know yet, or one that changed. Fix" + chr(10) + "     predict when surprised; plan with"
                          " it (plan(predict, goal)) once it explains what you see.")
        if os.environ.get("FREUD_NOUVEAU", "0") == "1":
            # v4.29 (H3) : ce qui change au niveau suivant, dit par le code
            c = c.replace("  7. Never repeat an action that did nothing in the same state.",
                          "  7. At a NEW LEVEL the step message lists what is NEW on the board compared with earlier"
                          " levels:" + chr(10) + "     first try your functions, then probe the new elements."
                          + chr(10) + "  8. Never repeat an action that did nothing in the same state.")
        if os.environ.get("FREUD_SANS_ETAT", "0") == "1":
            # v4.28 (H1) : chaque etape repart de zero ; la memoire, ce sont les notes et les fonctions
            c = c.replace("Thinking and Python are free: use them a lot.", SANS_ETAT_SCORE)
            c = c.replace(FIN_D_ETAPE_41, SANS_ETAT_METHODE)
        if self._fenetre_k():
            # v4.32 (H8) : le modele sait ce qu'il voit et ce qu'il doit garder lui-meme
            c = c.replace(FIN_D_ETAPE_41, FENETRE_METHODE % self._fenetre_k())
        if os.environ.get("FREUD_TIMELINE", "0") == "1":
            # v4.34c : les images de la derniere animation, lisibles
            c = c.replace("  H                this level's transitions",
                          "  timeline()       the LAST ANIMATED action, step by step (what each frame changed: what the final "
                          "image no" + chr(10) + "                   longer shows, e.g. a liquid flowing, a projectile); frames()"
                          " returns the frames" + chr(10) + "  H                this level's transitions")
        if os.environ.get("FREUD_EFFACE", "0") == "1":
            # v4.33 (H10a) : les variables sont effacees avant chaque appel ; les fonctions restent
            c = c.replace("YOUR TOOL `python` runs in a persistent REPL (variables survive between calls). Preloaded:",
                          EFFACE_CONSIGNE)
        elif os.environ.get("FREUD_EFFACE", "0") == "2":
            c = c.replace("YOUR TOOL `python` runs in a persistent REPL (variables survive between calls). Preloaded:",
                          EFFACE_NIVEAU_CONSIGNE)
        if not self.conventions:
            c = re.sub(r"CONVENTIONS OF SUCH GAMES.*?(?=METHOD \(observe)", "", c, flags=re.S)
        if not self.avec_coarse:
            c = re.sub(r"  coarse\(\)   .*?(?=  goto\(row|  G\(\) )", "", c, flags=re.S)
        if not self.avec_monde:
            c = re.sub(r"  goto\(row, col\)   .*?(?=  G\(\) )", "", c, flags=re.S)
        if not self.avec_registre:
            c = c.replace(" Each step message also lists the EFFECTS OF YOUR ACTIONS on this level so far.", "")
        return c

    def _outil(self):
        if not self.noms:
            return OUTIL_PYTHON
        efface = os.environ.get("FREUD_EFFACE", "0") == "1"
        efface_niveau = os.environ.get("FREUD_EFFACE", "0") == "2"
        chrono = os.environ.get("FREUD_TIMELINE", "0") == "1"
        outils9 = os.environ.get("FREUD_OUTILS9", "0") == "1"
        lettres = os.environ.get("FREUD_ASCII", "0") == "1"
        portage = os.environ.get("FREUD_PORTAGE", "0") == "1"
        orchestre = os.environ.get("FREUD_ORCHESTRE", "0") == "1"
        if (self.avec_coarse and self.avec_monde and not efface and not chrono and not outils9 and not efface_niveau
                and not lettres and not portage and not orchestre):
            return OUTIL_PYTHON_41
        o = json.loads(json.dumps(OUTIL_PYTHON_41))
        if chrono:
            o["function"]["description"] = o["function"]["description"].replace(
                "explore(n), undo()", "explore(n), timeline(), frames(), undo()")
        if outils9:
            o["function"]["description"] = o["function"]["description"].replace(
                "explore(n), ", "explore(n), probe(), solve(start, moves, goal), check_model(abstract, step), canon(a), ")
        if lettres:
            o["function"]["description"] = o["function"]["description"].replace(
                "segmentation(), G(), ", "segmentation(), G(), letters(), ")
        if efface:
            o["function"]["description"] = o["function"]["description"].replace(
                "Variables persist between calls.", "Variables are cleared before each call; your functions (def), "
                "imports and notes persist.")
        if efface_niveau:
            o["function"]["description"] = o["function"]["description"].replace(
                "Variables persist between calls.", "Variables persist during a level (g is refreshed to the current "
                "grid before each call); functions, imports and notes persist across levels.")
        if not self.avec_coarse:
            o["function"]["description"] = o["function"]["description"].replace("coarse(), ", "")
        if not self.avec_monde:
            o["function"]["description"] = o["function"]["description"].replace("goto(row, col), avatar(), ", "")
        if portage:                                                  # v4.42 : joue le plan de solve_level()
            o["function"]["description"] = o["function"]["description"].replace("undo(), ", "undo(), rerun(), ")
        if orchestre:                                                # v5.0 : le plan du modele du jeu, verifie
            o["function"]["description"] = o["function"]["description"].replace("undo(), ", "undo(), run_plan(), ")
            if "check_model(" not in o["function"]["description"]:
                o["function"]["description"] = o["function"]["description"].replace(
                    "run_plan(), ", "run_plan(), solve(start, moves, goal), check_model(abstract, step), ")
        return o
