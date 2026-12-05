# -*- coding: utf-8 -*-
"""freud_facteurs.py (1/11, relecture n22, phase 2) : les facteurs du banc factoriel randomise par TENTATIVE DE NIVEAU, dans un module a part.

Ce fichier est copie par le notebook dans `inference/agent/freud_facteurs.py` ; `tool_agent.py` n'est modifie que par quelques crochets d'une ligne qui l'appellent
(voir `fabrique_facteurs.py`, liste PATCHS). Il est importable seul (aucune dependance du harnais a l'import) pour les tests de `test_facteurs.py`.

Reglage : variable d'environnement `FREUD_FACTEURS`, une liste `NOM=mode` separee par des virgules, mode dans {off, on, random} :

    FREUD_FACTEURS="DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=on"

  DIFF      a la fin d'un snippet qui a execute au moins une action a effet, une cle `changes` (diff d'objets, `compute_frame_diff` + `_render_auto_frame_diff`, entre le plateau d'avant
            le snippet et celui d'apres, budget FREUD_DIFF_BUDGET, 200 par defaut) est ajoutee au resultat d'outil. Rien si le plateau ne change pas, ni au franchissement d'un niveau,
            ni a une mort. Aucune phrase de consigne, aucune modification du prompt systeme.
  T         temperature 0,3 (FREUD_T_VALEUR) sur toutes les requetes de la tentative, sinon la valeur du reglage de base (0,7).
  TOUR      le message d'ouverture de tour perd les phrases qu'il partage MOT POUR MOT avec le prompt systeme (les trois phrases du format d'appel d'outil : ~320 caracteres, ~100 jetons
            par ouverture). Ni le systeme, ni le message de reprise ne sont touches.
  LIT       les litteraux de tete de module dont une fonction retenue depend sont conserves avec elle (voir les crochets de retained_functions), sans consigne, pour la tentative.
  BLANKFIX  (correctif, pas un facteur de decision ; mode `on` partout) le raisonnement et le contenu stockes dans l'historique sont ceux du serveur, lignes vides comprises. Le harnais
            d'origine les retirait (`_normalize_message_content`, tool_agent.py:866), ce qui faisait diverger le re-rendu du gabarit des jetons echantillonnes : 48,9 % des suites
            perdaient la reponse entiere (cache hybride, un etat Mamba seulement en fin de noeud).

Tirage en mode `random` : hachage SHA-1 stable de (cle de partie, niveau, facteur, sel FREUD_SEL), un bit par (jeu, niveau, facteur) ; avec FREUD_ANTITHETIQUE=1 (defaut) la passe
paire prend le bit et la passe impaire son complement (bit XOR passe) : sur un meme (jeu, niveau) les deux passes recoivent des valeurs opposees pour chaque facteur, ce qui double
l'information par strate. Avec FREUD_ANTITHETIQUE=0 : tirage independant par (jeu, passe, niveau, facteur, sel). Journalise dans chaque requete (cle `freud` des lignes *_requests.jsonl).
"""
import hashlib
import json
import os
import re

FACTEURS = ("DIFF", "T", "TOUR", "LIT", "BLANKFIX")
RX_THINK = re.compile(r"</?think>", re.I)
RX_PASSE = re.compile(r"_p(\d+)$")
RX_PHRASE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`])")


def _env(nom, defaut=""):
    return os.environ.get(nom, defaut)


def modes():
    """FREUD_FACTEURS -> {facteur: 'off'|'on'|'random'}. Facteur absent : off."""
    out = {f: "off" for f in FACTEURS}
    for morceau in _env("FREUD_FACTEURS", "").split(","):
        morceau = morceau.strip()
        if not morceau:
            continue
        if "=" not in morceau:
            raise ValueError("FREUD_FACTEURS : %r n'est pas de la forme NOM=mode" % morceau)
        nom, mode = (x.strip() for x in morceau.split("=", 1))
        if nom not in FACTEURS:
            raise ValueError("FREUD_FACTEURS : facteur inconnu %r (attendu %s)" % (nom, ", ".join(FACTEURS)))
        if mode not in ("off", "on", "random"):
            raise ValueError("FREUD_FACTEURS : mode inconnu %r pour %s" % (mode, nom))
        out[nom] = mode
    return out


def _u(texte):
    return int(hashlib.sha1(texte.encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)


def tirage(cle, niveau, facteur, sel, antithetique=True):
    """Pile ou face stable : True = facteur allume pour cette tentative de niveau."""
    m = RX_PASSE.search(cle)
    if antithetique and m:
        u = _u("%s|%s|%s|%s" % (cle[:m.start()], niveau, facteur, sel))
        return (u < 0.5) != (int(m.group(1)) % 2 == 1)             # bit XOR passe
    return _u("%s|%s|%s|%s" % (cle, niveau, facteur, sel)) < 0.5


class Etat:
    """Etat par agent (un agent = une partie = une passe)."""

    def __init__(self):
        self.modes = modes()
        self.sel = _env("FREUD_SEL", "e140")
        self.antithetique = _env("FREUD_ANTITHETIQUE", "1").strip().lower() in ("1", "true", "yes", "on")
        self.cle = ""
        self.niveau = None
        self.tirages = {}            # niveau -> {facteur: bool}
        self.deja_journalise = set()
        self.derniere_temperature = None
        self.tour_retire = 0


def etat(agent):
    e = agent.__dict__.get("_freud_etat")
    if e is None:
        e = Etat()
        agent.__dict__["_freud_etat"] = e
    return e


def _niveau(frame):
    n = getattr(frame, "level", None)
    return n if isinstance(n, int) else 0


def actif(agent, facteur):
    e = etat(agent)
    mode = e.modes.get(facteur, "off")
    if mode == "off":
        return False
    if mode == "on":
        return True
    return bool(e.tirages.get(e.niveau, {}).get(facteur, False))


def begin_turn(agent, nom_fichier_journal, current_frame):
    """Appele au debut de analyze() : fixe la tentative (partie, passe, niveau) et tire les facteurs a l'entree du niveau."""
    e = etat(agent)
    cle = os.path.basename(str(nom_fichier_journal))
    for suf in ("_requests.jsonl", ".jsonl"):
        if cle.endswith(suf):
            cle = cle[:-len(suf)]
            break
    niveau = _niveau(current_frame)
    if niveau != e.niveau or cle != e.cle:
        e.cle, e.niveau = cle, niveau
        if niveau not in e.tirages:
            e.tirages[niveau] = {f: (e.modes[f] == "on") or (e.modes[f] == "random" and tirage(cle, niveau, f, e.sel, e.antithetique)) for f in FACTEURS}
        marque = (cle, niveau)
        if marque not in e.deja_journalise:
            e.deja_journalise.add(marque)
            print("FREUD_TIRAGE %s niveau=%s modes=%s tirages=%s" % (cle, niveau, json.dumps({k: v for k, v in e.modes.items() if v != "off"}),
                                                                       json.dumps({k: int(v) for k, v in e.tirages[niveau].items() if e.modes[k] != "off"})), flush=True)


def snapshot(agent):
    """Cle `freud` journalisee dans chaque ligne de requete."""
    e = etat(agent)
    if e.niveau is None:
        return None
    return {"cle": e.cle, "niveau": e.niveau, "modes": {k: v for k, v in e.modes.items() if v != "off"},
            "tirages": {k: int(v) for k, v in e.tirages.get(e.niveau, {}).items() if e.modes[k] != "off"}, "temperature": e.derniere_temperature}


def temperature(agent, base):
    e = etat(agent)
    t = float(_env("FREUD_T_VALEUR", "0.3")) if actif(agent, "T") else base
    e.derniere_temperature = t
    return t


# ------------------------------------------------------------------ TOUR
def tour(agent, prompt, reprise):
    """Retire de l'ouverture de tour les phrases presentes MOT POUR MOT dans le prompt systeme. Jamais sur une reprise."""
    if reprise or not actif(agent, "TOUR") or not isinstance(prompt, str):
        return prompt
    systeme = getattr(agent, "_system_prompt", "") or ""
    sn = re.sub(r"\s+", " ", systeme)
    sorties = []
    retire = 0
    for ligne in prompt.split("\n"):
        morceaux = RX_PHRASE.split(ligne) if ligne.strip() else [ligne]
        gardes = []
        for m in morceaux:
            mn = re.sub(r"\s+", " ", m).strip()
            if len(mn) >= 40 and mn in sn:
                retire += len(m) + 1
            else:
                gardes.append(m)
        nouvelle = " ".join(gardes) if len(gardes) != len(morceaux) else ligne
        if len(gardes) != len(morceaux) and not nouvelle.strip():
            continue                                   # toute la ligne etait deja dans le systeme : elle disparait
        sorties.append(nouvelle)
    etat(agent).tour_retire = retire
    return "\n".join(sorties) if retire else prompt


# ------------------------------------------------------------------ BLANKFIX
def texte_brut(contenu):
    """Texte tel que le serveur l'a renvoye : balises <think> retirees, bords rognes, LIGNES VIDES CONSERVEES."""
    if isinstance(contenu, str):
        t = contenu
    elif isinstance(contenu, list):
        t = "\n".join(str(p.get("text", "")) for p in contenu if isinstance(p, dict) and p.get("type") == "text" and p.get("text"))
    else:
        return ""
    return RX_THINK.sub("", t).strip()


def raisonnement(agent, message, original):
    if actif(agent, "BLANKFIX"):
        r = message.get("reasoning")
        if r in (None, ""):
            r = message.get("reasoning_content", "")
        return texte_brut(r)
    return original(message)


def contenu(agent, valeur, original):
    if actif(agent, "BLANKFIX"):
        return texte_brut(valeur)
    return original(valeur)


# ------------------------------------------------------------------ DIFF
def diff_line(agent, frame_avant, charger_etat, action_results, state_path, rendre, compute_frame_diff=None, segment_layer=None, couleurs=None):
    """Ligne de diff d'objets pour le resultat d'outil, ou None. `rendre` = _render_auto_frame_diff du harnais."""
    if not actif(agent, "DIFF"):
        return None
    executes = [r for r in action_results if isinstance(r, dict) and r.get("executed")]
    if not executes:
        return None
    if any(r.get("level_completed") or r.get("game_over") or r.get("run_complete") for r in executes):
        return None
    apres = charger_etat(state_path)[0]
    ga, gb = getattr(frame_avant, "grid", None), getattr(apres, "grid", None)
    if not ga or not gb or len(ga) != len(gb) or max(len(r) for r in ga) != max(len(r) for r in gb) or ga == gb:
        return None
    if compute_frame_diff is None:
        from inference.utils.frame_diff import compute_frame_diff as _cfd
        from inference.utils.grid_utils import ARC_COLOR_CHARS as _cc
        from inference.utils.segmentation import segment_layer as _sl
        compute_frame_diff, segment_layer, couleurs = _cfd, _sl, _cc
    diff = compute_frame_diff(ga, gb, segment_layer(ga, couleurs).get("nodes", []), segment_layer(gb, couleurs).get("nodes", []), max_group_match=40)
    lignes = rendre(diff, int(_env("FREUD_DIFF_BUDGET", "200")), total_cells=len(ga) * max(len(r) for r in ga))
    texte = " ".join(l.strip() for l in lignes if l and l.strip())
    return texte or None
