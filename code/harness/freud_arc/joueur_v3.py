# -*- coding: utf-8 -*-
"""
LE JOUEUR v3 — L'AGENT REPL SUR LES JEUX PUBLICS, SCORE OFFICIEL

Joue chaque jeu avec le harnais REPL (freud_arc/repl/harnais.py), plusieurs jeux de front
(un fil par jeu : le temps passe a attendre le raisonneur, pas a calculer), et calcule le
score OFFICIEL (plafond 1,15 par niveau, pondere par le numero du niveau) comme le banc.

    python -m freud_arc.joueur_v3 --partage developpement --actions 400 --tours 80 --paralleles 13 \\
        [--url http://127.0.0.1:8000/v1] [--jetons 6000] [--reflexion] [--faux] [--journal dossier]

--faux : un raisonneur de paille qui ecrit du code simple (tester la plomberie sans GPU).
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .banc import DOSSIER_JEUX, score_jeu
from .raisonneur.client import Raisonneur
from .repl.harnais import PartieREPL
from .repl.harnais_v4 import PartieV4

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VERROU = threading.Lock()


def faux_raisonneur(messages):
    """De la paille : regarde, puis essaie chaque action disponible une fois par tour."""
    n = sum(1 for m in messages if m["role"] == "assistant")
    if n == 0:
        return "```python\nprint(len(objects()), 'objects'); print(M.disponibles)\n```"
    return ("```python\n"
            "import random\n"
            "acts = [a for a in M.disponibles if a not in ('ACTION7',)]\n"
            "for a in random.sample(acts, min(3, len(acts))):\n"
            "    if a == 'ACTION6':\n"
            "        o = random.choice(objects() or [dict(center=(32, 32))])\n"
            "        print(act(a, o['center'][1], o['center'][0]))\n"
            "    else:\n"
            "        print(act(a))\n"
            "notes['tours'] = notes.get('tours', 0) + 1\n"
            "```")


class FauxV4(object):
    """Raisonneur de paille pour le harnais v4 : alterne un appel d'outil et une conclusion d'etape."""
    def __init__(self):
        self.n, self.appels = 0, 0
    def message(self, messages, outils=None, max_jetons=None):
        self.n += 1
        self.appels += 1
        if self.n % 3 == 0:
            return dict(texte='step done', appels=[], raisonnement='', fin='stop')
        code = chr(10).join([
            's = segmentation(); print(len(s["nodes"]), "objects")',
            'a = [x for x in M.disponibles if x != "ACTION7"][0]',
            'print(act(a) if a != "ACTION6" else act(a, 10, 10))'])
        return dict(texte='', appels=[{'id': 'c%d' % self.n, 'type': 'function',
                                       'function': {'name': 'python', 'arguments': json.dumps({'code': code})}}],
                    raisonnement='', fin='tool_calls')
    def bilan(self):
        return dict(appels=self.appels)


class FauxRejoue(object):
    """Raisonneur de paille qui REJOUE une partie connue, un geste par appel (v4.23, test de la chaine de soumission :
    la passerelle doit enregistrer le niveau franchi). sequences = {prefixe de jeu: [gestes]} ; un jeu absent joue
    la paille de FauxV4."""
    def __init__(self, game_id, sequences):
        self.seq = next((v for k, v in sequences.items() if game_id.startswith(k)), None)
        self.i, self.n, self.appels = 0, 0, 0
        self.paille = FauxV4()

    def message(self, messages, outils=None, max_jetons=None, **k):
        if self.seq is None:
            return self.paille.message(messages, outils, max_jetons)
        self.n += 1
        self.appels += 1
        if self.i >= len(self.seq):
            return dict(texte='done', appels=[], raisonnement='', fin='stop')
        code = 'print(act(%r))' % self.seq[self.i]
        self.i += 1
        return dict(texte='', appels=[{'id': 'c%d' % self.n, 'type': 'function',
                                       'function': {'name': 'python', 'arguments': json.dumps({'code': code})}}],
                    raisonnement='', fin='tool_calls')

    def bilan(self):
        return dict(appels=self.appels)


def _extra(a):
    """Champs de requete en plus : echantillonnage (celui que Qwen recommande en mode reflexion) et gabarit."""
    extra = {"top_p": 0.95}
    kw = {}
    if a.reflexion is not None:
        kw["enable_thinking"] = bool(a.reflexion)
    if a.version == 4:
        extra["top_k"] = 20
        if a.pensee == 2 or getattr(a, "epoques", 0):
            kw["preserve_thinking"] = True        # gabarit Qwen3.6+ : reflexion de tout l'historique gardee (et
                                                  # rendue a l'identique d'un appel a l'autre : le prefixe ne bouge pas)
    if kw:
        extra["chat_template_kwargs"] = kw
    return extra


def sonde_pensee(a):
    """Le serveur reinsere-t-il la reflexion renvoyee (reasoning_content) dans le gabarit ? On compare les jetons
    d'entree d'une meme conversation avec et sans elle. Sans cette preuve, pensee=1 pourrait ne rien faire."""
    r = Raisonneur(url=a.url, max_jetons=16, temperature=0.0, echeance_s=120, extra=_extra(a))
    pensee = "I need to check the counter first. " * 60
    base = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Count to three."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "s1", "type": "function", "function": {
                "name": "python", "arguments": json.dumps({"code": "print(1)"})}}]},
            {"role": "tool", "tool_call_id": "s1", "content": "1"}]
    avec = [dict(m) for m in base]
    avec[2]["reasoning_content"] = pensee
    avec[2]["reasoning"] = pensee
    from .repl.harnais_v4 import OUTIL_PYTHON_41
    n0 = r.message(base, outils=[OUTIL_PYTHON_41], max_jetons=16)
    n1 = r.message(avec, outils=[OUTIL_PYTHON_41], max_jetons=16)
    e0 = (n0 or {}).get("usage", {}).get("prompt_tokens")
    e1 = (n1 or {}).get("usage", {}).get("prompt_tokens")
    print("SONDE PENSEE : jetons d'entree sans reflexion %s, avec %s -> %s" % (
        e0, e1, "REINSEREE" if (e0 and e1 and e1 - e0 > 200) else "IGNOREE (ou erreur : %s)" % getattr(r, "derniere_erreur", "")))
    # v4.7 : la reflexion d'un tour PASSE (avant une nouvelle question) est-elle gardee avec preserve_thinking ?
    # Sinon, le gabarit la retire des qu'une question arrive : le prefixe change et le cache est perdu.
    passe = avec + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "Again."}]
    res = {}
    for garder in (False, True):
        ex = dict(r.extra)
        kw = dict(ex.get("chat_template_kwargs") or {})
        kw["preserve_thinking"] = garder
        ex["chat_template_kwargs"] = kw
        r2 = Raisonneur(url=a.url, max_jetons=16, temperature=0.0, echeance_s=120, extra=ex)
        n = r2.message(passe, outils=[OUTIL_PYTHON_41], max_jetons=16)
        res[garder] = (n or {}).get("usage", {}).get("prompt_tokens")
    print("SONDE PRESERVE_THINKING : tour passe sans %s, avec %s -> %s" % (
        res[False], res[True], "GARDEE" if (res[False] and res[True] and res[True] - res[False] > 200) else "IGNOREE"))
    sys.stdout.flush()


def joue(game_id, a, journal_dir, rep=0):
    from arc_agi import Arcade, OperationMode
    with _VERROU:                     # le chargement des jeux n'est pas fait pour plusieurs fils a la fois
        arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)
        info = next(e for e in arc.get_environments() if e.game_id == game_id)
        env = arc.make(game_id.split("-")[0])
    extra = _extra(a)
    raisonneur = None if a.faux else Raisonneur(url=a.url, max_jetons=a.jetons, temperature=a.temperature, echeance_s=900,
                                                extra=extra)
    if a.faux and a.version == 4:
        raisonneur = FauxV4()
    journal = os.path.join(journal_dir, game_id + ("_r%d" % rep if rep else "") + ".jsonl") if journal_dir else None
    t0 = time.time()
    if a.version == 4:
        p = PartieV4(env, game_id, raisonneur=raisonneur, actions_max=a.actions, tours_max=a.tours,
                     echeance_jeu_s=a.echeance, journal=journal, images=bool(a.images), noms=bool(a.noms),
                     pensee=a.pensee, contexte_max=a.contexte, sortie_max=a.sortie_max, plafond=a.plafond,
                     registre=bool(a.registre), conventions=bool(a.conventions), coarse=bool(a.coarse),
                     monde=bool(a.monde), priorite=bool(a.priorite), epoques=bool(a.epoques), agrandi=a.agrandi,
                     image_diff=bool(a.image_diff), ranger=a.ranger, couper=a.couper,
                     propositions=bool(a.propositions), jetons_reels=bool(a.jetons_reels), ordo=a.ordo,
                     bibliotheque=bool(a.bibliotheque), reset_niveau=bool(a.reset_niveau))
    else:
        p = PartieREPL(env, game_id, raisonneur=raisonneur, actions_max=a.actions, tours_max=a.tours,
                       echeance_jeu_s=a.echeance, journal=journal, faux=faux_raisonneur if a.faux else None)
    try:
        r = p.joue()
        erreur = None
    except Exception as e:
        r, erreur = dict(actions_par_niveau=p.par_niveau, actions=p.actions, niveau=p.niveau, tours=0,
                         raison_fin="exception"), "%s: %s" % (type(e).__name__, str(e)[:300])
    base = list(info.baseline_actions or [])
    return dict(jeu=game_id, rep=rep, agent="v%d_repl" % a.version, actions_par_niveau=r["actions_par_niveau"], baseline=base,
                niveaux=len(base), franchis=len(r["actions_par_niveau"]), actions=r["actions"],
                tours=r["tours"], raison_fin=r["raison_fin"], erreur=erreur, stats=r.get("stats"),
                score=score_jeu(r["actions_par_niveau"], base), score_115=score_jeu(r["actions_par_niveau"], base, 1.15),
                duree_s=round(time.time() - t0, 1), bilan=(raisonneur.bilan() if raisonneur else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeux", default="")
    ap.add_argument("--partage", default="", choices=["", "developpement", "controle"])
    ap.add_argument("--actions", type=int, default=400)
    ap.add_argument("--tours", type=int, default=80)
    ap.add_argument("--echeance", type=float, default=2400.0, help="secondes par jeu")
    ap.add_argument("--paralleles", type=int, default=13)
    ap.add_argument("--repetitions", type=int, default=1, help="passages par jeu dans la session")
    ap.add_argument("--url", default=os.environ.get("FREUD_LLM_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--jetons", type=int, default=6000)
    ap.add_argument("--reflexion", type=int, default=None, help="1/0 : enable_thinking (modeles hybrides)")
    ap.add_argument("--faux", action="store_true")
    ap.add_argument("--version", type=int, default=3, help="3 = un bloc de code par message ; 4 = appel d'outils natif")
    ap.add_argument("--images", type=int, default=1, help="v4 : joindre l'image du plateau (1/0)")
    ap.add_argument("--noms", type=int, default=0, help="v4.1 : noms parlants UP/DOWN/.../CLICK(row, col) (1/0)")
    ap.add_argument("--pensee", type=int, default=0, help="v4.1 : reflexion rendue (0 non, 1 etape, 2 tout)")
    ap.add_argument("--contexte", type=int, default=32768, help="v4.1 : fenetre du serveur (jetons)")
    ap.add_argument("--sortie-max", type=int, default=16384, help="v4.1 : plafond des reponses (jetons)")
    ap.add_argument("--quota", type=int, default=6, help="v4.1 : actions au plus par appel d'outil")
    ap.add_argument("--plafond", type=int, default=0, help="v4.4 : jetons de sortie au plus par appel (0 = sans)")
    ap.add_argument("--gardes", type=int, default=1, help="v4.4 : geste inutile refuse, sequence coupee (1/0)")
    ap.add_argument("--registre", type=int, default=1, help="v4.4 : registre des effets dans chaque etape (1/0)")
    ap.add_argument("--conventions", type=int, default=1, help="v4.4 : section conventions de la consigne (1/0)")
    ap.add_argument("--coarse", type=int, default=1, help="v4.4 : coarse() annonce au modele (1/0)")
    ap.add_argument("--monde", type=int, default=1, help="v4.5 : modele de l'avatar tenu par le code, goto() (1/0)")
    ap.add_argument("--epoques", type=int, default=0, help="v4.7 : contexte en epoques, ajout seul (1/0)")
    ap.add_argument("--places", type=int, default=0, help="v4.8 : places de calcul partagees (0 = sans ordonnanceur)")
    ap.add_argument("--agrandi", type=int, default=4, help="v4.10 : pixels par case dans l'image du plateau")
    ap.add_argument("--image-diff", type=int, default=0, help="v4.10 : seconde image, les differences (1/0)")
    ap.add_argument("--ranger", type=float, default=0.62, help="v4.10 : part de la fenetre ou l'on fait ranger")
    ap.add_argument("--couper", type=float, default=0.80, help="v4.10 : part de la fenetre ou l'on compacte")
    ap.add_argument("--propositions", type=int, default=0, help="v4.10 : plans proposes par le code (1/0)")
    ap.add_argument("--ordo", default="classes", help="v4.13 : politique de l'ordonnanceur (classes, gain)")
    ap.add_argument("--bibliotheque", type=int, default=0, help="v4.14 : lecons partagees entre les jeux (1/0)")
    ap.add_argument("--relations", type=int, default=0, help="v4.15 : relations de forme dans segmentation() (1/0)")
    ap.add_argument("--animations", type=int, default=0, help="v4.17 : ce que montrent les animations (1/0)")
    ap.add_argument("--theorie", type=int, default=0, help="v4.19 : carnet de theorie + revision forcee (1/0)")
    ap.add_argument("--fonctions", type=int, default=0, help="v4.21 : fonctions du modele conservees et annoncees (1/0)")
    ap.add_argument("--image-mort", type=int, default=0, help="v4.27 : apres un GAME OVER, image de la "
                    "derniere position avant le geste fatal (1/0)")
    ap.add_argument("--bac-a-sable", type=int, default=0, help="v4.26 : REPL sans acces aux fichiers ni aux "
                    "processus (le modele lisait le code des jeux) (1/0)")
    ap.add_argument("--un-appel", type=int, default=0, help="v4.25 : un appel = observer + decider + agir "
                    "(consigne + rappel non bloquant) (1/0)")
    ap.add_argument("--tolerant", type=int, default=0, help="v4.24 : interface tolerante (o.color, seg[0], "
                    "clics en texte, getsource) (1/0)")
    ap.add_argument("--reset-niveau", type=int, default=0, help="v4.22 : manuel puis epoque neuve a chaque niveau (1/0)")
    ap.add_argument("--stagnation", type=int, default=12, help="v4.19 : actions sans effet avant revision forcee")
    ap.add_argument("--temperature", type=float, default=0.6, help="temperature d'echantillonnage du modele")
    ap.add_argument("--kv-budget", default="0",
                    help="v4.13 : jetons de cache KV pour les places tenues ensemble (0 = sans limite, auto)")
    ap.add_argument("--jetons-reels", type=int, default=0,
                    help="v4.12 : la fenetre se compte en jetons du serveur, appris a chaque appel (1/0)")
    ap.add_argument("--inertes", type=int, default=3, help="v4.9 : clics sans effet avant qu'une sorte soit inerte "
                                                         "(0 = sans)")
    ap.add_argument("--priorite", type=int, default=0, help="v4.6 : priorite de service par jeu (serveur en "
                                                           "--scheduling-policy priority) (1/0)")
    ap.add_argument("--journal", default="")
    ap.add_argument("--sortie", default="resultats")
    a = ap.parse_args()
    logging.disable(logging.INFO)
    # lus par les REPL (processus enfants) a leur demarrage : a fixer avant le premier jeu
    os.environ["FREUD_NOMS_PARLANTS"] = "1" if a.noms else "0"
    os.environ["FREUD_QUOTA_EXEC"] = str(a.quota)
    os.environ["FREUD_GARDES"] = str(a.gardes)
    os.environ["FREUD_MONDE"] = str(a.monde)
    os.environ["FREUD_PLACES"] = str(a.places)
    os.environ["FREUD_INERTES"] = str(a.inertes)
    os.environ["FREUD_PROPOSITIONS"] = str(a.propositions)
    os.environ["FREUD_JETONS_REELS"] = str(a.jetons_reels)
    os.environ["FREUD_ORDO"] = a.ordo
    os.environ["FREUD_BIBLIOTHEQUE"] = str(a.bibliotheque)
    os.environ["FREUD_RELATIONS"] = str(a.relations)
    os.environ["FREUD_ANIMATIONS"] = str(a.animations)
    os.environ["FREUD_THEORIE"] = str(a.theorie)
    os.environ["FREUD_FONCTIONS"] = str(a.fonctions)
    os.environ["FREUD_TOLERANT"] = str(a.tolerant)
    os.environ["FREUD_UN_APPEL"] = str(a.un_appel)
    os.environ["FREUD_BAC_A_SABLE"] = str(a.bac_a_sable)
    os.environ["FREUD_IMAGE_MORT"] = str(a.image_mort)
    os.environ["FREUD_STAGNATION"] = str(a.stagnation)
    os.environ["FREUD_TEMPERATURE"] = str(a.temperature)
    os.environ["FREUD_KV_BUDGET"] = a.kv_budget
    if a.version == 4 and (a.pensee or a.epoques) and not a.faux:
        sonde_pensee(a)
    from arc_agi import Arcade, OperationMode
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=DOSSIER_JEUX)
    ids = sorted(e.game_id for e in arc.get_environments())
    if a.jeux:
        ids = [i for i in ids if any(i.startswith(v.strip()) for v in a.jeux.split(","))]
    if a.partage:
        garde = json.load(open(os.path.join(RACINE, "jeux_partage.json"), encoding="utf-8"))[a.partage]
        ids = [i for i in ids if i.split("-")[0] in garde]
    if a.journal:
        os.makedirs(a.journal, exist_ok=True)
    t0 = time.time()
    # v4.6 : chaque jeu joue `repetitions` fois dans la meme session (relectures n° 2 : la variance d'un essai a
    # l'autre est forte ; deux passages par jeu doublent les echantillons par heure de GPU, a une concurrence plus
    # proche de l'evaluation reelle)
    taches = [(g, k) for k in range(a.repetitions) for g in ids]
    with ThreadPoolExecutor(a.paralleles) as ex:
        res = list(ex.map(lambda t: joue(t[0], a, a.journal, t[1]), taches))
    os.makedirs(a.sortie, exist_ok=True)
    tag = "v3_%s_b%d" % (datetime.now().strftime("%Y%m%d_%H%M%S"), a.actions)
    json.dump(res, open(os.path.join(a.sortie, tag + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for r in res:
        print("%-14s niveaux %d/%d  actions %4d  tours %3d  fin %-16s score %.2f %% (1,15)  %s"
              % (r["jeu"], r["franchis"], r["niveaux"], r["actions"], r["tours"], r["raison_fin"], 100 * r["score_115"],
                 r["erreur"] or ""))
    from .repl.ordonnanceur import ordonnanceur
    if ordonnanceur() is not None:
        print("ordonnanceur :", ordonnanceur().bilan())
    print("\nSCORE TOTAL v3 : %.2f %% officiel (plafond 1,15) ; %.2f %% au plafond 1  (%d jeux, %.0f s) -> %s"
          % (100 * sum(r["score_115"] for r in res) / max(len(res), 1), 100 * sum(r["score"] for r in res) / max(len(res), 1),
             len(res), time.time() - t0, os.path.join(a.sortie, tag + ".json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
