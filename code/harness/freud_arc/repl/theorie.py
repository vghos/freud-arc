# -*- coding: utf-8 -*-
"""
LE CARNET DE THEORIE — LA DISCIPLINE D'HYPOTHESES, TENUE PAR LE CODE (v4.19)

POURQUOI (relectures n° 5, unanimes : Gemini, Kimi, GPT). Jouer a la main ls20, g50t, tn36, sp80 a
montre que l'information etait presque toujours sous les yeux du modele ; ce qui manquait, c'etait de
RELIER les indices et de CHANGER d'hypothese quand une action ne donne rien. Le modele s'entete.

Le remede n'est pas « reflechis mieux » dans la consigne (quatre outils de modelisation, check/plan/goto,
ne sont JAMAIS appeles spontanement). C'est un etat STRUCTURE, tenu dans le REPL :
  - il SURVIT aux compactions (il vit dans le processus, pas dans le fil de la conversation) ;
  - le CODE peut le MESURER (hypotheses non testees, age de la derniere revision) et declencher une
    revision forcee quand le jeu stagne (detecteur de stagnation, travailleur.py) ;
  - le modele le remplit par une petite API, pas en prose libre (qui derive).

Clause de derogation (Kimi) : la revision forcee se leve avec act(..., force=True) — le modele garde
le dernier mot, au prix d'une action. Un garde-fou faux ne doit pas interdire une decouverte.
"""

import time


class Carnet(object):
    def __init__(self):
        self.hypotheses = []       # {id, enonce, pour:[...], contre:[...], statut}
        self.regles = []           # {id, quand, alors, confiance, maj}
        self.inconnues = []        # questions ouvertes (texte)
        self.buts = []             # candidats-buts (texte)
        self.type = None           # famille de jeu nommee (navigation, cle-serrure, programme, boucle, ...)
        self._seq = 0
        self.derniere_maj = -1     # index d'action a la derniere modification du carnet
        self.actions = 0           # miroir local du compteur d'actions (pose par le harnais)

    # ------------------------------------------------------------- l'API du modele
    def _neuf(self, prefixe):
        self._seq += 1
        self.derniere_maj = self.actions
        return "%s%d" % (prefixe, self._seq)

    def hypothese(self, enonce, pour=None, test=None):
        """Pose une hypothese a tester. `test` : l'experience qui la trancherait. Rend son id (ex. 'H3')."""
        i = self._neuf("H")
        h = dict(id=i, enonce=str(enonce)[:200], pour=[str(pour)[:120]] if pour else [], contre=[],
                 statut="candidate", test=str(test)[:160] if test else "")
        self.hypotheses.append(h)
        return i

    def _trouve(self, i):
        for h in self.hypotheses:
            if h["id"] == i:
                return h
        raise KeyError("no hypothesis %r (use carnet() to list them)" % i)

    def pour(self, i, preuve):
        h = self._trouve(i); h["pour"].append(str(preuve)[:120]); self.derniere_maj = self.actions; return i

    def contre(self, i, preuve):
        h = self._trouve(i); h["contre"].append(str(preuve)[:120]); self.derniere_maj = self.actions; return i

    def confirme(self, i):
        self._trouve(i)["statut"] = "confirmee"; self.derniere_maj = self.actions; return i

    def refute(self, i):
        self._trouve(i)["statut"] = "refutee"; self.derniere_maj = self.actions; return i

    def regle(self, quand, alors, confiance="moyenne"):
        """Une regle confirmee (quand -> alors), avec sa confiance. Rend son id (ex. 'R2')."""
        i = self._neuf("R")
        self.regles.append(dict(id=i, quand=str(quand)[:140], alors=str(alors)[:140], confiance=confiance,
                                maj=self.actions))
        return i

    def inconnue(self, question):
        self.inconnues.append(str(question)[:160]); self.derniere_maj = self.actions

    def but(self, candidat):
        self.buts.append(str(candidat)[:160]); self.derniere_maj = self.actions

    def jeu(self, famille, regle_supposee=None):
        """Nomme la FAMILLE du jeu (hypothese de travail, pas un verdict) et, au besoin, la premiere regle supposee."""
        self.type = str(famille)[:60]
        if regle_supposee:
            self.hypothese(regle_supposee, pour="premiere lecture du plateau")
        self.derniere_maj = self.actions
        return self.type

    # ------------------------------------------------------------- ce que le code lit
    def ouvertes(self):
        """Les hypotheses encore candidates (ni confirmees ni refutees).  C'est ce que le detecteur de stagnation
        veut voir grandir : stagner = jouer sans jamais poser ni trancher d'hypothese."""
        return [h for h in self.hypotheses if h["statut"] == "candidate"]

    def resume(self, limite=2200):
        """Le carnet, pour le message d'etape et pour la compaction. Court : c'est un aide-memoire, pas un journal."""
        if not (self.hypotheses or self.regles or self.inconnues or self.buts or self.type):
            return ""
        L = ["THEORY NOTEBOOK (kept by the code; it survives context compaction):"]
        if self.type:
            L.append("  game type (working guess): %s" % self.type)
        if self.buts:
            L.append("  goal candidates: " + " | ".join(self.buts[-3:]))
        conf = [h for h in self.hypotheses if h["statut"] == "confirmee"]
        cand = self.ouvertes()
        ref = [h for h in self.hypotheses if h["statut"] == "refutee"]
        for h in conf[-4:]:
            L.append("  [confirmed] %s (%s)" % (h["enonce"], h["id"]))
        for h in cand[-5:]:
            t = (" -- test: " + h["test"]) if h["test"] else ""
            L.append("  [open] %s (%s)%s" % (h["enonce"], h["id"], t))
        if ref:
            L.append("  [refuted, do NOT retry] " + " ; ".join(h["enonce"] for h in ref[-4:]))
        for r in self.regles[-5:]:
            L.append("  rule %s: when %s -> %s (%s)" % (r["id"], r["quand"], r["alors"], r["confiance"]))
        if self.inconnues:
            L.append("  open questions: " + " | ".join(self.inconnues[-3:]))
        s = chr(10).join(L)
        return s[:limite]

    def etat_pour_transfert(self):
        """Les regles confirmees et le type : ce qui passe au niveau suivant (re-verifie avant d'etre cru)."""
        return dict(type=self.type, regles=list(self.regles),
                    confirmees=[h["enonce"] for h in self.hypotheses if h["statut"] == "confirmee"])

    def nouveau_niveau(self, garder_transfert=True):
        """Au franchissement d'un niveau : les hypotheses du niveau tombent ; les regles confirmees restent comme
        a priori A RE-VERIFIER (leur confiance passe a 'a verifier')."""
        transfert = self.etat_pour_transfert() if garder_transfert else None
        self.hypotheses = []
        self.inconnues = []
        self.buts = []
        if garder_transfert:
            for r in self.regles:
                r["confiance"] = "a verifier"
        else:
            self.regles = []
        self.derniere_maj = self.actions
        return transfert
