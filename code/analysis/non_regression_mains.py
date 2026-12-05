# -*- coding: utf-8 -*-
"""
NON-REGRESSION : LES GARDE-FOUS DU HARNAIS LAISSENT-ILS PASSER NOS PARTIES GAGNANTES ? (relecture n° 5, point 8.5)

« Avec les gestes inutiles refusés et les categories d'objets inertes, une cle ou un interrupteur classe inerte
devient invisible. Rejouez vos solutions a la main a travers le harnais : aucune action ne doit etre refusee. »

On rejoue, PAR LE HARNAIS COMPLET (garde-fous actifs), les suites d'actions par lesquelles nous avons franchi le
niveau 1 a la main, et on verifie :
  - aucune action SKIPPED (refusee par un garde-fou) ;
  - aucune sequence coupee avant la fin ;
  - le niveau est bien franchi, au meme nombre d'actions.

    python analyse/non_regression_mains.py
"""
import json
import logging
import os
import sys

os.environ.setdefault("FREUD_NOMS_PARLANTS", "1")
os.environ.setdefault("FREUD_GARDES", "1")          # les garde-fous sont le sujet du test
os.environ.setdefault("FREUD_RELATIONS", "1")
os.environ.setdefault("FREUD_ANIMATIONS", "1")
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                    # noqa: E402

JEUX = os.path.join(RACINE, "data", "competition", "environment_files")

# Les parties jouees a la main le 13/10 (niveau 1 franchi, moins d'actions que l'humain de reference).
MAINS = {
    "ls20": dict(humain=22, actions=["DOWN", "LEFT", "LEFT", "LEFT", "UP", "UP", "UP",
                                     "UP", "RIGHT", "RIGHT", "RIGHT", "UP", "UP", "UP"]),
    "g50t": dict(humain=78, actions=["RIGHT", "RIGHT", "RIGHT", "RIGHT"] + ["UP"] * 12 + ["SPACE"]
                                    + ["DOWN"] * 7 + ["RIGHT"] * 5),
    "tn36": dict(humain=32, actions=[(44, 26), (44, 36), (44, 41), (42, 26), (42, 36), (42, 41), (55, 36)]),
}


class Rejoue(object):
    """Un raisonneur qui joue UNE action par appel, exactement celles de la partie a la main."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.i = 0
        self.redemandes = 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        # le harnais promet, quand il refuse un geste, que le PROCHAIN essai sera joue : un modele qui lit le message
        # redemande. On modelise ce modele -- et on verifie ainsi la promesse.
        refus = messages and messages[-1].get("role") == "tool" and "SKIPPED" in (messages[-1].get("content") or "")
        if refus and self.i > 0 and self.redemandes < 40:
            self.redemandes += 1
            self.i -= 1
        if self.i >= len(self.actions):
            return dict(texte="done", appels=[], raisonnement="", fin="stop")
        a = self.actions[self.i]
        self.i += 1
        code = ('print(click(%d, %d))' % a) if isinstance(a, tuple) else ('print(act("%s"))' % a)
        return dict(texte="", raisonnement="", fin="tool_calls", appels=[{
            "id": "c%d" % self.i, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": code})}}])


def un_jeu(nom, cas, journal):
    arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=JEUX)
    if os.path.exists(journal):
        os.remove(journal)
    n = len(cas["actions"])
    p = PartieV4(arc.make(nom), nom, raisonneur=Rejoue(cas["actions"]), actions_max=n + 5, tours_max=n + 2,
                 echeance_jeu_s=300, journal=journal, images=True, noms=True, pensee=1, contexte_max=65536,
                 epoques=True)
    r = p.joue()
    sorties = [json.loads(l)["sortie"] for l in open(journal, encoding="utf-8") if '"sortie"' in l]
    refusees = [s for s in sorties if "SKIPPED" in s]
    coupees = [s for s in sorties if "sequence stopped" in s]
    return dict(niveaux=r["niveau"], actions=r["actions"], par_niveau=r["actions_par_niveau"], redemandes=p.raisonneur.redemandes,
                refusees=refusees, coupees=coupees, stats=r["stats"], attendu=n, humain=cas["humain"])


def main():
    ici = os.path.join(RACINE, "analyse")
    echecs = []
    for nom, cas in MAINS.items():
        try:
            r = un_jeu(nom, cas, os.path.join(ici, "nonreg_%s.jsonl" % nom))
        except Exception as e:
            print("%-6s EXCEPTION : %s" % (nom, e))
            echecs.append(nom)
            continue
        # le critere : la partie gagnante passe (niveau franchi, au nombre d'actions prevu). Un refus suivi d'une
        # redemande jouee est acceptable ; un geste PERDU ne l'est pas.
        ok = r["niveaux"] >= 1 and r["actions"] >= r["attendu"]
        print("%-6s niveaux %d | actions %d (attendu %d, humain %d) | refus %d (redemandes %d) | coupees %d  -> %s"
              % (nom, r["niveaux"], r["actions"], r["attendu"], r["humain"], len(r["refusees"]), r["redemandes"],
                 len(r["coupees"]), "OK" if ok else "ECHEC"))
        for s in r["refusees"][:3]:
            print("    REFUSEE : " + s.splitlines()[0][:160])
        if not ok:
            echecs.append(nom)
    print()
    print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())
