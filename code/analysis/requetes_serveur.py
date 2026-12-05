# -*- coding: utf-8 -*-
"""CHAQUE REQUETE VUE PAR LE SERVEUR (30/10/2026) : lignes ReqTimeStats de serve.log.

POURQUOI. 10,8 M de jetons preremplis pour 4,3 M generes sur la passe de 2 h. Deux questions :
  1. le cache reprend-il la reponse que le modele vient de generer ? Pour chaque requete, on cherche la requete precedente
     de la meme partie (celle dont l'entree + sortie colle le mieux a l'entree courante) et on compare ce qui est repris a
     l'entree seule, puis a l'entree + sortie ;
  2. combien de temps les requetes passent-elles en file, en preremplissage, en decodage ?

    python analyse/requetes_serveur.py [serve.log]
"""
import os
import re
import statistics
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAUT = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h", "serve.log")
LIGNE = re.compile(r"ReqTimeStats\(rid=(\w+), input_len=(\d+), cached_input_len=(\d+), output_len=(\d+), attempts=(\d+).*?"
                   r"queue_duration=([\d.]+)ms, initial_prefill_elapsed=([\d.]+)ms, post_prefill_elapsed=([\d.]+)ms, forward_duration=([\d.]+)ms")


def main():
    chemin = sys.argv[1] if len(sys.argv) > 1 else DEFAUT
    R = []
    for l in open(chemin, encoding="utf-8", errors="replace"):
        m = LIGNE.search(l)
        if m:
            R.append(dict(ent=int(m.group(2)), rep=int(m.group(3)), sor=int(m.group(4)), essais=int(m.group(5)), file=float(m.group(6)) / 1e3,
                          pre=float(m.group(7)) / 1e3, post=float(m.group(8)) / 1e3, tot=float(m.group(9)) / 1e3))
    R = [r for r in R if r["ent"] > 2000]
    print("requetes %d ; entree %.1f M, reprise %.1f M, sortie %.2f M" % (
        len(R), sum(r["ent"] for r in R) / 1e6, sum(r["rep"] for r in R) / 1e6, sum(r["sor"] for r in R) / 1e6))
    nouv = [r["ent"] - r["rep"] for r in R]
    print("recalcule par requete : moyenne %.0f, mediane %.0f ; total %.2f M" % (statistics.mean(nouv), statistics.median(nouv), sum(nouv) / 1e6))
    print("sortie par requete    : moyenne %.0f, mediane %.0f" % (statistics.mean(r["sor"] for r in R), statistics.median(r["sor"] for r in R)))
    print("temps par requete (s) : file %.2f, preremplissage %.2f, decodage %.2f, total %.2f" % (
        statistics.mean(r["file"] for r in R), statistics.mean(r["pre"] for r in R),
        statistics.mean(r["post"] for r in R), statistics.mean(r["tot"] for r in R)))
    print("somme des preremplissages %.0f s ; somme des decodages %.0f s" % (sum(r["pre"] for r in R), sum(r["post"] for r in R)))

    # chainage : la requete precedente de la meme partie est celle dont entree + sortie est juste en dessous de l'entree courante
    ouvertes = []
    classes = dict(sortie_reprise=0, sortie_perdue=0, autre=0)
    perdu = 0
    repris_sortie = []
    for r in R:
        meilleur = None
        for o in ouvertes:
            ecart = r["ent"] - (o["ent"] + o["sor"])
            if 0 <= ecart < 12000 and r["rep"] >= o["ent"] * 0.8 and (meilleur is None or ecart < meilleur[0]):
                meilleur = (ecart, o)
        if meilleur:
            ecart, o = meilleur
            ouvertes.remove(o)
            part = (r["rep"] - o["ent"]) / max(o["sor"], 1)
            repris_sortie.append(part)
            if r["rep"] >= o["ent"] + o["sor"] - 300:
                classes["sortie_reprise"] += 1
            elif r["rep"] <= o["ent"] + 300:
                classes["sortie_perdue"] += 1
                perdu += o["sor"]
            else:
                classes["autre"] += 1
                perdu += o["ent"] + o["sor"] - r["rep"]
        else:
            classes["autre"] += 0
        ouvertes.append(r)
        ouvertes = ouvertes[-30:]
    print("chainage :", classes, "; part de la sortie reprise, quantiles", [round(q, 2) for q in statistics.quantiles(repris_sortie, n=4)] if repris_sortie else [])
    print("jetons de sortie recalcules : %.2f M" % (perdu / 1e6))


if __name__ == "__main__":
    main()
