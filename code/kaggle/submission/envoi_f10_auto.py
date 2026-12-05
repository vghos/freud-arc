# -*- coding: utf-8 -*-
"""envoi_f10_auto.py (1/11, 23:59 UTC) : envoie F10 des que F9 est notee, selon la regle acceptee par l'utilisateur (« envoie f10 des que f9 tombe »).

  F9 (n° 57879201) notee normalement, score public >= 25  ->  F10 = cakpovital/freud-arc-franzen-f7-f10-25 v1 (E142)
  F9 en erreur, sans score ou sous 25                      ->  F10 = cakpovital/freud-arc-franzen-f7-r416n22mem-d72 v1 (sans crochets ni BLANKFIX)

L'envoi passe par soumet.py (il verifie que la soumission figure dans la liste). En cas de refus (une soumission encore en attente,
limite du jour), nouvel essai toutes les 5 min, 12 fois. Journal : kaggle/soumission_v5/envoi_f10_auto.log.

    python kaggle/soumission_v5/envoi_f10_auto.py            # en arriere-plan : attend, decide, envoie
    python kaggle/soumission_v5/envoi_f10_auto.py --essai    # un seul releve, decision affichee, rien n'est envoye
"""
import datetime
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
PY = os.path.join(RACINE, ".venv", "Scripts", "python.exe")
JOURNAL = os.path.join(ICI, "envoi_f10_auto.log")
REF_F9 = "57879201"
SEUIL = 25.0
F10 = ("cakpovital/freud-arc-franzen-f7-f10-25", "FREUD-ARC F10 :",
       "F9 + 25 places, 27 flux, 129 etats, fenetre 108 k (E142) ; envoi automatique a la note de F9 ; accord de l'utilisateur")
D72 = ("cakpovital/freud-arc-franzen-f7-r416n22mem-d72", "FREUD-ARC F10 (d72) :",
       "F8 + vidange 72 k, envoyee parce que F9 est en erreur ou sous 25 (E142) ; accord de l'utilisateur")


def log(texte):
    ligne = "%s %s" % (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"), texte)
    print(ligne, flush=True)
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(ligne + "\n")


def champ(d, mot):
    for k, v in d.items():
        if mot in k.lower():
            return v
    return None


def releve():
    """(statut, score public) de F9, ou (None, None) si la liste est illisible."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()                       # nouvelle instance : relit le jeton renouvele par kaggle/garde_jeton.py
    api.authenticate()
    for s in api.competition_submissions("arc-prize-2026-arc-agi-3"):
        d = s if isinstance(s, dict) else vars(s)
        if str(champ(d, "ref")) == REF_F9:
            return str(champ(d, "status")), champ(d, "public")
    return None, None


def en_attente(statut):
    return any(m in statut.upper() for m in ("PENDING", "RUNNING", "QUEUED"))


def decide(statut, public):
    """Renvoie la cible (noyau, etiquette, message) selon la regle."""
    try:
        note = float(public)
    except (TypeError, ValueError):
        note = None
    if "COMPLETE" in statut.upper() and note is not None and note >= SEUIL:
        return F10, note
    return D72, note


def envoie(cible):
    noyau, etiquette, message = cible
    for essai in range(1, 13):
        r = subprocess.run([PY, os.path.join(ICI, "soumet.py"), "--noyau", noyau, "--version", "1", "--etiquette", etiquette, "--message", message],
                           capture_output=True, text=True, cwd=RACINE)
        sortie = (r.stdout + r.stderr).strip().replace("\n", " | ")[-300:]
        log("essai %d : %s v1, code %d, %s" % (essai, noyau, r.returncode, sortie))
        if r.returncode == 0:
            return True
        time.sleep(300)
    return False


def main():
    essai = "--essai" in sys.argv
    fin = time.time() + 20 * 3600
    log("depart (%s) : attente de la note de F9 (n° %s)" % ("essai" if essai else "reel", REF_F9))
    while time.time() < fin:
        try:
            statut, public = releve()
        except Exception as e:
            statut, public = None, None
            log("liste illisible : %r" % (e,))
        if statut and not en_attente(statut):
            cible, note = decide(statut, public)
            log("F9 : %s, score public %s -> F10 = %s v1" % (statut, public, cible[0]))
            if essai:
                return 0
            ok = envoie(cible)
            log("FIN : %s" % ("F10 ENVOYEE" if ok else "ECHEC DE L'ENVOI apres 12 essais"))
            return 0 if ok else 3
        if essai:
            log("F9 : %s (en attente) : rien a faire" % statut)
            return 0
        time.sleep(300)
    log("FIN : delai de 20 h ecoule sans note de F9")
    return 4


if __name__ == "__main__":
    sys.exit(main())
