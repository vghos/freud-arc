# -*- coding: utf-8 -*-
"""Tente la soumission d'une version du notebook, une fois par appel ; se verifie contre la liste des soumissions.

HISTORIQUE (14/10, 02 h) : la tache planifiee prevue pour 02 h 03 est morte sans bruit (code 0xC000013A) avant d'avoir
envoye quoi que ce soit ; j'ai alors envoye a la main a 02 h 11 locale (00 h 11 UTC) : la soumission 57160608 est passee.
ATTENTION AU PIEGE DE LECTURE : en competition de code, le CLI n'ecrit pas « Successfully submitted » mais seulement
« 0 submissions remaining today. » — la quantite qui RESTE, apres l'envoi. Je l'ai lu comme un refus. La verite est dans
la liste (`kaggle competitions submissions`), que ce script consulte : c'est lui qui m'a corrige. La regle « un envoi
par jour » se reinitialise a minuit UTC ; un envoi plus tard dans la journee UTC ne perd rien (il retarde la note).

v4.23 (14/10) : version, etiquette et marqueur passes en parametres ; l'etiquette (debut du message) est propre a
chaque soumission, pour que la verification ne confonde pas l'envoi du jour avec un envoi precedent.

    python soumet.py --version 4 --etiquette "FREUD-ARC v5 veille :" --message "..."
        une tentative ; ne fait rien si le marqueur soumission_v<version>.ok existe
"""
import argparse
import datetime
import os
import subprocess
import sys

RACINE = r"E:\arc-agi-3"
K = os.path.join(RACINE, ".venv", "Scripts", "kaggle.exe")
DOSSIER = os.path.join(RACINE, "kaggle", "soumission_v5")
COMP = "arc-prize-2026-arc-agi-3"


def kaggle(*args, delai=300):
    r = subprocess.run([K] + list(args), capture_output=True, text=True, timeout=delai, cwd=RACINE,
                       encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True, help="version du notebook cakpovital/freud-arc-soumission")
    ap.add_argument("--etiquette", required=True, help="debut du message, propre a cette soumission")
    ap.add_argument("--message", required=True, help="suite du message")
    ap.add_argument("--noyau", default="cakpovital/freud-arc-soumission",
                    help="22/10 : le notebook a soumettre (un notebook neuf, apres 7 « system error » sur l'ancien)")
    a = ap.parse_args()
    suffixe = "" if a.noyau == "cakpovital/freud-arc-soumission" else "_" + a.noyau.split("/")[-1]
    if suffixe and "(essai" in a.etiquette:
        # 22/10 : une relance de la MEME version apres une « system error » a son propre marqueur (kaggle/relance_auto.py)
        import hashlib
        suffixe += "_" + hashlib.sha1(a.etiquette.encode("utf-8")).hexdigest()[:8]
    marqueur = os.path.join(DOSSIER, "soumission%s_v%d.ok" % (suffixe, a.version))
    journal = os.path.join(DOSSIER, "soumission%s_v%d.log" % (suffixe, a.version))

    def log(texte):
        with open(journal, "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%SZ"), texte))

    def deja_envoyee():
        """L'etiquette figure-t-elle deja dans la liste ? (le message de succes du CLI n'est pas fiable)"""
        try:
            return a.etiquette in kaggle("competitions", "submissions", COMP, delai=120)
        except Exception as e:
            log("liste des soumissions illisible : %r" % (e,))
            return False

    if os.path.exists(marqueur):
        print("marqueur present : deja envoyee")
        return 0
    if deja_envoyee():
        open(marqueur, "w").write("deja presente\n")
        log("la soumission figure deja dans la liste : marqueur pose, fin")
        print("deja dans la liste : marqueur pose")
        return 0
    try:
        sortie = kaggle("competitions", "submit", COMP, "-k", a.noyau, "-v", str(a.version),
                        "-f", "submission.parquet", "-m", a.etiquette + " " + a.message).strip()
    except Exception as e:
        log("exception pendant l'envoi : %r" % (e,))
        print("exception : %r" % (e,))
        return 1
    log("tentative : " + sortie[-400:].replace("\n", " | "))
    if "400 Client Error" in sortie:
        # le CLI cache le motif ; l'API Python le donne (14/10 : « daily Submission allowance (1) ... 11 hours ») :
        # on le consigne, pour qu'un refus de nuit soit lisible au matin
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            api.competition_submit_code(file_name="submission.parquet", message=a.etiquette + " " + a.message,
                                        competition=COMP, kernel=a.noyau,
                                        kernel_version=a.version)
            log("ENVOYEE par l'API apres le refus du CLI")
        except Exception as e:
            corps = getattr(getattr(e, "response", None), "text", "") or repr(e)
            log("motif du refus : " + corps[:400].replace("\n", " "))
    if "uccessfully submitted" in sortie or deja_envoyee():
        open(marqueur, "w").write(sortie + "\n")
        log("ENVOYEE. Marqueur pose.")
        print("ENVOYEE (verifiee dans la liste)")
        return 0
    print("pas envoyee : " + sortie[-300:])
    return 2


if __name__ == "__main__":
    sys.exit(main())
