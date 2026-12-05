#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""garde_jeton.py (27/10) : renouvelle le jeton OAuth du CLI Kaggle AVANT son expiration.

Le SDK (kagglesdk, kaggle_creds.py) ne renouvelle le jeton que 30 min APRES son expiration (access_token_has_expired
compare l'expiration a maintenant - 30 min) : pendant ces 30 min, chaque appel envoie un jeton perime et repond
« Permission denied », et un guetteur devient aveugle sans le dire (27/10, 11:45 et 15:46 UTC). Ce gardien demande un
nouveau jeton (12 h, le defaut du SDK) des qu'il en reste moins de --marge minutes. Il n'importe pas le paquet kaggle (son
import authentifie, et sur un 401 le CLI efface credentials.json). Il n'affiche jamais le jeton. Sur un echec, il s'arrete
avec le code 1 : relancer alors `kaggle auth login --force` (l'utilisateur valide dans le navigateur).

    .venv/Scripts/python.exe kaggle/garde_jeton.py --une-fois --force   # essai : renouvelle tout de suite
    .venv/Scripts/python.exe kaggle/garde_jeton.py --heures 30          # en arriere-plan
"""
import argparse
import re
import sys
import time
from datetime import datetime, timezone

from kagglesdk import KaggleClient, KaggleCredentials, KaggleEnv


def heure():
    return datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC")


def creds(k):
    c = KaggleCredentials.load(client=k)
    if c is None:
        sys.exit("%s pas de ~/.kaggle/credentials.json lisible : lancer kaggle auth login --force" % heure())
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--marge", type=float, default=45, help="renouveler quand il reste moins de tant de minutes")
    p.add_argument("--pas", type=float, default=10, help="minutes entre deux regards")
    p.add_argument("--heures", type=float, default=30, help="duree de garde")
    p.add_argument("--une-fois", action="store_true")
    p.add_argument("--force", action="store_true", help="renouveler au premier regard quelle que soit l'expiration")
    a = p.parse_args()
    fin, force = time.time() + a.heures * 3600, a.force
    while True:
        with KaggleClient(env=KaggleEnv.PROD) as k:
            c = creds(k)
            avant = c._access_token_expiration
            reste = (avant - datetime.now(timezone.utc)).total_seconds() / 60 if avant else -1
            if force or reste < a.marge:
                try:
                    c.refresh_access_token()
                except Exception as e:
                    motif = re.sub(r"[A-Za-z0-9_\-.]{30,}", "<masque>", "%s: %s" % (type(e).__name__, e))[:300]
                    sys.exit("%s ECHEC du renouvellement (%s) ; expiration %s ; relancer kaggle auth login --force"
                             % (heure(), motif, avant))
                print("%s renouvele : expirait %s, expire %s" % (heure(), avant, c._access_token_expiration), flush=True)
        if a.une_fois or time.time() > fin:
            return
        force = False
        time.sleep(a.pas * 60)


if __name__ == "__main__":
    main()
