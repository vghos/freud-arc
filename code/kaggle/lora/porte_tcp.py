#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PORTE TCP (option --lora des notebooks) : relais d'octets 127.0.0.1:<ecoute> -> 127.0.0.1:<vers>, sans rien comprendre du HTTP.

POURQUOI. Les agents du cadre officiel considerent le modele pret des que `<FREUD_LLM_URL>/models` repond, et lancent leurs
parties aussitot. Avec une LoRA, rien ne doit jouer tant que les poids fusionnes ne sont pas poussees dans le serveur (et
verifiees) : le notebook lance donc SGLang sur un port INTERNE (8100) et n'ouvre cette porte sur le port public (8000, celui
que les agents connaissent) qu'une fois l'etape LoRA terminee, reussie ou non. Avant l'ouverture, personne n'ecoute sur 8000 :
les agents voient 'connexion refusee', exactement comme pendant le chargement du modele (leurs gestes de veille continuent).

CE QUE FAIT LE RELAIS (et rien d'autre) : chaque connexion entrante ouvre une connexion vers le serveur et recopie les octets
dans les deux sens. Fin de flux d'un cote = fin d'ecriture transmise a l'autre (demi-fermeture), comme sans relais ; fin du
serveur ou erreur = fermeture des deux cotes. Un client qui part en cours de generation ferme donc la connexion amont, et SGLang
abandonne la requete comme d'habitude. Aucune temporisation (une generation silencieuse peut durer des minutes), aucun tampon
non borne (contre-pression par drain()).

Le notebook le relance s'il tombe (superviseur). Ce fichier n'utilise que la bibliotheque standard.

    python porte_tcp.py --ecoute 8000 --vers 8100
"""
import argparse
import asyncio
import sys
import time

T0 = time.time()
STAT = {"connexions": 0, "en_cours": 0, "octets_aller": 0, "octets_retour": 0, "erreurs_amont": 0}


def log(*a):
    print("[porte %7.1f s] %s" % (time.time() - T0, " ".join(str(x) for x in a)), flush=True)


async def pompe(lecteur, ecrivain, cle):
    """Recopie lecteur -> ecrivain. Rend True si le flux s'est termine proprement, False sur une erreur de connexion."""
    try:
        while True:
            bloc = await lecteur.read(65536)
            if not bloc:
                return True
            STAT[cle] += len(bloc)
            ecrivain.write(bloc)
            await ecrivain.drain()
    except (ConnectionError, OSError):
        return False


def ferme(ecrivain):
    try:
        ecrivain.close()
    except Exception:
        pass


async def relais(lecteur_c, ecrivain_c, hote, port):
    STAT["connexions"] += 1
    STAT["en_cours"] += 1
    taches = []
    ecrivain_s = None
    try:
        try:
            lecteur_s, ecrivain_s = await asyncio.open_connection(hote, port)
        except OSError:
            STAT["erreurs_amont"] += 1
            return
        aller = asyncio.ensure_future(pompe(lecteur_c, ecrivain_s, "octets_aller"))
        retour = asyncio.ensure_future(pompe(lecteur_s, ecrivain_c, "octets_retour"))
        taches = [aller, retour]
        attente = {aller, retour}
        while attente:
            fini, attente = await asyncio.wait(attente, return_when=asyncio.FIRST_COMPLETED)
            if retour in fini:
                break                      # le serveur a fini (ou casse) : tout s'arrete
            if aller in fini:
                if aller.result():
                    # le client n'ecrira plus : on le dit au serveur et on attend la fin de sa reponse
                    try:
                        if ecrivain_s.can_write_eof():
                            ecrivain_s.write_eof()
                    except Exception:
                        pass
                else:
                    break                  # le client a saute : on coupe l'amont (SGLang abandonne la requete)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log("erreur de relais : %s: %s" % (type(e).__name__, str(e)[:200]))
    finally:
        for t in taches:
            if not t.done():
                t.cancel()
        ferme(ecrivain_c)
        if ecrivain_s is not None:
            ferme(ecrivain_s)
        STAT["en_cours"] -= 1


async def principal(a):
    async def sur_connexion(lecteur, ecrivain):
        await relais(lecteur, ecrivain, a.hote, a.vers)

    try:
        serveur = await asyncio.start_server(sur_connexion, a.hote, a.ecoute, backlog=512)
    except OSError as e:
        log("IMPOSSIBLE d'ecouter sur %s:%d : %s" % (a.hote, a.ecoute, e))
        return 3
    log("PORTE OUVERTE %s:%d -> %s:%d" % (a.hote, a.ecoute, a.hote, a.vers))

    async def bilan():
        while True:
            await asyncio.sleep(a.bilan_s)
            log("bilan : %s" % STAT)

    async with serveur:
        tache = asyncio.ensure_future(bilan()) if a.bilan_s > 0 else None
        try:
            await serveur.serve_forever()
        finally:
            if tache is not None:
                tache.cancel()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ecoute", type=int, required=True, help="port public (celui des agents)")
    ap.add_argument("--vers", type=int, required=True, help="port interne du serveur SGLang")
    ap.add_argument("--hote", default="127.0.0.1")
    ap.add_argument("--bilan-s", dest="bilan_s", type=int, default=900, help="secondes entre deux lignes de bilan (0 : aucune)")
    a = ap.parse_args()
    try:
        code = asyncio.run(principal(a))
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
