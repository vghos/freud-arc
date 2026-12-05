#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_preflight.py (30/10) : la section « modele » du pre-vol ThinkingCap (genere_preflight.MODELE_TC), executee en
local sur de petits fichiers factices, avec un faux kagglehub, un faux Drive et une place disque choisie :
  1. disque local assez grand, drafter deja sur le Drive : ThinkingCap sur le disque, drafter relu sur le Drive, liens ;
  2. disque local juste : ce qui ne tient pas (30 Go gardes pour le moteur) va sur le Drive ; cache local vide ensuite ;
  3. tout deja sur le Drive : aucun telechargement ;
  4. le cas reel (207 Go sur la G4, 72 Go sur le Drive, 181,25 Go de ThinkingCap) : le partage tient, sans rien
     supprimer ; et sans la place (60 Go et 72 Go) : arret AVANT tout telechargement ;
  5. un fichier non essentiel qui echoue est ignore (pas de lien), un poids qui echoue arrete.

    python kaggle/colab/test_preflight.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import time
import types
from collections import namedtuple

ICI = os.path.dirname(os.path.abspath(__file__))
H = "lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround/transformers/default/1"
D = "dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1"
FICHIERS = [[H, "config.json", 50], [H, "model-00001-of-00002.safetensors", 4000], [H, "model-00002-of-00002.safetensors", 3000],
            [H, "vocab.json", 70], [D, "config.json", 20], [D, "model.safetensors", 900]]
Usage = namedtuple("Usage", "total used free")


class Arret(Exception):
    pass


def essai(G, racine, libre_local, libre_drive, echecs=(), sur_drive=(), fichiers=FICHIERS, arret_au_telechargement=False):
    """Execute la section ; rend (espace de noms, telechargements demandes, exception)."""
    contenu = os.path.join(racine, "content").replace("\\", "/")
    os.makedirs(contenu + "/kaggle/working", exist_ok=True)
    appels = []

    def model_download(h, path=None):
        appels.append((h, path))
        if arret_au_telechargement:
            raise Arret("telechargement interdit dans ce cas")
        if path in echecs:
            raise RuntimeError("echec simule de %s" % path)
        taille = next(t for hh, n, t in fichiers if hh == h and n == path)
        d = os.path.join(os.environ["KAGGLEHUB_CACHE"], "models", h.replace("/", "__"))
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, path)
        with open(p, "wb") as f:
            f.write(b"x" * taille)
        return p

    kh = types.ModuleType("kagglehub")
    kh.model_download = model_download
    montes = []
    gc = types.ModuleType("google.colab")
    gc.drive = types.SimpleNamespace(mount=lambda p: (montes.append(p), os.makedirs(os.path.join(p, "MyDrive"), exist_ok=True)))
    sys.modules.update({"kagglehub": kh, "google": types.ModuleType("google"), "google.colab": gc})
    for h, n, t in fichiers:                       # fichiers deja copies sur le Drive (le drafter, en vrai)
        if h in sur_drive:
            d = os.path.join(contenu, "drive", "MyDrive", "freud-arc-modeles", h.replace("/", "__"))
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, n), "wb") as f:
                f.write(b"x" * t)

    def disk_usage(p):
        return Usage(10 ** 13, 0, libre_drive if "/drive/" in str(p).replace("\\", "/") + "/" else libre_local)

    faux_shutil = types.SimpleNamespace(disk_usage=disk_usage, copyfile=shutil.copyfile)
    faux_temps = types.SimpleNamespace(time=time.time, sleep=lambda s: None)

    def lien(cible, nom):
        with open(nom, "w") as f:
            f.write(cible)

    code = (G.MODELE_TC.replace("@MODELES@", repr([H, D])).replace("@FICHIERS@", repr(fichiers))
            .replace("os.symlink(", "_lien(")                      # pas de liens symboliques sous Windows sans droits
            .replace("'/content", "'" + contenu).replace("'/kaggle/", "'" + contenu + "/kaggle/"))
    ns = {"os": os, "sys": sys, "time": faux_temps, "shutil": faux_shutil, "NL": "\n", "t0": time.time(), "_lien": lien}
    sortie = sys.stdout
    sys.stdout = open(os.devnull, "w")              # la boucle de progression ecrit sans attendre (sommeil factice)
    try:
        exec(code, ns)
        return ns, appels, montes, None
    except BaseException as e:                      # SystemExit compris
        return ns, appels, montes, e
    finally:
        sys.stdout.close()
        sys.stdout = sortie


def lien_de(racine, h, n):
    return open(os.path.join(racine, "content", "kaggle", "input", "models", *h.split("/"), n)).read()


def main():
    spec = importlib.util.spec_from_file_location("gp", os.path.join(ICI, "genere_preflight.py"))
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    tc = sum(t for h, _, t in FICHIERS if h == H)
    ok = 0

    # 1. disque local assez grand, drafter deja sur le Drive
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=tc + 30e9 + 100, libre_drive=1e9, sur_drive=(D,))
    assert e is None, e
    assert {p for _, p in appels} == {n for h, n, _ in FICHIERS if h == H}, appels      # le drafter n'est pas retelecharge
    for h, n, t in FICHIERS:
        ou = "drive/MyDrive/freud-arc-modeles" if h == D else "modeles"
        p = os.path.join(r, "content", *ou.split("/"), h.replace("/", "__"), n)
        assert os.path.getsize(p) == t, (n, os.path.getsize(p))
        assert ("/drive/" in lien_de(r, h, n)) == (h == D), (n, lien_de(r, h, n))
    assert os.environ["FREUD_PRECHAUFFE"] == "0" and len(montes) == 1
    print("1. disque assez grand : ThinkingCap sur le disque (%d fichiers), drafter relu sur le Drive sans telechargement"
          % len(appels))
    ok += 1
    shutil.rmtree(r, ignore_errors=True)

    # 2. disque juste : 30 Go gardes pour le moteur, le reste sur le Drive
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=30e9 + 4500, libre_drive=6e9, sur_drive=(D,))
    assert e is None, e
    place = {f[1]: ou for f, ou in ns["place"].items() if f[0] == H}
    assert place == {"model-00001-of-00002.safetensors": "local", "model-00002-of-00002.safetensors": "drive",
                     "config.json": "local", "vocab.json": "local"}, place
    assert sum(f[2] for f, ou in ns["place"].items() if ou == "local" and f[0] == H) <= 4500
    assert "/drive/" in lien_de(r, H, "model-00002-of-00002.safetensors")
    assert os.path.getsize(os.path.join(r, "content", "drive", "MyDrive", "freud-arc-modeles", H.replace("/", "__"),
                                        "model-00002-of-00002.safetensors")) == 3000
    restes = [f for _, _, fs in os.walk(os.path.join(r, "content", "kh")) for f in fs]
    assert not restes, restes
    print("2. disque juste : %s ; cache local vide" % ", ".join("%s -> %s" % (n[:14], ou) for n, ou in sorted(place.items())))
    ok += 1
    shutil.rmtree(r, ignore_errors=True)

    # 3. tout deja sur le Drive (seance suivante) : aucun telechargement, meme sans place
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=0, libre_drive=0, sur_drive=(H, D))
    assert e is None and not appels, (e, appels)
    print("3. modele deja sur le Drive : 0 telechargement, aucune place demandee")
    ok += 1
    shutil.rmtree(r, ignore_errors=True)

    # 4. le cas reel : 70 fichiers de ThinkingCap (181,25 Go), 207 Go sur la G4, 72 Go sur le Drive, drafter sur le Drive
    gros = [[H, "model-%05d-of-00070.safetensors" % i, int(181.25e9 / 70)] for i in range(1, 71)] + [[D, "model.safetensors", 900]]
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=207e9, libre_drive=72e9, sur_drive=(D,), fichiers=gros,
                                  arret_au_telechargement=True)
    assert isinstance(e, RuntimeError) and "echec de" in str(e), e      # arrete au 1er telechargement (place deja decidee)
    loc = sum(f[2] for f, ou in ns["place"].items() if ou == "local" and f[0] == H) / 1e9
    drv = sum(f[2] for f, ou in ns["place"].items() if ou == "drive" and f[0] == H) / 1e9
    assert loc <= 177 and 0 < drv <= 67 and abs(loc + drv - 181.25) < 0.01, (loc, drv)
    shutil.rmtree(r, ignore_errors=True)
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=60e9, libre_drive=72e9, sur_drive=(D,), fichiers=gros)
    assert isinstance(e, SystemExit) and "pas assez de place" in str(e) and not appels, (e, appels)
    print("4. cas reel (207 Go sur la G4, 72 sur le Drive) : %.1f Go sur le disque, %.1f Go sur le Drive, rien a supprimer ;"
          " avec 60 Go sur la G4 : arret avant tout telechargement" % (loc, drv))
    ok += 1
    shutil.rmtree(r, ignore_errors=True)

    # 5. echecs : un fichier non essentiel ignore (sans lien), un poids arrete
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=tc + 31e9, libre_drive=1e9, sur_drive=(D,), echecs=("vocab.json",))
    assert e is None, e
    assert not os.path.exists(os.path.join(r, "content", "kaggle", "input", "models", *H.split("/"), "vocab.json"))
    shutil.rmtree(r, ignore_errors=True)
    r = tempfile.mkdtemp(prefix="test_pv_")
    ns, appels, montes, e = essai(G, r, libre_local=tc + 31e9, libre_drive=1e9, sur_drive=(D,),
                                  echecs=("model-00002-of-00002.safetensors",))
    assert isinstance(e, RuntimeError) and "model-00002" in str(e), e
    print("5. vocab.json en echec : ignore, sans lien ; un fichier de poids en echec : arret (RuntimeError)")
    ok += 1
    shutil.rmtree(r, ignore_errors=True)
    print("TEST PRE-VOL : %d/5 PASSENT" % ok)


if __name__ == "__main__":
    main()
