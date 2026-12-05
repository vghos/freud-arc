# -*- coding: utf-8 -*-
"""
CLIENT DU RAISONNEUR — UN SERVEUR COMPATIBLE OPENAI (vLLM), RIEN D'AUTRE

POURQUOI SI PEU : hors ligne sur Kaggle, le raisonneur est un serveur vLLM local
(http://127.0.0.1:8000/v1). Une seule route sert : /chat/completions. Le client
n'a donc besoin que de urllib — pas de dependance de plus a embarquer en roue.

TROIS CHOSES COMPTENT ICI
  - le TEMPS : chaque appel a une echeance ; un appel qui depasse est perdu,
    pas attendu (9 h pour ~110 jeux : un jeu ne doit pas bloquer les autres) ;
  - la REPRISE : une erreur reseau passagere est retentee deux fois, pas plus ;
  - le DECOMPTE : jetons d'entree et de sortie cumules, par jeu. C'est le
    budget du raisonnement, au meme titre que les actions sont le budget du jeu.

Le modele « thinking » de Qwen ecrit son raisonnement puis sa reponse ; vLLM
peut les separer (reasoning_content). On lit la reponse, et a defaut on retire
nous-memes le bloc <think>...</think>.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
import zlib

BALISE_PENSEE = re.compile(r"<think>.*?</think>", re.S)


def boucle(texte):
    """v4.39 (relecture n° 9, Argon L2 et Sonnet B1) : vrai si la fin d'une reflexion tourne en rond. Les 80 derniers
    caracteres reviennent au moins 3 fois dans les 3 000 derniers (sb26, appel 10 : le meme paragraphe jusqu'a 16 384
    jetons), ou ces 3 000 caracteres se compriment a moins de 18 % (une boucle a peine variee)."""
    queue_ = texte[-3000:]
    if len(queue_) < 1500:
        return False
    if queue_.count(queue_[-80:]) >= 3:
        return True
    octets = queue_.encode("utf-8", "ignore")
    return len(zlib.compress(octets)) < 0.18 * len(octets)


class Raisonneur(object):
    def __init__(self, url="http://127.0.0.1:8000/v1", modele="freud", max_jetons=4096, temperature=0.6,
                 echeance_s=600.0, extra=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.modele = modele
        self.max_jetons = max_jetons
        self.temperature = temperature
        self.echeance_s = echeance_s
        self.extra = dict(extra or {})     # champs de requete en plus (chat_template_kwargs, top_p...)
        self.coupees = 0                   # reponses arretees par la limite de jetons (finish_reason = length)
        self.jetons_entree = 0
        self.jetons_sortie = 0
        self.appels = 0
        self.echecs = 0
        self.secondes = 0.0

    def demande(self, messages, max_jetons=None):
        """Rend le texte de la reponse (sans le raisonnement), ou None si echec."""
        requete = {"model": self.modele, "messages": messages, "temperature": self.temperature,
                   "max_tokens": max_jetons or self.max_jetons}
        requete.update(self.extra)
        corps = json.dumps(requete).encode("utf-8")
        t0 = time.time()
        for essai in range(3):
            try:
                req = urllib.request.Request(self.url, data=corps, headers={"Content-Type": "application/json"})
                rep = json.loads(urllib.request.urlopen(req, timeout=self.echeance_s).read())
                u = rep.get("usage", {})
                self.jetons_entree += int(u.get("prompt_tokens", 0))
                self.jetons_sortie += int(u.get("completion_tokens", 0))
                self.appels += 1
                self.secondes += time.time() - t0
                msg = rep["choices"][0]["message"]
                if rep["choices"][0].get("finish_reason") == "length":
                    self.coupees += 1
                texte = msg.get("content") or ""
                # Qwen3-Thinking-2507 : le gabarit ouvre lui-meme la reflexion, la sortie
                # ne porte donc que la balise FERMANTE. La reponse est apres la derniere.
                if "</think>" in texte:
                    texte = texte.rsplit("</think>", 1)[1]
                return BALISE_PENSEE.sub("", texte).strip()
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, ValueError):
                time.sleep(2.0 * (essai + 1))
        self.echecs += 1
        self.secondes += time.time() - t0
        return None

    def _flux(self, requete):
        """v4.39 : la meme requete, lue EN FLUX ; coupee des que la reflexion tourne en rond (fin = « boucle »).
        Rend la reponse au meme format que message(), ou leve une exception (message() repasse alors sans flux)."""
        requete = dict(requete, stream=True, stream_options={"include_usage": True})
        req = urllib.request.Request(self.url, data=json.dumps(requete).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        rep = urllib.request.urlopen(req, timeout=self.echeance_s)
        texte, pensee, appels, fin, usage, vu = [], [], {}, None, {}, 0
        try:
            for brut in rep:
                ligne = brut.decode("utf-8", "replace").strip()
                if not ligne.startswith("data:"):
                    continue
                donnee = ligne[5:].strip()
                if donnee == "[DONE]":
                    break
                morceau = json.loads(donnee)
                if morceau.get("usage"):
                    usage = morceau["usage"]
                for ch in morceau.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        texte.append(d["content"])
                    p = d.get("reasoning_content") or d.get("reasoning")
                    if p:
                        pensee.append(p)
                    for tc in d.get("tool_calls") or []:
                        a = appels.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                                    "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            a["id"] = tc["id"]
                        f = tc.get("function") or {}
                        if f.get("name"):
                            a["function"]["name"] = f["name"]
                        if f.get("arguments"):
                            a["function"]["arguments"] += f["arguments"]
                    if ch.get("finish_reason"):
                        fin = ch["finish_reason"]
                n = sum(len(x) for x in pensee)
                if not appels and n - vu >= 500:
                    vu = n
                    if boucle("".join(pensee)):
                        fin = "boucle"
                        self.boucles = getattr(self, "boucles", 0) + 1
                        break
        finally:
            rep.close()                      # client parti : le serveur arrete de generer (requete abandonnee)
        p = "".join(pensee)
        if not usage:
            usage = {"completion_tokens": int((len(p) + sum(len(x) for x in texte)) / 3.6)}
        return dict(texte="".join(texte), appels=[appels[k] for k in sorted(appels)], raisonnement=p, fin=fin,
                    usage=usage)

    def message(self, messages, outils=None, max_jetons=None, sans_reflexion=False):
        """Agent v4 : la reponse COMPLETE (texte, appels d'outils, raisonnement, fin), ou None si echec.
        sans_reflexion (v4.4) : cet appel-la seulement, reflexion coupee (reponse forcee apres un plafond)."""
        requete = {"model": self.modele, "messages": messages, "temperature": self.temperature,
                   "max_tokens": max_jetons or self.max_jetons}
        if outils:
            requete["tools"] = outils
            requete["tool_choice"] = "auto"
        requete.update(self.extra)
        if sans_reflexion:
            kw = dict(requete.get("chat_template_kwargs") or {})
            kw["enable_thinking"] = False
            requete["chat_template_kwargs"] = kw
        if os.environ.get("FREUD_FLUX", "0") == "1" and not sans_reflexion:
            t0 = time.time()
            try:
                r = self._flux(requete)
                u = r["usage"]
                self.jetons_entree += int(u.get("prompt_tokens", 0) or 0)
                self.jetons_sortie += int(u.get("completion_tokens", 0) or 0)
                self.appels += 1
                self.secondes += time.time() - t0
                if r["fin"] == "length":
                    self.coupees += 1
                return r
            except Exception as e:                   # flux illisible : la meme requete, sans flux (ci-dessous)
                self.derniere_erreur = "flux : %r" % (e,)
                self.replis_flux = getattr(self, "replis_flux", 0) + 1
        corps = json.dumps(requete).encode("utf-8")
        t0 = time.time()
        for essai in range(3):
            try:
                req = urllib.request.Request(self.url, data=corps, headers={"Content-Type": "application/json"})
                rep = json.loads(urllib.request.urlopen(req, timeout=self.echeance_s).read())
                u = rep.get("usage", {})
                self.jetons_entree += int(u.get("prompt_tokens", 0))
                self.jetons_sortie += int(u.get("completion_tokens", 0))
                self.appels += 1
                self.secondes += time.time() - t0
                ch = rep["choices"][0]
                if ch.get("finish_reason") == "length":
                    self.coupees += 1
                m = ch["message"]
                return dict(texte=m.get("content") or "", appels=m.get("tool_calls") or [],
                            raisonnement=m.get("reasoning_content") or m.get("reasoning") or "",
                            fin=ch.get("finish_reason"), usage=u)
            except urllib.error.HTTPError as e:
                self.derniere_erreur = "HTTP %s : %s" % (e.code, e.read()[:400])
                time.sleep(2.0 * (essai + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, ValueError) as e:
                self.derniere_erreur = repr(e)[:300]
                time.sleep(2.0 * (essai + 1))
        self.echecs += 1
        self.secondes += time.time() - t0
        return None

    def bilan(self):
        return dict(appels=self.appels, echecs=self.echecs, coupees=self.coupees, jetons_entree=self.jetons_entree,
                    jetons_sortie=self.jetons_sortie, secondes=round(self.secondes, 1))


def extrait_json(texte):
    """Le DERNIER objet JSON equilibre du texte (le modele peut en ecrire plusieurs en
    reflechissant ; c'est la conclusion qui compte). None si aucun ne se lit."""
    if not texte:
        return None
    fins = [i for i, ch in enumerate(texte) if ch == "}"]
    for fin in reversed(fins):
        profondeur = 0
        for debut in range(fin, -1, -1):
            if texte[debut] == "}":
                profondeur += 1
            elif texte[debut] == "{":
                profondeur -= 1
                if profondeur == 0:
                    try:
                        return json.loads(texte[debut:fin + 1])
                    except ValueError:
                        break
    return None
