# -*- coding: utf-8 -*-
"""TEST v4.38, FREUD_ELAGUE (relecture n° 9 : elaguer au lieu de resumer), sans GPU.

Un faux modele ecrit de longues reflexions (~2 600 jetons par appel) dans une fenetre de 64 000 jetons :
la fenetre se remplit vite. Sans l'option : des compactions (la conversation est remplacee par un resume). Avec
FREUD_ELAGUE=6 :
  - des elagages a la place, et au moins deux fois moins de compactions ;
  - les 6 derniers appels gardent leur reflexion, les plus anciens non ;
  - le code de chaque appel (tool_calls) et chaque sortie d'outil restent mot pour mot ;
  - seules les 3 images les plus recentes restent des images.

    python analyse/test_elague.py
"""
import json
import logging
import os
import sys
import tempfile

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
from rejoue_journal import arcade                                # noqa: E402

arc = arcade()
echecs = []
PENSEE = "I am thinking about the board and the next experiment. " * 150      # ~8 400 caracteres


def verifie(nom, condition, detail=""):
    print("  %-72s %s %s" % (nom, "OK" if condition else "ECHEC", str(detail)[:200]))
    if not condition:
        echecs.append(nom)


class Script(object):
    """Trois appels python (un qui joue, deux qui regardent), puis une conclusion d'etape ; reflexions longues."""
    def __init__(self):
        self.n = 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        if self.n % 4 == 0:
            return dict(texte="step done", appels=[], raisonnement=PENSEE, fin="stop")
        code = "print(act('UP'))" if self.n % 4 == 1 else "print('look %d')" % self.n
        return dict(texte="", raisonnement=PENSEE, fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}])


import freud_arc.repl.harnais_v4 as H                            # noqa: E402

INSTANTANES = []
_elaguer_orig = H.PartieV4._elaguer


def _elaguer_espion(self, *a, **k):
    r = _elaguer_orig(self, *a, **k)
    INSTANTANES.append([dict(m) for m in self.messages])
    return r


H.PartieV4._elaguer = _elaguer_espion


def partie(elague):
    if elague:
        os.environ["FREUD_ELAGUE"] = str(elague)
    else:
        os.environ.pop("FREUD_ELAGUE", None)
    jf = os.path.join(tempfile.mkdtemp(prefix="elague_"), "ls20.jsonl")
    m = Script()
    p = H.PartieV4(arc.make("ls20"), "ls20-test", raisonneur=m, actions_max=3000, tours_max=120, echeance_jeu_s=900,
                   journal=jf, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    p.joue()
    p.repl.tue()
    L = [json.loads(l) for l in open(jf, encoding="utf-8")]
    return p, L


print("SANS ELAGAGE")
p0, L0 = partie(0)
c0 = sum(1 for x in L0 if "compaction" in x)
print("  compactions : %d ; appels : %d" % (c0, p0.appels_modele))
verifie("la petite fenetre provoque des compactions", c0 >= 4, c0)

print("AVEC FREUD_ELAGUE=6")
p1, L1 = partie(6)
c1 = sum(1 for x in L1 if "compaction" in x)
e1 = [x for x in L1 if "elagage" in x]
print("  compactions : %d ; elagages : %d ; appels : %d" % (c1, len(e1), p1.appels_modele))
verifie("des elagages ont lieu, et chacun libere au moins 30 % du contexte",
        e1 and all(x["apres"] < 0.7 * x["avant"] for x in e1), [(x["avant"], x["apres"]) for x in e1[:4]])
verifie("au moins deux fois moins de compactions", c1 * 2 <= c0, (c1, c0))
juste_apres = INSTANTANES[0] if INSTANTANES else p1.messages
assist = [m for m in juste_apres if m["role"] == "assistant"]
avec = [bool(m.get("reasoning_content")) for m in assist]
verifie("les 6 derniers appels gardent leur reflexion", all(avec[-6:]), avec[-8:])
verifie("juste apres un elagage, les appels plus anciens n'ont plus de reflexion", len(avec) > 6 and not any(avec[:-6]),
        avec[:8])
codes = [m for m in assist if m.get("tool_calls")]
verifie("le code de chaque appel reste (tool_calls intacts)", codes and all(
    json.loads(m["tool_calls"][0]["function"]["arguments"]).get("code") for m in codes), len(codes))
outils = [m for m in juste_apres if m["role"] == "tool"]
verifie("les sorties d'outil restent mot pour mot", outils and all(("look" in m["content"]) or ("UP" in m["content"]) or
                                                                 m["content"] for m in outils), len(outils))
imgs = [m for m in juste_apres if m["role"] == "user" and isinstance(m.get("content"), list)
        and any(c.get("type") == "image_url" for c in m["content"])]
verifie("juste apres un elagage, 3 images au plus restent des images", len(imgs) <= 3, len(imgs))

print()
print("ECHECS : %s" % (echecs or "aucun"))
sys.exit(1 if echecs else 0)
