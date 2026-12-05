# -*- coding: utf-8 -*-
"""TEST v4.32 (H8) : la fenetre glissante (FREUD_FENETRE=K).

Un faux modele pietine sur ls20 : 3 appels d'outil (dont un qui ecrit dans les notes, un qui joue), puis une conclusion
d'etape. On verifie, sur ce que le modele RECOIT a chaque appel :
  - la consigne, puis UN message de registres compose par le code (statut, image du plateau courant, notes,
    conclusions d'etape), puis au plus K appels, chacun suivi de sa reponse d'outil, reflexion comprise ;
  - le dernier appel montre est bien le precedent ; aucun message d'etape ni conclusion brute dans la fenetre ;
  - aucune compaction en 100 appels, et un contexte borne ;
  - avec la relance (H6) : le texte STALL arrive dans les registres, sans parler de compaction, et la relance revient ;
  - sans l'option : la conversation en epoques d'avant (compaction, messages d'etape).

    python analyse/test_fenetre.py
"""
import json
import logging
import os
import sys

os.environ["FREUD_NOMS_PARLANTS"] = "1"
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from arc_agi import Arcade, OperationMode                        # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4, _jetons          # noqa: E402


def texte(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


class Pietine(object):
    """3 appels d'outil puis une conclusion ; la reflexion porte le numero de l'appel."""
    def __init__(self):
        self.n, self.vus = 0, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.n += 1
        self.vus.append([dict(m) for m in messages])
        if self.n % 4 == 0:
            return dict(texte="CONCL-%d: the blue thing moves when I press UP" % self.n, appels=[],
                        raisonnement="R%d end of step" % self.n, fin="stop")
        if self.n % 4 == 1:
            code = "notes['seen'] = notes.get('seen', 0) + 1\nprint('noted %d')" % self.n
        elif self.n % 4 == 2:
            code = "act('UP')\nprint('up %d')" % self.n
        else:
            code = "print('look %d')" % self.n
        return dict(texte="", raisonnement="R%d " % self.n + "thinking " * 50, fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": code})}}])


arc = Arcade(operation_mode=OperationMode.OFFLINE,
             environments_dir=os.path.join(RACINE, "data", "competition", "environment_files"))
echecs = []


def verifie(nom, condition, detail=""):
    print("  %-74s %s %s" % (nom, "OK" if condition else "ECHEC", detail))
    if not condition:
        echecs.append(nom)


def joue(fenetre, relance=0, tours=100):
    os.environ["FREUD_FENETRE"] = str(fenetre)
    os.environ["FREUD_RELANCE"] = str(relance)
    m = Pietine()
    p = PartieV4(arc.make("ls20"), "ls20", raisonneur=m, actions_max=400, tours_max=tours,
                 echeance_jeu_s=600, images=True, noms=True, pensee=1, contexte_max=65536, epoques=True)
    r = p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    return p, r, m


K = 3
print("AVEC la fenetre (K = %d)" % K)
p, r, m = joue(K)
forme_ok, k_ok, rep_ok, pensee_ok, image_ok, dernier_ok = True, True, True, True, True, True
for i, ctx in enumerate(m.vus):
    if ctx[0]["role"] != "system" or ctx[1]["role"] != "user" or "STATUS:" not in texte(ctx[1]):
        forme_ok = False
    if not (isinstance(ctx[1].get("content"), list) and any(c.get("type") == "image_url" for c in ctx[1]["content"])):
        image_ok = False
    reste = ctx[2:]
    if any(x["role"] == "user" for x in reste) or any(x["role"] == "assistant" and not x.get("tool_calls")
                                                     for x in reste):
        forme_ok = False
    assist = [x for x in reste if x["role"] == "assistant"]
    if len(assist) > K:
        k_ok = False
    for j, x in enumerate(reste):
        if x["role"] == "assistant" and (j + 1 >= len(reste) or reste[j + 1]["role"] != "tool"):
            rep_ok = False
        if x["role"] == "assistant" and not (x.get("reasoning_content") or "").startswith("R"):
            pensee_ok = False
    # l'appel precedent (s'il etait un appel d'outil) est le dernier montre
    prec = i                       # numero (1-based) de l'appel precedent = i
    if i >= 1 and prec % 4 != 0 and assist:
        if not assist[-1]["reasoning_content"].startswith("R%d " % prec):
            dernier_ok = False
verifie("forme : consigne, registres (STATUS), puis seulement des appels d'outil", forme_ok)
verifie("l'image du plateau courant est dans les registres a chaque appel", image_ok)
verifie("au plus K appels dans la fenetre", k_ok, "max %d" % max(len([x for x in c if x["role"] == "assistant"])
                                                                for c in m.vus))
verifie("chaque appel montre est suivi de sa reponse d'outil", rep_ok)
verifie("la reflexion des appels de la fenetre est rendue", pensee_ok)
verifie("le dernier appel montre est l'appel precedent", dernier_ok)
reg = [texte(c[1]) for c in m.vus]
verifie("les notes du modele sont dans les registres", any("YOUR NOTES:" in t and '"seen"' in t for t in reg[5:]))
verifie("les conclusions d'etape sont dans les registres", any("CONCL-4" in t for t in reg[5:9]))
verifie("aucune compaction en %d appels" % len(m.vus), r["stats"].get("epoques", 0) == 0 and len(m.vus) >= 95,
        "epoques %s, appels %d" % (r["stats"].get("epoques"), len(m.vus)))
tailles = [sum(_jetons(x) for x in c) for c in m.vus]
verifie("contexte borne (estime < 12 000 jetons) et stable", max(tailles) < 12000 and max(tailles[50:]) < 2 * max(tailles[:20]),
        "max %d, debut %d" % (max(tailles), max(tailles[:20])))
verifie("la consigne annonce la memoire en fenetre", "MEMORY:" in m.vus[0][0]["content"]
        and "last %d python calls" % K in m.vus[0][0]["content"].replace(chr(10), " "))
verifie("la memoire de la conversation reste bornee", len(p.messages) <= 170, str(len(p.messages)))

print("AVEC la fenetre ET la relance (40)")
p2, r2, m2 = joue(K, relance=40, tours=110)
stall = [i for i, c in enumerate(m2.vus) if "STALL:" in texte(c[1])]
verifie("le texte STALL arrive dans les registres apres 40 appels", bool(stall) and 40 <= stall[0] <= 46, str(stall[:3]))
verifie("...sans annoncer de compaction", bool(stall) and "compacted" not in texte(m2.vus[stall[0]][1]))
verifie("la relance revient (au moins 2) et aucune compaction", r2["stats"].get("relances", 0) >= 2
        and r2["stats"].get("epoques", 0) == 0, "relances %s, epoques %s" % (r2["stats"].get("relances"),
                                                                          r2["stats"].get("epoques")))

print("SANS l'option")
p3, r3, m3 = joue(0, tours=100)
verifie("conversation en epoques : messages d'etape et contexte qui s'allonge",
        any(sum(1 for x in c if x["role"] == "user") >= 2 for c in m3.vus)
        and len(m3.vus[60]) > len(m3.vus[10]), "messages %d -> %d" % (len(m3.vus[10]), len(m3.vus[60])))
verifie("pas de texte MEMORY dans la consigne", "MEMORY:" not in m3.vus[0][0]["content"])
os.environ["FREUD_FENETRE"] = "0"
os.environ["FREUD_RELANCE"] = "0"
print()
print("ECHECS : %s" % (", ".join(echecs) if echecs else "aucun"))
sys.exit(1 if echecs else 0)
