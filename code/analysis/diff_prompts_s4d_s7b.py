# -*- coding: utf-8 -*-
"""S7b (toutes les corrections) = 10,59 contre 14,47 pour S4d. Qu'est-ce que le modele VOIT de different ?
On rejoue les memes appels de l74 (le code reel du modele) dans le harnais, une fois avec les reglages de S4d, une fois
avec ceux de S7b, et on capture tout ce qui est envoye au modele : consigne (message system), description des outils,
messages d'etape, sorties d'outil. Sortie : tailles par appel et fichiers texte a comparer.

    python analyse/diff_prompts_s4d_s7b.py [jeu] [appels]
"""
import json
import logging
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
JEU = sys.argv[1] if len(sys.argv) > 1 else "ls20"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SORTIE = os.path.join(RACINE, "analyse", "sorties_tests", "diff_prompts")
os.makedirs(SORTIE, exist_ok=True)


def reglages(dossier):
    import ast, glob, re
    nb = json.load(open(glob.glob(os.path.join(RACINE, "kaggle", "soumission_v5", dossier, "*.ipynb"))[0], encoding="utf-8"))
    src = "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"])
    return ast.literal_eval(re.search(r"env\.update\((\{'FREUD_AGENT'.*?\})\)", src, re.S).group(1))


def codes(jeu):
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
    f = os.path.join(d, [x for x in os.listdir(d) if x.startswith(jeu + "-")][0])
    out = []
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            for a in (x.get("appels") or []):
                try:
                    dd = json.loads(a)
                except (ValueError, TypeError):
                    continue
                if "code" in dd:
                    out.append(dd["code"])
                elif "actions" in dd:
                    out.append("print(act(%r))" % (list(dd["actions"]),))
    return out


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.vus, self.outils = pas, 0, [], []

    def message(self, messages, outils=None, max_jetons=None, **k):
        self.vus.append([dict(m) for m in messages])
        self.outils.append(outils)
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="(raisonnement)", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def texte(c):
    if isinstance(c, list):
        return "\n".join(p.get("text", "[IMAGE]") if p.get("type") == "text" else "[IMAGE]" for p in c)
    return c or ""


def joue(nom, regl):
    for k in [k for k in os.environ if k.startswith("FREUD_")]:
        os.environ.pop(k)
    regl = dict(regl)
    regl.update(FREUD_FLUX="0", FREUD_LLM_URL="")
    os.environ.update(regl)
    for m in list(sys.modules):
        if m.startswith("freud_arc"):
            del sys.modules[m]
    logging.disable(logging.INFO)
    from rejoue_journal import arcade
    from freud_arc.repl.harnais_v4 import PartieV4
    pas = codes(JEU)[:N]
    m = Script(pas)
    p = PartieV4(arcade().make(JEU), JEU, raisonneur=m, actions_max=3000, tours_max=N + 2, echeance_jeu_s=1800,
                 images=True, noms=True, pensee=1, contexte_max=131072, epoques=True,
                 plafond=int(regl.get("FREUD_PLAFOND", "0")), agrandi=4, image_diff=regl.get("FREUD_IMAGE_DIFF") == "1")
    p.joue()
    try:
        p.repl.tue()
    except Exception:
        pass
    msgs = m.vus[-1] if m.vus else []
    with open(os.path.join(SORTIE, "%s_%s.txt" % (nom, JEU)), "w", encoding="utf-8") as f:
        for i, x in enumerate(msgs):
            f.write("===== %d %s =====\n%s\n" % (i, x.get("role"), texte(x.get("content"))))
        f.write("===== OUTILS =====\n%s\n" % json.dumps(m.outils[-1] if m.outils else None, ensure_ascii=False, indent=1))
    tailles = []
    for vus in m.vus:
        tailles.append(sum(len(texte(x.get("content"))) for x in vus))
    systeme = next((texte(x.get("content")) for x in msgs if x.get("role") == "system"), "")
    etapes = [texte(x.get("content")) for x in msgs if x.get("role") == "user"]
    outils_sortie = [texte(x.get("content")) for x in msgs if x.get("role") == "tool"]
    refus = sum(1 for o in outils_sortie if "REFUSED" in o)
    return dict(systeme=len(systeme), outils=len(json.dumps(m.outils[-1] if m.outils else "")),
                etape_moy=sum(map(len, etapes)) / max(1, len(etapes)), sortie_moy=sum(map(len, outils_sortie)) / max(1, len(outils_sortie)),
                total_dernier=tailles[-1] if tailles else 0, appels=len(m.vus), refus=refus,
                outils_noms=[o["function"]["name"] for o in (m.outils[-1] or [])] if m.outils else [])


if __name__ == "__main__":
    a = joue("S4d", reglages("soumission_s4d"))
    b = joue("S7b", reglages("soumission_s7b"))
    for k in a:
        print("%-14s S4d %-28s S7b %s" % (k, a[k], b[k]))
