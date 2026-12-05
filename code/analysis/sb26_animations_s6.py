# -*- coding: utf-8 -*-
"""sb26 niveau 5 (l74 : 33 SPACE, la longueur de l'animation dite 6 fois) : que lit le modele avec les reglages de S6
(FREUD_ANIM_LONGUE + FREUD_TIMELINE) ? On rejoue les gestes de l74, un appel = un act([...]), et on compte."""
import json, os, re, sys, logging
logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE); sys.path.insert(0, os.path.join(RACINE, "analyse"))
R = json.load(open(os.path.join(RACINE, "kaggle", "soumission_v5", "soumission_s6", "reglages_agent.json")))
R.update(FREUD_GARDES="0", FREUD_QUOTA_EXEC="400", FREUD_AGIR="0", FREUD_FLUX="0", FREUD_JOURNAL_CONTEXTE="0")
if len(sys.argv) > 1 and sys.argv[1] == "s4d":
    R.update(FREUD_ANIM_LONGUE="0", FREUD_RAPPORT2="0")
for k in [k for k in os.environ if k.startswith("FREUD_")]:
    os.environ.pop(k)
os.environ.update(R)
from rejoue_journal import arcade
from freud_arc.repl.harnais_v4 import PartieV4
D = os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "l74", "journal")
f = os.path.join(D, [x for x in os.listdir(D) if x.startswith("sb26-")][0])
pas, niveaux = [], []
cur = None
for l in open(f, encoding="utf-8"):
    x = json.loads(l)
    if "jetons_sortie" in x:
        cur = int(x.get("niveau") or 0)
    elif "sortie" in x and cur is not None and x.get("gestes"):
        g = []
        for v in x["gestes"]:
            g.append(dict(action=v[0], x=v[1], y=v[2]) if v[0] == "ACTION6" else v[0])
        pas.append("for e in %r:\n    r = act(e, force=True)\n    print(r)\n    if 'LEVEL COMPLETED' in r or 'GAME OVER' in r:\n        break" % (g,))
        niveaux.append(cur)


class Script(object):
    def __init__(self, pas):
        self.pas, self.n = pas, 0

    def message(self, messages, outils=None, max_jetons=None, **k):
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{"id": "c%d" % self.n, "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": self.pas[self.n - 1]})}}])


m = Script(pas)
p = PartieV4(arcade().make("sb26"), "sb26", raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=3600,
             images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
p.joue()
sorties = {x.get("tool_call_id"): x.get("content") or "" for x in p.messages if x.get("role") == "tool"}
space, avec, longs = 0, 0, []
for i, niv in enumerate(niveaux):
    if niv != 4:
        continue
    for ligne in sorties.get("c%d" % (i + 1), "").splitlines():
        if ligne.startswith("SPACE"):
            space += 1
            mm = re.search(r"(\d+) of its (\d+) frames kept|all (\d+) frames of this animation|ANIMATION \((\d+) frames", ligne)
            if mm:
                avec += 1
                longs.append(int(next(g for g in mm.groups()[1:] if g)))
print("reglages %s : SPACE au niveau 5 : %d lignes ; la longueur de l'animation y est dite %d fois ; longueurs lues : %s" % (
    sys.argv[1] if len(sys.argv) > 1 else "S6", space, avec, longs[:40]))
