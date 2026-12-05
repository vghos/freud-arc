# Que fait le modele de ses requetes sans action ? Classe le code de chaque appel python depuis *_requests.jsonl (reponses relues dans l'historique suivant).
# Usage : python analyse/requetes_sans_action.py [bras] ; ecrit analyse/requetes_sans_action_<bras>.json
import ast, collections, glob, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
R = "E:/arc-agi-3/resultats_kaggle/banc_31/"
bras = sys.argv[1] if len(sys.argv) > 1 else "banc-r416n22mem"
F = sorted(glob.glob(R + bras + "/*_p0_requests.jsonl"))
CAT = [
    ("animation", re.compile(r"animation|timeline")),
    ("frame_diff", re.compile(r"frame_diff|previous_frame|prev_frame|\.previous|history\[")),
    ("segmentation", re.compile(r"segmentation|\.segments|\.nodes|connected|label\(")),
    ("simulateur", re.compile(r"\bdef \w*(sim|step|solve|bfs|search|plan|path|predict|model|apply|move)\w*\(|\bdeque\b|heapq|\bbfs\b|itertools")),
    ("fonction", re.compile(r"\bdef \w+\(")),
    ("ascii/grille", re.compile(r"\.ascii|\.crop|\.grid|_grid|current_frame|\.level|\.step|print\(")),
]


def code_de(tc):
    a = (tc.get("function") or {}).get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return a
    return (a or {}).get("code", "") if isinstance(a, dict) else ""


cats = collections.Counter()
jetons = collections.Counter()
suite = collections.Counter()    # categorie de l'appel sans action qui suit immediatement une action
serie = collections.Counter()    # longueur des series sans action apres une action
sorties = collections.Counter()
vus = 0
for f in F:
    ids = set()
    prec = None
    rang = 0
    for l in open(f, encoding="utf-8"):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        m = d.get("messages") or []
        # derniers appels nouveaux de cet historique
        for x in m[-6:]:
            if x.get("role") != "assistant":
                continue
            for tc in x.get("tool_calls") or []:
                i = tc.get("id")
                if i in ids:
                    continue
                ids.add(i)
                code = code_de(tc)
                r = x.get("reasoning_content") or ""
                vus += 1
                agit = bool(re.search(r"\baction\(|\baction\s*=|plan\b.*action", code)) and "action(" in code
                if agit:
                    c = "AVEC action"
                    if rang:
                        serie[min(rang, 8)] += 1
                    rang = 0
                else:
                    c = "autre"
                    for nom, rx in CAT:
                        if rx.search(code):
                            c = nom
                            break
                    if prec == "AVEC action":
                        suite[c] += 1
                    rang += 1
                cats[c] += 1
                jetons[c] += len(r) + len(code)
                prec = c
tc = sum(jetons.values())
print(bras, len(F), "parties,", vus, "appels distincts")
for k, v in cats.most_common():
    print("  %-14s %6d  %5.1f %% des appels  %5.1f %% des caracteres  moy %6d car | juste apres une action %5d" % (k, v, 100 * v / vus, 100 * jetons[k] / tc, jetons[k] / v, suite[k]))
print("series sans action entre deux actions :", sorted(serie.items()))
json.dump({"cats": cats, "jetons": jetons, "suite": suite, "serie": serie}, open("E:/arc-agi-3/analyse/requetes_sans_action_%s.json" % bras, "w"))
