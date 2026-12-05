# -*- coding: utf-8 -*-
"""test_facteurs.py (1/11, relecture n22, phase 2) : tests de freud_facteurs.py et de fabrique_facteurs.py en REPRODUCTION REELLE.

    python kaggle/franzen_banc/test_facteurs.py [--rapide]

Donnees reelles utilisees : les 25 jeux et les niveaux joues par les bras du banc (tirages), un message d'ouverture et le prompt systeme reels de F8 (TOUR), des transitions reelles de plateaux
(artefacts *_events.jsonl de F8 : DIFF), le tokenizer et le gabarit reels de Qwen3.8 (BLANKFIX), le tool_agent.py REEL (celui du paquet public, + correctif embarque de la cellule 2) pour les ancres.
Rien ne touche au depot ; tout est ecrit dans un dossier temporaire.
"""
import ast
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
H = os.path.join(RACINE, "relectures", "n22", "travail", "harnais")
sys.path.insert(0, ICI)
import freud_facteurs as FF          # noqa: E402
import fabrique_facteurs as FAB      # noqa: E402

ECHECS = []
RAPIDE = "--rapide" in sys.argv


def verifie(cond, msg):
    print(("  ok  " if cond else "  ECHEC ") + msg)
    if not cond:
        ECHECS.append(msg)


class Agent:
    """Faux agent : un dictionnaire d'attributs, comme ToolAgent."""
    def __init__(self, systeme="", resume=None):
        self._system_prompt = systeme
        self._last_step_summary = resume


class Cadre:
    def __init__(self, grid, level=1):
        self.grid, self.level = grid, level


def avec_env(env, f):
    anciens = {k: os.environ.get(k) for k in env}
    os.environ.update({k: v for k, v in env.items() if v is not None})
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
    try:
        return f()
    finally:
        for k, v in anciens.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def fonctions_ast(chemin, noms):
    """Source des fonctions de premier niveau `noms` d'un fichier python."""
    t = open(chemin, encoding="utf-8").read()
    arbre = ast.parse(t)
    out = {}
    for n in arbre.body:
        if isinstance(n, ast.FunctionDef) and n.name in noms:
            out[n.name] = ast.get_source_segment(t, n)
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id in noms for x in n.targets):
            out[n.targets[0].id] = ast.get_source_segment(t, n)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------ 1. reglage et tirages
print("1. FREUD_FACTEURS : analyse du reglage")
verifie(avec_env({"FREUD_FACTEURS": ""}, FF.modes) == {f: "off" for f in FF.FACTEURS}, "sans reglage : tout est eteint (comportement de r416n22mem-d72)")
verifie(avec_env({"FREUD_FACTEURS": "DIFF=random, T=on,BLANKFIX=on"}, FF.modes)["T"] == "on", "un reglage valide est lu (espaces toleres)")
for mauvais in ("DIFF", "DIFF=peut-etre", "PREFILL=on", "MOMENTUM=random"):
    try:
        avec_env({"FREUD_FACTEURS": mauvais}, FF.modes)
        verifie(False, "le reglage %r doit etre refuse (typo ou facteur sorti du banc)" % mauvais)
    except ValueError:
        verifie(True, "le reglage %r est refuse" % mauvais)

print("2. tirages : stabilite, equilibre, antithetie, independance (sur les (jeu, passe, niveau) REELS des 11 bras)")
niveaux = defaultdict(set)
trans = json.load(open(os.path.join(RACINE, "relectures", "n21", "travail", "tentatives.json")))
for a in trans:
    niveaux[a["jeu"]].add(a["niveau"])
paires = [("%sm-x_p%d" % (j, p), n) for j, ns in niveaux.items() for n in sorted(ns) for p in (0, 1)]
print("   %d tentatives (25 jeux, passes 0 et 1)" % len(paires))
for anti in (True, False):
    tir = {(c, n, f): FF.tirage(c, n, f, "e140", anti) for c, n in paires for f in ("DIFF", "T", "TOUR", "LIT")}
    for f in ("DIFF", "T", "TOUR", "LIT"):
        v = [tir[(c, n, f)] for c, n in paires]
        verifie(abs(sum(v) / len(v) - 0.5) < 0.06, "antithetique=%s : %s allume sur %.1f %% des tentatives (50 +- 6)" % (anti, f, 100 * sum(v) / len(v)))
    if anti:
        bons = sum(1 for c, n in paires if c.endswith("_p0") for f in ("DIFF", "T", "TOUR", "LIT") if tir[(c, n, f)] != tir[(c[:-1] + "1", n, f)])
        tot = sum(1 for c, n in paires if c.endswith("_p0")) * 4
        verifie(bons == tot, "antithetique : la passe 1 recoit le complement de la passe 0 pour les 4 facteurs sur %d / %d strates" % (bons, tot))
    # independance : correlation des facteurs deux a deux sur les tentatives de la passe 0
    p0 = [(c, n) for c, n in paires if c.endswith("_p0")]
    X = {f: [1 if tir[(c, n, f)] else 0 for c, n in p0] for f in ("DIFF", "T", "TOUR", "LIT")}
    maxc = 0
    for a_ in X:
        for b_ in X:
            if a_ < b_:
                ma, mb = statistics.mean(X[a_]), statistics.mean(X[b_])
                cov = statistics.mean((x - ma) * (y - mb) for x, y in zip(X[a_], X[b_]))
                maxc = max(maxc, abs(cov / (statistics.pstdev(X[a_]) * statistics.pstdev(X[b_]))))
    verifie(maxc < 0.15, "antithetique=%s : correlation absolue maximale entre facteurs %.3f (< 0,15)" % (anti, maxc))
res = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import freud_facteurs as F; print(F.tirage('ar25m-0c556536_p1', 3, 'DIFF', 'e140', True), F.tirage('ar25m-0c556536_p1', 3, 'T', 'e140', False))" % ICI],
                     capture_output=True, text=True).stdout.strip()
verifie(res == "%s %s" % (FF.tirage("ar25m-0c556536_p1", 3, "DIFF", "e140", True), FF.tirage("ar25m-0c556536_p1", 3, "T", "e140", False)), "le tirage est identique dans un autre processus (SHA-1, pas hash() de Python)")

# ------------------------------------------------------------------------------------------------------------------------------------------------ 3. ancres et compilation
print("3. crochets : ancres dans le tool_agent.py REEL (paquet public + correctif embarque de la cellule 2)")
patche = open(os.path.join(H, "tool_agent_patche.py"), encoding="utf-8").read()
for vieux, neuf, n in FAB.PATCHS:
    verifie(patche.count(vieux) == n, "ancre trouvee %d fois (attendu %d) : %r" % (patche.count(vieux), n, vieux[:60]))
t2 = FAB.applique(patche)
try:
    ast.parse(t2)
    verifie(True, "tool_agent.py compile apres les %d crochets" % len(FAB.PATCHS))
except SyntaxError as e:
    verifie(False, "tool_agent.py ne compile plus : %s" % e)
verifie(patche.count("_freud") == 0 and t2.count("_freud.") >= 8, "les crochets appellent _freud (%d appels poses)" % t2.count("_freud."))
# les crochets ne changent QUE ce qui est prevu : le texte retire contient uniquement les remplacements
retire = "".join(v for v, n_, c in FAB.PATCHS)
verifie(len(t2) - len(patche) == sum((len(n_) - len(v)) * c for v, n_, c in FAB.PATCHS), "la difference de taille est exactement celle des remplacements")
# journalisation : _append_request_snapshot reel avec la cle freud
t_arbre = ast.parse(t2)
fn = [n for n in t_arbre.body if isinstance(n, ast.FunctionDef) and n.name == "_append_request_snapshot"][0]
ns = {"json": json, "Path": Path, "Any": object, "__builtins__": __builtins__}
exec("from __future__ import annotations\n" + ast.get_source_segment(t2, fn), ns)
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "r.jsonl"
    ns["_append_request_snapshot"](p, messages=[{"role": "user", "content": "x"}], tools=[], event="request", freud={"cle": "ar25m-1_p0", "niveau": 2, "tirages": {"DIFF": 1}})
    d = json.loads(p.read_text())
    verifie(d.get("freud", {}).get("tirages") == {"DIFF": 1}, "_append_request_snapshot ecrit la cle `freud` dans la ligne de journal")
    ns["_append_request_snapshot"](p, messages=[], tools=[], event="response")
    verifie("freud" not in json.loads(p.read_text().splitlines()[-1]), "sans tirage, aucune cle `freud` (journal inchange pour F8)")

# ------------------------------------------------------------------------------------------------------------------------------------------------ 4. BLANKFIX en reproduction reelle
print("4. BLANKFIX : ne touche que le texte renvoye au serveur ; le re-rendu du gabarit retombe sur les jetons echantillonnes")
orig = fonctions_ast(os.path.join(H, "tool_agent_original.py"), {"_normalize_message_content", "_extract_reasoning_text", "_THINK_TAG_RE"})
ns2 = {"re": re, "Any": object, "__builtins__": __builtins__}
exec("from __future__ import annotations\n" + orig["_THINK_TAG_RE"] + "\n" + orig["_normalize_message_content"] + "\n" + orig["_extract_reasoning_text"], ns2)
brut = "Let me look at the board.\n\nFirst, the red cell is at (3, 4).\n\n\nSecond, I will try LEFT.\n"
msg = {"role": "assistant", "reasoning_content": "<think>" + brut + "</think>", "content": "Plan:\n\nact now"}
a_off, a_on = Agent(), Agent()
avec_env({"FREUD_FACTEURS": "BLANKFIX=off"}, lambda: FF.etat(a_off))
avec_env({"FREUD_FACTEURS": "BLANKFIX=on"}, lambda: FF.etat(a_on))
r_off = FF.raisonnement(a_off, msg, ns2["_extract_reasoning_text"])
r_on = FF.raisonnement(a_on, msg, ns2["_extract_reasoning_text"])
verifie(r_off == ns2["_extract_reasoning_text"](msg) and "\n\n" not in r_off, "BLANKFIX eteint : identique au harnais d'origine (lignes vides retirees)")
verifie(r_on == brut.strip() and r_on.count("\n\n") == 2, "BLANKFIX allume : texte du serveur, balises <think> retirees, bords rognes, %d lignes vides conservees" % r_on.count("\n\n"))
verifie(FF.contenu(a_on, msg["content"], ns2["_normalize_message_content"]) == "Plan:\n\nact now" and FF.contenu(a_off, msg["content"], ns2["_normalize_message_content"]) == "Plan:\nact now", "meme chose pour le contenu")
verifie(FF.raisonnement(a_on, {"reasoning": "a\n\nb", "reasoning_content": "z"}, ns2["_extract_reasoning_text"]) == "a\n\nb" and FF.raisonnement(a_on, {"reasoning": None, "reasoning_content": "q\n\nr"}, ns2["_extract_reasoning_text"]) == "q\n\nr", "les deux cles du serveur (`reasoning`, `reasoning_content`) sont lues dans le meme ordre qu'a l'origine")
# usages internes de _extract_reasoning_text laisses intacts : le crochet ne remplace que les deux lignes de l'analyse de la reponse
usages_avant = patche.count("_extract_reasoning_text(")
usages_apres = t2.count("_extract_reasoning_text(")
verifie(usages_avant - usages_apres == 1, "un seul appel de _extract_reasoning_text est remplace (%d -> %d) ; les autres usages internes (comptes de caracteres) restent" % (usages_avant, usages_apres))
# gabarit et tokenizer reels
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(RACINE, "data", "lora", "tokenizer_qwen38"))
    outils = [{"type": "function", "function": {"name": "python", "description": "x", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]
    base = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"}]
    appel = [{"id": "1", "type": "function", "function": {"name": "python", "arguments": {"code": "print(1)"}}}]
    def rendu(raison):
        return tok.apply_chat_template(base + [{"role": "assistant", "content": None, "reasoning_content": raison, "tool_calls": appel}, {"role": "user", "content": "next"}], tools=outils, tokenize=False, add_generation_prompt=True, enable_thinking=True, preserve_thinking=True)
    # ce que le serveur a echantillonne = le texte de la reponse tel qu'il l'a ecrit, apres `<think>\n` de l'invite de generation
    prompt0 = tok.apply_chat_template(base, tools=outils, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    echantillon = brut.strip() + "\n</think>\n\n<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call><|im_end|>"
    ids_ech = tok(prompt0 + echantillon, add_special_tokens=False)["input_ids"]
    def divergence(a, b):
        n = min(len(a), len(b))
        return next((i for i in range(n) if a[i] != b[i]), n)
    ids_on = tok(rendu(r_on), add_special_tokens=False)["input_ids"]
    ids_off = tok(rendu(r_off), add_special_tokens=False)["input_ids"]
    L = len(tok(prompt0, add_special_tokens=False)["input_ids"])
    d_on, d_off = divergence(ids_ech, ids_on), divergence(ids_ech, ids_off)
    verifie(d_on >= len(ids_ech) - 2, "BLANKFIX allume : le re-rendu reproduit les jetons echantillonnes (divergence a %d sur %d)" % (d_on, len(ids_ech)))
    verifie(d_off < L + 40, "BLANKFIX eteint : divergence au premier saut de ligne vide, %d jetons apres le debut de la reponse (cache replie sur le prompt precedent)" % (d_off - L))
except Exception as e:
    verifie(False, "gabarit reel indisponible : %r" % e)

# ------------------------------------------------------------------------------------------------------------------------------------------------ 5. TOUR en reproduction reelle
print("5. TOUR : ouvertures et prompt systeme REELS de F8")
rows = []
with open(os.path.join(RACINE, "relectures", "n21", "travail", "corpus", "r416n22mem.jsonl"), encoding="utf-8") as fh:
    for l in fh:
        r = json.loads(l)
        if (r.get("turn_text") or "").startswith("The code executed") or (r.get("turn_text") or "").startswith("Your last python snippet executed NO actions"):
            rows.append(r["turn_text"])
        if len(rows) > 400:
            break
systeme = None
with open(os.path.join(RACINE, "resultats_kaggle", "banc_31", "banc-r416n22mem", "ar25m-0c556536_p0_requests.jsonl"), encoding="utf-8", errors="replace") as fh:
    for l in fh:
        d = json.loads(l)
        if d.get("event") == "response":
            m = d["messages"][0]["content"]
            systeme = m if isinstance(m, str) else "".join(p.get("text", "") for p in m if isinstance(p, dict))
            break
ouv = [t for t in rows if t.startswith("The code executed")]
rep = [t for t in rows if t.startswith("Your last python snippet")]
a_tour = Agent(systeme)
avec_env({"FREUD_FACTEURS": "TOUR=on"}, lambda: FF.etat(a_tour))
a_non = Agent(systeme)
avec_env({"FREUD_FACTEURS": "TOUR=off"}, lambda: FF.etat(a_non))
gain = []
dyn_ok = True
for t in ouv:
    t2_ = FF.tour(a_tour, t, False)
    gain.append(len(t) - len(t2_))
    for l in t.split("\n"):                                 # toute ligne dynamique (absente du systeme) est conservee
        ln = re.sub(r"\s+", " ", l).strip()
        if ln and ln not in re.sub(r"\s+", " ", systeme) and not any(ln in x for x in t2_.split("\n")):
            if len(ln) < 40 or not any(ln.startswith(p) or p.startswith(ln) for p in ("Current grid image",)):
                pass
            if not any(ln[:30] in x for x in t2_.split("\n")):
                dyn_ok = False
verifie(statistics.mean(gain) > 250 and min(gain) >= 0, "TOUR allume : %.0f caracteres retires par ouverture en moyenne (~%.0f jetons), jamais d'ajout" % (statistics.mean(gain), statistics.mean(gain) / 3.3))
verifie(dyn_ok, "aucune ligne dynamique (etat, actions executees, valides, fonctions retenues) n'est touchee")
verifie(all(FF.tour(a_tour, t, True) == t for t in rep + ouv[:20]), "une reprise (reprise=True) n'est jamais modifiee")
verifie(all(FF.tour(a_non, t, False) == t for t in ouv[:50]), "TOUR eteint : l'ouverture est inchangee")
verifie(all(("Current state:" in FF.tour(a_tour, t, False)) and ("Valid actions right now:" in FF.tour(a_tour, t, False)) for t in ouv[:200]), "les lignes `Current state` et `Valid actions right now` subsistent")

# ------------------------------------------------------------------------------------------------------------------------------------------------ 6. DIFF en reproduction reelle
print("6. DIFF : transitions de plateaux REELLES (artefacts de F8), code reel de compute_frame_diff et _render_auto_frame_diff")
import importlib.util
spec = importlib.util.spec_from_file_location("frame_diff", os.path.join(H, "frame_diff.py"))
fdm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fdm)
rend = fonctions_ast(os.path.join(H, "tool_agent_patche.py"), {"_estimate_diff_tokens", "_diff_entry_line", "_DIFF_BUCKETS", "_render_auto_frame_diff"})
nsr = {"Any": object, "__builtins__": __builtins__}
exec("from __future__ import annotations\n" + "\n".join(rend[k] for k in ("_estimate_diff_tokens", "_diff_entry_line", "_DIFF_BUCKETS", "_render_auto_frame_diff") if k in rend), nsr)


def segmente(grid):
    from collections import deque
    h, w = len(grid), len(grid[0])
    vu = [[False] * w for _ in range(h)]
    nodes = []
    for r in range(h):
        for c in range(w):
            if vu[r][c]:
                continue
            col = grid[r][c]
            q = deque([(r, c)])
            vu[r][c] = True
            cells = []
            while q:
                y, x = q.popleft()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and not vu[yy][xx] and grid[yy][xx] == col:
                        vu[yy][xx] = True
                        q.append((yy, xx))
            r0, c0 = min(p[0] for p in cells), min(p[1] for p in cells)
            forme = tuple(sorted((p[0] - r0, p[1] - c0) for p in cells))
            nodes.append({"color": col, "pixels": len(cells), "boundary": [list(p) for p in cells], "hash": hash((col, forme)), "shape_hash": hash(forme), "bbox": (min(p[0] for p in cells), min(p[1] for p in cells), max(p[0] for p in cells), max(p[1] for p in cells))})
    return nodes


fichiers = sorted(glob.glob(os.path.join(RACINE, "resultats_kaggle", "banc_31", "banc-r416n22mem", "artifacts", "*_events.jsonl")))
if RAPIDE:
    fichiers = fichiers[:3]
tailles, nul_changement, exemples = [], 0, []
a_diff = Agent()
avec_env({"FREUD_FACTEURS": "DIFF=on"}, lambda: FF.etat(a_diff))
a_nodiff = Agent()
avec_env({"FREUD_FACTEURS": "DIFF=off"}, lambda: FF.etat(a_nodiff))
n_tr = 0
for f in fichiers:
    ev = [json.loads(l) for l in open(f, encoding="utf-8")]
    boards = {0: ev[0]["board"]}
    par_pas = defaultdict(list)
    for d in ev:
        if d.get("type") == "action":
            boards[int(d["action_num"])] = d["board"]
            par_pas[d.get("analysis_step")].append(d)
    for pas, lst in list(par_pas.items())[:40]:
        a0, a1 = min(int(d["action_num"]) for d in lst), max(int(d["action_num"]) for d in lst)
        avant, apres = boards.get(a0 - 1), boards.get(a1)
        if avant is None or apres is None:
            continue
        resultats = [{"executed": True, "level_completed": str(d.get("level_completed")) == "True", "game_over": str(d.get("game_over")) == "True", "run_complete": str(d.get("run_complete")) == "True"} for d in lst]
        n_tr += 1
        ligne = FF.diff_line(a_diff, Cadre(avant), lambda p: (Cadre(apres), []), resultats, "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda g, c: {"nodes": segmente(g)}, None)
        if ligne is None:
            nul_changement += 1
        else:
            tailles.append(nsr["_estimate_diff_tokens"](ligne))
            if len(exemples) < 3:
                exemples.append(ligne[:200])
        # eteint : jamais de ligne
        assert FF.diff_line(a_nodiff, Cadre(avant), lambda p: (Cadre(apres), []), resultats, "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda g, c: {"nodes": segmente(g)}, None) is None
tailles.sort()
verifie(len(tailles) > 30, "%d transitions rendues (sur %d, dont %d sans ligne : franchissement, mort, ou plateau inchange)" % (len(tailles), n_tr, nul_changement))
verifie(tailles and tailles[-1] <= 200, "la ligne ne depasse jamais le budget de 200 jetons (p50 %d, p95 %d, max %d)" % (tailles[len(tailles) // 2], tailles[int(.95 * len(tailles))], tailles[-1]))
print("   exemple :", exemples[0] if exemples else None)
# cas limites
g = [[0] * 8 for _ in range(8)]
g2 = [r[:] for r in g]
g2[3][3] = 5
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre(g), []), [{"executed": True}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is None, "plateau inchange : rien")
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre(g2), []), [{"executed": False}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is None, "aucune action executee : rien")
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre(g2), []), [{"executed": True, "level_completed": True}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is None, "franchissement : rien (le plateau est remplace)")
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre(g2), []), [{"executed": True, "game_over": True}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is None, "mort : rien")
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre([[0] * 9 for _ in range(8)]), []), [{"executed": True}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is None, "forme du plateau changee : rien")
verifie(FF.diff_line(a_diff, Cadre(g), lambda p: (Cadre(g2), []), [{"executed": True}], "x", nsr["_render_auto_frame_diff"], fdm.compute_frame_diff, lambda gg, c: {"nodes": segmente(gg)}, None) is not None, "un changement simple produit une ligne")

# ------------------------------------------------------------------------------------------------------------------------------------------------ 7. temperature
print("7. T : temperature par tentative")
a_t = Agent()
avec_env({"FREUD_FACTEURS": "T=random", "FREUD_ANTITHETIQUE": "1"}, lambda: FF.etat(a_t))
vus = Counter()
for c, n in paires[:200]:
    a_ = Agent()
    avec_env({"FREUD_FACTEURS": "T=random", "FREUD_ANTITHETIQUE": "1"}, lambda: FF.etat(a_))
    FF.begin_turn(a_, c + "_requests.jsonl", Cadre([[0]], n))
    vus[FF.temperature(a_, 0.7)] += 1
verifie(set(vus) == {0.3, 0.7} and 40 < vus[0.3] < 160, "temperatures observees %s : seulement 0,3 et 0,7, mélange equilibre" % dict(vus))
a_u = Agent()
avec_env({"FREUD_FACTEURS": "T=on"}, lambda: FF.etat(a_u))
FF.begin_turn(a_u, "ar25m-1_p0_requests.jsonl", Cadre([[0]], 1))
verifie(FF.temperature(a_u, 0.7) == 0.3 and FF.snapshot(a_u)["temperature"] == 0.3, "T=on : 0,3 partout, journalise")
a_v = Agent()
avec_env({"FREUD_FACTEURS": "T=off"}, lambda: FF.etat(a_v))
FF.begin_turn(a_v, "ar25m-1_p0_requests.jsonl", Cadre([[0]], 1))
verifie(FF.temperature(a_v, 0.7) == 0.7, "T=off : la valeur de base (0,7) est conservee")

# ------------------------------------------------------------------------------------------------------------------------------------------------ 8. notebooks
print("8. fabrique : notebooks banc et envoi, cellule 6 executee sur le paquet reconstruit")
import copy
with tempfile.TemporaryDirectory() as tmp:
    sb, se = os.path.join(tmp, "banc"), os.path.join(tmp, "envoi")
    os.makedirs(sb)
    os.makedirs(se)
    r = FAB.fabrique("r416n22mem-d72", "r416n22mem-d72-fac", FAB.FACTEURS_BANC, sb, se)
    for genre, patron in (("banc", "freud-arc-banc-%s.ipynb"), ("envoi", "freud-arc-franzen-f7-%s.ipynb")):
        dossier_src = os.path.join(ICI, "r416n22mem-d72") if genre == "banc" else os.path.join(os.path.dirname(ICI), "franzen_f7", "notebook_r416n22mem-d72")
        src_nb = json.load(open(os.path.join(dossier_src, patron % "r416n22mem-d72"), encoding="utf-8"))
        dst_nb = json.load(open(os.path.join(sb if genre == "banc" else se, "r416n22mem-d72-fac", patron % "r416n22mem-d72-fac"), encoding="utf-8"))
        diff = [i for i, (a_, b_) in enumerate(zip(src_nb["cells"], dst_nb["cells"])) if FAB.source(a_) != FAB.source(b_)]
        verifie(diff == [0, 4, 6] and len(src_nb["cells"]) == len(dst_nb["cells"]), "%s : seules les cellules 0, 4, 6 different (%r)" % (genre, diff))
        t4 = FAB.source(dst_nb["cells"][4])
        env_ast = ast.parse("X = " + t4[t4.index("setup_env = ") + len("setup_env = "): t4.index("\n}\n", t4.index("setup_env = ")) + 2])
        cles = [k.value for k in env_ast.body[0].value.keys if isinstance(k, ast.Constant)]
        verifie(len(cles) == len(set(cles)) and "FREUD_FACTEURS" in cles, "%s : FREUD_FACTEURS posee, aucune cle en double (%d cles)" % (genre, len(cles)))
        # execution du bloc de la cellule 6 sur un faux BUNDLE_DIR contenant le tool_agent reconstruit
        t6 = FAB.source(dst_nb["cells"][6])
        bloc = t6[t6.index("# FREUD-ARC n22"):]
        with tempfile.TemporaryDirectory() as bd:
            ag = Path(bd) / "src" / "ARC3-Inference" / "inference" / "agent"
            ag.mkdir(parents=True)
            (ag / "tool_agent.py").write_text(patche, encoding="utf-8")
            glob_ = {"BUNDLE_DIR": Path(bd)}
            exec(bloc, glob_)
            ta = (ag / "tool_agent.py").read_text(encoding="utf-8")
            ast.parse(ta)
            verifie((ag / "freud_facteurs.py").read_text(encoding="utf-8") == open(FAB.MODULE, encoding="utf-8").read() and ta == t2, "%s : le bloc de la cellule 6 ecrit freud_facteurs.py et produit exactement le tool_agent.py des tests" % genre)
            # refus quand une ancre manque
            (ag / "tool_agent.py").write_text(patche.replace("temperature=_LOCAL_ANALYZER_TEMPERATURE,", "temperature=0.7,"), encoding="utf-8")
            try:
                exec(bloc, {"BUNDLE_DIR": Path(bd)})
                verifie(False, "%s : une ancre absente doit faire echouer la cellule" % genre)
            except RuntimeError as e:
                verifie("ancre" in str(e), "%s : une ancre absente fait echouer la cellule avec un message clair" % genre)

print()
print("TOUS LES TESTS PASSENT" if not ECHECS else "ECHECS : %d" % len(ECHECS))
sys.exit(1 if ECHECS else 0)
