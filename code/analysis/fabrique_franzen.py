# -*- coding: utf-8 -*-
"""JEU v8 (28/10) : les tours REUSSIS du harnais de Franzen, au format de train_lora.py (iteration experte).

POURQUOI. La LoRA v6 apprenait nos propres traces (harnais a ~10-11 au classement) : NLL reservee -8 %, aucun gain au
classement. Le plan de la synthese du 28/10 etait « le meilleur harnais d'abord, l'entrainement ensuite » : le meilleur
harnais est celui de Franzen (26-34). On apprend donc au modele SES PROPRES reussites dans CE harnais (iteration experte,
STaR), sur les jeux originaux ET leurs copies perturbees (rotations, recolorations : la piste « cercles et spheres » de
l'utilisateur, appliquee aux donnees).

SOURCES (aucune requete GPU) : trois passes de la solution publique sur nos 25 jeux, deja en local :
  f2h   resultats_kaggle/vague_samedi/franzen2h       (17/10, 2 h, 109 niveaux)
  f50   kaggle/mesure_publique/sortie_franzen         (14/10, 50 min, 54 niveaux)
  fmeta resultats_kaggle/vague_samedi/franzen_meta    (17/10, 50 min, jeux perturbes)
Chaque transcription donne, par tour : la consigne, le message utilisateur (images remplacees par « [image attached] »),
la reflexion, les arguments EXACTS de l'appel d'outil (raw_tool_calls) et le resultat de l'outil. Les plateaux viennent
des evenements (artifacts/*_events.jsonl, un evenement « analysis » par tour) : on redessine l'image du plateau (x10) et
l'image de difference comme le harnais (cases inchangees en bleu nuit (16, 24, 48)).

REGLES (celles de fabrique_donnees.py, adaptees) : seulement les niveaux FRANCHIS ; roles franchit / effet / orientation /
inspection / conclusion ; exclus : reflexion coupee (finish_reason length), erreur Python, refus d'un garde-fou ; poids de
vitesse du niveau (<= 10 reponses x1,5 ; <= 30 x1 ; au-dela x0,5), niveau >= 2 x1,3 ; plafonds par (passe, jeu, niveau),
par jeu, au niveau 1 ; les 5 jeux reserves (et leurs copies perturbees) ne vont qu'a l'evaluation.

    python analyse/fabrique_franzen.py verifie          # compte de jetons du serveur retrouve ? (premieres requetes)
    python analyse/fabrique_franzen.py fabrique [--max_len 12288] [--total 800]
"""
import argparse
import base64
import collections
import io
import json
import multiprocessing
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "analyse"))
sys.path.insert(0, RACINE)
import rendu_qwen as R                                                            # noqa: E402
from fabrique_donnees import RESERVES, ecrit_jeu, fenetre, ids_prompt, texte_cible, verifie_cible   # noqa: E402

PASSES = {
    "f2h": os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen2h"),
    "f50": os.path.join(RACINE, "kaggle", "mesure_publique", "sortie_franzen"),
    "fmeta": os.path.join(RACINE, "resultats_kaggle", "vague_samedi", "franzen_meta"),
}
SECTION = re.compile(r"^\[(SYSTEM PROMPT|USER PROMPT|MODEL RESPONSE META|THINKING|ANALYZER STATUS|ASSISTANT|"
                     r"TOOL CALL: [^\]\n]+|TOOL RESULT: [^\]\n]+)\]$", re.M)
ENTETE = re.compile(r"^--- analysis_step=.*\| tool-agent ---$", re.M)
ETAT = re.compile(r"Current state: step (\d+), level (\d+)\.")
CALIB = re.compile(r"\[prompt_tokens (\d+), images (\d+), text chars (\d+)\]")
IMAGE = "[image attached]"
NUIT = (16, 24, 48)                    # DIFF_UNCHANGED_RGB du harnais
AGRANDI = 10                           # MULTIMODAL_UPSCALE

# schema des parametres de l'outil python (le texte de description vient de l'instantane de requete de chaque passe) ;
# la variante retenue est celle dont le compte de jetons egale prompt_tokens du serveur (sous-commande verifie)
SCHEMAS = {
    # le schema du harnais Duck (Tufalabs/duck-harness@7652836, tool_agent.py, _tools), que le correctif de Franzen ne touche pas
    "duck": {"type": "object", "properties": {"code": {"type": "string", "description": (
        "Python code to run. The snippet is ephemeral and is not saved across tool calls.")}}, "required": ["code"]},
    "code_nu": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
}


# ------------------------------------------------------------------------------------------------ lecture
def _palette():
    from freud_arc.repl.image import PALETTE
    return PALETTE


def png_url(grille, precedente=None):
    """Le plateau en PNG x10 (ou l'image de difference si `precedente` est donnee), en data URL."""
    from PIL import Image
    pal = _palette()
    h, l = len(grille), max(len(r) for r in grille)
    im = Image.new("RGB", (l, h), NUIT if precedente is not None else pal[0])
    px = im.load()
    for i, ligne in enumerate(grille):
        for j, v in enumerate(ligne):
            if precedente is None:
                px[j, i] = pal.get(int(v), pal[0])
            else:
                av = precedente[i][j] if i < len(precedente) and j < len(precedente[i]) else 0
                if av != v:
                    px[j, i] = pal.get(int(v), pal[0])
    im = im.resize((l * AGRANDI, h * AGRANDI), Image.Resampling.NEAREST)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def plateaux(dossier, partie):
    """Les plateaux des evenements « analysis », dans l'ordre (un par tour)."""
    f = os.path.join(dossier, "artifacts", partie + "_events.jsonl")
    out = []
    if not os.path.exists(f):
        return out
    for ligne in open(f, encoding="utf-8"):
        try:
            e = json.loads(ligne)
        except ValueError:
            continue
        if e.get("type") == "analysis":
            b = e.get("board")
            out.append(json.loads(b) if isinstance(b, str) else b)
    return out


def description_outil(dossier):
    for nom in sorted(os.listdir(os.path.join(dossier, "prompts"))):
        t = open(os.path.join(dossier, "prompts", nom), encoding="utf-8", errors="replace").read()
        m = re.search(r"\[AVAILABLE TOOLS\]\n- python: (.*?)\n\n\[MODEL INPUT\]", t, re.S)
        if m:
            return m.group(1).strip()
    raise SystemExit("description de l'outil introuvable dans %s/prompts" % dossier)


def outils(dossier, schema):
    return [{"type": "function", "function": {"name": "python", "description": description_outil(dossier),
                                              "parameters": SCHEMAS[schema]}}]


def sections(bloc):
    marques = list(SECTION.finditer(bloc))
    out = []
    for k, m in enumerate(marques):
        fin = marques[k + 1].start() if k + 1 < len(marques) else len(bloc)
        texte = bloc[m.end():fin]
        if texte.startswith("\n"):
            texte = texte[1:]
        out.append((m.group(1), texte.rstrip("\n")))
    return out


def meta(texte):
    d = {}
    for cle in ("finish_reason", "content_chars", "reasoning_chars", "tool_call_count"):
        m = re.search(r"^%s: (.*)$" % cle, texte, re.M)
        d[cle] = m.group(1).strip() if m else None
    i = texte.find("raw_tool_calls:")
    appels = []
    if i >= 0:
        try:
            appels = json.loads(texte[i + len("raw_tool_calls:"):].strip())
        except ValueError:
            appels = None
    d["appels"] = appels
    return d


def lit_partie(chemin):
    """La partie en tours : chaque tour = consigne, message utilisateur, reponses (reflexion, appels, resultat, etat)."""
    t = open(chemin, encoding="utf-8", errors="replace").read()
    debuts = [m.end() for m in ENTETE.finditer(t)]
    fins = [m.start() for m in ENTETE.finditer(t)][1:] + [len(t)]
    tours = []
    for d, f in zip(debuts, fins):
        tour = dict(systeme=None, utilisateur=None, reponses=[])
        rep = None
        etat = ""          # l'etat de l'analyseur est ecrit AVANT la reponse qu'il decrit (compte du serveur de SA requete)
        for nom, texte in sections(t[d:f]):
            if nom == "SYSTEM PROMPT":
                tour["systeme"] = texte
            elif nom == "USER PROMPT":
                tour["utilisateur"] = texte
            elif nom == "ANALYZER STATUS":
                etat = texte
            elif nom == "MODEL RESPONSE META":
                rep = dict(meta=meta(texte), reflexion="", texte="", resultat=None, etat=etat)
                etat = ""
                tour["reponses"].append(rep)
            elif rep is None:
                continue
            elif nom == "THINKING":
                rep["reflexion"] = texte
            elif nom == "ASSISTANT":
                rep["texte"] = texte
            elif nom.startswith("TOOL RESULT"):
                rep["resultat"] = texte
        tours.append(tour)
    return tours


# ------------------------------------------------------------------------------------------------ messages
def message_utilisateur(texte, courant, precedent):
    """Le message utilisateur avec ses images : le plateau courant apres « Current grid image: », la difference apres
    « Diff image ». Sans plateau connu, les images sont remplacees par du texte (exemple marque sans images)."""
    morceaux = texte.split(IMAGE)
    if len(morceaux) == 1:
        return {"role": "user", "content": texte}, 0
    parts, n = [], 0
    for k, m in enumerate(morceaux):
        if k > 0:
            avant = morceaux[k - 1]
            est_diff = avant.rfind("Diff image") > avant.rfind("Current grid image")
            if courant is None or (est_diff and precedent is None):
                parts.append({"type": "text", "text": "[image]"})
            else:
                parts.append({"type": "image_url", "image_url": {"url": png_url(courant, precedent if est_diff else None)}})
                n += 1
        bout = m.strip("\n") if k > 0 else m.rstrip("\n")
        if bout:
            parts.append({"type": "text", "text": bout})
    return {"role": "user", "content": parts}, n


RELANCE = "Your previous exchange this turn produced no tool call and executed no actions."

# 29/10 : avec --consigne F5, les textes que le harnais F5 a changes ailleurs que dans la consigne (message de tour, sortie
# d'outil du correctif « animation vide ») sont remplaces aussi : le modele apprend sous le texte EXACT du harnais final
REMPLACEMENTS_F5 = [
    ("You may call `action(actions)` more than once in one Python snippet if your search or control loop needs it.",
     "You may call `action(actions)` more than once per snippet, but a no-op may block later calls."),
    ("{'error': 'No animation is available",
     "{'action': None, 'frames': 0, 'steps': [], 'error': 'No animation is available"),
]


def remplace_f5(texte):
    for a, b in REMPLACEMENTS_F5:
        texte = texte.replace(a, b)
    return texte


def message_relance(texte_tour, variante):
    """Le message que le harnais insere entre deux reponses d'un meme tour (vu dans l'instantane de requete ; absent des
    transcriptions) : la phrase de relance, le rappel de la derniere sequence jouee, puis le message du tour a partir de
    « Current state: », SANS image (le serveur ne compte que les images des messages de tour). `variante` : avec ou sans
    la ligne finale « Current grid image: »."""
    i = texte_tour.find("Current state:")
    if i < 0:
        return None
    lignes = [RELANCE]
    m = re.search(r"Executed actions: (.*?)\.\n", texte_tour)
    if m:
        lignes.append("For reference, the most recent executed sequence earlier this turn was: %s." % m.group(1))
    reste = texte_tour[i:].replace(IMAGE, "")
    j = reste.find("Current grid image:")
    if j >= 0:
        reste = reste[:j] + ("Current grid image:" if variante == "ligne" else "")
    reste = re.sub(r"\nDiff image \(.*", "", reste, flags=re.S) if "Diff image" in reste else reste
    return {"role": "user", "content": "\n".join(lignes) + "\n" + reste.rstrip("\n")}


def messages_reponse(rep, k):
    appels = rep["meta"]["appels"] or []
    tcs = [{"id": a.get("id") or "c%d_%d" % (k, j), "type": "function",
            "function": {"name": (a.get("function") or {}).get("name", "python"),
                         "arguments": (a.get("function") or {}).get("arguments", "{}")}} for j, a in enumerate(appels)]
    am = {"role": "assistant", "content": rep["texte"] or "", "reasoning_content": rep["reflexion"] or ""}
    if tcs:
        am["tool_calls"] = tcs
    out = [am]
    for tc in tcs:
        out.append({"role": "tool", "tool_call_id": tc["id"], "content": rep["resultat"] or ""})
    return out


# ------------------------------------------------------------------------------------------------ verification
def verifie(a):
    """Les requetes dont le serveur a donne le compte (ligne de calibration de l'etat qui les precede) : l'historique
    reconstruit (consigne, messages, reflexions passees, resultats d'outil, images) == prompt_tokens du serveur ?
    Seulement avant la premiere vidange de l'historique (contexte < 40 k jetons)."""
    for passe, dossier in PASSES.items():
        o = outils(dossier, a.schema)
        ecarts = []
        for nom in sorted(os.listdir(os.path.join(dossier, "transcripts")))[: a.n_jeux]:
            partie = nom[:-4]
            tours = lit_partie(os.path.join(dossier, "transcripts", nom))
            pl = plateaux(dossier, partie)
            aligne = len(pl) == len(tours)
            msgs, n_ok, prec_niv = [{"role": "system", "content": tours[0]["systeme"]}], 0, None
            niv = 1
            for i, t in enumerate(tours):
                m = ETAT.search(t["utilisateur"] or "")
                if m:
                    niv = int(m.group(2))
                prec = pl[i - 1] if aligne and i > 0 and prec_niv == niv else None
                u, _ = message_utilisateur(t["utilisateur"] or "", pl[i] if aligne else None, prec)
                msgs.append(u)
                prec_niv = niv
                for j, r in enumerate(t["reponses"]):
                    if j > 0 and a.relance != "aucune":
                        mr = message_relance(t["utilisateur"] or "", a.relance)
                        if mr:
                            msgs.append(mr)
                    c = CALIB.search(r["etat"] or "")
                    if c and n_ok < a.n_requetes and int(c.group(1)) < 40000:
                        ecarts.append((partie.split("-")[0], i, j, R.compte_prompt(msgs, o) - int(c.group(1))))
                        n_ok += 1
                    msgs += messages_reponse(r, j)
                if n_ok >= a.n_requetes:
                    break
        print("%-6s schema %s : %d requetes ; ecarts (jeu, tour, reponse, ecart) %s" % (passe, a.schema, len(ecarts), ecarts))


# ------------------------------------------------------------------------------------------------ fabrique
def jeu_de(partie):
    return partie.split("-")[0]


def reserve(jeu):
    return (jeu[:-1] if jeu.endswith("m") and jeu[:-1] in RESERVES else jeu) in RESERVES


def niveaux_franchis(dossier):
    out = {}
    s = os.path.join(dossier, "summary.txt")
    for ligne in open(s, encoding="utf-8"):
        m = re.match(r"\s*(\S+): score=[\d.]+, levels=([\d.]+)/(\d+)", ligne)
        if m:
            out[m.group(1)] = int(float(m.group(2)))
    return out


def traite_partie(args):
    """Les exemples d'une partie (appelee en parallele, un processus par partie)."""
    passe, dossier, nom, schema, max_len, cible_max, consigne = args
    partie = nom[:-4]
    jeu = jeu_de(partie)
    o = outils(dossier, schema)
    tok = R.tokenizer()
    fin_pensee = tok.convert_tokens_to_ids("</think>")
    franchis = niveaux_franchis(dossier).get(partie.rsplit("_p", 1)[0], 0)      # summary.txt : « tr87-cd924810 », sans « _p0 »
    tours = lit_partie(os.path.join(dossier, "transcripts", nom))
    if consigne:
        for t in tours:
            t["utilisateur"] = remplace_f5(t["utilisateur"] or "")
            for r in t["reponses"]:
                r["resultat"] = remplace_f5(r["resultat"] or "")
    pl = plateaux(dossier, partie)
    aligne = len(pl) == len(tours)
    bilan = collections.Counter()
    bilan["tours"] += len(tours)
    if not aligne:
        bilan["sans_images_desaligne"] += 1
    # niveau de chaque tour, reponses par niveau
    niv, courant = [], 1
    for t in tours:
        m = ETAT.search(t["utilisateur"] or "")
        if m:
            courant = int(m.group(2))
        niv.append(courant)
    par_niveau = collections.defaultdict(list)
    for i, t in enumerate(tours):
        for j, _ in enumerate(t["reponses"]):
            par_niveau[niv[i]].append((i, j))
    # roles
    roles = {}
    for l, ix in par_niveau.items():
        if l > franchis:
            continue
        for k, (i, j) in enumerate(ix):
            r = tours[i]["reponses"][j]
            res = r["resultat"] or ""
            if "LEVEL COMPLETED" in res:
                roles[(i, j)] = "franchit"
            elif "-> effect" in res:
                roles[(i, j)] = "effet"
            elif k < 2:
                roles[(i, j)] = "orientation"
            elif not (r["meta"]["appels"] or []) and (r["texte"] or "").strip():
                roles[(i, j)] = "conclusion"
        for k, (i, j) in enumerate(ix):
            if roles.get((i, j)) in ("effet", "franchit"):
                for q in ix[max(0, k - 2):k]:
                    roles.setdefault(q, "inspection")
    # messages de toute la partie, avec le debut de chaque niveau
    msgs_tours = []
    for i, t in enumerate(tours):
        cur = pl[i] if aligne else None
        prec = pl[i - 1] if aligne and i > 0 and niv[i - 1] == niv[i] else None
        u, _ = message_utilisateur(t["utilisateur"] or "", cur, prec)
        msgs_tours.append(u)
    exemples = []
    for (i, j), role in sorted(roles.items()):
        r = tours[i]["reponses"][j]
        mt = r["meta"]
        if mt["appels"] is None:
            bilan["exclu_appels_illisibles"] += 1
            continue
        if mt["finish_reason"] == "length":
            bilan["exclu_pensee_tronquee"] += 1
            continue
        if mt["reasoning_chars"] and mt["reasoning_chars"].isdigit() and int(mt["reasoning_chars"]) != len(r["reflexion"]):
            bilan["exclu_reflexion_incomplete"] += 1
            continue
        res = r["resultat"] or ""
        if "Traceback (most recent call last)" in res:
            bilan["exclu_erreur"] += 1
            continue
        if "BLOCKED" in res or "stop_reason: known_" in res:
            bilan["exclu_refus"] += 1
            continue
        # contexte : consigne, premier message du niveau, puis tout ce qui suit jusqu'a la reponse
        debut = min(k for k in range(len(tours)) if niv[k] == niv[i])
        # 28/10 : --consigne = la consigne EXACTE du harnais qui jouera (F4, relevee dans sa sauvegarde) a la place de celle des
        # passes sources (Franzen d'origine, identique dans les 3 097 tours) : on apprend sous la consigne qu'on soumettra
        msgs = [{"role": "system", "content": consigne or tours[debut]["systeme"]}, msgs_tours[debut]]
        for k in range(debut, i + 1):
            if k > debut:
                msgs.append(msgs_tours[k])
            for jj, rr in enumerate(tours[k]["reponses"]):
                if k == i and jj >= j:
                    break
                msgs += messages_reponse(rr, jj)
        rep = dict(raisonnement=r["reflexion"], texte=r["texte"],
                   appels=[(a.get("function") or {}).get("arguments", "{}") for a in mt["appels"]])
        if bilan["verif"] < 3:
            if not verifie_cible(msgs, o, rep):
                bilan["cible_hors_gabarit"] += 1
                continue
            bilan["verif"] += 1
        cible = tok(texte_cible(rep, o), add_special_tokens=False)["input_ids"]
        if len(cible) > cible_max:
            bilan["exclu_cible_longue"] += 1
            continue
        fen = fenetre(msgs, o, max_len - len(cible))
        if fen is None:
            bilan["exclu_fenetre"] += 1
            continue
        ids_p, urls, k_blocs, msgs_f = fen
        ids = ids_p + cible
        p_fin = next((k for k, x in enumerate(cible) if x == fin_pensee), -1)
        mask = [0] * len(ids_p) + [1 if k <= p_fin else 2 for k in range(len(cible))]
        n = len(par_niveau[niv[i]])
        w = (1.5 if n <= 10 else (1.0 if n <= 30 else 0.5)) * (1.3 if niv[i] >= 2 else 1.0) * (0.5 if role == "conclusion" else 1.0)
        parle = bool(re.search(r"\b(image|picture)", r["reflexion"] or "", re.I))
        ids_t = None if parle else ids_prompt(msgs_f, o, texte_seul=True)[0]
        exemples.append(dict(ids=ids, mask=mask, w=round(w, 3), game=jeu, level=niv[i], id="%s/%s/%d/%d" % (passe, partie, i, j),
                             images=urls, role=role, bras=passe, n_prompt=len(ids_p), n_cible=len(cible), blocs=k_blocs,
                             tronquees_fenetre=0, recuperee=False, parle_image=parle, ids_texte=ids_t, resume_inexact=False,
                             eval=reserve(jeu)))
        bilan["gardes_" + ("eval" if reserve(jeu) else "train")] += 1
    return exemples, dict(bilan)


def fabrique(a):
    os.makedirs(a.sortie, exist_ok=True)
    if a.passes:
        # 29/10 : jeu v9 = les passes du harnais final F5 (samedi), a la place des passes du Franzen d'origine
        PASSES.clear()
        for x in a.passes.split(","):
            nom, dossier = x.split("=", 1)
            PASSES[nom] = dossier
        print("passes :", PASSES, flush=True)
    consigne = open(a.consigne, encoding="utf-8").read() if a.consigne else None
    if consigne:
        print("consigne remplacee par %s (%d car.)" % (a.consigne, len(consigne)), flush=True)
    taches = []
    for passe, dossier in PASSES.items():
        for nom in sorted(os.listdir(os.path.join(dossier, "transcripts"))):
            if nom.endswith(".txt"):
                taches.append((passe, dossier, nom, a.schema, a.max_len, a.cible_max, consigne))
    exemples, bilan = {"train": [], "eval": []}, collections.Counter()
    with multiprocessing.Pool(a.processus) as pool:
        for exs, b in pool.imap_unordered(traite_partie, taches):
            bilan.update(b)
            for e in exs:
                exemples["eval" if e["eval"] else "train"].append(e)
            print("%d exemples (train %d, eval %d)" % (len(exs), len(exemples["train"]), len(exemples["eval"])), flush=True)
    print("bilan :", dict(bilan), flush=True)
    return ecrit_jeu(a, exemples, bilan, [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commande", choices=["verifie", "fabrique"])
    ap.add_argument("--sortie", default=os.path.join(RACINE, "data", "lora", "donnees_lora_v8"))
    ap.add_argument("--schema", default="duck", choices=sorted(SCHEMAS))
    ap.add_argument("--n_jeux", type=int, default=6)
    ap.add_argument("--n_requetes", type=int, default=4, help="verifie : requetes controlees par jeu")
    ap.add_argument("--relance", default="ligne", choices=["ligne", "sans", "aucune"],
                    help="message de relance entre deux reponses d'un tour : avec la ligne « Current grid image: », sans, ou aucun")
    ap.add_argument("--max_len", type=int, default=12288)
    ap.add_argument("--cible_max", type=int, default=6000)
    ap.add_argument("--total", type=int, default=800)
    ap.add_argument("--par_niveau", type=int, default=8)
    ap.add_argument("--part_jeu", type=float, default=0.06)
    ap.add_argument("--part_niveau1", type=float, default=0.15)
    ap.add_argument("--eval_max", type=int, default=200)
    ap.add_argument("--processus", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--consigne", default="", help="fichier : consigne systeme a mettre a la place de celle des passes sources")
    ap.add_argument("--passes", default="", help="nom=dossier,nom=dossier... : passes a utiliser a la place des passes par defaut")
    a = ap.parse_args()
    if a.commande == "verifie":
        return verifie(a)
    return fabrique(a)


if __name__ == "__main__":
    main()
