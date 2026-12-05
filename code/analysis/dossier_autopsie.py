# -*- coding: utf-8 -*-
"""DOSSIER DE RELECTURE N° 7 : L'AUTOPSIE DIFFERENTIELLE (18/10, demande de l'utilisateur : « exploiter serieusement la
capacite de reflexion d'Argon et de Sonnet »).

L'etalonnage du 17/10 a montre que la solution publique, avec le meme modele, franchit un niveau en 21 appels contre
45 a 67 chez nous. Les relectures precedentes travaillaient sur des RESUMES ; leurs auteurs y ont fait des
affirmations que nos donnees ont refutees. Ici, on leur donne la MATIERE BRUTE : pour un meme niveau d'un meme jeu,
la trace de notre agent qui echoue et celle de l'agent public qui reussit, appel par appel (reflexion, programme,
sortie). Leur force est de lire de longues traces de raisonnement et d'y trouver l'erreur.

Rien n'est repris de la solution publique : ses traces sont LUES pour comprendre ou notre harnais perd de
l'information ou du temps ; ce que nous changerons sera notre propre ingenierie.

    python analyse/dossier_autopsie.py      -> relectures/n7/cas_<jeu>_n<niveau>.md
"""
import glob
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAGUE = os.path.join(RACINE, "resultats_kaggle", "vague_samedi")
SORTIE = os.path.join(RACINE, "relectures", "n7")
# (jeu, niveau en base 1, notre essai) : un niveau que la solution publique franchit et ou nous echouons
CAS = [("cn04", 1, "l58a"), ("ls20", 1, "l58a"), ("tr87", 1, "l71"), ("sp80", 2, "l58a"), ("tu93", 5, "l71")]
# dossier n° 8 (18/10) : la meme autopsie sur l74, le nouveau tour (python analyse/dossier_autopsie.py n8)
CAS_N8 = [("sb26", 5, "l74"), ("s5i5", 3, "l74"), ("tr87", 2, "l74"), ("r11l", 2, "l74"), ("cn04", 2, "l74"),
          ("lp85", 8, "l74")]
# dossier n° 10 (18/10, relecture n° 9, Sonnet A0 : autopsie ronde 2) : des bloquants de l74 ou l74 a vraiment essaye
# (28 appels ou plus) ; g50t et tn36 restent JAMAIS LUS (Sonnet C5 : mesurer la generalisation des correctifs)
CAS_N10 = [("bp35", 1, "l74"), ("sk48", 1, "l74"), ("dc22", 2, "l74"), ("wa30", 3, "l74"), ("tu93", 6, "l74")]
if len(sys.argv) > 1 and sys.argv[1] == "n8":
    SORTIE = os.path.join(RACINE, "relectures", "n8")
    CAS = CAS_N8
if len(sys.argv) > 1 and sys.argv[1] == "n10":
    SORTIE = os.path.join(RACINE, "relectures", "n10")
    CAS = CAS_N10
MARQUEURS = ("[SYSTEM PROMPT]", "[USER PROMPT]", "[THINKING]", "[TOOL CALL: python]", "[TOOL RESULT: python]",
             "[MODEL RESPONSE META]", "[ANALYZER STATUS]")
MAX_NOTRE, MAX_PUBLIC = 38000, 30000


def coupe(t, n):
    t = (t or "").strip()
    return t if len(t) <= n else t[:n] + " [...coupe : %d caracteres de plus]" % (len(t) - n)


# --------------------------------------------------------------------------------------------- notre agent (FREUD)
def nos_appels(essai, jeu, niveau0):
    f = glob.glob(os.path.join(VAGUE, essai, "journal", jeu + "*.jsonl"))[0]
    appels, cur = [], None
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" in x:
            cur = dict(x, sorties=[])
            appels.append(cur)
        elif "sortie" in x and cur is not None:
            cur["sorties"].append(x["sortie"])
        elif "compaction" in x and cur is not None:
            cur.setdefault("evenements", []).append("[COMPACTION n° %s : la conversation est remplacee par un resume]"
                                                     % x["compaction"])
    tous = appels
    du_niveau = [a for a in appels if a["niveau"] == niveau0]
    return du_niveau, tous


def bloc_notre(i, a, detail):
    cr, cc, cs = (1800, 1500, 1200) if detail else (500, 400, 300)
    lignes = ["### Appel %d (etape %s ; actions jouees depuis le debut du jeu : %s ; %s jetons ecrits)"
              % (i, a.get("etape"), a.get("actions"), a.get("jetons_sortie"))]
    if a.get("raisonnement"):
        lignes.append("REFLEXION (debut) :\n" + coupe(a["raisonnement"], cr))
    if (a.get("texte") or "").strip():
        lignes.append("TEXTE :\n" + coupe(a["texte"], 600))
    for c in a.get("appels") or []:
        try:
            code = json.loads(c).get("code", c)
        except (ValueError, AttributeError):
            code = c
        lignes.append("PROGRAMME :\n```python\n" + coupe(code, cc) + "\n```")
    for s in a.get("sorties") or []:
        lignes.append("SORTIE :\n```\n" + coupe(s, cs) + "\n```")
    for e in a.get("evenements") or []:
        lignes.append(e)
    return "\n".join(lignes)


# --------------------------------------------------------------------------------------------- l'agent public
def tours_publics(jeu, niveau1):
    f = glob.glob(os.path.join(VAGUE, "franzen2h", "transcripts", jeu + "*.txt"))[0]
    texte = open(f, encoding="utf-8", errors="replace").read()
    blocs = re.split(r"\n(?=--- analysis_step=)", texte)
    out = []
    for b in blocs:
        m = re.search(r"Current state: step (\d+), level (\d+)\.", b)
        if not m or int(m.group(2)) != niveau1:
            continue
        out.append(b)
    return out


def sections(b):
    """[(marqueur, texte)] dans l'ordre, pour les marqueurs connus."""
    res, cur, buf = [], None, []
    for ligne in b.split("\n"):
        if ligne.strip() in MARQUEURS:
            if cur is not None:
                res.append((cur, "\n".join(buf)))
            cur, buf = ligne.strip(), []
        else:
            buf.append(ligne)
    if cur is not None:
        res.append((cur, "\n".join(buf)))
    return res


def bloc_public(i, b, detail):
    ct, cc, cr = (2500, 1800, 1200) if detail else (700, 500, 400)
    tete = b.split("\n", 1)[0]
    lignes = ["### Tour %d (%s)" % (i, tete.strip("- ").strip())]
    for marq, txt in sections(b):
        if marq == "[USER PROMPT]":
            utiles = []
            for l in txt.split("\n"):
                if l.startswith("Only tool:"):
                    break
                if l.strip():
                    utiles.append(l)
            ret = [l for l in txt.split("\n") if l.startswith("Your retained functions")]
            lignes.append("MESSAGE DU HARNAIS (debut) :\n" + coupe("\n".join(utiles + ret), 900))
        elif marq == "[THINKING]":
            lignes.append("REFLEXION :\n" + coupe(txt, ct))
        elif marq == "[TOOL CALL: python]":
            lignes.append("PROGRAMME :\n```python\n" + coupe(txt, cc) + "\n```")
        elif marq == "[TOOL RESULT: python]":
            lignes.append("SORTIE :\n```\n" + coupe(txt, cr) + "\n```")
    return "\n".join(lignes)


def main():
    os.makedirs(SORTIE, exist_ok=True)
    pub = {g["game_id"][:4]: g for g in json.load(open(os.path.join(VAGUE, "franzen2h", "benchmark.json")))["game_runs"]}
    for jeu, niveau1, essai in CAS:
        nous, tous = nos_appels(essai, jeu, niveau1 - 1)
        eux = tours_publics(jeu, niveau1)
        g = pub[jeu]
        franchi_nous = any(a["niveau"] >= niveau1 for a in tous)
        # 18/10 : le niveau peut se franchir au DERNIER appel du jeu (lp85 n8 dans l74 : victoire au 40e appel), sans
        # appel suivant qui le montre ; la feuille de la passerelle fait foi (le dossier n° 8 disait « jamais franchi »)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from compare_endurance import feuille, par_jeu
        franchi_nous = franchi_nous or par_jeu(feuille(os.path.join(VAGUE, essai))).get(jeu, 0) >= niveau1
        tete = ["# Cas %s, niveau %d (autopsie differentielle, dossier n° %s)" % (jeu, niveau1, "10" if SORTIE.endswith("n10") else "8" if SORTIE.endswith("n8") else "7"), "",
                "- **Notre agent (FREUD, essai %s, 2 h de jeu)** : %d appels au modele sur ce niveau, %s." % (
                    essai, len(nous), "franchi a la fin" if franchi_nous else "**jamais franchi**"),
                "- **Agent public (meme modele, meme machine, meme banc, 2 h)** : %d tours sur ce niveau, franchi en "
                "%d actions de jeu (reference humaine : %d)." % (len(eux), g["actions_per_level"][niveau1 - 1],
                                                                  g["base_actions_per_level"][niveau1 - 1]), "",
                "Les deux traces sont reproduites appel par appel : reflexion (le debut pour la notre, que notre "
                "journal coupe a 3 000 caracteres), programme Python, sortie. Les premiers appels sont donnes en "
                "detail, les suivants resumes.", ""]
        corps = ["## A. Notre agent (FREUD) sur ce niveau", ""]
        taille = 0
        for i, a in enumerate(nous, 1):
            bl = bloc_notre(i, a, i <= 15)
            if taille + len(bl) > MAX_NOTRE:
                corps.append("[... %d appels suivants omis faute de place ; meme niveau, sans le franchir]" % (
                    len(nous) - i + 1))
                break
            corps.append(bl)
            corps.append("")
            taille += len(bl)
        corps += ["", "## B. Agent public sur le meme niveau", ""]
        taille = 0
        for i, b in enumerate(eux, 1):
            bl = bloc_public(i, b, i <= 10)
            if taille + len(bl) > MAX_PUBLIC:
                corps.append("[... %d tours suivants omis faute de place]" % (len(eux) - i + 1))
                break
            corps.append(bl)
            corps.append("")
            taille += len(bl)
        chemin = os.path.join(SORTIE, "cas_%s_n%d.md" % (jeu, niveau1))
        open(chemin, "w", encoding="utf-8").write("\n".join(tete + corps))
        print("%s : nous %d appels, eux %d tours -> %s (%d caracteres)" % (jeu, len(nous), len(eux), chemin,
                                                                         os.path.getsize(chemin)))


if __name__ == "__main__":
    main()
