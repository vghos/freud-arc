# -*- coding: utf-8 -*-
"""fabrique_facteurs.py (1/11, relecture n22, phase 2) : pose les facteurs du banc factoriel (freud_facteurs.py) dans un bras deja genere, sur le modele de fabrique_economie.py.

    python kaggle/franzen_banc/fabrique_facteurs.py [--source r416n22mem-d72] [--nom r416n22mem-d72-fac] [--facteurs "DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=on"]

Ce que fait le script (le depot n'est PAS modifie hors des dossiers de sortie) :
  1. lit les notebooks du bras source (banc : kaggle/franzen_banc/<source>/, envoi : kaggle/franzen_f7/notebook_<source>/) ;
  2. AJOUTE a la cellule 6 (correctifs sur le disque juste apres `git apply`) un bloc qui ecrit `freud_facteurs.py` dans `inference/agent/` et applique la liste PATCHS
     (remplacements exacts sur tool_agent.py, chacun refuse s'il n'est pas trouve le bon nombre de fois) ;
  3. AJOUTE a l'environnement de la cellule 4 : FREUD_FACTEURS, FREUD_SEL, FREUD_ANTITHETIQUE, FREUD_DIFF_BUDGET, FREUD_T_VALEUR ;
  4. ecrit sous <sortie>/banc/<nom>/ et <sortie>/envoi/<nom>/ (par defaut kaggle/franzen_banc/<nom>/ et kaggle/franzen_f7/notebook_<nom>/ SI --ecrire-depot, sinon un dossier
     relectures/n22/sortie_facteurs/).
Les memes PATCHS servent au notebook Colab (kaggle/colab/genere_banc_jeux.py) et aux tests (test_facteurs.py).
"""
import argparse
import copy
import json
import os
import shutil

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
F7 = os.path.join(os.path.dirname(ICI), "franzen_f7")
SORTIE = os.path.join(RACINE, "relectures", "n22", "sortie_facteurs")
MODULE = os.path.join(ICI, "freud_facteurs.py")
FACTEURS_BANC = "DIFF=random,T=random,TOUR=random,LIT=off,BLANKFIX=on"

# (ancre, remplacement, nombre d'occurrences attendu) : chaque ancre doit etre trouvee EXACTEMENT ce nombre de fois dans tool_agent.py apres `git apply`.
PATCHS = [
    # P1 : import du module
    ("\nimport requests\n", "\nimport requests\nfrom inference.agent import freud_facteurs as _freud\n", 1),
    # P2 : debut de analyze() : tirage des facteurs a l'entree du niveau, puis TOUR sur l'ouverture (jamais sur une reprise)
    ("        current_frame, history_entries = load_runtime_state(state_path)\n        user_prompt = self._build_user_prompt(\n",
     "        current_frame, history_entries = load_runtime_state(state_path)\n        _freud.begin_turn(self, _resolve_request_log_path(state_path), current_frame)\n        user_prompt = self._build_user_prompt(\n", 1),
    ("            previous_step_summary=self._last_step_summary,\n        )\n        display_action_num = _display_action_number(action_num)\n",
     "            previous_step_summary=self._last_step_summary,\n        )\n        user_prompt = _freud.tour(self, user_prompt, bool(getattr(self, \"_resume_after_yield\", False)))\n        display_action_num = _display_action_number(action_num)\n", 1),
    # P3 : temperature
    ("            temperature=_LOCAL_ANALYZER_TEMPERATURE,\n            top_p=_LOCAL_ANALYZER_TOP_P,\n",
     "            temperature=_freud.temperature(self, _LOCAL_ANALYZER_TEMPERATURE),\n            top_p=_LOCAL_ANALYZER_TOP_P,\n", 1),
    # P4 : journalisation des tirages dans chaque ligne de requete
    ("    chat_template_kwargs: dict[str, Any] | None = None,\n) -> None:\n    payload = {\n        \"messages\": messages,\n",
     "    chat_template_kwargs: dict[str, Any] | None = None,\n    freud: dict[str, Any] | None = None,\n) -> None:\n    payload = {\n        \"messages\": messages,\n", 1),
    ("    if isinstance(usage, dict) and usage:\n        payload[\"usage\"] = usage\n    if event:\n",
     "    if isinstance(usage, dict) and usage:\n        payload[\"usage\"] = usage\n    if freud:\n        payload[\"freud\"] = freud\n    if event:\n", 1),
    ("                            chat_template_kwargs=self._harness_template_kwargs(),\n                        )\n",
     "                            chat_template_kwargs=self._harness_template_kwargs(),\n                            freud=_freud.snapshot(self),\n                        )\n", 2),
    # P5 : BLANKFIX : le raisonnement et le contenu stockes sont ceux du serveur (lignes vides comprises)
    ("                raw_reasoning = _extract_reasoning_text(result.message)\n                raw_content = _normalize_message_content(result.message.get(\"content\", \"\"))\n",
     "                raw_reasoning = _freud.raisonnement(self, result.message, _extract_reasoning_text)\n                raw_content = _freud.contenu(self, result.message.get(\"content\", \"\"), _normalize_message_content)\n", 1),
    # P6 : DIFF dans le resultat d'outil du snippet qui a execute des actions
    ("        if step_executed:\n            self._last_step_summary = self._summarize_step_sequence(action_results)\n",
     "        try:\n            _chg = _freud.diff_line(self, current_frame, load_runtime_state, action_results, state_path, _render_auto_frame_diff)\n"
     "        except Exception as _exc:          # ne casse jamais un tour\n            _chg = None\n            log.warning(\"freud diff : %s\", _exc)\n"
     "        if _chg:\n            payload[\"changes\"] = _chg\n"
     "        if step_executed:\n            self._last_step_summary = self._summarize_step_sequence(action_results)\n", 1),
]

BLOC_CELLULE = '''
# FREUD-ARC n22 (SAUT_SONNET_22.md, phase 2) : facteurs du banc factoriel et BLANKFIX, SUR LE DISQUE juste apres `git apply`.
# freud_facteurs.py est ecrit dans inference/agent/ ; tool_agent.py recoit des crochets exacts (chaque ancre doit etre trouvee le bon nombre de fois).
_fa_dir = BUNDLE_DIR / "src" / "ARC3-Inference" / "inference" / "agent"
_fa_dir.joinpath("freud_facteurs.py").write_text(%(source)r)
_fa_ta = _fa_dir / "tool_agent.py"
_fa_t = _fa_ta.read_text()
for _fa_vieux, _fa_neuf, _fa_n in %(patchs)r:
    if _fa_t.count(_fa_vieux) != _fa_n:
        raise RuntimeError("FREUD-ARC n22 : ancre trouvee %%d fois au lieu de %%d dans tool_agent.py : %%r" %% (_fa_t.count(_fa_vieux), _fa_n, _fa_vieux[:80]))
    _fa_t = _fa_t.replace(_fa_vieux, _fa_neuf)
_fa_ta.write_text(_fa_t)
print("FREUD-ARC n22 : freud_facteurs.py ecrit, %%d crochets poses dans tool_agent.py" %% len(%(patchs)r), flush=True)
'''

LIGNES_ENV = '''
    ########## FREUD-ARC n22 : facteurs du banc ##########
    'FREUD_FACTEURS': %(facteurs)r,
    'FREUD_SEL': 'e140',
    'FREUD_ANTITHETIQUE': '1',
    'FREUD_DIFF_BUDGET': '200',
    'FREUD_T_VALEUR': '0.3',
'''
ANCRE_ENV = "    'ARC3_PERSISTENT_FUNCTIONS_IMPORTS': '1',\n"


def source(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def bloc_cellule(patchs=None):
    return BLOC_CELLULE % dict(source=open(MODULE, encoding="utf-8").read(), patchs=patchs if patchs is not None else PATCHS)


def lignes_env(facteurs):
    return LIGNES_ENV % dict(facteurs=facteurs)


def applique(texte_tool_agent, patchs=None):
    """Applique les PATCHS a un texte de tool_agent.py ; leve une erreur si une ancre n'est pas trouvee le bon nombre de fois."""
    for vieux, neuf, n in (patchs if patchs is not None else PATCHS):
        if texte_tool_agent.count(vieux) != n:
            raise RuntimeError("ancre trouvee %d fois au lieu de %d : %r" % (texte_tool_agent.count(vieux), n, vieux[:80]))
        texte_tool_agent = texte_tool_agent.replace(vieux, neuf)
    return texte_tool_agent


def ajoute(cells, facteurs):
    i6 = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "_anim = BUNDLE_DIR" in source(c)]
    i4 = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "setup_env = {" in source(c)]
    if len(i6) != 1 or len(i4) != 1:
        raise SystemExit("ECHEC : cellules 4 / 6 introuvables (%r, %r)" % (i4, i6))
    t4 = source(cells[i4[0]])
    if t4.count(ANCRE_ENV) != 1 or "FREUD_FACTEURS" in t4:
        raise SystemExit("ECHEC : ancre d'environnement absente ou facteurs deja poses")
    cells[i4[0]]["source"] = t4.replace(ANCRE_ENV, ANCRE_ENV + lignes_env(facteurs)).splitlines(True)
    cells[i6[0]]["source"] = (source(cells[i6[0]]).rstrip("\n") + "\n" + bloc_cellule()).splitlines(True)
    return i4[0], i6[0]


def fabrique(source_arm, nom, facteurs, sortie_banc, sortie_envoi):
    rapport = {}
    for genre, dossier, patron, titre, sortie in (
            ("banc", os.path.join(ICI, source_arm), "freud-arc-banc-%s.ipynb", "FREUD-ARC banc %s", sortie_banc),
            ("envoi", os.path.join(F7, "notebook_" + source_arm), "freud-arc-franzen-f7-%s.ipynb", "FREUD-ARC Franzen F7 %s", sortie_envoi)):
        nb = json.load(open(os.path.join(dossier, patron % source_arm), encoding="utf-8"))
        meta = json.load(open(os.path.join(dossier, "kernel-metadata.json"), encoding="utf-8"))
        cells = copy.deepcopy(nb["cells"])
        i4, i6 = ajoute(cells, facteurs)
        t0 = source(cells[0])
        cells[0]["source"] = ("# VARIANTE n22 : %s = %s + facteurs %s (relectures/n22/SAUT_SONNET_22.md, phase 2)\n\n%s" % (nom, source_arm, facteurs, t0)).splitlines(True)
        slug = (patron % nom)[:-len(".ipynb")]
        meta.update(id="cakpovital/" + slug, title=titre % nom, code_file=slug + ".ipynb")
        out = os.path.join(sortie, nom)
        os.makedirs(out, exist_ok=True)
        nb2 = dict(nb)
        nb2["cells"] = cells
        with open(os.path.join(out, slug + ".ipynb"), "w", encoding="utf-8") as f:
            json.dump(nb2, f, ensure_ascii=False, indent=1)
        with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        rapport[genre] = dict(cellule_env=i4, cellule_patch=i6, slug=slug, dossier=out)
    att = os.path.join(F7, "attendus_%s.json" % source_arm)
    if os.path.exists(att):
        shutil.copy(att, os.path.join(sortie_envoi, "attendus_%s.json" % nom))
    return rapport


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="r416n22mem-d72")
    ap.add_argument("--nom", default=None)
    ap.add_argument("--facteurs", default=FACTEURS_BANC)
    ap.add_argument("--ecrire-depot", action="store_true", help="ecrit directement sous kaggle/franzen_banc/<nom>/ et kaggle/franzen_f7/notebook_<nom>/")
    a = ap.parse_args()
    nom = a.nom or a.source + "-fac"
    if a.ecrire_depot:
        sb, se = ICI, F7
        os.makedirs(os.path.join(ICI), exist_ok=True)
        # les dossiers cibles sont <dossier>/<nom> pour le banc et <F7>/notebook_<nom> pour l'envoi : on passe par un adaptateur
        r = fabrique_depot(a.source, nom, a.facteurs)
    else:
        sb = os.path.join(SORTIE, "banc")
        se = os.path.join(SORTIE, "envoi")
        os.makedirs(sb, exist_ok=True)
        os.makedirs(se, exist_ok=True)
        r = fabrique(a.source, nom, a.facteurs, sb, se)
    for genre, d in r.items():
        print("%-5s %s : cellule 4 (env) %d, cellule 6 (crochets) %d -> %s" % (genre, d["slug"], d["cellule_env"], d["cellule_patch"], d["dossier"]))


def fabrique_depot(source_arm, nom, facteurs):
    # variante qui ecrit dans le depot : banc dans kaggle/franzen_banc/<nom>/, envoi dans kaggle/franzen_f7/notebook_<nom>/
    rapport = {}
    for genre, dossier_src, patron, titre, dossier_dst in (
            ("banc", os.path.join(ICI, source_arm), "freud-arc-banc-%s.ipynb", "FREUD-ARC banc %s", os.path.join(ICI, nom)),
            ("envoi", os.path.join(F7, "notebook_" + source_arm), "freud-arc-franzen-f7-%s.ipynb", "FREUD-ARC Franzen F7 %s", os.path.join(F7, "notebook_" + nom))):
        nb = json.load(open(os.path.join(dossier_src, patron % source_arm), encoding="utf-8"))
        meta = json.load(open(os.path.join(dossier_src, "kernel-metadata.json"), encoding="utf-8"))
        cells = copy.deepcopy(nb["cells"])
        i4, i6 = ajoute(cells, facteurs)
        t0 = source(cells[0])
        cells[0]["source"] = ("# VARIANTE n22 : %s = %s + facteurs %s (relectures/n22/SAUT_SONNET_22.md, phase 2)\n\n%s" % (nom, source_arm, facteurs, t0)).splitlines(True)
        slug = (patron % nom)[:-len(".ipynb")]
        meta.update(id="cakpovital/" + slug, title=titre % nom, code_file=slug + ".ipynb")
        os.makedirs(dossier_dst, exist_ok=True)
        nb2 = dict(nb)
        nb2["cells"] = cells
        with open(os.path.join(dossier_dst, slug + ".ipynb"), "w", encoding="utf-8") as f:
            json.dump(nb2, f, ensure_ascii=False, indent=1)
        with open(os.path.join(dossier_dst, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        rapport[genre] = dict(cellule_env=i4, cellule_patch=i6, slug=slug, dossier=dossier_dst)
    att = os.path.join(F7, "attendus_%s.json" % source_arm)
    if os.path.exists(att):
        shutil.copy(att, os.path.join(F7, "attendus_%s.json" % nom))
    return rapport


if __name__ == "__main__":
    main()
