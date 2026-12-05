#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_elagage.py : tests CPU de l'elagage d'experts au chargement (plan, flux de poids, config, crochets, sitecustomize).

  python -m unittest -v test_elagage        # depuis kaggle/elagage ; quelques secondes (torch n'est charge que par 2 tests)

Pas de GPU, pas de SGLang installe : les crochets sont testes sur de faux paquets `sglang.*` aux memes noms, le
sitecustomize dans un vrai sous-processus Python. Variables facultatives (les tests concernes sont sautes sans elles) :
  FREUD_SGLANG_SRC   dossier `sglang` extrait de la roue 0.5.19 (controles de contrat par `ast`, vrai Qwen4ExpConfig,
                     vraie make_expert_params_mapping) ;
  FREUD_INDEX_CKPT   model.safetensors.index.json du checkpoint (les 224 280 vrais noms de tenseurs) ;
  FREUD_CONFIG       config.json du modele (defaut : data/lora/tokenizer_qwen38/config.json du depot) ;
  FREUD_TEST_SANS_TORCH=1   saute les tests qui importent torch.
"""
import ast
import contextlib
import copy
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)

import freud_elagage as fe  # noqa: E402
import plan_elagage as pe  # noqa: E402
import verifie_elagage as ve  # noqa: E402

SRC_SGLANG = os.environ.get("FREUD_SGLANG_SRC", "")
INDEX_CKPT = os.environ.get("FREUD_INDEX_CKPT", "")
CONFIG = os.environ.get("FREUD_CONFIG", os.path.join(ICI, "..", "..", "data", "lora", "tokenizer_qwen38", "config.json"))
SANS_TORCH = os.environ.get("FREUD_TEST_SANS_TORCH") == "1"

PROJS = ("gate_proj", "up_proj", "down_proj")
SUFFIXES = ("qweight", "qzeros", "scales")


# ---------------------------------------------------------------------------------------------------------------------
# outils
# ---------------------------------------------------------------------------------------------------------------------
class Faux(object):
    """Tenseur factice sans torch : `lignes` est une liste de listes ; sert de charge utile identifiable."""

    def __init__(self, lignes):
        self.lignes = [list(l) for l in lignes]

    @property
    def shape(self):
        return (len(self.lignes), len(self.lignes[0]) if self.lignes else 0)

    def index_select(self, dim, idx):
        assert dim == 0
        return Faux([self.lignes[i] for i in idx])

    def contiguous(self):
        return self

    def numel(self):
        return sum(len(l) for l in self.lignes)

    def element_size(self):
        return 2


def faire_plan(couches=3, n_experts=16, garder=10, top_k=4, graine=0):
    rnd = random.Random(graine)
    d = {"version": 1, "n_experts": n_experts, "garder": garder, "top_k": top_k, "n_couches": couches,
         "couches": {str(c): sorted(rnd.sample(range(n_experts), garder)) for c in range(couches)}}
    return fe.plan_depuis_dict(d, "test")


def flux_modele(plan, graine=1, avec_mtp=True, prefixe="model.language_model."):
    """Flux (nom, Faux) d'un modele jouet a plan.n_experts experts ; la charge dit d'ou vient chaque tenseur."""
    out = [(prefixe + "embed_tokens.weight", Faux([["embed"]])), ("lm_head.weight", Faux([["tete"]]))]
    for c in range(plan.n_couches):
        base = "%slayers.%d." % (prefixe, c)
        out.append((base + "attn_hyper_connection.input_mix_weight_up.weight", Faux([["hc", c]])))
        out.append((base + "mlp.shared_expert.up_proj.weight", Faux([["partage", c]])))
        out.append((base + "mlp.shared_expert_gate.weight", Faux([["porte_partage", c]])))
        out.append((base + "mlp.gate.weight", Faux([[c, r] for r in range(plan.n_experts)])))
        for j in range(plan.n_experts):
            for p in PROJS:
                for s in SUFFIXES:
                    out.append(("%smlp.experts.%d.%s.%s" % (base, j, p, s), Faux([[c, j, p + "." + s]])))
    if avec_mtp:  # le drafter vit dans le meme index : il ne doit JAMAIS etre touche
        out.append(("mtp.layers.0.mlp.experts.5.up_proj.weight", Faux([["mtp", 5]])))
        out.append(("mtp.layers.0.mlp.gate.weight", Faux([["mtp", r] for r in range(plan.n_experts)])))
    random.Random(graine).shuffle(out)
    return out


@contextlib.contextmanager
def sans_torch():
    """Les tenseurs factices n'ont pas besoin de torch : on fabrique les index en listes."""
    ancien = fe._fabriquer_index
    fe._fabriquer_index = lambda ids, like: list(ids)
    try:
        yield
    finally:
        fe._fabriquer_index = ancien


# ---------------------------------------------------------------------------------------------------------------------
# 1. plan
# ---------------------------------------------------------------------------------------------------------------------
class TestPlan(unittest.TestCase):
    def dict_valide(self):
        return {"version": 1, "n_experts": 8, "garder": 5, "top_k": 2, "n_couches": 2,
                "couches": {"0": [0, 2, 3, 5, 7], "1": [1, 2, 4, 6, 7]}}

    def test_valide_et_index(self):
        p = fe.plan_depuis_dict(self.dict_valide(), "t")
        self.assertEqual((p.garder, p.n_experts, p.n_couches, p.top_k), (5, 8, 2, 2))
        self.assertEqual(p.nouvel_id(0, 5), 3)  # position dans la liste gardee
        self.assertIsNone(p.nouvel_id(0, 1))  # ecarte
        self.assertEqual(p.nouvel_id(1, 1), 0)
        self.assertEqual(len(p.empreinte), 16)

    def test_refus(self):
        cas = {
            "version": lambda d: d.update(version=2),
            "K non uniforme": lambda d: d["couches"].update({"1": [1, 2, 4, 6]}),
            "non tries": lambda d: d["couches"].update({"0": [0, 3, 2, 5, 7]}),
            "doublon": lambda d: d["couches"].update({"0": [0, 2, 2, 5, 7]}),
            "hors bornes": lambda d: d["couches"].update({"0": [0, 2, 3, 5, 8]}),
            "negatif": lambda d: d["couches"].update({"0": [-1, 2, 3, 5, 7]}),
            "couche manquante": lambda d: d["couches"].pop("1"),
            "couche en trop": lambda d: d["couches"].update({"2": [0, 1, 2, 3, 4]}),
            "sous le top-k": lambda d: d.update(top_k=6),
            "K > n_experts": lambda d: d.update(garder=9),
            "ids non entiers": lambda d: d["couches"].update({"0": ["a", 2, 3, 5, 7]}),
            "couches vide": lambda d: d.update(couches={}),
            "cle non entiere": lambda d: d["couches"].update({"x": [0, 1, 2, 3, 4]}),
            "empreinte": lambda d: d.update(empreinte="0123456789abcdef"),
            "champ absent": lambda d: d.pop("garder"),
        }
        for nom, alterer in cas.items():
            with self.subTest(nom):
                d = self.dict_valide()
                alterer(d)
                with self.assertRaises(fe.ErreurPlan):
                    fe.plan_depuis_dict(d, "t")
        with self.assertRaises(fe.ErreurPlan):
            fe.plan_depuis_dict([1, 2], "t")

    def test_empreinte_stable_et_verifiee(self):
        d = self.dict_valide()
        e1 = fe.plan_depuis_dict(d).empreinte
        d["empreinte"] = e1
        self.assertEqual(fe.plan_depuis_dict(d).empreinte, e1)
        d["couches"]["0"] = [0, 2, 3, 5, 6]
        with self.assertRaises(fe.ErreurPlan):  # contenu change, empreinte ancienne
            fe.plan_depuis_dict(d)

    def test_charger_et_plan_actif(self):
        with tempfile.TemporaryDirectory() as tmp:
            chemin = os.path.join(tmp, "plan.json")
            with open(chemin, "w") as f:
                json.dump(self.dict_valide(), f)
            ancien = os.environ.get(fe.ENV_PLAN)
            try:
                os.environ.pop(fe.ENV_PLAN, None)
                self.assertIsNone(fe.plan_actif())  # inactif sans variable
                os.environ[fe.ENV_PLAN] = chemin
                fe._PLANS.clear()
                with contextlib.redirect_stderr(io.StringIO()):
                    p = fe.plan_actif()
                self.assertEqual(p.garder, 5)
                self.assertIs(fe.plan_actif(), p)  # charge une seule fois
                os.environ[fe.ENV_PLAN] = os.path.join(tmp, "absent.json")
                with self.assertRaises(fe.ErreurPlan):
                    fe.plan_actif()
            finally:
                fe._PLANS.clear()
                if ancien is None:
                    os.environ.pop(fe.ENV_PLAN, None)
                else:
                    os.environ[fe.ENV_PLAN] = ancien


# ---------------------------------------------------------------------------------------------------------------------
# 2. noms de tenseurs
# ---------------------------------------------------------------------------------------------------------------------
class TestNoms(unittest.TestCase):
    def test_classement(self):
        b = "model.language_model.layers.7.mlp."
        self.assertEqual(fe.classer_nom(b + "experts.311.down_proj.qzeros")[:3], ("expert", 7, 311))
        self.assertEqual(fe.classer_nom(b + "gate.weight")[:2], ("routeur", 7))
        self.assertEqual(fe.classer_nom(b + "experts.gate_up_proj")[:3], ("fusionne", 7, "gate_up_proj"))
        self.assertEqual(fe.classer_nom(b + "experts.down_proj")[:3], ("fusionne", 7, "down_proj"))
        # hors sujet : experts partages, porte de l'expert partage, drafter, vision, tete, couches non MoE
        for nom in (b + "shared_expert.gate_proj.weight", b + "shared_expert_gate.weight",
                    "mtp.layers.0.mlp.experts.3.gate_proj.weight", "mtp.layers.0.mlp.gate.weight",
                    "model.visual.blocks.3.mlp.linear_fc1.weight", "lm_head.weight",
                    "model.language_model.layers.7.linear_attn.in_proj_qkv.weight",
                    "model.language_model.layers.7.self_attn.indexer.index_qk_proj.weight"):
            with self.subTest(nom):
                self.assertIsNone(fe.classer_nom(nom))

    def test_prefixes_alternatifs(self):
        for pre in ("model.", "language_model.model."):
            c = fe.classer_nom("%slayers.0.mlp.experts.12.up_proj.scales" % pre)
            self.assertEqual(c[:3], ("expert", 0, 12), pre)

    def test_renumerotation_dans_le_nom(self):
        nom = "model.language_model.layers.12.mlp.experts.12.gate_proj.qweight"  # 12 apparait deux fois
        genre, couche, ancien, (a, b) = fe.classer_nom(nom)
        self.assertEqual(nom[:a] + "3" + nom[b:], "model.language_model.layers.12.mlp.experts.3.gate_proj.qweight")

    @unittest.skipUnless(INDEX_CKPT and os.path.isfile(INDEX_CKPT), "FREUD_INDEX_CKPT absent")
    def test_vrais_noms_du_checkpoint(self):
        with open(INDEX_CKPT, "r", encoding="utf-8") as f:
            noms = list(json.load(f)["weight_map"])
        genres = {}
        for n in noms:
            c = fe.classer_nom(n)
            genres.setdefault(None if c is None else c[0], []).append(n)
        self.assertEqual(len(genres["expert"]), 48 * 512 * 9)
        self.assertEqual(len(genres["routeur"]), 48)
        self.assertNotIn("fusionne", genres)
        # tout "experts" qui n'est pas capture par un motif doit etre un expert du drafter (mtp.) : aucun oubli
        restes = [n for n in genres[None] if ".mlp.experts." in n or n.endswith("mlp.gate.weight")]
        self.assertTrue(all(n.startswith("mtp.") for n in restes), restes[:3])
        self.assertEqual(len([n for n in restes if "experts" in n]), 512 * 3)
        # plan K=384 sur le vrai index : exactement 48*384*9 tenseurs d'experts gardes, noms denses 0..383
        plan = faire_plan(couches=48, n_experts=512, garder=384, top_k=10)
        gardes = set()
        for n in genres["expert"]:
            genre, couche, ancien, (a, b) = fe.classer_nom(n)
            nouveau = plan.nouvel_id(couche, ancien)
            if nouveau is not None:
                gardes.add(n[:a] + str(nouveau) + n[b:])
        self.assertEqual(len(gardes), 48 * 384 * 9)
        attendu = {"model.language_model.layers.%d.mlp.experts.%d.%s.%s" % (c, j, p, s)
                   for c in range(48) for j in range(384) for p in PROJS for s in SUFFIXES}
        self.assertEqual(gardes, attendu)


# ---------------------------------------------------------------------------------------------------------------------
# 3. flux de poids
# ---------------------------------------------------------------------------------------------------------------------
class TestFlux(unittest.TestCase):
    def setUp(self):
        self.plan = faire_plan(couches=3, n_experts=16, garder=10)

    def lancer(self, flux, **kw):
        with sans_torch():
            f = fe.FluxElague(flux, self.plan, **kw)
            return list(f), f.bilan

    def test_experts_renumerotes_et_routeur_tranche(self):
        entree = flux_modele(self.plan)
        sortie, bilan = self.lancer(entree)
        d = dict(sortie)
        self.assertEqual(len(d), len(sortie))  # pas de nom en double
        for c in range(3):
            gardes = self.plan.couches[c]
            for nouveau, ancien in enumerate(gardes):
                for p in PROJS:
                    for s in SUFFIXES:
                        t = d["model.language_model.layers.%d.mlp.experts.%d.%s.%s" % (c, nouveau, p, s)]
                        self.assertEqual(t.lignes, [[c, ancien, p + "." + s]])
            # routeur : la ligne i du nouveau routeur est la ligne gardes[i] de l'ancien
            r = d["model.language_model.layers.%d.mlp.gate.weight" % c]
            self.assertEqual(r.lignes, [[c, ancien] for ancien in gardes])
            # aucun nom d'expert au-dela de K-1
            self.assertNotIn("model.language_model.layers.%d.mlp.experts.%d.gate_proj.qweight" % (c, 10), d)
        # compte : 3 couches * 10 experts * 9 tenseurs gardes, 3 * 6 * 9 ecartes, 3 routeurs
        self.assertEqual((bilan.gardes, bilan.ecartes, len(bilan.routeurs)), (3 * 10 * 9, 3 * 6 * 9, 3))
        self.assertEqual(len(sortie), len(entree) - bilan.ecartes)

    def test_le_reste_passe_intact_et_dans_l_ordre(self):
        entree = flux_modele(self.plan)
        sortie, _ = self.lancer(entree)
        neutres_in = [(n, t) for n, t in entree if fe.classer_nom(n) is None]
        neutres_out = [(n, t) for n, t in sortie if fe.classer_nom(n) is None]
        self.assertEqual([n for n, _ in neutres_out], [n for n, _ in neutres_in])
        for (_, a), (_, b) in zip(neutres_in, neutres_out):
            self.assertIs(a, b)  # meme objet : rien n'est copie
        d = dict(sortie)
        # le drafter (mtp.*) n'est pas tranche : 16 lignes, expert 5 inchange
        self.assertEqual(len(d["mtp.layers.0.mlp.gate.weight"].lignes), 16)
        self.assertEqual(d["mtp.layers.0.mlp.experts.5.up_proj.weight"].lignes, [["mtp", 5]])
        # l'ordre relatif des experts gardes suit celui du flux d'entree
        pos_in = {n: i for i, (n, _) in enumerate(entree)}
        d_in = {id(t): n for n, t in entree}
        ordre = [pos_in[d_in[id(t)]] for n, t in sortie if fe.classer_nom(n) and fe.classer_nom(n)[0] == "expert"]
        self.assertEqual(ordre, sorted(ordre))

    def test_prefixe_court_du_modele(self):
        sortie, _ = self.lancer(flux_modele(self.plan, prefixe="model."))
        self.assertIn("model.layers.0.mlp.experts.9.down_proj.scales", dict(sortie))

    def test_couverture_expert_absent(self):
        ancien = self.plan.couches[1][4]  # tous les tenseurs de cet expert disparaissent du flux
        entree = [(n, t) for n, t in flux_modele(self.plan)
                  if not n.startswith("model.language_model.layers.1.mlp.experts.%d." % ancien)]
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.lancer(entree)
        self.assertIn("couche 1 : 1 experts absents (nouveaux ids [4])", str(cm.exception))

    def test_couverture_expert_incomplet(self):
        ancien = self.plan.couches[2][7]  # un seul tenseur (scales de down_proj) manque a cet expert
        entree = [(n, t) for n, t in flux_modele(self.plan)
                  if n != "model.language_model.layers.2.mlp.experts.%d.down_proj.scales" % ancien]
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.lancer(entree)
        self.assertIn("couche 2 : 0 experts absents", str(cm.exception))
        self.assertIn("1 incomplets ([7])", str(cm.exception))

    def test_couverture_routeur_manquant(self):
        entree = [(n, t) for n, t in flux_modele(self.plan) if n != "model.language_model.layers.2.mlp.gate.weight"]
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.lancer(entree)
        self.assertIn("routeur", str(cm.exception))

    def test_verification_desactivable(self):
        entree = [(n, t) for n, t in flux_modele(self.plan) if "layers.2.mlp.gate.weight" not in n]
        sortie, _ = self.lancer(entree, verifier=False)
        self.assertTrue(sortie)

    def test_routeur_deja_tranche_refuse(self):
        entree = [("model.language_model.layers.0.mlp.gate.weight", Faux([[0, r] for r in range(10)]))]
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.lancer(entree, verifier=False)
        self.assertIn("deja elague", str(cm.exception))

    def test_ids_et_couches_hors_plan(self):
        with self.assertRaises(fe.ErreurElagage):
            self.lancer([("model.language_model.layers.0.mlp.experts.16.up_proj.qweight", Faux([[0]]))], verifier=False)
        with self.assertRaises(fe.ErreurElagage):
            self.lancer([("model.language_model.layers.3.mlp.experts.0.up_proj.qweight", Faux([[0]]))], verifier=False)

    def test_format_fusionne(self):
        entree = []
        for c in range(3):
            b = "model.language_model.layers.%d.mlp." % c
            entree.append((b + "gate.weight", Faux([[c, r] for r in range(16)])))
            entree.append((b + "experts.gate_up_proj", Faux([[c, "gu", r] for r in range(16)])))
            entree.append((b + "experts.down_proj", Faux([[c, "d", r] for r in range(16)])))
        sortie, _ = self.lancer(entree)  # la couverture est satisfaite par les deux tenseurs fusionnes
        d = dict(sortie)
        for c in range(3):
            attendu = [[c, "gu", a] for a in self.plan.couches[c]]
            self.assertEqual(d["model.language_model.layers.%d.mlp.experts.gate_up_proj" % c].lignes, attendu)
        # il en manque un : erreur
        with self.assertRaises(fe.ErreurElagage):
            self.lancer([e for e in entree if not e[0].endswith("layers.1.mlp.experts.down_proj")])

    def test_simulation_du_chargeur_sglang(self):
        """Rejoue la boucle d'experts de Qwen4ExpForConditionalGeneration.load_weights (qwen4_exp.py l.2204-2331)
        avec FusedMoE.make_expert_params_mapping pour K experts : tout (couche, parametre, partie, id<K) est atteint
        une fois, par le tenseur de l'expert d'origine voulu."""
        K = self.plan.garder
        mapping = mapping_experts(K)
        sortie, _ = self.lancer(flux_modele(self.plan))
        recu = {}
        for nom, t in sortie:
            if "mtp" in nom:  # qwen4_exp.py l.2207 : la cible ignore le drafter
                continue
            nom = nom.replace("model.language_model.", "model.")
            if ".mlp.experts." not in nom:
                continue
            for param_name, weight_name, expert_id, shard_id in mapping:
                if weight_name not in nom:
                    continue
                mapped = nom.replace(weight_name, param_name)
                cle = (mapped, shard_id, expert_id)
                self.assertNotIn(cle, recu)  # chaque case n'est ecrite qu'une fois
                recu[cle] = t.lignes
                break
            else:
                self.fail("aucun mapping pour %s" % nom)
        for c in range(3):
            for expert_id, ancien in enumerate(self.plan.couches[c]):
                for p, (prefixe_param, shard) in {"gate_proj": ("w13_", "w1"), "up_proj": ("w13_", "w3"), "down_proj": ("w2_", "w2")}.items():
                    for s in SUFFIXES:
                        cle = ("model.layers.%d.mlp.experts.%s%s" % (c, prefixe_param, s), shard, expert_id)
                        self.assertEqual(recu[cle], [[c, ancien, p + "." + s]], cle)
        self.assertEqual(len(recu), 3 * K * 9)


def mapping_experts(K):
    """FusedMoE.make_expert_params_mapping : la vraie fonction de la roue si FREUD_SGLANG_SRC est donne, sinon sa copie."""
    if SRC_SGLANG:
        chemin = os.path.join(SRC_SGLANG, "srt", "layers", "moe", "fused_moe_triton", "layer.py")
        with open(chemin, "r", encoding="utf-8") as f:
            src = f.read()
        for noeud in ast.walk(ast.parse(src)):
            if isinstance(noeud, ast.FunctionDef) and noeud.name == "make_expert_params_mapping":
                code = textwrap.dedent(ast.get_source_segment(src, noeud))
                code = code.replace("@classmethod\n", "")
                ns = {"List": list, "Tuple": tuple}
                exec("from typing import List, Tuple\n" + code, ns)
                return ns["make_expert_params_mapping"](None, "gate_proj", "down_proj", "up_proj", K)
    return [(("experts.w13_" if w in ("gate_proj", "up_proj") else "experts.w2_"), "experts.%d.%s." % (e, w), e, sh)
            for e in range(K) for sh, w in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj"))]


@unittest.skipIf(SANS_TORCH, "FREUD_TEST_SANS_TORCH=1")
class TestFluxTorch(unittest.TestCase):
    def test_routeur_bf16_et_experts_intacts(self):
        import torch

        plan = faire_plan(couches=2, n_experts=16, garder=10)
        g = torch.Generator().manual_seed(0)
        routeurs = {c: torch.randn(16, 12, generator=g).to(torch.bfloat16) for c in range(2)}
        qw = torch.randint(0, 100, (4, 5), dtype=torch.int32)
        entree = []
        for c in range(2):
            entree.append(("model.language_model.layers.%d.mlp.gate.weight" % c, routeurs[c]))
            for j in range(16):
                entree.append(("model.language_model.layers.%d.mlp.experts.%d.gate_proj.qweight" % (c, j), qw + j))
        sortie = dict(fe.elaguer_flux(iter(entree), plan))
        for c in range(2):
            r = sortie["model.language_model.layers.%d.mlp.gate.weight" % c]
            self.assertEqual((r.dtype, tuple(r.shape), r.is_contiguous()), (torch.bfloat16, (10, 12), True))
            self.assertTrue(torch.equal(r, routeurs[c][plan.couches[c]]))  # lignes dans l'ordre du plan
            for nouveau, ancien in enumerate(plan.couches[c]):
                t = sortie["model.language_model.layers.%d.mlp.experts.%d.gate_proj.qweight" % (c, nouveau)]
                self.assertTrue(torch.equal(t, qw + ancien))
        # le routeur d'origine n'a pas ete modifie (index_select copie)
        self.assertEqual(tuple(routeurs[0].shape), (16, 12))

    def test_index_en_cache_par_device(self):
        import torch

        plan = faire_plan(couches=1, n_experts=16, garder=10)
        x = torch.zeros(16, 4)
        a = plan.indices(0, x)
        self.assertIs(plan.indices(0, x), a)
        self.assertEqual((a.dtype, a.tolist()), (torch.long, plan.couches[0]))


# ---------------------------------------------------------------------------------------------------------------------
# 4. config
# ---------------------------------------------------------------------------------------------------------------------
def faux_model_config(draft=False, arch=fe.ARCH_CIBLE, experts=16, couches=3, top_k=4, exterieur_a_num_experts=False):
    tc = types.SimpleNamespace(num_experts=experts, num_hidden_layers=couches, num_experts_per_tok=top_k,
                               hidden_size=64, moe_intermediate_size=32)
    hf = types.SimpleNamespace(architectures=[arch], text_config=tc)
    if exterieur_a_num_experts:
        hf.num_experts = experts
    return types.SimpleNamespace(is_draft_model=draft, hf_config=hf, hf_text_config=tc)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.plan = faire_plan(couches=3, n_experts=16, garder=10, top_k=4)

    def appliquer(self, mc):
        with contextlib.redirect_stderr(io.StringIO()):
            return fe.appliquer_a_config(mc, self.plan)

    def test_cible_elaguee(self):
        mc = faux_model_config(exterieur_a_num_experts=True)
        self.assertTrue(self.appliquer(mc))
        self.assertEqual(mc.hf_text_config.num_experts, 10)
        self.assertEqual(mc.hf_config.num_experts, 10)  # copie sur la config exterieure
        self.assertEqual(mc.hf_text_config.freud_elagage_empreinte, self.plan.empreinte)

    def test_drafter_et_autres_modeles_intacts(self):
        d = faux_model_config(draft=True)
        self.assertFalse(self.appliquer(d))
        self.assertEqual(d.hf_text_config.num_experts, 16)
        o = faux_model_config(arch="LlamaForCausalLM")
        self.assertFalse(self.appliquer(o))
        self.assertEqual(o.hf_text_config.num_experts, 16)

    def test_idempotent(self):
        mc = faux_model_config()
        self.assertTrue(self.appliquer(mc))
        self.assertTrue(self.appliquer(mc))  # deuxieme appel : rien ne bouge, pas d'erreur
        self.assertEqual(mc.hf_text_config.num_experts, 10)

    def test_incompatibilites(self):
        for nom, mc in {"experts": faux_model_config(experts=32), "couches": faux_model_config(couches=5),
                        "top-k": faux_model_config(top_k=11)}.items():
            with self.subTest(nom):
                with self.assertRaises(fe.ErreurElagage):
                    self.appliquer(mc)
        autre = faux_model_config()
        self.appliquer(autre)
        autre_plan = faire_plan(couches=3, n_experts=16, garder=10, top_k=4, graine=99)
        with self.assertRaises(fe.ErreurElagage):  # deja elague avec un autre plan
            fe.appliquer_a_config(autre, autre_plan)

    def test_metadonnees_du_modele(self):
        p = self.plan
        p.modele = {"hidden_size": 64, "moe_intermediate_size": 32}
        self.assertTrue(self.appliquer(faux_model_config()))
        p.modele = {"hidden_size": 128}
        with self.assertRaises(fe.ErreurElagage):
            self.appliquer(faux_model_config())

    def test_modele_construit(self):
        class M(object):
            def __init__(self, k, k_param):
                self.config = types.SimpleNamespace(num_experts=k)
                self.k_param = k_param

            def named_parameters(self):
                yield "model.layers.0.mlp.experts.w13_qweight", types.SimpleNamespace(shape=(self.k_param, 3))

        fe.verifier_modele_construit(M(10, 10), self.plan)
        with self.assertRaises(fe.ErreurElagage):
            fe.verifier_modele_construit(M(16, 16), self.plan)  # config non patchee
        with self.assertRaises(fe.ErreurElagage):
            fe.verifier_modele_construit(M(10, 16), self.plan)  # config patchee mais formes a 16

    @unittest.skipUnless(SRC_SGLANG and os.path.isfile(CONFIG) and not SANS_TORCH, "FREUD_SGLANG_SRC / config absents")
    def test_vraie_config_qwen4exp(self):
        """La vraie classe Qwen4ExpConfig (roue 0.5.19) lue sur le vrai config.json : num_experts est un simple attribut."""
        QC = charger_vraies_configs(self)
        with open(CONFIG, "r", encoding="utf-8") as f:
            brut = json.load(f)
        cfg = QC(**copy.deepcopy(brut))
        self.assertEqual(cfg.text_config.num_experts, 512)
        plan = faire_plan(couches=48, n_experts=512, garder=384, top_k=10)
        plan.modele = {"hidden_size": 2560, "moe_intermediate_size": 640}
        mc = types.SimpleNamespace(is_draft_model=False, hf_config=cfg, hf_text_config=cfg.text_config)
        self.assertIs(mc.hf_text_config, mc.hf_config.text_config)
        autre = copy.deepcopy(cfg)  # le drafter a sa propre copie profonde : il garde ses 512 experts
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(fe.appliquer_a_config(mc, plan))
        self.assertEqual(cfg.text_config.num_experts, 384)
        self.assertEqual(autre.text_config.num_experts, 512)
        self.assertEqual(cfg.to_dict()["text_config"]["num_experts"], 384)
        self.assertEqual(cfg.text_config.num_experts_per_tok, 10)


def charger_vraies_configs(test):
    """Importe qwen3_vl.py, qwen3_next.py et qwen4_exp.py de la roue avec des stubs pour leurs dependances lourdes."""
    import importlib.util

    avant = set(sys.modules)
    test.addCleanup(lambda: [sys.modules.pop(n) for n in list(sys.modules) if n not in avant and n.startswith("sglang")])
    for nom, rel in (("sglang", ""), ("sglang.srt", "srt"), ("sglang.srt.configs", os.path.join("srt", "configs"))):
        m = types.ModuleType(nom)
        m.__path__ = [os.path.join(SRC_SGLANG, rel)]
        sys.modules[nom] = m
    stubs = {
        "sglang.srt.configs.mamba_utils": dict(Mamba2CacheParams=object, Mamba2StateShape=object, mamba2_state_dtype=None),
        "sglang.srt.configs.update_config": dict(adjust_tp_num_heads_if_necessary=lambda *a, **k: None),
        "sglang.srt.runtime_context": dict(get_parallel=lambda: None),
        "sglang.srt.utils": dict(is_cpu=lambda: True),
    }
    for nom, attrs in stubs.items():
        m = types.ModuleType(nom)
        m.__dict__.update(attrs)
        sys.modules[nom] = m
    for nom in ("qwen3_vl", "qwen3_next", "qwen4_exp"):
        spec = importlib.util.spec_from_file_location("sglang.srt.configs." + nom,
                                                      os.path.join(SRC_SGLANG, "srt", "configs", nom + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["sglang.srt.configs.qwen4_exp"].Qwen4ExpConfig


# ---------------------------------------------------------------------------------------------------------------------
# 5. crochets d'import sur de faux paquets sglang.*
# ---------------------------------------------------------------------------------------------------------------------
FAUX_PAQUETS = {
    "sglang/__init__.py": '__version__ = "0.5.19+gd00d88efc8d6"\n',
    "sglang/srt/__init__.py": "",
    "sglang/srt/configs/__init__.py": "",
    "sglang/srt/configs/model_config.py": textwrap.dedent('''
        import types
        class ModelConfig:
            def __init__(self, model_path, is_draft_model=False, arch="Qwen4ExpForConditionalGeneration", experts=16):
                self.model_path, self.is_draft_model = model_path, is_draft_model
                tc = types.SimpleNamespace(num_experts=experts, num_hidden_layers=3, num_experts_per_tok=4)
                self.hf_config = types.SimpleNamespace(architectures=[arch], text_config=tc)
                self.hf_text_config = tc
        '''),
    "sglang/srt/models/__init__.py": "",
    "sglang/srt/models/qwen4_exp.py": textwrap.dedent('''
        class Qwen4ExpForConditionalGeneration:
            def __init__(self, config):
                self.config = config.text_config
            def load_weights(self, weights):
                self.recu = list(weights)
                return {n for n, _ in self.recu}
        '''),
    "sglang/srt/eplb/__init__.py": "",
    "sglang/srt/eplb/expert_location.py": textwrap.dedent('''
        class ExpertLocationMetadata:
            def __init__(self, n):
                self.n = n
            @property
            def num_logical_experts(self):
                return self.n
            def logical_to_all_physical(self, layer_id, logical_expert_id, require_global_experts=False):
                if logical_expert_id >= self.n:
                    raise IndexError("index %d is out of bounds for dimension 1 with size %d" % (logical_expert_id, self.n))
                return [logical_expert_id]
        '''),
}


def ecrire_faux_paquets(racine, surcharges=None):
    for rel, contenu in dict(FAUX_PAQUETS, **(surcharges or {})).items():
        chemin = os.path.join(racine, *rel.split("/"))
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        with open(chemin, "w", encoding="utf-8") as f:
            f.write(contenu)


class TestCrochets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.plan_path = os.path.join(self.tmp.name, "plan.json")
        faire_plan_fichier(self.plan_path)
        self.ancien_env = os.environ.get(fe.ENV_PLAN)
        os.environ[fe.ENV_PLAN] = self.plan_path
        fe._PLANS.clear()
        avant = set(sys.modules)
        self.addCleanup(lambda: [sys.modules.pop(n) for n in list(sys.modules) if n not in avant and n.startswith("sglang")])
        self.addCleanup(self.restaurer_env)
        self.addCleanup(fe.desinstaller)
        self.meta_path = list(sys.meta_path)
        self.chemin = list(sys.path)
        self.addCleanup(lambda: (sys.path.__setitem__(slice(None), self.chemin)))

    def restaurer_env(self):
        if self.ancien_env is None:
            os.environ.pop(fe.ENV_PLAN, None)
        else:
            os.environ[fe.ENV_PLAN] = self.ancien_env
        fe._PLANS.clear()

    def monter(self, surcharges=None):
        racine = os.path.join(self.tmp.name, "racine")
        ecrire_faux_paquets(racine, surcharges)
        sys.path.insert(0, racine)
        return racine

    def importer(self, nom):
        import importlib

        with contextlib.redirect_stderr(io.StringIO()):
            return importlib.import_module(nom)

    def test_inactif_sans_variable(self):
        os.environ.pop(fe.ENV_PLAN, None)
        self.assertFalse(fe.installer())
        self.assertEqual(sys.meta_path, self.meta_path)

    def test_les_trois_crochets_apres_import(self):
        self.monter()
        self.assertTrue(fe.installer())
        self.assertIsInstance(sys.meta_path[0], fe.Chercheur)
        mc = self.importer("sglang.srt.configs.model_config")
        q4 = self.importer("sglang.srt.models.qwen4_exp")
        el = self.importer("sglang.srt.eplb.expert_location")
        # (a) config : la cible passe a 10 experts, le drafter reste a 16
        with contextlib.redirect_stderr(io.StringIO()):
            cible = mc.ModelConfig("x")
            drafter = mc.ModelConfig("y", is_draft_model=True)
        self.assertEqual((cible.hf_text_config.num_experts, drafter.hf_text_config.num_experts), (10, 16))
        # (b)(c) chargement : experts renumerotes, routeur tranche
        plan = fe.plan_actif()
        modele = q4.Qwen4ExpForConditionalGeneration(cible.hf_config)
        with sans_torch(), contextlib.redirect_stderr(io.StringIO()):
            modele.load_weights(iter(flux_modele(plan)))
        noms = {n for n, _ in modele.recu}
        self.assertIn("model.language_model.layers.2.mlp.experts.9.up_proj.scales", noms)
        self.assertNotIn("model.language_model.layers.2.mlp.experts.10.up_proj.scales", noms)
        self.assertEqual(dict(modele.recu)["model.language_model.layers.1.mlp.gate.weight"].shape, (10, 2))
        # (d) carte d'emplacements : un id logique au-dela de la carte de la cible donne l'identite au lieu d'un IndexError
        carte = el.ExpertLocationMetadata(10)
        self.assertEqual(carte.logical_to_all_physical(0, 3), [3])
        self.assertEqual(carte.logical_to_all_physical(0, 511), [511])
        # le chargeur d'origine reste le chargeur de module (outils qui lisent __loader__)
        self.assertNotIsInstance(mc.__loader__, fe._Chargeur)
        self.assertNotIsInstance(mc.__spec__.loader, fe._Chargeur)

    def test_poussee_partielle_apres_le_premier_chargement(self):
        """weight_updater.py rappelle load_weights avec un sous-ensemble (LoRA fusionnee...) : pas d'exigence de couverture."""
        self.monter()
        fe.installer()
        mc = self.importer("sglang.srt.configs.model_config")
        q4 = self.importer("sglang.srt.models.qwen4_exp")
        with contextlib.redirect_stderr(io.StringIO()):
            cible = mc.ModelConfig("x")
        plan = fe.plan_actif()
        partiel = [("model.language_model.layers.0.mlp.shared_expert.up_proj.weight", Faux([[1]]))]
        modele = q4.Qwen4ExpForConditionalGeneration(cible.hf_config)
        with sans_torch(), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(fe.ErreurElagage):  # un PREMIER chargement partiel est une erreur (poids manquants)
                modele.load_weights(iter(list(partiel) + flux_modele(plan)[:5]))
            modele2 = q4.Qwen4ExpForConditionalGeneration(cible.hf_config)
            modele2.load_weights(iter(flux_modele(plan)))
            modele2.load_weights(iter([]))  # poussee vide : tolere
            modele2.load_weights(iter(partiel))  # poussee en ligne d'un sous-ensemble : tolere
        self.assertEqual(modele2.recu, partiel)

    def test_modele_non_patche_refuse(self):
        """Si la config n'a pas ete patchee avant la construction, load_weights refuse (formes a 16, poids a 10)."""
        self.monter()
        fe.installer()
        q4 = self.importer("sglang.srt.models.qwen4_exp")
        cfg = types.SimpleNamespace(text_config=types.SimpleNamespace(num_experts=16))  # construit a la main : 16 experts
        modele = q4.Qwen4ExpForConditionalGeneration(cfg)
        with self.assertRaises(fe.ErreurElagage) as cm, contextlib.redirect_stderr(io.StringIO()):
            modele.load_weights(iter([]))
        self.assertIn("construit avec config.num_experts=16", str(cm.exception))

    def test_modules_deja_importes(self):
        self.monter()
        mc = self.importer("sglang.srt.configs.model_config")
        self.assertFalse(getattr(mc.ModelConfig.__init__, "_freud_elagage", False))
        fe.installer()  # le module est deja la : crochet immediat
        self.assertTrue(mc.ModelConfig.__init__._freud_elagage)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(mc.ModelConfig("x").hf_text_config.num_experts, 10)

    def test_idempotence_des_poses(self):
        self.monter()
        mc = self.importer("sglang.srt.configs.model_config")
        fe.poser_config(mc)
        premier = mc.ModelConfig.__init__
        fe.poser_config(mc)
        self.assertIs(mc.ModelConfig.__init__, premier)  # pas de double enveloppe

    def test_sglang_a_change(self):
        self.monter({"sglang/srt/configs/model_config.py": "class ModelConfig:\n    def __init__(self, model_path):\n        pass\n",
                     "sglang/srt/models/qwen4_exp.py": "class Autre:\n    pass\n"})
        fe.installer()
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.importer("sglang.srt.configs.model_config")
        self.assertIn("is_draft_model", str(cm.exception))
        self.assertNotIn("sglang.srt.configs.model_config", sys.modules)  # l'import a echoue proprement
        with self.assertRaises(fe.ErreurElagage) as cm:
            self.importer("sglang.srt.models.qwen4_exp")
        self.assertIn("Qwen4ExpForConditionalGeneration", str(cm.exception))

    def test_modules_non_surveilles_intacts(self):
        racine = self.monter({"sglang/srt/autre.py": "X = 1\n"})
        fe.installer()
        autre = self.importer("sglang.srt.autre")
        self.assertEqual(autre.X, 1)
        self.assertNotIsInstance(autre.__loader__, fe._Chargeur)
        self.assertTrue(racine)


def faire_plan_fichier(chemin, **kw):
    p = faire_plan(couches=3, n_experts=16, garder=10, top_k=4, **kw)
    with open(chemin, "w") as f:
        json.dump({"version": 1, "n_experts": 16, "garder": 10, "top_k": 4, "n_couches": 3,
                   "couches": {str(c): ids for c, ids in p.couches.items()}}, f)
    return p


# ---------------------------------------------------------------------------------------------------------------------
# 6. sitecustomize dans un vrai sous-processus
# ---------------------------------------------------------------------------------------------------------------------
SONDE = textwrap.dedent('''
    import json, os, sys, types
    sortie = {"freud_importe_au_demarrage": "freud_elagage" in sys.modules,
              "autre_sitecustomize": os.environ.get("AUTRE_SITECUSTOMIZE")}
    import sglang.srt.configs.model_config as mc
    import sglang.srt.models.qwen4_exp as q4
    import sglang.srt.eplb.expert_location as el
    sortie["config_posee"] = bool(getattr(mc.ModelConfig.__init__, "_freud_elagage", False))
    if sortie["config_posee"]:
        cible, drafter = mc.ModelConfig("x"), mc.ModelConfig("y", is_draft_model=True)
        sortie["experts"] = [cible.hf_text_config.num_experts, drafter.hf_text_config.num_experts]
        class Routeur:
            def __init__(self, lignes): self.lignes = lignes
            @property
            def shape(self): return (len(self.lignes), 1)
            def index_select(self, dim, idx): return Routeur([self.lignes[i] for i in idx])
            def contiguous(self): return self
        poids = [("model.language_model.layers.%d.mlp.gate.weight" % c, Routeur(list(range(16)))) for c in range(3)]
        poids += [("model.language_model.layers.%d.mlp.experts.%d.up_proj.qweight" % (c, j), (c, j)) for c in range(3) for j in range(16)]
        poids += [("mtp.layers.0.mlp.experts.15.up_proj.weight", "drafter")]
        m = q4.Qwen4ExpForConditionalGeneration(cible.hf_config)
        m.load_weights(poids)
        sortie["noms_experts"] = sorted(n for n, _ in m.recu if ".experts." in n and n.startswith("model.language_model.layers.0."))
        sortie["routeur_0"] = dict(m.recu)["model.language_model.layers.0.mlp.gate.weight"].lignes
        sortie["drafter_intact"] = ("mtp.layers.0.mlp.experts.15.up_proj.weight", "drafter") in m.recu
        sortie["carte"] = el.ExpertLocationMetadata(10).logical_to_all_physical(0, 400)
        sortie["torch_importe"] = "torch" in sys.modules
    print("SORTIE=" + json.dumps(sortie))
''')


class TestSitecustomize(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = self.tmp.name
        self.racine = os.path.join(t, "racine")
        ecrire_faux_paquets(self.racine)
        # un faux torch qui refuse l'import : le sous-processus reste leger (les "tenseurs" y sont des objets maison)
        os.makedirs(os.path.join(self.racine, "torch"))
        with open(os.path.join(self.racine, "torch", "__init__.py"), "w") as f:
            f.write("raise ImportError('pas de torch dans ce test')\n")
        # un autre sitecustomize, plus loin dans le chemin : il doit tourner aussi
        self.autre = os.path.join(t, "autre")
        os.makedirs(self.autre)
        with open(os.path.join(self.autre, "sitecustomize.py"), "w") as f:
            f.write("import os\nos.environ['AUTRE_SITECUSTOMIZE'] = '1'\n")
        self.plan = os.path.join(t, "plan.json")
        faire_plan_fichier(self.plan)

    def lancer(self, avec_plan):
        env = dict(os.environ)
        env.pop(fe.ENV_PLAN, None)
        env.pop("AUTRE_SITECUSTOMIZE", None)
        env["PYTHONPATH"] = os.pathsep.join([ICI, self.autre, self.racine])
        if avec_plan:
            env[fe.ENV_PLAN] = self.plan
        r = subprocess.run([sys.executable, "-c", SONDE], env=env, capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        lignes = [l for l in r.stdout.splitlines() if l.startswith("SORTIE=")]
        self.assertEqual(len(lignes), 1, r.stdout + r.stderr[-1000:])
        return json.loads(lignes[0][len("SORTIE="):]), r.stderr

    def test_actif(self):
        s, err = self.lancer(True)
        self.assertEqual(s["autre_sitecustomize"], "1")  # le sitecustomize masque a tourne quand meme
        self.assertTrue(s["config_posee"])
        self.assertEqual(s["experts"], [10, 16])
        plan = faire_plan(couches=3, n_experts=16, garder=10, top_k=4)
        self.assertEqual(s["noms_experts"], sorted("model.language_model.layers.0.mlp.experts.%d.up_proj.qweight" % j for j in range(10)))
        self.assertEqual(s["routeur_0"], plan.couches[0])
        self.assertTrue(s["drafter_intact"])
        self.assertEqual(s["carte"], [400])
        self.assertFalse(s["torch_importe"])
        self.assertIn("[elagage] config : num_experts 16 -> 10", err)

    def test_inactif_sans_variable(self):
        s, err = self.lancer(False)
        self.assertEqual(s["autre_sitecustomize"], "1")
        self.assertFalse(s["freud_importe_au_demarrage"])  # rien n'est charge si l'elagage n'est pas demande
        self.assertFalse(s["config_posee"])
        self.assertNotIn("[elagage]", err)


# ---------------------------------------------------------------------------------------------------------------------
# 7. plan_elagage.py
# ---------------------------------------------------------------------------------------------------------------------
def faire_stats(couches=4, E=16, graine=0, avec_score=True, nul=()):
    """Statistiques au format exact de stats_experts (train_lora.py l.704-713)."""
    rnd = random.Random(graine)
    out = {"jetons": 1000, "exemples": 12, "s": 1.0, "couches": {}}
    for c in range(couches):
        n = [0 if (c, i) in nul else rnd.randint(1, 500) for i in range(E)]
        g = [0.0 if x == 0 else x * rnd.uniform(0.05, 0.15) for x in n]
        f = [rnd.uniform(0.5, 2.0) for _ in range(E)]
        e = {"n": [float(x) for x in n], "g": g, "g_moy": [a / max(b, 1) for a, b in zip(g, n)], "f_moy": f,
             "jamais": sum(1 for x in n if x == 0), "masse_75pct_experts": 0.9}
        if avec_score:
            e["score"] = [(a / sum(n)) * b for a, b in zip(g, f)]
        out["couches"][str(c)] = e
    return out


class TestPlanElagage(unittest.TestCase):
    def test_selection_par_score(self):
        stats = faire_stats()
        plan = pe.construire_plan(stats, 12, "score", top_k=4)
        for c in range(4):
            sc = stats["couches"][str(c)]["score"]
            attendu = sorted(sorted(range(16), key=lambda i: (-sc[i], i))[:12])
            self.assertEqual(plan["couches"][str(c)], attendu)
            self.assertEqual(plan["couches"][str(c)], sorted(set(plan["couches"][str(c)])))
        self.assertEqual((plan["garder"], plan["n_experts"], plan["n_couches"]), (12, 16, 4))

    def test_criteres_differents(self):
        stats = faire_stats(couches=1, E=8)
        e = stats["couches"]["0"]
        e["n"] = [10.0] * 8
        e["g"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]  # l'expert 7 domine en masse...
        e["score"] = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 0.1]  # ...mais pas en score (sortie de faible norme)
        self.assertEqual(pe.construire_plan(stats, 4, "g", 2)["couches"]["0"], [4, 5, 6, 7])
        self.assertEqual(pe.construire_plan(stats, 4, "score", 2)["couches"]["0"], [0, 1, 2, 3])
        e["n"] = [0.0, 50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 1.0]
        self.assertEqual(pe.construire_plan(stats, 3, "n", 2)["couches"]["0"], [1, 2, 3])

    def test_critere_reap(self):
        """reap = g_moy * f_moy (moyenne sur les jetons ROUTES) : un expert rare mais fort est garde, pas par score."""
        stats = faire_stats(couches=1, E=8)
        e = stats["couches"]["0"]
        e["n"] = [1000.0, 900.0, 800.0, 700.0, 10.0, 600.0, 500.0, 400.0]  # l'expert 4 est tres rare...
        e["g"] = [100.0, 90.0, 80.0, 70.0, 1.0, 60.0, 50.0, 40.0]
        e["score"] = [0.9, 0.8, 0.7, 0.6, 0.001, 0.5, 0.4, 0.3]  # ...donc dernier au score pondere par la frequence
        e["g_moy"] = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        e["f_moy"] = [1.0, 1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0]  # mais sa sortie est enorme quand il est choisi
        self.assertNotIn(4, pe.construire_plan(stats, 4, "score", 2)["couches"]["0"])
        self.assertIn(4, pe.construire_plan(stats, 4, "reap", 2)["couches"]["0"])
        self.assertEqual(pe.construire_plan(stats, 4, "reap", 2)["couches"]["0"], [0, 1, 2, 4])  # puis departage par g
        e["f_moy"] = [0.0] * 8  # normes non mesurees : refus explicite plutot qu'un classement silencieux par g
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(stats, 4, "reap", 2)
        del e["f_moy"]
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(stats, 4, "reap", 2)

    def test_determinisme_et_egalites(self):
        stats = faire_stats(couches=1, E=10)
        e = stats["couches"]["0"]
        e["n"] = [0.0] * 10
        e["g"] = [0.0] * 10
        e["score"] = [0.0] * 10  # rien n'a ete mesure : l'ordre des ids tranche
        self.assertEqual(pe.construire_plan(stats, 6, "score", 2)["couches"]["0"], [0, 1, 2, 3, 4, 5])
        e["score"] = [float("nan"), 1.0, float("inf"), 1.0] + [0.5] * 6  # valeurs non finies : en dernier
        e["g"] = [1.0] * 10
        e["n"] = [1.0] * 10
        self.assertEqual(pe.construire_plan(stats, 3, "score", 2)["couches"]["0"], [1, 3, 4])

    def test_rapport(self):
        stats = faire_stats(couches=2, E=8)
        e = stats["couches"]["0"]
        e["n"] = [10.0, 0.0, 30.0, 0.0, 20.0, 40.0, 0.0, 0.0]
        e["g"] = [1.0, 0.0, 3.0, 0.0, 2.0, 4.0, 0.0, 0.0]
        e["score"] = list(e["g"])
        plan = pe.construire_plan(stats, 4, "score", top_k=2)
        c0 = plan["couches"]["0"]
        self.assertEqual(c0, [0, 2, 4, 5])
        d = plan["rapport"]["par_couche"]["0"]
        self.assertAlmostEqual(d["masse_gardee"], 1.0)
        self.assertAlmostEqual(d["affectations_gardees"], 1.0)
        self.assertEqual((d["jamais_choisis"], d["jamais_choisis_gardes"]), (4, 0))
        plan = pe.construire_plan(stats, 3, "score", top_k=2)
        d = plan["rapport"]["par_couche"]["0"]
        self.assertAlmostEqual(d["masse_gardee"], (3.0 + 2.0 + 4.0) / 10.0)
        self.assertAlmostEqual(d["affectations_gardees"], (30.0 + 20.0 + 40.0) / 100.0)
        r = plan["rapport"]
        self.assertEqual(r["masse_gardee"]["min"], min(x["masse_gardee"] for x in r["par_couche"].values()))
        self.assertEqual(r["pires_couches_masse"][0]["masse_gardee"], r["masse_gardee"]["min"])
        txt = pe.texte_rapport(plan)
        self.assertIn("garder 3 experts sur 8", txt)
        self.assertIn("masse de routage gardee", txt)
        self.assertTrue(all(ord(ch) < 128 for ch in txt))  # messages sans accents

    def test_refus(self):
        stats = faire_stats()
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(stats, 3, "score", top_k=4)  # sous le top-k
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(stats, 17, "score", top_k=4)  # plus que d'experts
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(stats, 8, "inconnu", top_k=4)
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(faire_stats(avec_score=False), 8, "score", top_k=4)
        pe.construire_plan(faire_stats(avec_score=False), 8, "g", top_k=4)  # sans score, g suffit
        incoherent = faire_stats()
        incoherent["couches"]["2"]["g"] = incoherent["couches"]["2"]["g"][:-1]
        with self.assertRaises(pe.ErreurStats):
            pe.construire_plan(incoherent, 8, "g", top_k=4)
        with self.assertRaises(pe.ErreurStats):  # la config annonce un autre nombre d'experts
            pe.construire_plan(stats, 8, "score", 4, modele={"num_experts": 512})
        with self.assertRaises(fe.ErreurPlan):  # la config annonce 6 couches, les stats n'en ont que 4
            pe.construire_plan(stats, 8, "score", 4, modele={"num_experts": 16, "num_hidden_layers": 6})

    def test_plan_chargeable_par_le_chargeur(self):
        plan = pe.construire_plan(faire_stats(), 12, "score", top_k=4)
        recharge = fe.plan_depuis_dict(json.loads(json.dumps(plan)), "relu")
        self.assertEqual(recharge.empreinte, plan["empreinte"])
        for c in range(4):
            for nouveau, ancien in enumerate(plan["couches"][str(c)]):
                self.assertEqual(recharge.nouvel_id(c, ancien), nouveau)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats = os.path.join(tmp, "stats_experts.json")
            with open(stats, "w") as f:
                json.dump(faire_stats(), f)
            sortie = os.path.join(tmp, "plan.json")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(pe.main([stats, "--garder", "12", "--top_k", "4", "--sortie", sortie]), 0)
            self.assertIn("garder 12 experts sur 16", out.getvalue())
            self.assertEqual(fe.charger_plan(sortie).garder, 12)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(pe.main(["--verifier", sortie]), 0)
            self.assertIn("PLAN VALIDE", out.getvalue())
            # sortie par defaut a cote des stats
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pe.main([stats, "--garder", "12", "--top_k", "4"]), 0)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "plan_elagage_K12.json")))
            # le top-k par defaut (10) interdit K=9 ; une config mal assortie est refusee
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(pe.main([stats, "--garder", "9", "--sortie", sortie]), 2)
            self.assertIn("top-k", err.getvalue())
            cfg = os.path.join(tmp, "config.json")
            with open(cfg, "w") as f:
                json.dump({"text_config": {"num_experts": 32, "num_hidden_layers": 4, "num_experts_per_tok": 4}}, f)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pe.main([stats, "--garder", "12", "--config", cfg, "--sortie", sortie]), 2)
                self.assertEqual(pe.main([os.path.join(tmp, "absent.json"), "--sortie", sortie]), 2)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pe.main(["--verifier", sortie, "--config", cfg]), 2)  # le plan ne colle pas a cette config

    @unittest.skipUnless(os.path.isfile(CONFIG), "config.json du modele absent")
    def test_echelle_reelle_avec_la_vraie_config(self):
        """48 couches x 512 experts, K=384 : plan produit, controle contre le vrai config.json, charge par le chargeur."""
        cfg = pe.lire_config(CONFIG)
        self.assertEqual((cfg["num_experts"], cfg["num_hidden_layers"], cfg["num_experts_per_tok"]), (512, 48, 10))
        stats = faire_stats(couches=48, E=512, graine=3, nul=[(c, i) for c in range(48) for i in range(0, 40)])
        plan = pe.construire_plan(stats, 384, "score", cfg["num_experts_per_tok"], cfg, "stats_synthetiques")
        self.assertEqual({len(v) for v in plan["couches"].values()}, {384})
        self.assertEqual(plan["modele"], {"hidden_size": 2560, "moe_intermediate_size": 640})
        p = fe.plan_depuis_dict(json.loads(json.dumps(plan)))
        fe.verifier_config(p, types.SimpleNamespace(**cfg))
        # 40 experts jamais choisis par couche : tous ecartes en premier
        for c in range(48):
            self.assertTrue(all(p.nouvel_id(c, i) is None for i in range(0, 40)))
        self.assertGreater(plan["rapport"]["masse_gardee"]["min"], 0.5)


# ---------------------------------------------------------------------------------------------------------------------
# 7b. verifie_elagage.py : comparaison, client /generate (faux serveur HTTP local), journaux
# ---------------------------------------------------------------------------------------------------------------------
def faux_logprobs(lps, top1=None, empreinte="e1"):
    return {"version": 1, "empreinte": empreinte, "n_sequences": len(lps),
            "sequences": [{"n": len(l) + 1, "lp": list(l), "top1": None if top1 is None else list(top1[i])}
                          for i, l in enumerate(lps)]}


class TestVerifie(unittest.TestCase):
    def test_comparaison_et_seuils(self):
        avant = faux_logprobs([[-1.0] * 10, [-2.0] * 10], top1=[[1] * 10, [2] * 10])
        apres = faux_logprobs([[-1.04] * 10, [-2.04] * 10], top1=[[1] * 9 + [9], [2] * 10])
        m = ve.comparer(avant, apres)
        self.assertEqual((m["n_jetons"], m["n_sequences"]), (20, 2))
        self.assertAlmostEqual(m["nll_avant"], 1.5)
        self.assertAlmostEqual(m["delta_nll"], 0.04)
        self.assertAlmostEqual(m["accord_top1"], 19 / 20)
        self.assertEqual(m["part_jetons_perdant_plus_1_nat"], 0.0)
        self.assertEqual(ve.verdict(m), "ACCEPTABLE")  # 0.04 > 0.03
        m["delta_nll"] = 0.02
        m["accord_top1"] = 0.97
        self.assertEqual(ve.verdict(m), "BON")
        m["accord_top1"] = 0.90
        self.assertTrue(ve.verdict(m).startswith("ACCEPTABLE (accord top-1"))
        for d, attendu in ((0.10, "DEGRADE"), (0.20, "TROP DEGRADE")):
            m["delta_nll"] = d
            self.assertEqual(ve.verdict(m), attendu)
        self.assertIn("VERDICT", ve.texte_comparaison(m))

    def test_bruit_et_refus(self):
        a = faux_logprobs([[-1.0, -2.0, -3.0]])
        b = faux_logprobs([[-1.0, -2.0, -4.0]])
        bis = faux_logprobs([[-1.1, -2.0, -3.0]])
        m = ve.comparer(a, b, bis)
        self.assertAlmostEqual(m["bruit_repetition_moy_abs"], 0.1 / 3)
        self.assertAlmostEqual(m["delta_nll"], 1.0 / 3)
        self.assertAlmostEqual(m["part_jetons_perdant_plus_1_nat"], 0.0)  # -1.0 n'est pas < -1.0
        with self.assertRaises(ValueError):
            ve.comparer(a, faux_logprobs([[-1.0, -2.0, -3.0]], empreinte="autre"))
        with self.assertRaises(ValueError):
            ve.comparer(a, faux_logprobs([[-1.0, -2.0]]))
        with self.assertRaises(ValueError):
            ve.comparer(a, b, faux_logprobs([[-1.0, -2.0, -3.0]], empreinte="autre"))

    def test_client_logprobs_contre_faux_serveur(self):
        import http.server
        import threading

        vus = []

        class Faux(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                vus.append(corps)
                ids = corps["input_ids"]
                rep = ids if self.server.mode != "altere" else ids[:-1] + [0]
                il = [[None, rep[0], None]] + [[-0.5 - 0.1 * i, t, None] for i, t in enumerate(rep[1:])]
                m = {"input_token_logprobs": il}
                if corps.get("top_logprobs_num"):
                    m["input_top_logprobs"] = [None] + [[[-0.01, 7, None]] for _ in rep[1:]]
                data = json.dumps([{"meta_info": m}]).encode()
                self.send_response(200 if self.server.mode != "erreur" else 500)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = http.server.HTTPServer(("127.0.0.1", 0), Faux)
        srv.mode = "ok"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        with tempfile.TemporaryDirectory() as tmp:
            seq = os.path.join(tmp, "seq.json")
            with open(seq, "w") as f:
                json.dump([{"ids": [5, 6, 7, 8]}, [1, 2, 3], [9]], f)  # la 3e (1 jeton) est ecartee
            sortie = os.path.join(tmp, "base.json")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ve.main(["logprobs", "--url", url, "--sequences", seq, "--out", sortie, "--top1"]), 0)
            with open(sortie) as f:
                res = json.load(f)
            self.assertEqual(res["n_sequences"], 2)
            self.assertEqual([len(s["lp"]) for s in res["sequences"]], [3, 2])
            self.assertAlmostEqual(res["sequences"][0]["lp"][1], -0.6)
            self.assertEqual(res["sequences"][0]["top1"], [7, 7, 7])
            self.assertTrue(vus[0]["return_logprob"] and vus[0]["logprob_start_len"] == 0)
            self.assertEqual(vus[0]["sampling_params"]["max_new_tokens"], 1)
            # comparaison d'un fichier avec lui-meme : ecart nul, accord total
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(ve.main(["compare", "--avant", sortie, "--apres", sortie, "--avant2", sortie]), 0)
            self.assertIn("VERDICT : BON", out.getvalue())
            # le serveur voit d'autres jetons ou repond par une erreur : rien d'exploitable -> code 3, erreurs notees dans le fichier
            for mode, attendu in (("altere", "d'autres jetons"), ("erreur", "HTTP 500")):
                srv.mode = mode
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(ve.main(["logprobs", "--url", url, "--sequences", seq, "--out", sortie]), 3)
                with open(sortie) as f:
                    res = json.load(f)
                self.assertEqual((res["n_sequences"], res["complete"]), (0, False))
                self.assertIn(attendu, " ".join(res["erreurs"]))

    def test_journal(self):
        texte = "\n".join([
            "[2026-10-25 10:00:00] Load weight end. type=Qwen4ExpForConditionalGeneration, dtype=torch.bfloat16, avail mem=31.12 GB, mem usage=63.50 GB.",
            "[2026-10-25 10:00:09] KV Cache is allocated. #tokens: 1200000, K size: 9.00 GB, V size: 9.00 GB",
            "[elagage] flux elague : 165888 tenseurs ...",
            "ligne sans interet"])
        cles = ve.lignes_cles(texte)
        self.assertEqual(len(cles["Load weight end"]), 1)
        self.assertEqual(len(cles["[elagage]"]), 1)
        self.assertEqual(len(cles["avail mem"]), 1)
        self.assertEqual(len(cles["KV Cache is allocated"]), 1)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "a.log"), os.path.join(tmp, "b.log")
            for chemin in (a, b):
                with open(chemin, "w") as f:
                    f.write(texte)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(ve.main(["journal", "--avant", a, "--apres", b]), 0)
            self.assertIn("mem usage", out.getvalue())
            self.assertIn("AUCUNE", out.getvalue())  # pas de ligne d'acceptation MTP dans l'exemple


# ---------------------------------------------------------------------------------------------------------------------
# 8. garde-fous contre une derive de SGLang (lecture de la roue par ast, sans l'importer)
# ---------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(SRC_SGLANG and os.path.isdir(SRC_SGLANG), "FREUD_SGLANG_SRC absent")
class TestContratSglang(unittest.TestCase):
    def lire(self, rel):
        chemin = os.path.join(SRC_SGLANG, *rel.split("/"))
        with open(chemin, "r", encoding="utf-8") as f:
            src = f.read()
        return src, ast.parse(src)

    @staticmethod
    def trouver(arbre, classe, methode=None):
        for n in ast.walk(arbre):
            if isinstance(n, ast.ClassDef) and n.name == classe:
                if methode is None:
                    return n
                for m in n.body:
                    if isinstance(m, ast.FunctionDef) and m.name == methode:
                        return m
        return None

    def test_les_modules_surveilles_existent(self):
        for nom in fe.CROCHETS:
            rel = "/".join(nom.split(".")[1:]) + ".py"  # sglang.srt.x.y -> srt/x/y.py
            self.assertTrue(os.path.isfile(os.path.join(SRC_SGLANG, *rel.split("/"))), rel)

    def test_model_config(self):
        src, arbre = self.lire("srt/configs/model_config.py")
        init = self.trouver(arbre, "ModelConfig", "__init__")
        self.assertIsNotNone(init)
        self.assertIn("is_draft_model", [a.arg for a in init.args.args])
        self.assertIn("self.hf_text_config = get_hf_text_config(self.hf_config)", src)
        self.assertIn("self.is_draft_model = is_draft_model", src)

    def test_load_weights_de_la_cible(self):
        src, arbre = self.lire("srt/models/qwen4_exp.py")
        lw = self.trouver(arbre, "Qwen4ExpForConditionalGeneration", "load_weights")
        self.assertIsNotNone(lw)
        self.assertEqual([a.arg for a in lw.args.args], ["self", "weights"])
        corps = ast.get_source_segment(src, lw)
        self.assertIn('num_experts = getattr(self.config, "num_experts", None)', corps)
        self.assertIn("FusedMoE.make_expert_params_mapping(", corps)
        self.assertIn('name.replace("model.language_model.", "model.")', corps)
        self.assertIn('if "mtp" in name:', corps)  # le drafter est ignore par la cible
        self.assertIn("for name, loaded_weight in weights:", corps)  # boucle sur le flux : tout iterable convient
        # la carte d'emplacements lit num_experts de la config texte
        self.assertIn("num_logical_experts=text_config.num_experts", src)

    def test_bloc_moe_lit_num_experts_de_la_config(self):
        src, arbre = self.lire("srt/models/qwen2_moe.py")
        init = ast.get_source_segment(src, self.trouver(arbre, "Qwen2MoeSparseMoeBlock", "__init__"))
        self.assertIn("config.num_experts", init)
        self.assertIn("ReplicatedLinear(", init)
        self.assertIn("config.hidden_size,\n            config.num_experts,", init)  # routeur [num_experts, hidden]

    def test_carte_d_emplacements(self):
        src, arbre = self.lire("srt/eplb/expert_location.py")
        f = self.trouver(arbre, "ExpertLocationMetadata", "logical_to_all_physical")
        self.assertIsNotNone(f)
        self.assertEqual([a.arg for a in f.args.args][:3], ["self", "layer_id", "logical_expert_id"])
        self.assertIn("def num_logical_experts(self)", src)
        # le chargeur d'experts interroge bien la carte globale
        src_l, _ = self.lire("srt/layers/moe/fused_moe_triton/layer.py")
        self.assertIn("global_expert_location_metadata.logical_to_all_physical(", src_l)

    def test_le_drafter_a_sa_propre_config(self):
        src, _ = self.lire("srt/managers/tp_worker.py")
        self.assertIn("is_draft_model=self.is_draft_worker", src)
        self.assertIn("get_spec().speculative_draft_model_path", src)
        src_m, _ = self.lire("srt/models/qwen4_exp_mtp.py")
        self.assertIn("config = copy.deepcopy(config)", src_m)
        src_r, _ = self.lire("srt/model_executor/model_runner.py")
        self.assertIn("if self.is_draft_worker:\n            return\n        expert_rank", src_r)

    def test_pas_de_fusion_de_l_expert_partage_sur_cuda(self):
        src, _ = self.lire("srt/models/qwen3_5.py")
        self.assertNotIn("enable_cuda_shared_expert_fusion", src)

    def test_surcharge_json_heritee_par_le_drafter(self):
        """C'est la raison de ne pas passer par --json-model-override-args."""
        src, _ = self.lire("srt/server_args.py")
        self.assertIn("When unset, the draft inherits", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
