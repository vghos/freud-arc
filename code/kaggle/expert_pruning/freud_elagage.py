#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""freud_elagage.py : elagage d'experts facon REAP, applique AU CHARGEMENT dans SGLang (aucun nouveau checkpoint).

Pourquoi : le checkpoint (~181 Go) ne peut pas etre re-televerse. Les experts routes 4 bits pesent ~64 Go sur la carte ;
en garder K=384 sur 512 libere ~16 Go pour le cache KV (plus de parties en parallele) et reduit le nombre d'experts
distincts lus a chaque pas de decodage. Le plan (quels experts garder, couche par couche) vient de plan_elagage.py.

Ce module n'importe NI torch NI sglang au demarrage (il est charge par sitecustomize.py dans CHAQUE processus Python
de l'environnement, y compris les sous-processus du scheduler lances en "spawn") : il pose seulement un chercheur
d'import qui, quand SGLang importe l'un des trois modules ci-dessous, enveloppe la fonction voulue APRES l'execution du
module. Rien n'est actif si la variable d'environnement FREUD_ELAGAGE_PLAN est absente.

Les trois crochets (references : roue sglang-0.5.19+gd00d88efc8d6, chemins relatifs a sglang/srt/) :

  (a) configs/model_config.py : ModelConfig.__init__ (l.275-337). Une fois l'objet construit, si ce n'est PAS un
      drafter (self.is_draft_model, l.304) et si l'architecture est Qwen4ExpForConditionalGeneration, on pose
      hf_text_config.num_experts = K. Tout ce qui lit num_experts ensuite voit K : Qwen2MoeSparseMoeBlock (models/
      qwen2_moe.py l.278-283, 330-336 : FusedMoE(num_experts=...), l.346-352 : routeur ReplicatedLinear(hidden, K)),
      get_model_config_for_expert_location (models/qwen4_exp.py l.2379-2388 -> carte des emplacements d'experts,
      model_runner.py l.692-715, calculee AVANT le chargement), self.config.num_experts de load_weights (l.2044).
      Le drafter a son propre ModelConfig (managers/tp_worker.py l.451-468 : chemin et is_draft_model=True ; config
      lue dans SON dossier, get_config est mis en cache mais ModelConfig en prend une copie profonde, l.327) : il
      garde ses 512 experts. On ne touche donc JAMAIS --json-model-override-args (il serait herite par le drafter,
      server_args.py l.2171-2177).

  (b)+(c) models/qwen4_exp.py : Qwen4ExpForConditionalGeneration.load_weights (l.2028-2377). Le flux de poids
      (nom, tenseur) est enveloppe : les experts ecartes sont abandonnes avant d'etre passes au chargeur, les experts
      gardes sont RENUMEROTES 0..K-1 dans l'ordre du plan (nom "...mlp.experts.J.gate_proj.qweight" -> J devient la
      position de J dans la liste gardee ; le chargeur existant les range alors dans w13_qweight[nouvel_id] via
      FusedMoE.make_expert_params_mapping, fused_moe_triton/layer.py l.1538-1563 et weight_loader l.916-989), et la
      matrice du routeur "...mlp.gate.weight" [512, 2560] est reduite aux K lignes gardees, dans le meme ordre.
      A la fin du flux on verifie que chaque couche a recu son routeur et ses K experts (sinon erreur franche : une
      memoire non initialisee dans un expert se verrait trop tard).

  (d) eplb/expert_location.py : ExpertLocationMetadata.logical_to_all_physical (l.347-378). La carte d'emplacements
      est GLOBALE au processus et calculee pour la cible (K experts logiques). Le drafter (couche 0, 512 experts BF16)
      la consulte quand FusedMoE.weight_loader charge ses experts (fused_moe_triton/layer.py l.941-989) : sans garde, les
      experts 384..511 du drafter donneraient un IndexError. On renvoie l'identite pour un id logique hors de la carte.

Hypotheses (a verifier sur GPU, cf. README.md) :
  * un seul GPU, ep_size=1 (FusedMoE exige K % ep_size == 0, l.304), pas d'EPLB, pas de DeepEP/Mori (forward non
    concerne par la carte d'emplacements : seul le chemin deepep passe ExpertLocationDispatchInfo, qwen2_moe.py l.572) ;
  * experts GPTQ-Marlin (AutoRound W4A16) : create_weights/process_weights_after_loading ne lisent que la forme des
    tenseurs (quantization/gptq/schemes/gptq_moe.py, hardware_backend/gpu/quantization/gptq_kernels.py l.276-355) ;
  * routeur Triton "moe_fused_gate" : BLOCK_N = prochaine puissance de 2 avec masque, tout N convient (kernels/ops/moe/
    moe_fused_gate.py l.349) ; norm_topk_prob=True (configs/qwen3_next.py l.214) : les poids top-10 sont renormalises,
    la constante du softmax sur 512 vs K experts n'a aucune importance ;
  * pas de fusion de l'expert partage dans FusedMoE sur CUDA (qwen3_5.py l.879/1136 ne passent pas
    enable_cuda_shared_expert_fusion) : les tenseurs "mlp.shared_expert*" ne dependent pas du nombre d'experts.

Usage : voir README.md. Variables : FREUD_ELAGAGE_PLAN=/chemin/plan_elagage.json (active), et PYTHONPATH contenant le
dossier de ce fichier (pour que sitecustomize.py soit charge dans tous les processus).
"""
from __future__ import annotations

import functools
import os
import re
import sys

ENV_PLAN = "FREUD_ELAGAGE_PLAN"
ARCH_CIBLE = "Qwen4ExpForConditionalGeneration"
VERSION_PLAN = 1
SGLANG_TESTE = "0.5.19+gd00d88efc8d6"


class ErreurPlan(ValueError):
    """Le fichier de plan est invalide (structure, bornes, empreinte)."""


class ErreurElagage(RuntimeError):
    """Le plan ne colle pas au modele / au flux de poids, ou SGLang a change sous nos pieds."""


def _log(msg):
    try:
        sys.stderr.write("[elagage] %s\n" % msg)
        sys.stderr.flush()
    except Exception:
        pass


# =====================================================================================================================
# 1. LE PLAN
# =====================================================================================================================
def _empreinte(couches):
    import hashlib

    h = hashlib.sha1(usedforsecurity=False)  # simple empreinte de plan, pas de securite
    for c in sorted(couches):
        h.update(("%d:%s;" % (c, ",".join(str(i) for i in couches[c]))).encode("ascii"))
    return h.hexdigest()[:16]


class Plan(object):
    """Experts d'origine gardes, couche par couche (K identique partout) ; nouvel id = position dans la liste."""

    def __init__(self, garder, n_experts, n_couches, top_k, couches, empreinte, chemin="<dict>", modele=None):
        self.garder = garder
        self.n_experts = n_experts
        self.n_couches = n_couches
        self.top_k = top_k
        self.couches = couches
        self.empreinte = empreinte
        self.chemin = chemin
        self.modele = modele or {}
        self.index = {c: {ancien: nouveau for nouveau, ancien in enumerate(ids)} for c, ids in couches.items()}
        self._cache_index = {}

    def nouvel_id(self, couche, ancien):
        """Nouvel id (0..K-1) d'un expert d'origine, ou None s'il est ecarte."""
        return self.index[couche].get(ancien)

    def indices(self, couche, like=None):
        """Les K ids d'origine gardes de la couche, en tenseur d'index (sur le meme device que `like`)."""
        cle = (couche, str(getattr(like, "device", None)))
        idx = self._cache_index.get(cle)
        if idx is None:
            idx = _fabriquer_index(self.couches[couche], like)
            self._cache_index[cle] = idx
        return idx

    def resume(self):
        return "K=%d sur %d experts, %d couches, plan %s (%s)" % (
            self.garder, self.n_experts, self.n_couches, self.empreinte, self.chemin)


def _lire_couches(brut, source):
    """{"3": [ids]} -> {3: [ids]} avec types verifies."""
    if not isinstance(brut, dict) or not brut:
        raise ErreurPlan("%s : champ 'couches' absent ou vide" % source)
    couches = {}
    for cle, ids in brut.items():
        try:
            c = int(cle)
        except (TypeError, ValueError):
            raise ErreurPlan("%s : cle de couche non entiere %r" % (source, cle))
        if not isinstance(ids, (list, tuple)):
            raise ErreurPlan("%s : couche %s : liste d'ids attendue" % (source, cle))
        try:
            couches[c] = [int(i) for i in ids]
        except (TypeError, ValueError):
            raise ErreurPlan("%s : couche %s : ids non entiers" % (source, cle))
    return couches


def _verifier_listes(couches, garder, n_experts, source):
    """K identique partout, ids tries strictement croissants et dans [0, n_experts[."""
    for c, ids in sorted(couches.items()):
        if len(ids) != garder:
            raise ErreurPlan("%s : couche %d : %d ids au lieu de K=%d (K doit etre le meme partout, "
                             "le modele est construit avec un seul num_experts)" % (source, c, len(ids), garder))
        if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)):
            raise ErreurPlan("%s : couche %d : ids non strictement croissants (liste triee et sans doublon attendue)"
                             % (source, c))
        if ids[0] < 0 or ids[-1] >= n_experts:
            raise ErreurPlan("%s : couche %d : ids hors de [0, %d[" % (source, c, n_experts))


def plan_depuis_dict(d, source="<dict>"):
    """Valide un plan deja charge (dict) et le renvoie sous forme de Plan. Toute anomalie leve ErreurPlan."""
    if not isinstance(d, dict):
        raise ErreurPlan("%s : le plan doit etre un objet JSON" % source)
    if d.get("version") != VERSION_PLAN:
        raise ErreurPlan("%s : version de plan %r non geree (attendu %d)" % (source, d.get("version"), VERSION_PLAN))
    try:
        garder, n_experts = int(d["garder"]), int(d["n_experts"])
        top_k = int(d.get("top_k", 10))
    except (KeyError, TypeError, ValueError) as e:
        raise ErreurPlan("%s : champs 'garder' / 'n_experts' absents ou non entiers (%r)" % (source, e))
    couches = _lire_couches(d.get("couches"), source)
    n_couches = int(d.get("n_couches", len(couches)))
    if not 1 <= top_k <= garder <= n_experts:
        raise ErreurPlan("%s : il faut 1 <= top_k (%d) <= garder (%d) <= n_experts (%d) : on n'elague jamais sous le "
                         "top-k" % (source, top_k, garder, n_experts))
    if sorted(couches) != list(range(n_couches)):
        manque = sorted(set(range(n_couches)) - set(couches))
        raise ErreurPlan("%s : les couches du plan doivent etre exactement 0..%d (manquantes : %s ; en trop : %s)" % (
            source, n_couches - 1, manque[:8], sorted(set(couches) - set(range(n_couches)))[:8]))
    _verifier_listes(couches, garder, n_experts, source)
    emp = _empreinte(couches)
    if d.get("empreinte") not in (None, emp):
        raise ErreurPlan("%s : empreinte %r != %r recalculee (plan modifie a la main ?)" % (source, d.get("empreinte"), emp))
    modele = d.get("modele") if isinstance(d.get("modele"), dict) else None
    return Plan(garder, n_experts, n_couches, top_k, couches, emp, source, modele)


def charger_plan(chemin):
    import json

    try:
        with open(chemin, "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise ErreurPlan("plan illisible %s : %s" % (chemin, e))
    return plan_depuis_dict(d, chemin)


_PLANS = {}


def plan_actif():
    """Le plan designe par FREUD_ELAGAGE_PLAN (charge une fois par processus), ou None si l'elagage est inactif."""
    chemin = os.environ.get(ENV_PLAN, "").strip()
    if not chemin:
        return None
    plan = _PLANS.get(chemin)
    if plan is None:
        plan = _PLANS[chemin] = charger_plan(chemin)
        _log("plan charge : %s" % plan.resume())
    return plan


# =====================================================================================================================
# 2. NOMS DE TENSEURS ET FLUX DE POIDS
# =====================================================================================================================
# Noms du checkpoint (models/qwen4_exp.py l.2212-2213 remplace ensuite "model.language_model." par "model.") :
#   model.language_model.layers.L.mlp.experts.J.{gate,up,down}_proj.{qweight,qzeros,scales}   (experts 4 bits)
#   model.language_model.layers.L.mlp.gate.weight                                              (routeur [E, hidden])
#   model.language_model.layers.L.mlp.experts.{gate_up_proj,down_proj}                         (format fusionne [E,...])
# Le drafter (mtp.layers.0.mlp.experts.J...) ne correspond a aucun motif : il n'est jamais touche.
_PREFIXE = r"^(?:language_model\.model\.|model\.language_model\.|model\.)layers\.(?P<couche>\d+)\.mlp\."
_RE_EXPERT = re.compile(_PREFIXE + r"experts\.(?P<expert>\d+)\.(?P<reste>.+)$")
_RE_ROUTEUR = re.compile(_PREFIXE + r"gate\.weight$")
_RE_FUSIONNE = re.compile(_PREFIXE + r"experts\.(?P<court>gate_up_proj|down_proj)$")


def classer_nom(nom):
    """None si le tenseur n'est pas concerne ; sinon (genre, couche, ancien_id, (debut, fin)).

    genre : "expert" (ancien_id et position de l'id dans le nom), "routeur", "fusionne" (ancien_id = nom court)."""
    if ".mlp." not in nom:
        return None
    m = _RE_EXPERT.match(nom)
    if m is not None:
        return ("expert", int(m.group("couche")), int(m.group("expert")), m.span("expert"))
    m = _RE_ROUTEUR.match(nom)
    if m is not None:
        return ("routeur", int(m.group("couche")), None, None)
    m = _RE_FUSIONNE.match(nom)
    if m is not None:
        return ("fusionne", int(m.group("couche")), m.group("court"), None)
    return None


def _fabriquer_index(ids, like):
    """Tenseur d'index long pour index_select (isole pour que les tests puissent se passer de torch)."""
    try:
        import torch
    except ImportError:  # pragma: no cover - sans torch il n'y a pas de tenseur a trancher
        return list(ids)
    return torch.as_tensor(ids, dtype=torch.long, device=getattr(like, "device", None))


def _trancher(tenseur, index):
    """Lignes `index` du tenseur sur la dimension 0, en memoire contigue (copie)."""
    return tenseur.index_select(0, index).contiguous()


class Bilan(object):
    """Comptes du flux elague + verification de couverture a la fin du flux."""

    def __init__(self, plan):
        self.plan = plan
        self.vus = {}  # couche -> {nouvel id d'expert : masque de bits des tenseurs recus (gate_proj.qweight, ...)}
        self._bits = {}  # "gate_proj.qweight" -> bit
        self.routeurs = set()  # couches dont le routeur a ete tranche
        self.fusionnes = {}  # couche -> ensemble des noms courts fusionnes recus
        self.gardes = 0
        self.ecartes = 0
        self.octets_ecartes = 0

    def noter_expert(self, couche, nouveau, reste):
        """Un tenseur `reste` ("gate_proj.qweight") de l'expert `nouveau` de la couche est arrive."""
        bit = self._bits.get(reste)
        if bit is None:
            bit = self._bits[reste] = 1 << len(self._bits)
        par_id = self.vus.setdefault(couche, {})
        par_id[nouveau] = par_id.get(nouveau, 0) | bit
        self.gardes += 1

    def compter_ecart(self, tenseur):
        self.ecartes += 1
        try:
            self.octets_ecartes += int(tenseur.numel()) * int(tenseur.element_size())
        except Exception:
            pass

    def manquants(self):
        """Anomalies de couverture : routeur jamais vu, expert absent, expert auquel il manque un tenseur.

        Un expert est complet quand il a recu le meme ensemble de tenseurs (gate_proj.qweight, ...scales, etc.) que
        l'union de ce qu'on a vu sur tous les experts gardes."""
        ref = 0
        for par_id in self.vus.values():
            for masque in par_id.values():
                ref |= masque
        out = []
        for c in sorted(self.plan.couches):
            if c not in self.routeurs:
                out.append("couche %d : routeur 'mlp.gate.weight' jamais vu" % c)
            if self.fusionnes.get(c, set()) >= {"gate_up_proj", "down_proj"}:
                continue
            par_id = self.vus.get(c, {})
            absents = [j for j in range(self.plan.garder) if j not in par_id]
            incomplets = sorted(j for j, masque in par_id.items() if masque != ref)
            if absents or incomplets:
                out.append("couche %d : %d experts absents (nouveaux ids %s), %d incomplets (%s)" % (
                    c, len(absents), absents[:4], len(incomplets), incomplets[:4]))
        return out

    def verifier(self):
        m = self.manquants()
        if m:
            raise ErreurElagage("flux de poids incomplet apres elagage (%d anomalies), premieres : %s" % (len(m), " ; ".join(m[:6])))

    def resume(self):
        return "flux elague : %d tenseurs d'experts gardes (renumerotes), %d ecartes (~%.1f Go non charges), %d routeurs " \
               "tranches a %d lignes (%s)" % (self.gardes, self.ecartes, self.octets_ecartes / 2 ** 30, len(self.routeurs),
                                              self.plan.garder, self.plan.empreinte)


class FluxElague(object):
    """Itere sur le flux (nom, tenseur) du chargeur en appliquant le plan. `bilan` sert au journal et aux tests."""

    def __init__(self, poids, plan, verifier=True):
        self.poids = poids
        self.plan = plan
        self.bilan = Bilan(plan)
        self._verifier = verifier

    def __iter__(self):
        for nom, tenseur in self.poids:
            c = classer_nom(nom)
            if c is None:
                yield nom, tenseur
                continue
            sortie = self._traiter(nom, tenseur, *c)
            if sortie is not None:
                yield sortie
        if self._verifier:
            self.bilan.verifier()

    def _traiter(self, nom, tenseur, genre, couche, ancien, span):
        """(nom, tenseur) a transmettre au chargeur, ou None si le tenseur est ecarte."""
        plan = self.plan
        if couche not in plan.index:
            raise ErreurElagage("tenseur %r : la couche %d n'est pas dans le plan (0..%d)" % (nom, couche, plan.n_couches - 1))
        if genre == "expert":
            return self._expert(nom, tenseur, couche, ancien, span)
        return self._lignes(nom, tenseur, genre, couche, ancien)

    def _expert(self, nom, tenseur, couche, ancien, span):
        plan, bilan = self.plan, self.bilan
        if ancien >= plan.n_experts:
            raise ErreurElagage("tenseur %r : expert %d >= n_experts=%d du plan" % (nom, ancien, plan.n_experts))
        nouveau = plan.index[couche].get(ancien)
        if nouveau is None:
            bilan.compter_ecart(tenseur)
            return None
        bilan.noter_expert(couche, nouveau, nom[span[1] + 1:])
        return nom[:span[0]] + str(nouveau) + nom[span[1]:], tenseur

    def _lignes(self, nom, tenseur, genre, couche, court):
        """Routeur ou experts au format fusionne : la dimension 0 est celle des experts, on garde les lignes du plan."""
        plan, bilan = self.plan, self.bilan
        if tenseur.shape[0] != plan.n_experts:
            raise ErreurElagage("tenseur %r : %d lignes au lieu de n_experts=%d du plan (deja elague ? autre modele ?)" % (
                nom, tenseur.shape[0], plan.n_experts))
        if genre == "routeur":
            bilan.routeurs.add(couche)
        else:
            bilan.fusionnes.setdefault(couche, set()).add(court)
        return nom, _trancher(tenseur, plan.indices(couche, tenseur))


def elaguer_flux(poids, plan, verifier=True):
    """Generateur (nom, tenseur) elague ; pour obtenir aussi le bilan, utiliser FluxElague directement."""
    return iter(FluxElague(poids, plan, verifier))


# =====================================================================================================================
# 3. CONFIG ET CONTROLES
# =====================================================================================================================
def verifier_config(plan, tc):
    """Le plan colle-t-il a la config texte (avant ou apres l'application) ? Sinon ErreurElagage."""
    err = []
    marque = getattr(tc, "freud_elagage_empreinte", None)
    ne = getattr(tc, "num_experts", None)
    if marque is not None:
        if marque != plan.empreinte:
            err.append("config deja elaguee avec un autre plan (%s != %s)" % (marque, plan.empreinte))
    elif ne != plan.n_experts:
        err.append("num_experts=%r dans la config, le plan attend %d" % (ne, plan.n_experts))
    nl = getattr(tc, "num_hidden_layers", None)
    if nl is not None and nl != plan.n_couches:
        err.append("num_hidden_layers=%r, le plan couvre %d couches" % (nl, plan.n_couches))
    tk = getattr(tc, "num_experts_per_tok", None)
    if tk is not None and tk > plan.garder:
        err.append("num_experts_per_tok=%r > K=%d : on n'elague jamais sous le top-k" % (tk, plan.garder))
    for cle in ("hidden_size", "moe_intermediate_size"):
        if cle in plan.modele and getattr(tc, cle, None) != plan.modele[cle]:
            err.append("%s=%r, le plan a ete fait pour %r" % (cle, getattr(tc, cle, None), plan.modele[cle]))
    if err:
        raise ErreurElagage("plan incompatible avec le modele : " + " ; ".join(err))


def appliquer_a_config(model_config, plan=None):
    """Pose num_experts=K sur la config texte de la CIBLE (jamais du drafter). True si elle a ete (ou etait deja) elaguee."""
    plan = plan or plan_actif()
    if plan is None or getattr(model_config, "is_draft_model", False):
        return False
    hf = getattr(model_config, "hf_config", None)
    if ARCH_CIBLE not in list(getattr(hf, "architectures", None) or []):
        return False
    tc = getattr(model_config, "hf_text_config", None) or getattr(hf, "text_config", None) or hf
    verifier_config(plan, tc)
    if getattr(tc, "freud_elagage_empreinte", None) is None:
        ancien = tc.num_experts
        tc.num_experts = plan.garder
        tc.freud_elagage_empreinte = plan.empreinte
        if hf is not tc and hasattr(hf, "num_experts"):  # copie eventuelle sur la config exterieure
            hf.num_experts = plan.garder
        _log("config : num_experts %d -> %d (%s)" % (ancien, plan.garder, plan.resume()))
    return True


def verifier_modele_construit(modele, plan):
    """Le modele a-t-il ete CONSTRUIT avec K experts ? (config non patchee => poids elagues mais formes a 512)."""
    ne = getattr(getattr(modele, "config", None), "num_experts", None)
    if ne != plan.garder:
        raise ErreurElagage("le modele a ete construit avec config.num_experts=%r au lieu de K=%d : le crochet de config "
                            "(ModelConfig.__init__) n'a pas agi avant la construction" % (ne, plan.garder))
    try:
        for nom, p in modele.named_parameters():
            if nom.endswith(("mlp.experts.w13_qweight", "mlp.experts.w13_weight")):
                if p.shape[0] != plan.garder:
                    raise ErreurElagage("parametre %s : %d experts au lieu de K=%d" % (nom, p.shape[0], plan.garder))
                return
    except ErreurElagage:
        raise
    except Exception:
        pass


# =====================================================================================================================
# 4. LES CROCHETS SGLANG (poses apres l'import du module concerne)
# =====================================================================================================================
def _exiger(obj, nom, module):
    r = getattr(obj, nom, None)
    if r is None:
        raise ErreurElagage("%s.%s introuvable : SGLang a change (teste avec %s) ; elagage impossible" % (
            getattr(module, "__name__", "?"), nom, SGLANG_TESTE))
    return r


def _exiger_parametres(fn, noms, ou):
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return
    absents = [n for n in noms if n not in params]
    if absents:
        raise ErreurElagage("%s : parametres %s absents de la signature %s : SGLang a change (teste avec %s)" % (
            ou, absents, list(params), SGLANG_TESTE))


def _version_sglang():
    return getattr(sys.modules.get("sglang"), "__version__", "?")


def poser_config(module):
    """(a) ModelConfig.__init__ : num_experts=K sur la config texte de la cible, avant toute construction."""
    cls = _exiger(module, "ModelConfig", module)
    orig = cls.__init__
    if getattr(orig, "_freud_elagage", False):
        return
    _exiger_parametres(orig, ["is_draft_model"], "ModelConfig.__init__")

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        appliquer_a_config(self)

    __init__._freud_elagage = True
    cls.__init__ = __init__
    if _version_sglang() not in (SGLANG_TESTE, "?"):
        _log("ATTENTION : SGLang %s, ce module a ete ecrit pour %s" % (_version_sglang(), SGLANG_TESTE))


def poser_chargement(module):
    """(b)+(c) Qwen4ExpForConditionalGeneration.load_weights : experts ecartes/renumerotes, routeur tranche."""
    cls = _exiger(module, "Qwen4ExpForConditionalGeneration", module)
    orig = _exiger(cls, "load_weights", module)
    if getattr(orig, "_freud_elagage", False):
        return
    _exiger_parametres(orig, ["weights"], "Qwen4ExpForConditionalGeneration.load_weights")

    @functools.wraps(orig)
    def load_weights(self, weights):
        plan = plan_actif()
        if plan is None:
            return orig(self, weights)
        verifier_modele_construit(self, plan)
        # Couverture exigee au PREMIER chargement seulement : les poussees de poids en ligne (weight_updater.py l.273/350 :
        # LoRA fusionnee, etc.) rappellent load_weights avec un sous-ensemble de tenseurs, sans routeurs ni experts.
        premier = not getattr(self, "_freud_elagage_charge", False)
        flux = FluxElague(weights, plan, verifier=premier)
        res = orig(self, flux)
        self._freud_elagage_charge = True
        if flux.bilan.gardes or flux.bilan.ecartes or flux.bilan.routeurs or flux.bilan.fusionnes:
            _log(flux.bilan.resume())
        return res

    load_weights._freud_elagage = True
    cls.load_weights = load_weights


def poser_localisation(module):
    """(d) ExpertLocationMetadata.logical_to_all_physical : identite pour les experts du drafter au-dela des K de la cible."""
    cls = _exiger(module, "ExpertLocationMetadata", module)
    orig = _exiger(cls, "logical_to_all_physical", module)
    if getattr(orig, "_freud_elagage", False):
        return
    _exiger_parametres(orig, ["layer_id", "logical_expert_id"], "ExpertLocationMetadata.logical_to_all_physical")

    @functools.wraps(orig)
    def logical_to_all_physical(self, layer_id, logical_expert_id, require_global_experts=False):
        if plan_actif() is not None and logical_expert_id >= self.num_logical_experts:
            # expert du drafter (512 experts, non elague) : la carte globale est celle de la cible (K experts logiques)
            return [int(logical_expert_id)]
        return orig(self, layer_id, logical_expert_id, require_global_experts)

    logical_to_all_physical._freud_elagage = True
    cls.logical_to_all_physical = logical_to_all_physical


CROCHETS = {
    "sglang.srt.configs.model_config": poser_config,
    "sglang.srt.models.qwen4_exp": poser_chargement,
    "sglang.srt.eplb.expert_location": poser_localisation,
}


# =====================================================================================================================
# 5. CHERCHEUR D'IMPORT : lance un crochet quand le module surveille a fini de s'executer
# =====================================================================================================================
class _Chargeur(object):
    """Enveloppe d'un chargeur de module : meme comportement, puis le crochet. Tout le reste est delegue."""

    def __init__(self, vrai, nom, crochet, chercheur):
        self._vrai = vrai
        self._nom = nom
        self._crochet = crochet
        self._chercheur = chercheur

    def create_module(self, spec):
        cm = getattr(self._vrai, "create_module", None)
        return cm(spec) if cm is not None else None

    def exec_module(self, module):
        self._vrai.exec_module(module)
        try:  # les outils qui interrogent module.__loader__ (get_source...) retrouvent le vrai chargeur
            module.__loader__ = self._vrai
            spec = getattr(module, "__spec__", None)
            if spec is not None:
                spec.loader = self._vrai
        except Exception:
            pass
        try:
            self._crochet(module)
        except BaseException as e:
            _log("ERREUR dans le crochet de %s : %s: %s" % (self._nom, type(e).__name__, e))
            raise
        self._chercheur.crochets.pop(self._nom, None)

    def __getattr__(self, nom):
        return getattr(self._vrai, nom)


class Chercheur(object):
    def __init__(self, crochets):
        self.crochets = dict(crochets)

    def find_spec(self, fullname, path=None, target=None):
        crochet = self.crochets.get(fullname)
        if crochet is None:
            return None
        spec = None
        for autre in sys.meta_path:
            if autre is self:
                continue
            find = getattr(autre, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Chargeur(spec.loader, fullname, crochet, self)
        return spec


_CHERCHEUR = None


def installer(crochets=None):
    """Pose le chercheur d'import (idempotent). Sans FREUD_ELAGAGE_PLAN, ne fait rien et renvoie False."""
    global _CHERCHEUR
    chemin = os.environ.get(ENV_PLAN, "").strip()
    if not chemin:
        return False
    if _CHERCHEUR is not None:
        return True
    if not os.path.isfile(chemin):
        _log("ATTENTION : %s=%s n'existe pas (le chargement echouera au premier usage)" % (ENV_PLAN, chemin))
    attente = dict(CROCHETS if crochets is None else crochets)
    for nom in list(attente):  # modules deja importes : crochet immediat
        mod = sys.modules.get(nom)
        if mod is not None:
            attente.pop(nom)(mod)
    _CHERCHEUR = Chercheur(attente)
    sys.meta_path.insert(0, _CHERCHEUR)
    return True


def desinstaller():
    """Retire le chercheur (tests)."""
    global _CHERCHEUR
    if _CHERCHEUR is not None and _CHERCHEUR in sys.meta_path:
        sys.meta_path.remove(_CHERCHEUR)
    _CHERCHEUR = None
    _PLANS.clear()


__all__ = ["Plan", "ErreurPlan", "ErreurElagage", "plan_depuis_dict", "charger_plan", "plan_actif", "classer_nom",
           "FluxElague", "elaguer_flux", "appliquer_a_config", "installer", "desinstaller", "CROCHETS"]
