#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_lora.py : LoRA sur Qwen3.8-Flash-Next W4A16 (AutoRound, experts 4 bits geles) sur UNE carte de 96 Go.

Dossier n° 13, E8. Un seul fichier, cinq commandes :

  python train_lora.py selftest                      # CPU, modele jouet de la meme classe : 13 verifications, ~1 min
  python train_lora.py bench   --model DIR [--sample echantillon.txt]   # sonde v2 : temps par composant, debit, memoire
  python train_lora.py mkgeneric --text un_texte.txt --tokenizer DIR --out generique.jsonl   # jeu « texte generique » (garde-fou)
  python train_lora.py train   --model DIR --data train.jsonl --eval eval.jsonl --eval_generic generique.jsonl --out /kaggle/working/run1
  python train_lora.py export  --ckpt run1/latest.pt --out lora_final.safetensors      # CPU, sans modele

Sorties de `train` (dans --out) : lora_final.safetensors (derniere), lora_meilleur.safetensors (meilleure NLL d'evaluation
ET sans derive), lora_retenue.safetensors (CELLE QU'IL FAUT FUSIONNER ; absente si aucune LoRA ne bat le modele de base),
probe_hf.json (logprobs calcules avec la LoRA retenue, pour le test a trois voies de fusion_push.py), resume.json.

Ce que le script fait (et pourquoi) :
  * CHARGEMENT : AutoRoundConfig(backend="torch") ; device_map construit depuis l'INDEX du checkpoint (toute table
    n-grammes -> "cpu", le reste -> carte 0). Les experts 4 bits restent geles ; le gradient les traverse (dequantification
    differentiable par rapport a l'entree).
  * INDEXEUR RAPIDE : l'indexeur d'attention clairsemee de transformers 5.16 boucle en Python sur CHAQUE jeton (un
    torch.nonzero qui synchronise le GPU par requete) dans les 12 couches d'attention : ~0,1 s par jeton et par passage.
    On le remplace par une version vectorisee, identique (verifiee par selftest et par `bench --compare_indexer`).
  * LoRA MAISON (pas PEFT) : parametres A,B en fp32, calcul en bf16, cibles par regex, `--min_layer N` = LoRA seulement dans
    les couches >= N : les couches basses tournent SANS autograd (plus rapide, moitie moins de points de reprise).
    N'appelle PAS enable_input_require_grads (inutile avec le recalcul non reentrant, et il force l'autograd partout).
  * PAS DE PAQUETAGE de plusieurs appels dans une sequence : la conv causale de l'attention lineaire, la conv PLE, le hachage
    n-grammes et l'indexeur fuient d'une sequence a l'autre (le repli PyTorch ignore cu_seqlens). 1 sequence = 1 appel du
    modele, `--accum` sequences par pas d'optimiseur.
  * PERTE : jetons de la reponse seulement (masque 0 = contexte, 1 = reflexion, 2 = appel d'outil/texte), poids par code
    (--w_think 0,5 ; --w_call 1,0) x poids de l'exemple, moyenne par jeton sur le pas entier, calculee par blocs
    (lm_head sur 512 positions a la fois, avec recalcul) pour ne jamais materialiser [L, 248k] en fp32.
  * REPRISE : point de controle atomique (os.replace) toutes les --save_minutes minutes : LoRA, etat AdamW, pas, epoque,
    curseur de donnees (l'ordre est une fonction de la graine et de l'epoque), RNG. SIGTERM => finit le pas, sauve, sort.
  * GARDE-FOUS : veilleur (RSS, RAM libre, memoire GPU toutes les 60 s : un OOM-kill ne laisse aucune trace sinon),
    pre-vol sur l'exemple le plus long, saut d'un pas en cas d'OOM, NLL d'evaluation sur exemples reserves (+ longs
    contextes), derive du routeur, GARDE-FOU DE DERIVE (NLL sur du texte generique : si elle monte de plus de
    --max_generic_rise deux evaluations de suite, arret et on ne retient que la meilleure LoRA d'avant), arret anticipe
    (patience), budget de temps. « Meilleure » = meilleure que le modele de base sur l'evaluation reservee ; sinon rien n'est livre.

Format des donnees (jsonl, une ligne = UN appel du modele) :
  {"ids": [...int...], "mask": [...0/1/2 par jeton...], "w": 1.0, "game": "ls20", "level": 3, "id": "partie/appel"}
  ou  {"ids": [...], "n_ctx": 7421, ...}  (tout apres n_ctx est cible, code 2).
  `ids` = jetons EXACTS du prompt (gabarit de conversation + contexte tronque) suivis des jetons EXACTS generes (reflexion,
  </think>, appel d'outil, <|im_end|>). Ne pas re-tokeniser le texte si les identifiants de sortie sont journalises.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # avant d'importer torch

import argparse
import base64
import collections
import contextlib
import gc
import glob
import io
import json
import math
import types
import random
import re
import signal
import struct
import sys
import threading
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

T0 = time.time()
LOGFILE = None
ARRET = threading.Event()
LORA_ACTIF = [True]  # interrupteur global : False => le modele de base seul (pour les logprobs de reference)


def log(*a):
    s = "[%7.1f s] %s" % (time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    if LOGFILE:
        try:
            with open(LOGFILE, "a", encoding="utf-8") as f:
                f.write(s + "\n")
        except Exception:
            pass


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_empty():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def cuda_peak():
    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0


def cuda_peak_res():
    return torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0


def cuda_alloc():
    return torch.cuda.memory_allocated() if torch.cuda.is_available() else 0


def ressources():
    d = {}
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                d["rss_gib"] = round(int(l.split()[1]) / 2 ** 20, 1)
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                d["ram_dispo_gib"] = round(int(l.split()[1]) / 2 ** 20, 1)
    except Exception:
        pass
    if torch.cuda.is_available():
        libre, total = torch.cuda.mem_get_info()
        d["gpu_libre_gib"] = round(libre / 2 ** 30, 1)
        d["gpu_alloue_gib"] = round(torch.cuda.memory_allocated() / 2 ** 30, 1)
        d["gpu_reserve_gib"] = round(torch.cuda.memory_reserved() / 2 ** 30, 1)
    return d


class Veilleur(threading.Thread):
    """Ecrit l'etat des ressources toutes les `periode` s : si le processus est tue (OOM RAM), la derniere ligne dit pourquoi."""

    def __init__(self, periode=60):
        super().__init__(daemon=True)
        self.periode = periode
        self.fin = threading.Event()

    def run(self):
        while not self.fin.wait(self.periode):
            try:
                log("veille :", ressources())
            except Exception:
                pass


# ====================================================================================================================
# 1. CHARGEMENT
# ====================================================================================================================
def _noms_index(model_dir):
    ip = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(ip):
        return list(json.load(open(ip))["weight_map"].keys())
    noms = []
    for f in glob.glob(os.path.join(model_dir, "*.safetensors")):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            noms += [k for k in json.loads(h.read(n)) if k != "__metadata__"]
    return noms


def modules_ple(model_dir):
    """Modules (nn.Embedding) des tables n-grammes, d'apres les noms de tenseurs du checkpoint."""
    # transformers 5.16 ecrit la table en `split_ngram_parts` morceaux : ...ngram_embedding.shard_N.weight (verifie sur un
    # checkpoint jouet) ; le module a placer sur "cpu" est ...ple.ple_embedding.ngram_embedding
    pat = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)(?:\.shard_\d+)?\.weight$")
    return sorted({m.group(1) for k in _noms_index(model_dir) for m in [pat.match(k)] if m})


class TableNGrammes(nn.Module):
    """La table n-grammes TENUE HORS DE TRANSFORMERS (24/10, apres le banc G1 tue au chargement).

    Le checkpoint la stocke en 128 morceaux (`...ngram_embedding.shard_N.weight`, 102 Go en BF16). transformers 5.16 les recolle
    sur CPU puis envoie la table de 95 Gio sur le GPU MALGRE le device_map (OOM) ; le repli « auto » garde morceaux et table
    recollee en RAM (172 Go pour 175 : le processus est tue). Ici, aucun parametre : transformers n'a rien a charger ni a placer.
    La table est un tenseur CPU ordinaire, rempli morceau par morceau (charge_table_ngrammes), sans copie double."""

    def __init__(self, lignes, dim):
        super().__init__()
        self.forme = (int(lignes), int(dim))
        self.table = None                              # attribut ordinaire : ni parametre ni tampon (ni .to(), ni state_dict)
        self._ref = torch.zeros(1, device="cpu")       # device explicite : le modele est construit sous torch.device("meta")

    @property
    def weight(self):
        # le forward d'origine envoie les indices sur `ngram_embedding.weight.device`, puis rapatrie le resultat
        return self._ref

    def forward(self, ids):
        if self.table is None:
            raise RuntimeError("table n-grammes non chargee (charge_table_ngrammes)")
        return F.embedding(ids.to("cpu"), self.table)


@contextlib.contextmanager
def table_externe():
    """Le temps d'un from_pretrained : (1) la table d'origine (creee sur 'meta', rien n'est alloue) est remplacee par
    TableNGrammes ; (2) la conversion qui recolle les morceaux est retiree : ils deviennent des cles inattendues, jamais lues."""
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq
    from transformers import conversion_mapping as cm
    cls = mq.Qwen4ExpTextNGramEmbedding
    init0 = cls.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        e = self.ngram_embedding
        self.ngram_embedding = TableNGrammes(e.num_embeddings, e.embedding_dim)

    anciens = {}
    for cle in ("qwen4_exp", "qwen4_exp_text"):
        mp = cm.get_checkpoint_conversion_mapping(cle)
        if mp:
            garde = [t for t in mp if "ngram_embedding" not in str(getattr(t, "target_patterns", ""))]
            if len(garde) != len(mp):
                anciens[cle] = mp
                cm.register_checkpoint_conversion_mapping(cle, garde, overwrite=True)
    log("table n-grammes externe : conversion retiree pour %s" % sorted(anciens))
    cls.__init__ = init
    try:
        yield
    finally:
        cls.__init__ = init0
        for cle, mp in anciens.items():
            cm.register_checkpoint_conversion_mapping(cle, mp, overwrite=True)


def charge_table_ngrammes(model, model_dir, fils=8):
    """Remplit chaque TableNGrammes depuis les morceaux du checkpoint, dans l'ordre numerique (celui du Concatenate de
    transformers, qui trie les cles par ordre naturel), en parallele, dans UN tenseur CPU prealloue (pic : table + `fils` morceaux)."""
    from concurrent.futures import ThreadPoolExecutor
    from safetensors import safe_open
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, TableNGrammes)]
    if not mods:
        return
    ip = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(ip):
        wm = json.load(open(ip))["weight_map"]
    else:
        wm = {}
        for f in glob.glob(os.path.join(model_dir, "*.safetensors")):
            with safe_open(f, framework="pt", device="cpu") as h:
                wm.update({k: os.path.basename(f) for k in h.keys()})
    for nom, mod in mods:
        t = time.time()
        pat = re.compile(r"^" + re.escape(nom) + r"\.shard_(\d+)\.weight$")
        morceaux = sorted((int(m.group(1)), k) for k in wm for m in [pat.match(k)] if m)
        if not morceaux and (nom + ".weight") in wm:
            morceaux = [(0, nom + ".weight")]
        if not morceaux:
            raise RuntimeError("aucun morceau de %s dans le checkpoint" % nom)
        formes = []
        for _, k in morceaux:
            with safe_open(os.path.join(model_dir, wm[k]), framework="pt", device="cpu") as h:
                formes.append(tuple(h.get_slice(k).get_shape()))
        lignes = sum(s[0] for s in formes)
        dim = formes[0][1]
        if (lignes, dim) != mod.forme:
            raise RuntimeError("%s : %d x %d dans le checkpoint, %d x %d attendus" % ((nom, lignes, dim) + mod.forme))
        k0 = morceaux[0][1]
        with safe_open(os.path.join(model_dir, wm[k0]), framework="pt", device="cpu") as h:
            dtype = h.get_slice(k0)[0:1].dtype            # une seule ligne lue : le type du fichier
        table = torch.empty(lignes, dim, dtype=dtype)
        debuts = [0]
        for s in formes[:-1]:
            debuts.append(debuts[-1] + s[0])

        def copie(i):
            _, k = morceaux[i]
            with safe_open(os.path.join(model_dir, wm[k]), framework="pt", device="cpu") as h:
                table[debuts[i]: debuts[i] + formes[i][0]].copy_(h.get_tensor(k))

        with ThreadPoolExecutor(max(1, fils)) as ex:
            list(ex.map(copie, range(len(morceaux))))
        mod.table = table
        log("table %s : %d morceaux, %d x %d %s (%.1f Go) chargee en %.0f s ; ressources : %s" %
            (nom, len(morceaux), lignes, dim, dtype, table.numel() * table.element_size() / 1e9, time.time() - t, ressources()))


def charge_modele(model_dir, backend="torch", gpu=0, attn="sdpa"):
    from transformers import AutoRoundConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    log("tables n-grammes du checkpoint (tenues hors de transformers) :", modules_ple(model_dir))
    log("ressources avant chargement :", ressources())
    qc = AutoRoundConfig(backend=backend)
    t = time.time()
    # 24/10 : plus de repli device_map="auto" (il saturait la RAM) ; sans la table, les poids (73,6 Go) tiennent sur la carte
    with table_externe():
        m = Qwen4ExpForConditionalGeneration.from_pretrained(model_dir, quantization_config=qc, dtype=torch.bfloat16,
                                                              device_map={"": gpu}, attn_implementation=attn)
    log("poids hors table charges en %.0f s ; ressources :" % (time.time() - t), ressources())
    charge_table_ngrammes(m, model_dir, fils=int(os.environ.get("FREUD_FILS_TABLE", "8") or 8))
    if os.path.exists(os.path.join(model_dir, "preprocessor_config.json")):
        processeur_images(model_dir)
    log("charge en %.0f s ; ressources :" % (time.time() - t), ressources())
    m.config.use_cache = False
    for p in m.parameters():
        p.requires_grad_(False)
    meta = [n for n, p in m.named_parameters() if p.device.type == "meta"]
    if meta:
        raise RuntimeError("parametres restes sur 'meta' (non charges) : %s ..." % meta[:5])
    log("poids sur la carte : %.1f Go" % (cuda_alloc() / 1e9))
    return m


# ====================================================================================================================
# 2. INDEXEUR D'ATTENTION CLAIRSEMEE VECTORISE (remplace la boucle Python de transformers 5.16)
# ====================================================================================================================
ETAT = {"rapide": True, "mq": None, "installe": False}


def _indexeur_rapide(self, hidden_states, position_embeddings, attention_mask, past_key_values):
    """Meme resultat que Qwen4ExpTextQSAIndexer.forward (boucle sur (lot, requete)) quand : pas de cache et masque causal
    simple (aucun remplissage a gauche) : c'est le cas de l'entrainement et de l'evaluation ici (1 sequence, sans masque).
    Principe : pour la requete q, les blocs complets sont les j < (q+1)//r ; la cle poolee du bloc j ne depend PAS de q ;
    on calcule donc toutes les cles de blocs une fois, les scores [requete, bloc] en une fois (par tranches de requetes),
    un top-k par ligne (les blocs invalides sont a -inf et ecartes), puis la queue (jetons apres le dernier bloc complet)
    est toujours visible."""
    if past_key_values is not None or not ETAT["rapide"]:
        return self._freud_ref_forward(hidden_states, position_embeddings, attention_mask, past_key_values)
    mq = ETAT["mq"]
    with torch.no_grad():
        B, L, _ = hidden_states.shape
        d, r = self.index_head_dim, self.compress_ratio
        full_cos, full_sin = position_embeddings
        cur_cos, cur_sin = full_cos[:, -L:, :], full_sin[:, -L:, :]
        qk = self.index_qk_proj(hidden_states)
        q, token_k = torch.split(qk, [self.index_n_heads * d, self.index_kv_heads * d], dim=-1)
        q = q.reshape(B, L, -1, d)
        raw_keys = token_k.reshape(B, L, -1, d).squeeze(2)
        q = self.q_layernorm(q)
        q = mq.apply_rotary_pos_emb(q, cos=cur_cos, sin=cur_sin, unsqueeze_dim=2)
        kv_len = attention_mask.shape[-1]
        nB = kv_len // r
        dev = hidden_states.device
        qpos = torch.arange(L, device=dev)
        nbq = (qpos + 1) // r  # blocs complets visibles par chaque requete (cas sans cache : kv_len == L)
        sel_tok = torch.zeros(B, L, kv_len, dtype=torch.bool, device=dev)
        if nB > 0:
            keys = raw_keys[:, : nB * r].reshape(B, nB, r, d)
            pooled = keys.float().mean(dim=2).to(raw_keys.dtype)
            pooled = self.k_layernorm(pooled)
            starts = torch.arange(nB, device=dev) * r
            K = mq.apply_rotary_pos_emb(pooled.unsqueeze(2), cos=full_cos[:, starts, :], sin=full_sin[:, starts, :],
                                        unsqueeze_dim=2).squeeze(2).float()
            kk = min(self.block_topk, nB)
            jidx = torch.arange(nB, device=dev)
            H = q.shape[2]
            CH = max(32, min(L, (256 << 20) // (4 * B * H * max(nB, 1))))
            sel_blocks = torch.zeros(B, L, nB, dtype=torch.bool, device=dev)
            for s in range(0, L, CH):
                e = min(L, s + CH)
                sc = torch.einsum("bchd,bjd->bchj", q[:, s:e].float(), K)
                sc = torch.relu(sc).sum(dim=2) / math.sqrt(d)
                valid = jidx[None, :] < nbq[s:e, None]
                sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
                v, ix = sc.topk(kk, dim=-1)
                sel_blocks[:, s:e].scatter_(-1, ix, torch.isfinite(v))
            sel_tok[:, :, : nB * r] = sel_blocks.repeat_interleave(r, dim=-1)
        t = torch.arange(kv_len, device=dev)
        tail = (t[None, :] >= (nbq * r)[:, None]) & (t[None, :] <= qpos[:, None])
        sel_tok |= tail.unsqueeze(0)
        mask = sel_tok.unsqueeze(1)
        if attention_mask.is_floating_point():
            mask = torch.where(mask, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
        return mask


def installe_indexeur_rapide():
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq
    cls = mq.Qwen4ExpTextQSAIndexer
    ETAT["mq"] = mq
    if not ETAT["installe"]:
        cls._freud_ref_forward = cls.forward
        cls.forward = _indexeur_rapide
        ETAT["installe"] = True
    ETAT["rapide"] = True
    return cls


@contextlib.contextmanager
def indexeur(rapide):
    old = ETAT["rapide"]
    ETAT["rapide"] = rapide
    try:
        yield
    finally:
        ETAT["rapide"] = old


# ====================================================================================================================
# 3. LoRA MAISON
# ====================================================================================================================
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not LORA_ACTIF[0]:
            return y
        dx = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return y + dx * self.scaling

    def delta_poids(self):
        """DeltaW fp32 [out, in] = scaling * B @ A (pour la fusion)."""
        return self.scaling * (self.lora_B.detach().float() @ self.lora_A.detach().float())


CIBLES = {
    "attn": r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)",
    "attn+shared": r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                   r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj)",
}


def injecte_lora(model, cibles="attn", r=16, alpha=32, min_layer=0, regex=None, seed=0):
    torch.manual_seed(seed)
    motif = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(?:%s)$" % (regex or CIBLES[cibles]))
    n = 0
    for nom, mod in list(model.named_modules()):
        m = motif.match(nom)
        if not m or int(m.group(1)) < min_layer:
            continue
        if not isinstance(mod, nn.Linear) or type(mod) is not nn.Linear:
            raise RuntimeError("%s est un %s, pas un nn.Linear BF16 : cible refusee" % (nom, type(mod)))
        parent_nom, _, enfant = nom.rpartition(".")
        setattr(model.get_submodule(parent_nom), enfant, LoRALinear(mod, r, alpha))
        n += 1
    if n == 0:
        raise RuntimeError("aucun module LoRA injecte : regex %r" % (regex or CIBLES[cibles]))
    for nom, p in model.named_parameters():
        p.requires_grad_(nom.endswith(".lora_A") or nom.endswith(".lora_B"))
    ent = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log("LoRA : %d modules, %.1f M parametres entrainables (r=%d, alpha=%s, couches >= %d)" % (n, ent / 1e6, r, alpha, min_layer))
    return n


def etat_lora(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.endswith(".lora_A") or n.endswith(".lora_B")}


def charge_etat_lora(model, sd):
    cible = dict(model.named_parameters())
    manque = [k for k in sd if k not in cible]
    if manque:
        raise RuntimeError("cles LoRA absentes du modele : %s" % manque[:5])
    with torch.no_grad():
        for k, v in sd.items():
            cible[k].copy_(v.to(cible[k].device, cible[k].dtype))


def active_recalcul(model, min_layer=0):
    """Recalcul non reentrant sur les couches >= min_layer ; les couches basses n'ont ni parametre ni entree avec grad : aucun
    graphe n'y est construit, on coupe donc aussi leur enveloppe de recalcul."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    couches = model.model.language_model.layers
    for i, c in enumerate(couches):
        c.gradient_checkpointing = i >= min_layer
    model.train()


# ====================================================================================================================
# 4. DONNEES, PERTE
# ====================================================================================================================
class Ex:
    __slots__ = ("ids", "pos", "w", "wsum", "n", "game", "level", "uid", "mask", "images")


def charge_donnees(chemin, max_len, w_think, w_call, vocab, nom="donnees"):
    exs, saute = [], collections.Counter()
    tw = [0.0, w_think, w_call, w_call]
    for ligne in open(chemin, encoding="utf-8"):
        if not ligne.strip():
            continue
        d = json.loads(ligne)
        ids = d["ids"]
        n = len(ids)
        mask = d["mask"] if "mask" in d else [0] * d["n_ctx"] + [2] * (n - d["n_ctx"])
        if len(mask) != n:
            saute["mask_longueur"] += 1
            continue
        if n > max_len:
            saute["trop_long"] += 1
            continue
        if n < 2 or min(ids) < 0 or max(ids) >= vocab:
            saute["ids_invalides"] += 1
            continue
        pos = [p for p in range(1, n) if mask[p] > 0]
        if not pos:
            saute["sans_cible"] += 1
            continue
        e = Ex()
        e.ids = torch.tensor(ids, dtype=torch.long)
        e.pos = torch.tensor(pos, dtype=torch.long)
        e.mask = torch.tensor([mask[p] for p in pos], dtype=torch.long)
        e.w = torch.tensor([tw[mask[p]] * float(d.get("w", 1.0)) for p in pos], dtype=torch.float32)
        e.wsum = float(e.w.sum())
        e.n = n
        e.game, e.level, e.uid = d.get("game"), d.get("level"), d.get("id", "")
        e.images = d.get("images") or None      # 25/10 : data URL des plateaux, dans l'ordre du rendu
        exs.append(e)
    log("%s : %d exemples gardes, %d sautes %s ; jetons : %d (contexte+cible), cibles : %d" %
        (nom, len(exs), sum(saute.values()), dict(saute), sum(e.n for e in exs), sum(len(e.pos) for e in exs)))
    return exs


def _nll_bloc(h, y, w, W):
    return (F.cross_entropy(F.linear(h, W).float(), y, reduction="none") * w).sum()


def nll_par_blocs(W, h, y, w, bloc=512, grad=True):
    tot = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], bloc):
        a = (h[s:s + bloc], y[s:s + bloc], w[s:s + bloc], W)
        tot = tot + (checkpoint(_nll_bloc, *a, use_reentrant=False) if grad else _nll_bloc(*a))
    return tot


# 25/10 : LES IMAGES DU PLATEAU. Le harnais montre au modele l'image du plateau (et celle des differences) a chaque etape ;
# 14 % des reflexions de l74r decrivent ce qu'elles y voient. Les retirer apprendrait a decrire des images absentes
# (relecture n° 13, E4 de Sonnet, option 2). Chaque exemple porte ses images (data URL, dans l'ordre du rendu), et ses ids
# contiennent deja les <|image_pad|> etendus (fabrique_donnees.py). La tour de vision reste gelee : aucun de ses
# parametres ni de ses entrees n'exige de gradient, autograd n'en garde rien.
# Le pretraitement est celui de Qwen2VLImageProcessor, reecrit ici : dans transformers 5.16, AutoImageProcessor exige
# torchvision (T15b le compare au processeur officiel quand torchvision est la).
_IMAGES = {"cfg": None}


def processeur_images(model_dir=None):
    """Les reglages d'images du modele (preprocessor_config.json : patch 16, fusion 2x2, au moins 256x256)."""
    if model_dir or _IMAGES["cfg"] is None:
        c = {}
        chemin = os.path.join(model_dir, "preprocessor_config.json") if model_dir else ""
        if chemin and os.path.exists(chemin):
            c = json.load(open(chemin, encoding="utf-8"))
        taille = c.get("size") or {}
        _IMAGES["cfg"] = dict(patch=int(c.get("patch_size", 16)), fusion=int(c.get("merge_size", 2)),
                              temporel=int(c.get("temporal_patch_size", 2)), moy=list(c.get("image_mean", [0.5] * 3)),
                              ect=list(c.get("image_std", [0.5] * 3)), echelle=float(c.get("rescale_factor", 1 / 255.0)),
                              min_px=int(taille.get("shortest_edge", 65536)), max_px=int(taille.get("longest_edge", 16777216)))
    return _IMAGES["cfg"]


def _redimension(h, w, f, min_px, max_px):
    """smart_resize de Qwen2-VL : multiples de f, surface bornee."""
    hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
    if hb * wb > max_px:
        b = math.sqrt(h * w / max_px)
        hb, wb = max(f, math.floor(h / b / f) * f), max(f, math.floor(w / b / f) * f)
    elif hb * wb < min_px:
        b = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * b / f) * f, math.ceil(w * b / f) * f
    return hb, wb


def pretraite_images(pils, cfg=None):
    """(pixel_values [N, C*T*P*P], image_grid_thw [n, 3]) comme Qwen2VLImageProcessor : redimension, echelle,
    normalisation, image repetee sur T trames, carreaux de P ranges par blocs de fusion M x M."""
    from PIL import Image
    cfg = cfg or processeur_images()
    P, M, T = cfg["patch"], cfg["fusion"], cfg["temporel"]
    moy, ect = torch.tensor(cfg["moy"])[:, None, None], torch.tensor(cfg["ect"])[:, None, None]
    tout, grilles = [], []
    for im in pils:
        im = im.convert("RGB")
        w, h = im.size
        hb, wb = _redimension(h, w, P * M, cfg["min_px"], cfg["max_px"])
        if (wb, hb) != (w, h):
            im = im.resize((wb, hb), Image.BICUBIC)
        x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).reshape(hb, wb, 3).permute(2, 0, 1).float()
        x = (x * cfg["echelle"] - moy) / ect
        x = x[None].repeat(T, 1, 1, 1)
        gh, gw = hb // P, wb // P
        x = x.reshape(1, T, 3, gh // M, M, P, gw // M, M, P).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        tout.append(x.reshape(gh * gw, 3 * T * P * P))
        grilles.append([1, gh, gw])
    return torch.cat(tout), torch.tensor(grilles, dtype=torch.long)


def entrees_images(model, ids, images):
    """pixel_values, image_grid_thw et mm_token_type_ids (1 sur les <|image_pad|>, comme le processeur) ; verifie que
    le texte reserve a chaque image le nombre de jetons que le processeur lui donne."""
    from PIL import Image
    pil = [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))) for u in images]
    pv, thw = pretraite_images(pil)
    tok_img = model.config.image_token_id
    fusion = model.config.vision_config.spatial_merge_size
    attendus, n = int((thw.prod(-1) // (fusion * fusion)).sum()), int((ids == tok_img).sum())
    if n != attendus:
        raise ValueError("%d jetons d'image dans le texte, %d attendus pour %d images" % (n, attendus, len(images)))
    vis = next(model.model.visual.parameters())
    return dict(pixel_values=pv.to(ids.device, vis.dtype), image_grid_thw=thw.to(ids.device),
                mm_token_type_ids=(ids == tok_img).int())


def etats_caches(model, ids, images=None):
    """Etats cachés finaux [L, H] : meme chemin que Qwen4ExpForConditionalGeneration.forward, sans cache."""
    kw = entrees_images(model, ids, images) if images else {}
    return model.model(input_ids=ids, use_cache=False, **kw).last_hidden_state[0]


def perte_exemple(model, ex, dev, bloc=512, grad=True):
    """Somme ponderee des NLL sur les jetons cibles (scalaire fp32) ; la normalisation est faite par l'appelant."""
    ids = ex.ids.to(dev)[None]
    h = etats_caches(model, ids, getattr(ex, "images", None))
    pos = ex.pos.to(dev)
    return nll_par_blocs(model.lm_head.weight, h[pos - 1], ids[0, pos], ex.w.to(dev), bloc, grad)


@torch.no_grad()
def evaluer(model, exs, dev, bloc=512, nom="eval"):
    """NLL moyenne par jeton cible, ponderee (comme l'entrainement) et par code (1 = reflexion, 2 = appel)."""
    model.eval()
    tot = wt = 0.0
    par_code = collections.defaultdict(lambda: [0.0, 0.0])
    t = time.time()
    for ex in exs:
        ids = ex.ids.to(dev)[None]
        h = etats_caches(model, ids, getattr(ex, "images", None))
        pos = ex.pos.to(dev)
        lg = F.linear(h[pos - 1], model.lm_head.weight)
        nll = torch.cat([F.cross_entropy(lg[s:s + bloc].float(), ids[0, pos][s:s + bloc], reduction="none")
                         for s in range(0, lg.shape[0], bloc)])
        w = ex.w.to(dev)
        tot += float((nll * w).sum())
        wt += float(w.sum())
        for c in (1, 2, 3):
            mk = (ex.mask.to(dev) == c)
            if mk.any():
                par_code[c][0] += float(nll[mk].sum())
                par_code[c][1] += int(mk.sum())
        del h, lg, nll
    model.train()
    r = {"nll": tot / max(wt, 1e-9), "n": len(exs), "s": round(time.time() - t, 1)}
    for c, (s_, n_) in par_code.items():
        r["nll_code%d" % c] = s_ / max(n_, 1)
    return r


# ====================================================================================================================
# 4b'. MoE RAPIDE (26/10). Session n° 2 : un pas avant + arriere sur 8 k jetons prenait 82 s (90,7 Gio). transformers
# (implementation « linear_loop » d'auto-round) appelle les 512 experts 4 bits de chaque couche un par un, et chaque
# QuantLinear (torch_zp) redequantifie son poids avec ~8 grands temporaires a chaque appel : ~18 000 lancements de
# noyaux par couche et par passage, sur 48 couches, a l'aller, au recalcul et au retour. Ici : les poids d'un bloc
# d'experts sont dequantifies ensemble (memes operations, memes arrondis que QuantLinear), puis un produit par lot
# (bmm, lignes completees) par projection. Une fonction d'autograd ne garde que l'entree et le routage, et recalcule
# au retour ; elle rend le gradient de l'entree ET des poids de routage (le routeur est gele, mais son entree ne l'est
# pas). Les experts restent geles (aucun gradient de poids).
# ====================================================================================================================
_DECALAGES4 = {}


def _decalages(dev):
    if dev not in _DECALAGES4:
        _DECALAGES4[dev] = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
    return _DECALAGES4[dev]


def dequant_bloc(mods, dtype):
    """Poids [c, K, N] d'une liste de QuantLinear 4 bits (torch_zp), exactement comme leur forward :
    W = scales * (poids - (zero_stocke + 1)), poids et zeros en int8, produit dans le type des scales, puis dtype."""
    q0 = mods[0]
    G = q0.group_size
    qw = torch.stack([m.qweight for m in mods])                    # [c, K/8, N] int32
    qz = torch.stack([m.qzeros for m in mods])                     # [c, K/G, N/8] int32
    sc = torch.stack([m.scales for m in mods])                     # [c, K/G, N]
    wf = _decalages(qw.device)
    c, k8, n = qw.shape
    w = torch.bitwise_and(torch.bitwise_right_shift(qw.unsqueeze(2), wf.view(1, 1, 8, 1)), 15).to(torch.int8)
    w = w.reshape(c, k8 * 8, n)                                    # indice d'entree = 8 * i + j (quartet j)
    z = torch.bitwise_and(torch.bitwise_right_shift(qz.unsqueeze(3), wf.view(1, 1, 1, 8)), 15).to(torch.int8)
    z = z.reshape(c, qz.shape[1], n) + 1
    K = k8 * 8
    W = sc.unsqueeze(2) * (w.reshape(c, K // G, G, n) - z.unsqueeze(2))
    return W.reshape(c, K, n).to(dtype)


def _experts_de(module):
    return [module._modules[str(j)] for j in range(module.num_experts)]


def _tri_routage(idx, E):
    """Paires (jeton, expert) triees par expert : ordre, jeton de chaque paire, debuts par expert."""
    T, k = idx.shape
    e = idx.reshape(-1)
    ordre = torch.argsort(e, stable=True)
    jetons = torch.div(ordre, k, rounding_mode="floor")
    comptes = torch.bincount(e, minlength=E)
    debuts = torch.zeros(E + 1, dtype=torch.long, device=idx.device)
    debuts[1:] = torch.cumsum(comptes, 0)
    return ordre, jetons, debuts, comptes


def _blocs(comptes, taille, lignes_max):
    """26/10 (session n° 4 : OOM a 8 k jetons) : le routage reel est tres desequilibre (a 8 k jetons, l'expert le plus
    demande d'une couche recoit ~4 800 jetons pour 160 en moyenne) ; completer un bloc de 64 experts jusqu'au plus charge
    gaspillait ~30 fois la memoire au retour. Blocs par charge : experts (actifs) tries par nombre de jetons decroissant,
    regroupes tant que (nombre d'experts x charge du premier) <= lignes_max et nombre <= taille."""
    actifs = [int(e) for e in torch.argsort(comptes, descending=True).tolist() if int(comptes[e]) > 0]
    blocs, cur, tmax = [], [], 0
    for e in actifs:
        c = int(comptes[e])
        if cur and (len(cur) + 1 > taille or (len(cur) + 1) * tmax > lignes_max):
            blocs.append((cur, tmax))
            cur, tmax = [], 0
        if not cur:
            tmax = c
        cur.append(e)
    if cur:
        blocs.append((cur, tmax))
    return blocs


def _lignes_bloc(experts_bloc, debuts, comptes):
    """Indices (dans l'ordre trie par expert) des paires du bloc, expert local et rang de chacune."""
    dev = debuts.device
    ids = torch.tensor(experts_bloc, device=dev, dtype=torch.long)
    cpt = comptes[ids]
    rows = torch.cat([torch.arange(int(debuts[e]), int(debuts[e + 1]), device=dev) for e in experts_bloc])
    e_loc = torch.repeat_interleave(torch.arange(len(experts_bloc), device=dev), cpt)
    deb_loc = torch.cumsum(cpt, 0) - cpt
    rang = torch.arange(rows.shape[0], device=dev) - deb_loc[e_loc]
    return rows, e_loc, rang


def _complete(lignes, e_loc, rang, c, tmax):
    """Lignes [n, D] -> [c, tmax, D] completees de zeros."""
    out = lignes.new_zeros(c, tmax, lignes.shape[-1])
    out[e_loc, rang] = lignes
    return out


class _ExpertsRapides(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, poids, module, taille_bloc):
        E = module.num_experts
        experts = _experts_de(module)
        ordre, jetons, debuts, comptes = _tri_routage(idx, E)
        p_tri = poids.reshape(-1)[ordre].to(x.dtype)
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for eb, tmax in _blocs(comptes, taille_bloc, ETAT.get("moe_lignes", 24576)):
            rows, e_loc, rang = _lignes_bloc(eb, debuts, comptes)
            X = _complete(x[jetons[rows]], e_loc, rang, len(eb), tmax)
            Wg = dequant_bloc([experts[j].gate_proj for j in eb], x.dtype)
            Wu = dequant_bloc([experts[j].up_proj for j in eb], x.dtype)
            Hh = F.silu(torch.bmm(X, Wg)) * torch.bmm(X, Wu)
            del Wg, Wu, X
            Wd = dequant_bloc([experts[j].down_proj for j in eb], x.dtype)
            Fo = torch.bmm(Hh, Wd)[e_loc, rang]                                       # [n, H] sorties des experts
            del Wd, Hh
            y.index_add_(0, jetons[rows], (Fo * p_tri[rows, None]).float())
        ctx.save_for_backward(x, idx, poids)
        ctx.module, ctx.taille_bloc = module, taille_bloc
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        x, idx, poids = ctx.saved_tensors
        module = ctx.module
        E = module.num_experts
        experts = _experts_de(module)
        ordre, jetons, debuts, comptes = _tri_routage(idx, E)
        p_tri = poids.reshape(-1)[ordre].to(x.dtype)
        gx = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        gp_tri = torch.zeros(ordre.shape[0], dtype=torch.float32, device=x.device)
        gy = gy.to(x.dtype)
        for eb, tmax in _blocs(comptes, ctx.taille_bloc, ETAT.get("moe_lignes", 24576)):
            rows, e_loc, rang = _lignes_bloc(eb, debuts, comptes)
            c = len(eb)
            X = _complete(x[jetons[rows]], e_loc, rang, c, tmax)
            Wg = dequant_bloc([experts[j].gate_proj for j in eb], x.dtype)
            Wu = dequant_bloc([experts[j].up_proj for j in eb], x.dtype)
            Gp, Up = torch.bmm(X, Wg), torch.bmm(X, Wu)
            del X
            sg = torch.sigmoid(Gp.float())
            A = (Gp.float() * sg).to(x.dtype)
            dA = (sg * (1 + Gp.float() * (1 - sg))).to(x.dtype)                       # derivee de silu
            del sg, Gp
            Hh = A * Up
            Wd = dequant_bloc([experts[j].down_proj for j in eb], x.dtype)
            Fo = torch.bmm(Hh, Wd)[e_loc, rang]                                        # [n, H], vraies lignes seulement
            del Hh
            gyr = gy[jetons[rows]]
            gp_tri[rows] = (gyr.float() * Fo.float()).sum(-1)
            del Fo
            gF = _complete(gyr * p_tri[rows, None], e_loc, rang, c, tmax)
            del gyr
            gH = torch.bmm(gF, Wd.transpose(1, 2))
            del gF, Wd
            gU = gH * A
            gG = gH * Up * dA
            del gH, A, Up, dA
            gX = torch.bmm(gG, Wg.transpose(1, 2))
            del gG, Wg
            gX += torch.bmm(gU, Wu.transpose(1, 2))
            del gU, Wu
            gx.index_add_(0, jetons[rows], gX[e_loc, rang].float())
            del gX
        gp = torch.zeros_like(gp_tri)
        gp[ordre] = gp_tri
        return gx.to(x.dtype), None, gp.reshape(poids.shape).to(poids.dtype), None, None


def _forward_experts_rapide(self, hidden_states, top_k_index, top_k_weights):
    forme = hidden_states.shape
    x = hidden_states.reshape(-1, forme[-1])
    y = _ExpertsRapides.apply(x, top_k_index.reshape(x.shape[0], -1), top_k_weights.reshape(x.shape[0], -1), self,
                              ETAT.get("moe_bloc", 64))
    return y.reshape(forme)


def modules_experts(model):
    """Les conteneurs d'experts (enfants numerotes avec gate_proj / up_proj / down_proj, num_experts)."""
    out = []
    for n, m in model.named_modules():
        if hasattr(m, "num_experts") and "0" in m._modules and hasattr(m._modules["0"], "down_proj"):
            out.append((n, m))
    return out


def branche_fla():
    """26/10 (session n° 2 : « torch (repli) ») : transformers 5.16 prend `fla` a l'import s'il le peut, sinon replie
    sans message sur sa version PyTorch (lente et gourmande). On essaie l'import nous-memes, on journalise l'erreur
    exacte, et si fla s'importe on branche ses noyaux a la place du repli. compare_gdn (G1) verifie les sorties."""
    import importlib
    import inspect
    res = {}
    try:
        fla = importlib.import_module("fla")
        res["fla_version"] = getattr(fla, "__version__", "?")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    except Exception as e:
        res["erreur_import"] = "%s : %s" % (type(e).__name__, str(e)[:400])
        log("fla indisponible :", res)
        return res
    import transformers.models.qwen4_exp.modeling_qwen4_exp as mq_

    def adapte(f, orig):
        params = set(inspect.signature(f).parameters)

        def g(*args, **kw):
            return f(*args, **{k: v for k, v in kw.items() if k in params})
        g.__wrapped__ = getattr(orig, "__wrapped__", orig)      # le repli PyTorch, reference de compare_gdn
        g._fla = True
        return g
    res["avant"] = noyau_gdn() if ETAT.get("mq") is not None else "?"
    mq_.torch_chunk_gated_delta_rule = adapte(chunk_gated_delta_rule, mq_.torch_chunk_gated_delta_rule)
    if hasattr(mq_, "torch_recurrent_gated_delta_rule"):
        mq_.torch_recurrent_gated_delta_rule = adapte(fused_recurrent_gated_delta_rule, mq_.torch_recurrent_gated_delta_rule)
    res["branche"] = True
    log("fla branche :", res)
    return res


def installe_moe_rapide(model, taille_bloc=64, lignes_max=24576):
    ETAT["moe_bloc"] = taille_bloc
    ETAT["moe_lignes"] = lignes_max
    mods = modules_experts(model)
    for _, m in mods:
        if not hasattr(m, "_forward_origine"):
            m._forward_origine = m.forward
        m.forward = types.MethodType(_forward_experts_rapide, m)
    log("MoE rapide installe sur %d couches (blocs de %d experts)" % (len(mods), taille_bloc))
    return len(mods)


def compare_moe(model, dev, T=384, graine=0):
    """G1 : le MoE rapide contre l'implementation d'origine, sur la 1re couche, sortie et gradients (entree, poids)."""
    mods = modules_experts(model)
    if not mods:
        return {"present": False, "ok": False}
    _, m = mods[0]
    if not hasattr(m, "_forward_origine"):
        return {"present": True, "ok": False, "raison": "MoE rapide non installe"}
    g = torch.Generator(device="cpu").manual_seed(graine)
    H = m._modules["0"].gate_proj.infeatures
    x0 = (torch.randn(T, H, generator=g) * 0.5).to(dev, torch.bfloat16)
    k = 10
    idx = torch.stack([torch.randperm(m.num_experts, generator=g)[:k] for _ in range(T)]).to(dev)
    p0 = torch.rand(T, k, generator=g).to(dev)
    p0 = (p0 / p0.sum(-1, keepdim=True)).to(torch.bfloat16)
    res = {"present": True}
    sorties = {}
    for nom, f in (("origine", m._forward_origine), ("rapide", types.MethodType(_forward_experts_rapide, m))):
        x = x0.clone().requires_grad_(True)
        p = p0.clone().requires_grad_(True)
        cuda_sync()
        t = time.time()
        y = f(x, idx, p)
        (y.float() * torch.linspace(-1, 1, H, device=dev)).sum().backward()
        cuda_sync()
        sorties[nom] = (y.detach().float(), x.grad.float(), p.grad.float())
        res["s_" + nom] = round(time.time() - t, 3)

    def err(a, b):
        return float((a - b).norm() / max(float(b.norm()), 1e-12))
    res["err_sortie"] = err(sorties["rapide"][0], sorties["origine"][0])
    res["err_grad_entree"] = err(sorties["rapide"][1], sorties["origine"][1])
    res["err_grad_poids"] = err(sorties["rapide"][2], sorties["origine"][2])
    res["ok"] = bool(res["err_sortie"] < 2e-2 and res["err_grad_entree"] < 3e-2 and res["err_grad_poids"] < 3e-2)
    return res


# ====================================================================================================================
# 4b''. ATTENTION PAR TRANCHES (26/10). Session n° 3 : OOM a 12 k et a 8 k jetons, 86 Gio a 5,3 k, croissance quadratique.
# transformers calcule l'attention « clairsemee » (QSA) comme une attention DENSE avec un masque booleen [L, L] (indexeur
# ET causal) ; avec un masque quelconque et des tetes de 256, PyTorch retombe sur le noyau naif, qui materialise les
# scores [tetes, L, L] en fp32 (12 k : ~14 Go par couche, plus le retour). Meme calcul ici, par tranches de requetes,
# chacune recalculee au retour (checkpoint) : la memoire devient lineaire en L. Seule l'attention texte longue est
# concernee ; le reste (vision, sequences courtes) garde la fonction d'origine.
# ====================================================================================================================
def _bloc_attention(q, k, v, m, scaling):
    sc = torch.matmul(q, k.transpose(-1, -2)).float() * scaling
    if m is not None:
        sc = sc.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else sc + m.float()
    p = torch.softmax(sc, dim=-1)
    return torch.matmul(p.to(v.dtype), v)


def attention_par_tranches(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    orig = ETAT["sdpa_origine"]
    L, C = query.shape[2], ETAT.get("tranche_attn", 1024)
    if attention_mask is None or L <= C or type(module).__name__ != "Qwen4ExpTextAttention":
        return orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    rep_ = getattr(module, "num_key_value_groups", 1)
    if rep_ > 1:                                      # comme repeat_kv de transformers
        key, value = key.repeat_interleave(rep_, dim=1), value.repeat_interleave(rep_, dim=1)
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    outs = []
    for a in range(0, L, C):
        q = query[:, :, a:a + C]
        m = attention_mask[:, :, a:a + C] if attention_mask.shape[2] == L else attention_mask
        if torch.is_grad_enabled():
            outs.append(checkpoint(_bloc_attention, q, key, value, m, scaling, use_reentrant=False))
        else:
            outs.append(_bloc_attention(q, key, value, m, scaling))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


def installe_attention_tranches(tranche=1024):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if "sdpa_origine" not in ETAT:
        ETAT["sdpa_origine"] = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ETAT["tranche_attn"] = tranche
    ALL_ATTENTION_FUNCTIONS["sdpa"] = attention_par_tranches
    log("attention par tranches de %d requetes installee (attention texte longue)" % tranche)


# ====================================================================================================================
# 4c. USAGE DES EXPERTS (25/10) : la mesure qui decide d'un elagage facon REAP (Lasby et al., 2025) au chargement dans
# SGLang. Sur nos contextes de jeu, par couche et par expert : jetons routes, masse de routage (somme des poids top-k) et,
# si les experts sont des modules separes, norme moyenne de leur sortie. Score REAP approche : E[g] * E[||f||].
# ====================================================================================================================
@torch.no_grad()
def stats_experts(model, exs, dev, chemin, n_max=120):
    rx_couche = re.compile(r"layers\.(\d+)\.")
    rx_expert = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj$")
    stats, hooks = {}, []

    def _s(couche, E):
        return stats.setdefault(couche, {k: torch.zeros(E, dtype=torch.float64) for k in ("n", "g", "f", "nf")})

    def h_routeur(couche):
        def f(mod, inp, out):
            idx, poids = out[2].reshape(-1).cpu(), out[1].reshape(-1).float().cpu().double()
            s_ = _s(couche, mod.num_experts)
            s_["n"] += torch.bincount(idx, minlength=mod.num_experts).double()
            s_["g"].index_add_(0, idx, poids)
        return f

    def h_expert(couche, j):
        def f(mod, inp, out):
            s_ = stats.get(couche)
            if s_ is not None and j < s_["f"].numel():
                nrm = out.float().norm(dim=-1)
                s_["f"][j] += float(nrm.sum())
                s_["nf"][j] += nrm.numel()
        return f

    for n, m in model.named_modules():
        if type(m).__name__.endswith("TopKRouter"):
            mm = rx_couche.search(n)
            if mm:
                hooks.append(m.register_forward_hook(h_routeur(int(mm.group(1)))))
        else:
            mm = rx_expert.search(n)
            if mm:
                hooks.append(m.register_forward_hook(h_expert(int(mm.group(1)), int(mm.group(2)))))
    t, jetons = time.time(), 0
    model.eval()
    try:
        for ex in exs[:n_max]:
            etats_caches(model, ex.ids.to(dev)[None], getattr(ex, "images", None))
            jetons += ex.n
    finally:
        for h in hooks:
            h.remove()
        model.train()
    out = {"jetons": jetons, "exemples": min(len(exs), n_max), "s": round(time.time() - t, 1), "couches": {}}
    for c, s_ in sorted(stats.items()):
        g_moy = s_["g"] / s_["n"].clamp(min=1)
        f_moy = s_["f"] / s_["nf"].clamp(min=1)
        score = (s_["g"] / max(1.0, float(s_["n"].sum()))) * (f_moy if float(s_["nf"].sum()) > 0 else 1.0)
        ordre = torch.argsort(score, descending=True)
        masse = s_["g"][ordre].cumsum(0) / max(1e-12, float(s_["g"].sum()))
        out["couches"][str(c)] = {"n": s_["n"].tolist(), "g": s_["g"].tolist(), "g_moy": g_moy.tolist(), "f_moy": f_moy.tolist(),
                                  "score": score.tolist(), "jamais": int((s_["n"] == 0).sum()),
                                  "masse_75pct_experts": float(masse[int(0.75 * len(masse)) - 1])}
    json.dump(out, open(chemin, "w"))
    m75 = [v["masse_75pct_experts"] for v in out["couches"].values()]
    log("USAGE DES EXPERTS : %d jetons, %d couches, experts jamais choisis (median) %s, masse gardee par 75 %% des experts "
        "(min / median) %.4f / %.4f -> %s" % (jetons, len(out["couches"]), sorted(v["jamais"] for v in out["couches"].values())[len(m75) // 2] if m75 else "-",
                                               min(m75) if m75 else 0, sorted(m75)[len(m75) // 2] if m75 else 0, chemin))
    return out


# ====================================================================================================================
# 5. DERIVE DU ROUTEUR (le routeur est gele, mais ses entrees changent quand les couches d'attention changent)
# ====================================================================================================================
class SondeRouteur:
    def __init__(self, model):
        self.mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("TopKRouter")]
        self.cap = {}
        self.h = []

    def _hook(self, nom):
        def f(mod, inp, out):
            self.cap[nom] = out[2].detach().to("cpu", torch.int16)
        return f

    @torch.no_grad()
    def mesure(self, model, ids_dev):
        self.cap = {}
        hs = [m.register_forward_hook(self._hook(n)) for n, m in self.mods]
        try:
            model.eval()
            etats_caches(model, ids_dev)
        finally:
            for h in hs:
                h.remove()
            model.train()
        return dict(self.cap)

    @staticmethod
    def recouvrement(a, b):
        """Part moyenne des 10 experts (top-k) conservee, par couche ; renvoie (moyenne, minimum, couche_min)."""
        vals = {}
        for n in a:
            x, y = a[n].long(), b[n].long()
            eq = (x.unsqueeze(-1) == y.unsqueeze(-2)).any(-1).float().mean()
            vals[n] = float(eq)
        k = min(vals, key=vals.get)
        return sum(vals.values()) / len(vals), vals[k], k


# ====================================================================================================================
# 6. ENTRAINEMENT
# ====================================================================================================================
def lr_au_pas(s, total, lr, warmup, ratio_min):
    if s < warmup:
        return lr * (s + 1) / warmup
    p = (s - warmup) / max(1, total - warmup)
    return lr * (ratio_min + (1 - ratio_min) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def ordre_epoque(n, graine, epoque):
    r = random.Random(graine * 100003 + epoque)
    idx = list(range(n))
    r.shuffle(idx)
    return idx


def sauve_atomique(obj, chemin):
    tmp = chemin + ".tmp"
    torch.save(obj, tmp)
    with open(tmp, "rb+") as f:          # 24/10 : "rb" refuse fsync sous Windows (EBADF) ; "rb+" vaut sous Linux et Windows
        os.fsync(f.fileno())
    if os.path.exists(chemin):
        os.replace(chemin, chemin + ".prev")
    os.replace(tmp, chemin)


def charge_point(out):
    for nom in ("latest.pt", "latest.pt.prev"):
        p = os.path.join(out, nom)
        if os.path.exists(p):
            try:
                return torch.load(p, map_location="cpu", weights_only=False), p
            except Exception as e:
                log("point de controle illisible %s : %s" % (p, e))
    return None, None


def rapport_gradients(model):
    par_couche, sans = {}, 0
    for n, p in model.named_parameters():
        if p.requires_grad and n.endswith(".lora_B"):
            if p.grad is None:
                sans += 1
                continue
            m = re.search(r"layers\.(\d+)\.", n)
            c = int(m.group(1)) if m else -1
            par_couche[c] = max(par_couche.get(c, 0.0), float(p.grad.abs().max()))
    return par_couche, sans


def entraine(model, train, evals, evals_longs, args, dev, evals_gen=None):
    out = args.out
    os.makedirs(out, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
    par_epoque = math.ceil(len(train) / args.accum)
    total = args.steps or par_epoque * args.epochs
    S = {"step": 0, "epoch": 0, "pos": 0, "t_utilise": 0.0, "ema": None, "nll_base": None, "meilleur": None,
         "sans_progres": 0, "tokens": 0, "oom": 0, "nll_gen_base": None, "derive": 0}
    ck, chemin = (None, None) if args.no_resume else charge_point(out)
    if ck is not None:
        charge_etat_lora(model, ck["lora"])
        opt.load_state_dict(ck["opt"])
        S.update(ck["S"])
        random.setstate(ck["rng_py"])
        torch.set_rng_state(ck["rng_torch"])
        log("REPRISE depuis %s : pas %d, epoque %d, position %d, %.0f min deja utilisees" %
            (chemin, S["step"], S["epoch"], S["pos"], S["t_utilise"] / 60))
    sonde = None
    probe_ids = None
    if evals:
        probe_ids = evals[0].ids[: args.probe_len].to(dev)[None]
        sonde = SondeRouteur(model)
        base_p = os.path.join(out, "routeur_base.pt")
        if os.path.exists(base_p):
            routeur_base = torch.load(base_p)
        else:
            routeur_base = sonde.mesure(model, probe_ids) if S["step"] == 0 else None
            if routeur_base is not None:
                torch.save(routeur_base, base_p)
    # --- evaluation initiale (LoRA a B=0 : c'est le modele de base) ---
    if S["nll_base"] is None and evals:
        r = evaluer(model, evals, dev, args.ce_chunk)
        S["nll_base"] = r["nll"]
        log("EVAL initiale (modele de base) :", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
        with open(os.path.join(out, "eval.jsonl"), "a") as f:
            f.write(json.dumps({"step": 0, **r}) + "\n")
    if S["meilleur"] is None and S["nll_base"] is not None:
        S["meilleur"] = S["nll_base"]   # « meilleure » = meilleure que le modele de base sur l'evaluation ; sinon on ne livre rien
    if S["nll_gen_base"] is None and evals_gen:
        S["nll_gen_base"] = evaluer(model, evals_gen, dev, args.ce_chunk)["nll"]
        log("EVAL generique initiale (modele de base) : NLL %.4f sur %d textes" % (S["nll_gen_base"], len(evals_gen)))
    # --- pre-vol : l'exemple le plus long, avant/arriere sans pas d'optimiseur ---
    if S["step"] == 0 and args.preflight:
        ex = max(train, key=lambda e: e.n)
        cuda_reset_peak() if torch.cuda.is_available() else None
        t = time.time()
        try:
            s_ = perte_exemple(model, ex, dev, args.ce_chunk)
            (s_ / max(ex.wsum, 1e-9)).backward()
            g, sans = rapport_gradients(model)
            log("PRE-VOL : %d jetons en %.1f s ; pic %.1f Go (reserve %.1f) ; gradient |max| lora_B par couche : %s ; modules sans gradient : %d" %
                (ex.n, time.time() - t, cuda_peak() / 1e9 if torch.cuda.is_available() else 0,
                 cuda_peak_res() / 1e9 if torch.cuda.is_available() else 0,
                 {c: "%.1e" % g[c] for c in sorted(g)[:2] + sorted(g)[-2:]}, sans))
            if sans:
                log("ATTENTION : des modules LoRA n'ont recu AUCUN gradient (chemin coupe ?)")
        except torch.cuda.OutOfMemoryError as e:
            log("PRE-VOL : MEMOIRE INSUFFISANTE pour %d jetons : %s" % (ex.n, str(e)[:300]))
            raise SystemExit("reduisez --max_len ou augmentez --min_layer (voir bench)")
        finally:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            cuda_empty() if torch.cuda.is_available() else None
    t_session = time.time()
    dernier_save = time.time()
    fait = 0
    log("ENTRAINEMENT : %d exemples, %d pas prevus (%d par epoque), accum %d, lr %g" % (len(train), total, par_epoque, args.accum, args.lr))

    def sauve(nom="latest.pt"):
        S["t_utilise"] += time.time() - t_session - (S.get("_deja", 0.0))
        S["_deja"] = time.time() - t_session
        sauve_atomique({"lora": etat_lora(model), "opt": opt.state_dict(), "S": {k: v for k, v in S.items() if not k.startswith("_")},
                        "rng_py": random.getstate(), "rng_torch": torch.get_rng_state(), "args": vars(args)}, os.path.join(out, nom))

    try:
        while S["step"] < total and not ARRET.is_set():
            if S["pos"] >= len(train):
                S["epoch"] += 1
                S["pos"] = 0
                if S["epoch"] >= args.epochs and not args.steps:
                    break
            ordre = ordre_epoque(len(train), args.seed, S["epoch"])
            lot = ordre[S["pos"]: S["pos"] + args.accum]
            wstep = sum(train[i].wsum for i in lot)
            lr = lr_au_pas(S["step"], total, args.lr, args.warmup, args.lr_min_ratio)
            for g in opt.param_groups:
                g["lr"] = lr
            t = time.time()
            somme = 0.0
            jetons = 0
            ok = True
            try:
                for i in lot:
                    ex = train[i]
                    s_ = perte_exemple(model, ex, dev, args.ce_chunk)
                    (s_ / wstep).backward()
                    somme += s_.item()
                    jetons += ex.n
                    del s_
            except torch.cuda.OutOfMemoryError as e:
                ok = False
                S["oom"] += 1
                log("OOM au pas %d (exemple de %d jetons) : pas saute (%d OOM) : %s" % (S["step"], ex.n, S["oom"], str(e)[:200]))
                if S["oom"] > args.max_oom:
                    raise
            if ok:
                gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
                if math.isfinite(gn):
                    opt.step()
                else:
                    log("gradient non fini (%s) : pas ignore" % gn)
                nll = somme / max(wstep, 1e-9)
                S["ema"] = nll if S["ema"] is None else 0.9 * S["ema"] + 0.1 * nll
                S["tokens"] += jetons
                dt = time.time() - t
                log("pas %d/%d ep %d pos %d | NLL %.4f (ema %.4f) | |g| %.3f | lr %.2e | %d jetons %.1f s (%.0f jet/s) | pic %.1f Go" %
                    (S["step"] + 1, total, S["epoch"], S["pos"], nll, S["ema"], gn, lr, jetons, dt, jetons / dt,
                     cuda_peak() / 1e9 if torch.cuda.is_available() else 0))
                S["step"] += 1
                fait += 1
            opt.zero_grad(set_to_none=True)
            S["pos"] += len(lot)
            if not ok:
                gc.collect()
                cuda_empty()
            # --- evaluation periodique ---
            if ok and evals and (S["step"] % args.eval_every == 0 or S["step"] == total):
                r = evaluer(model, evals, dev, args.ce_chunk)
                rel = (r["nll"] - S["nll_base"]) / S["nll_base"]
                msg = {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
                log("EVAL pas %d :" % S["step"], msg, "| relatif a la base : %+.2f%%" % (100 * rel))
                with open(os.path.join(out, "eval.jsonl"), "a") as f:
                    f.write(json.dumps({"step": S["step"], **r, "rel_base": rel}) + "\n")
                if evals_longs:
                    rl = evaluer(model, evals_longs, dev, args.ce_chunk, "long")
                    log("EVAL LONGS contextes :", {k: round(v, 4) if isinstance(v, float) else v for k, v in rl.items()})
                    with open(os.path.join(out, "eval_long.jsonl"), "a") as f:
                        f.write(json.dumps({"step": S["step"], **rl}) + "\n")
                if sonde is not None and routeur_base is not None:
                    moy, mini, ou = SondeRouteur.recouvrement(routeur_base, sonde.mesure(model, probe_ids))
                    log("ROUTEUR : recouvrement top-k moyen %.4f ; minimum %.4f (%s)" % (moy, mini, ou))
                derive_ok = True
                if evals_gen and S["nll_gen_base"]:
                    rg = evaluer(model, evals_gen, dev, args.ce_chunk, "generique")
                    hausse = (rg["nll"] - S["nll_gen_base"]) / S["nll_gen_base"]
                    derive_ok = hausse <= args.max_generic_rise
                    S["derive"] = 0 if derive_ok else S["derive"] + 1
                    log("EVAL GENERIQUE pas %d : NLL %.4f (%+.2f%% vs base ; seuil %+.1f%%) %s" %
                        (S["step"], rg["nll"], 100 * hausse, 100 * args.max_generic_rise, "ok" if derive_ok else "DERIVE %d/2" % S["derive"]))
                    with open(os.path.join(out, "eval_generic.jsonl"), "a") as f:
                        f.write(json.dumps({"step": S["step"], "nll": rg["nll"], "hausse_rel": hausse}) + "\n")
                    if S["derive"] >= 2:
                        log("ARRET DERIVE : la NLL sur texte generique a depasse le seuil a 2 evaluations de suite ; on garde la meilleure LoRA d'avant")
                        break
                if derive_ok and r["nll"] < S["meilleur"] - args.min_delta:
                    S["meilleur"], S["sans_progres"] = r["nll"], 0
                    torch.save(etat_lora(model), os.path.join(out, "lora_meilleur.pt"))
                elif not derive_ok:
                    pass
                else:
                    S["sans_progres"] += 1
                    if S["sans_progres"] >= args.patience:
                        log("ARRET ANTICIPE : %d evaluations sans progres" % S["sans_progres"])
                        break
            if time.time() - dernier_save > args.save_minutes * 60:
                sauve()
                dernier_save = time.time()
                log("point de controle ecrit (pas %d)" % S["step"])
            if getattr(args, "stop_after", 0) and fait >= args.stop_after:
                log("--stop_after %d atteint : arret propre" % args.stop_after)
                break
            if (S["t_utilise"] + time.time() - t_session) / 60 > args.time_budget_min:
                log("BUDGET DE TEMPS atteint (%.0f min) : arret propre" % args.time_budget_min)
                break
    finally:
        sauve()
        log("point de controle final ecrit (pas %d)" % S["step"])
    return S


# ====================================================================================================================
# 7. EXPORT / SONDE DE LOGPROBS
# ====================================================================================================================
def exporte_safetensors(sd, chemin, r, alpha, extra=None):
    from safetensors.torch import save_file
    t = {k: v.float().contiguous() for k, v in sd.items()}
    meta = {"format": "freud_lora_v1", "r": str(r), "alpha": str(alpha), "scaling": str(alpha / r)}
    meta.update({k: str(v) for k, v in (extra or {}).items()})
    save_file(t, chemin, metadata=meta)
    log("LoRA exportee : %d tenseurs fp32, %.1f Mo -> %s" % (len(t), os.path.getsize(chemin) / 1e6, chemin))


@torch.no_grad()
def logprobs_sequence(model, ids_list, dev):
    ids = torch.tensor(ids_list, dtype=torch.long, device=dev)[None]
    h = etats_caches(model, ids)
    lp = []
    for s in range(0, h.shape[0] - 1, 512):
        lg = F.linear(h[s:s + 512][: h.shape[0] - 1 - s], model.lm_head.weight).float()
        lp.append(torch.log_softmax(lg, dim=-1).gather(-1, ids[0, s + 1: s + 1 + lg.shape[0], None])[:, 0])
    return torch.cat(lp).cpu().tolist()


def ecrit_probe(model, sequences, dev, chemin, gain=1.0):
    """Logprobs de reference (LoRA actif puis LoRA coupe) sur des sequences fixes : entree du test a trois voies de fusion_push.py.
    `gain` multiplie la LoRA pour le passage « actif » (test d'effet amplifie : fusion_push merge --gain doit etre le MEME)."""
    model.eval()
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    ancien = [m.scaling for m in mods]
    for m in mods:
        m.scaling = m.alpha / m.r * gain
    res = []
    try:
        for ids in sequences:
            LORA_ACTIF[0] = True
            a = logprobs_sequence(model, ids, dev)
            LORA_ACTIF[0] = False
            b = logprobs_sequence(model, ids, dev)
            LORA_ACTIF[0] = True
            res.append({"ids": ids, "lp_lora": a, "lp_base": b, "gain": gain})
    finally:
        for m, sc in zip(mods, ancien):
            m.scaling = sc
        LORA_ACTIF[0] = True
    json.dump(res, open(chemin, "w"))
    d = [x - y for r in res for x, y in zip(r["lp_lora"], r["lp_base"])]
    log("probe ecrite (%d sequences, gain %g) : |delta logprob| moyen %.4f" % (len(res), gain, sum(abs(x) for x in d) / max(1, len(d))))
    model.train()


# ====================================================================================================================
# 7b. CONTROLES DES EXPERTS 4 BITS ET DU REGLAGE min_layer
# ====================================================================================================================
def trouve_quantlinear(model):
    for n, m in model.named_modules():
        if hasattr(m, "qweight") and hasattr(m, "qzeros") and hasattr(m, "scales") and hasattr(m, "infeatures"):
            return n, m
    return None, None


def verifie_quantlinear(model, dev, dtype=torch.bfloat16):
    """Un vrai expert 4 bits : (1) poids decodes finis et centres (moyenne/ecart-type ~ 0 ; un zero decale d'un niveau donne ~0,4),
    (2) le gradient par rapport a l'ENTREE existe et egale celui de la multiplication dense par les poids decodes.
    (1) est independant de toute convention ; (2) prouve que le gradient traverse les experts (le simple fait que lora_B de la
    couche 0 recoive un gradient ne le prouve PAS : le flux residuel suffit)."""
    nom, q = trouve_quantlinear(model)
    if q is None:
        return {"present": False}
    K, N = q.infeatures, q.outfeatures
    with torch.no_grad():
        Wt = q(torch.eye(K, device=dev, dtype=dtype)).float()          # [K, N] = poids decodes, transposes
    sd = Wt.std().item()
    r = {"present": True, "module": nom, "classe": type(q).__module__ + "." + type(q).__name__, "K": K, "N": N,
         "poids_non_finis": int((~torch.isfinite(Wt)).sum()), "ecart_type_poids": round(sd, 5),
         "moyenne_sur_ecart_type": round(Wt.mean().item() / max(sd, 1e-12), 4)}
    x = torch.randn(7, K, device=dev, dtype=dtype, requires_grad=True)
    y = q(x)
    g = torch.randn_like(y)
    y.backward(g)
    ref = g.float() @ Wt.T
    gx = x.grad.float()
    r["gradient_entree_non_nul"] = bool(gx.abs().max() > 0)
    r["erreur_relative_gradient_vs_dense"] = round(((gx - ref).norm() / (ref.norm() + 1e-12)).item(), 5)
    r["alerte_zero_decale"] = abs(r["moyenne_sur_ecart_type"]) > 0.1
    r["ok"] = r["poids_non_finis"] == 0 and r["gradient_entree_non_nul"] and r["erreur_relative_gradient_vs_dense"] < 0.05
    return r


def regle_min_layer(model, N):
    """Emule `--min_layer N` sur un modele deja equipe de LoRA partout : les LoRA des couches < N sont geles (leurs couches
    tournent sans autograd) et seules les couches >= N sont recalculees."""
    for nom, p in model.named_parameters():
        if nom.endswith(".lora_A") or nom.endswith(".lora_B"):
            m = re.search(r"layers\.(\d+)\.", nom)
            p.requires_grad_(bool(m) and int(m.group(1)) >= N)
        p.grad = None
    active_recalcul(model, N)


# ====================================================================================================================
# 8. BENCH (sonde v2)
# ====================================================================================================================
class Chrono:
    """Temps par composant (inclusif), avec synchronisation : pour un passage AVANT seul, sans gradient."""

    def __init__(self, model):
        self.t = collections.defaultdict(float)
        self.n = collections.defaultdict(int)
        self.h = []
        self.pile = []
        for nom, m in model.named_modules():
            cle = None
            cn = type(m).__name__
            if cn == "Qwen4ExpTextQSAIndexer":
                cle = "indexeur"
            elif cn == "Qwen4ExpTextGatedDeltaNet":
                cle = "gdn_attention_lineaire"
            elif cn == "Qwen4ExpTextAttention":
                cle = "attention_pleine(+indexeur)"
            elif cn == "Qwen4ExpTextPLELayer":
                cle = "ple"
            elif nom.endswith(".mlp.experts"):
                cle = "experts_routes"
            elif nom.endswith(".mlp.shared_expert"):
                cle = "expert_partage"
            elif nom.endswith(".mlp.gate"):
                cle = "routeur"
            elif cn == "Qwen4ExpTextSparseMoeBlock":
                cle = "bloc_moe(total)"
            elif cn == "Qwen4ExpTextGatedResidual":
                cle = "hyper_connexions"
            elif cn == "Qwen4ExpTextDecoderLayer":
                cle = "couche(total)"
            if cle:
                self.h.append(m.register_forward_pre_hook(self._pre(cle)))
                self.h.append(m.register_forward_hook(self._post(cle)))

    def _sync(self):
        cuda_sync()

    def _pre(self, cle):
        def f(mod, inp):
            self._sync()
            self.pile.append(time.perf_counter())
        return f

    def _post(self, cle):
        def f(mod, inp, out):
            self._sync()
            self.t[cle] += time.perf_counter() - self.pile.pop()
            self.n[cle] += 1
        return f

    def fin(self):
        for h in self.h:
            h.remove()
        return {k: (round(v, 2), self.n[k]) for k, v in sorted(self.t.items(), key=lambda kv: -kv[1])}


def fenetre_synth(tok_ids, n, vocab, dev):
    if tok_ids is not None and tok_ids.numel() >= n:
        return tok_ids[:n].to(dev)[None]
    return torch.randint(10, vocab - 10, (1, n), device=dev)


def commande_bench(a):
    global LOGFILE
    os.makedirs(a.out, exist_ok=True)
    LOGFILE = os.path.join(a.out, "bench.log")
    v = Veilleur(60)
    v.start()
    dev = torch.device("cuda:0" if (torch.cuda.is_available() and not a.toy) else "cpu")
    installe_indexeur_rapide()
    if a.ref_indexer:
        ETAT["rapide"] = False
    model = modele_jouet(0) if a.toy else charge_modele(a.model, a.backend)
    vocab = model.config.text_config.vocab_size
    tok_ids = None
    if a.sample and not a.toy:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        tok_ids = tok(open(a.sample, encoding="utf-8").read(), return_tensors="pt").input_ids[0]
        log("echantillon : %d jetons" % tok_ids.numel())
    bilan = {"poids_go": round(cuda_alloc() / 1e9, 1), "ressources": ressources()}
    if not a.no_check_experts:
        bilan["experts_4_bits"] = verifie_quantlinear(model, dev)
        log("EXPERTS 4 BITS (decodage + gradient d'entree) :", bilan["experts_4_bits"])
    # 1. comparaison indexeur rapide / reference sur les vraies couches (bf16, activations reelles)
    if a.compare_indexer:
        bilan["comparaison_indexeur"] = compare_indexeur(model, fenetre_synth(tok_ids, a.compare_len, vocab, dev))
        log("COMPARAISON INDEXEUR :", bilan["comparaison_indexeur"])
    if not a.no_compare_gdn:
        bilan["noyau_gdn"] = noyau_gdn()
        log("NOYAU DE L'ATTENTION LINEAIRE retenu par transformers :", bilan["noyau_gdn"])
        bilan["comparaison_gdn"] = compare_gdn(model, fenetre_synth(tok_ids, a.compare_len, vocab, dev))
        log("COMPARAISON NOYAU PAR DEFAUT / REPLI TORCH (une couche, entrees reelles) :", bilan["comparaison_gdn"])
    # 2. temps par composant, avant seul, sans gradient
    if a.components:
        ids = fenetre_synth(tok_ids, a.components, vocab, dev)
        model.eval()
        with torch.no_grad():
            etats_caches(model, ids[:, :256])  # chauffe (noyaux Triton, allocateur)
            ch = Chrono(model)
            cuda_sync()
            t = time.time()
            etats_caches(model, ids)
            cuda_sync()
            dt = time.time() - t
            comp = ch.fin()
        bilan["composants_%d" % a.components] = {"avant_total_s": round(dt, 2), "par_composant_s_et_appels": comp}
        log("COMPOSANTS (avant seul, %d jetons, %.2f s) :" % (a.components, dt), comp)
    # 3. LoRA + balayage de longueurs : avant + arriere complets, pour chaque valeur de min_layer demandee
    mins = sorted(set(a.min_layers or [a.min_layer]))
    injecte_lora(model, a.targets, a.r, a.alpha, mins[0], seed=0)
    mesures = {}
    for N in mins:
        regle_min_layer(model, N)
        log("--- balayage avec LoRA dans les couches >= %d ---" % N)
        arret_taille = False
        for n in a.sizes:
            if arret_taille:
                break
            for rep in range(a.repeat):
                cle = "L>=%d|%d#%d" % (N, n, rep)
                ids = fenetre_synth(tok_ids, n + 1, vocab, dev)
                cuda_empty()
                cuda_reset_peak()
                cuda_sync()
                t = time.time()
                try:
                    h = etats_caches(model, ids[:, :n])
                    cible = min(1024, n - 1)
                    pos = torch.arange(n - cible, n, device=dev)
                    s_ = nll_par_blocs(model.lm_head.weight, h[pos - 1], ids[0, pos], torch.ones(cible, device=dev), a.ce_chunk)
                    s_.backward()
                    cuda_sync()
                    dt = time.time() - t
                    r_ = {"s": round(dt, 1), "jet_s": round(n / dt), "pic_alloue_go": round(cuda_peak() / 1e9, 1),
                          "pic_reserve_go": round(cuda_peak_res() / 1e9, 1), "nll": round(s_.item() / cible, 3)}
                    if rep == 0:
                        g, sans = rapport_gradients(model)
                        r_["gradient_max_lora_B"] = {c: "%.1e" % g[c] for c in sorted(g)[:2] + sorted(g)[-2:]}
                        r_["modules_sans_gradient"] = sans
                    mesures[cle] = r_
                    log("L>=%d, %6d jetons (essai %d) :" % (N, n, rep), r_)
                    suivant = a.sizes[a.sizes.index(n) + 1] if a.sizes.index(n) + 1 < len(a.sizes) else None
                    if suivant and dt * suivant / n > a.max_size_s:
                        log("taille suivante (%d) projetee a %.0f s > --max_size_s %.0f : balayage arrete pour L>=%d" %
                            (suivant, dt * suivant / n, a.max_size_s, N))
                        arret_taille = True
                except torch.cuda.OutOfMemoryError as e:
                    mesures[cle] = "OOM"
                    log("L>=%d, %6d jetons : MEMOIRE INSUFFISANTE" % (N, n), str(e)[:200])
                    arret_taille = True
                for p in model.parameters():
                    p.grad = None
                s_ = h = None
                gc.collect()
                cuda_empty()
                if mesures.get(cle) == "OOM" or arret_taille:
                    break
    bilan["balayage"] = mesures
    # 4. test de sur-apprentissage : la perte doit baisser d'au moins 30 % en quelques pas sur un seul exemple
    if a.overfit_steps:
        n = a.overfit_len
        ids = fenetre_synth(tok_ids, n + 1, vocab, dev)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.overfit_lr, weight_decay=0.0)
        pertes = []
        for k in range(a.overfit_steps):
            h = etats_caches(model, ids[:, :n])
            cible = min(512, n - 1)
            pos = torch.arange(n - cible, n, device=dev)
            s_ = nll_par_blocs(model.lm_head.weight, h[pos - 1], ids[0, pos], torch.ones(cible, device=dev), a.ce_chunk)
            (s_ / cible).backward()
            if k == 0:
                g, sans = rapport_gradients(model)
                bilan["gradient_couche_min"] = {c: "%.1e" % g[c] for c in sorted(g)[:3]}
                log("gradient |max| lora_B (3 premieres couches LoRA) :", bilan["gradient_couche_min"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            pertes.append(round(s_.item() / cible, 4))
            log("sur-apprentissage pas %d : NLL %.4f" % (k, pertes[-1]))
        bilan["surapprentissage"] = {"pertes": pertes, "baisse_relative": round(1 - pertes[-1] / pertes[0], 3)}
    json.dump(bilan, open(os.path.join(a.out, "bilan_bench.json"), "w"), indent=1)
    log("BILAN", json.dumps(bilan))
    v.fin.set()


def noyau_gdn():
    """Noyau de l'attention lineaire retenu par transformers 5.16 A L'IMPORT (decorateur use_kernel_func_from_hub_with_fallback : `fla`
    si importable, sinon repli PyTorch, sans message). On lit la fermeture du decorateur ; l'etiquette « __wrapped__ is not None »
    de la sonde v1 est toujours vraie (functools.wraps) et ne prouve rien."""
    import inspect
    mq = ETAT["mq"]
    f = mq.torch_chunk_gated_delta_rule
    if getattr(f, "_fla", False):
        return "fla (branche par train_lora)"
    try:
        impl = inspect.getclosurevars(f).nonlocals.get("implementation")
    except Exception as e:
        return "inconnu (%s)" % e
    if impl is None:
        return "inconnu (pas de fermeture lisible)"
    return "torch (repli)" if impl is getattr(f, "__wrapped__", None) else "fla (%s)" % getattr(impl, "__module__", "?")


def compare_gdn(model, ids):
    """Une couche d'attention lineaire sur ses vraies entrees : noyau par defaut (fla si present) contre le repli PyTorch (fp32 interne,
    reference) : ecart relatif de la sortie ET du gradient par rapport a l'entree. Un noyau Triton faux sur la carte donnerait des
    gradients faux SANS erreur."""
    mq = ETAT["mq"]
    gdn = next(m for m in model.modules() if type(m).__name__ == "Qwen4ExpTextGatedDeltaNet")
    cap = {}

    def pre(mod, args, kwargs):
        cap["a"] = (args, kwargs)
        raise StopIteration

    h = gdn.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        model.eval()
        with torch.no_grad():
            etats_caches(model, ids)
    except StopIteration:
        pass
    finally:
        h.remove()
    args, kwargs = cap["a"]

    def passe(repli):
        orig = mq.torch_chunk_gated_delta_rule
        if repli:
            mq.torch_chunk_gated_delta_rule = orig.__wrapped__
        try:
            k2 = dict(kwargs)
            a2 = list(args)
            if a2:
                x = a2[0].detach().clone().requires_grad_(True)
                a2[0] = x
            else:
                x = k2["hidden_states"].detach().clone().requires_grad_(True)
                k2["hidden_states"] = x
            with torch.enable_grad():
                out = gdn(*a2, **k2)
                out = out[0] if isinstance(out, tuple) else out
                cot = torch.randn(out.shape, generator=torch.Generator().manual_seed(0)).to(out.device, out.dtype)
                out.backward(cot)
            return out.detach().float(), x.grad.detach().float()
        finally:
            mq.torch_chunk_gated_delta_rule = orig

    t = time.time()
    o1, g1 = passe(False)
    cuda_sync()
    t1 = time.time() - t
    t = time.time()
    o2, g2 = passe(True)
    cuda_sync()
    t2 = time.time() - t
    ro = ((o1 - o2).norm() / (o2.norm() + 1e-12)).item()
    rg = ((g1 - g2).norm() / (g2.norm() + 1e-12)).item()
    return {"noyau_par_defaut": noyau_gdn(), "longueur": ids.shape[1], "ecart_relatif_sortie": round(ro, 5), "ecart_relatif_gradient_entree": round(rg, 5),
            "temps_defaut_s": round(t1, 3), "temps_repli_torch_s": round(t2, 3), "ok": bool(ro < 0.03 and rg < 0.08)}


@torch.no_grad()
def compare_indexeur(model, ids):
    """Capture les entrees de l'indexeur de la 1re couche d'attention pleine, calcule les deux versions, compare les masques."""
    cap = {}
    idx = next(m for m in model.modules() if type(m).__name__ == "Qwen4ExpTextQSAIndexer")

    def pre(mod, args, kwargs):
        cap["a"] = (args, kwargs)
        raise StopIteration

    h = idx.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        model.eval()
        etats_caches(model, ids)
    except StopIteration:
        pass
    finally:
        h.remove()
    args, kwargs = cap["a"]
    out = {}
    for nom, rap in (("reference", False), ("rapide", True)):
        t = time.time()
        with indexeur(rap):
            out[nom] = idx(*args, **kwargs)
        cuda_sync()
        out[nom + "_s"] = round(time.time() - t, 3)
    a, b = out["reference"], out["rapide"]
    diff = (a != b)
    return {"longueur": ids.shape[1], "temps_ref_s": out["reference_s"], "temps_rapide_s": out["rapide_s"],
            "elements_differents": int(diff.sum()), "lignes_differentes": int(diff.flatten(0, 2).any(-1).sum()),
            "identiques": bool(not diff.any())}


# ====================================================================================================================
# 9. SELFTEST (CPU, modele jouet de la vraie classe)
# ====================================================================================================================
def modele_jouet(seed=0, couches=4, dtype=torch.float32):
    from transformers import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    tc = dict(vocab_size=300, hidden_size=64, num_hidden_layers=couches, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
              moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
              hc_count=4, hc_lowrank=8, layer_types=["linear_attention"] * (couches - 1) + ["full_attention"],
              ple_layer_ids=[1], ple_embed_dim=32, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=500,
              indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=2,
              eos_token_id=2, pad_token_id=0, max_position_embeddings=512,
              rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]})
    vc = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, num_position_embeddings=16)
    cfg = Qwen4ExpConfig(text_config=tc, vision_config=vc)
    torch.manual_seed(seed)
    m = Qwen4ExpForConditionalGeneration(cfg).to(dtype)
    for p in m.parameters():
        p.requires_grad_(False)
    m.config.use_cache = False
    return m


def _ok(nom, cond, detail=""):
    log(("PASS " if cond else "FAIL ") + nom + ((" : " + str(detail)) if detail else ""))
    if not cond:
        raise AssertionError(nom + " " + str(detail))


def exemples_jouets(n, vocab=300, seed=0, long_min=24, long_max=60):
    r = random.Random(seed)
    exs = []
    for i in range(n):
        L = r.randint(long_min, long_max)
        nc = r.randint(8, L - 6)
        ids = [r.randint(10, vocab - 10) for _ in range(L)]
        mask = [0] * nc + [1] * ((L - nc) // 2) + [2] * (L - nc - (L - nc) // 2)
        e = Ex()
        e.ids = torch.tensor(ids)
        pos = [p for p in range(1, L) if mask[p] > 0]
        e.pos = torch.tensor(pos)
        e.mask = torch.tensor([mask[p] for p in pos])
        e.w = torch.tensor([{1: 0.5, 2: 1.0}[mask[p]] for p in pos])
        e.wsum = float(e.w.sum())
        e.n, e.game, e.level, e.uid = L, "toy", 1, str(i)
        exs.append(e)
    return exs


def commande_selftest(a):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    installe_indexeur_rapide()
    dev = torch.device("cpu")
    # ---- T1 : indexeur rapide == reference, plusieurs longueurs et graines
    m = modele_jouet(0)
    m.eval()
    idx = next(x for x in m.modules() if type(x).__name__ == "Qwen4ExpTextQSAIndexer")
    pos_emb_fn = m.model.language_model.rotary_emb
    nbad = 0
    for L in (3, 8, 31, 64, 130, 257):
        for seed in range(3):
            torch.manual_seed(100 + seed)
            hs = torch.randn(1, L, 64) * 2
            pid = torch.arange(L)[None].expand(4, 1, -1)[1:]
            pe = pos_emb_fn(hs, pid)
            cm = torch.ones(L, L, dtype=torch.bool).tril()[None, None]
            with indexeur(False):
                ref = idx(hs, pe, cm, None)
            with indexeur(True):
                fast = idx(hs, pe, cm, None)
            nbad += int((ref != fast).sum())
            if L >= 64 and seed == 0:
                # la selection doit etre non triviale : moins de jetons visibles que le masque causal plein
                frac = float(ref.float().sum() / cm.float().sum())
                _ok("T1 selection non triviale L=%d" % L, frac < 0.95, "fraction visible %.3f" % frac)
    _ok("T1 indexeur rapide identique a la boucle de reference", nbad == 0, "%d elements differents" % nbad)
    # float (eager) aussi
    cmf = torch.zeros(1, 1, 64, 64).masked_fill(~torch.ones(64, 64, dtype=torch.bool).tril(), torch.finfo(torch.float32).min)
    hs = torch.randn(1, 64, 64)
    pe = pos_emb_fn(hs, torch.arange(64)[None].expand(4, 1, -1)[1:])
    with indexeur(False):
        r1 = idx(hs, pe, cmf, None)
    with indexeur(True):
        r2 = idx(hs, pe, cmf, None)
    _ok("T1b masque flottant identique", bool(torch.equal(r1, r2)))

    # ---- T2 : le jouet tourne, perte finie, et chunk == complet
    train = exemples_jouets(12, seed=1)
    m = modele_jouet(0)
    injecte_lora(m, "attn+shared", 4, 8, 0, seed=0)
    active_recalcul(m, 0)
    ex = train[0]
    s_chunk = perte_exemple(m, ex, dev, bloc=7)
    s_plein = perte_exemple(m, ex, dev, bloc=10 ** 6)
    _ok("T2 perte finie", bool(torch.isfinite(s_chunk)), s_chunk.item())
    _ok("T2 perte par blocs == perte complete", abs(s_chunk.item() - s_plein.item()) < 1e-4 * max(1, abs(s_plein.item())))
    # reference independante : logits du modele HF complet
    m.eval()
    with torch.no_grad():
        lg = m(input_ids=ex.ids[None], use_cache=False).logits[0]
    ref = sum(float(F.cross_entropy(lg[p - 1][None], ex.ids[p][None]) * w) for p, w in zip(ex.pos.tolist(), ex.w.tolist()))
    _ok("T2 perte == celle du forward() officiel", abs(ref - s_plein.item()) < 1e-3 * max(1, ref), "%.5f vs %.5f" % (ref, s_plein.item()))
    m.train()

    # ---- T3 : B=0 => sortie identique au modele de base ; gradient de B non nul, de A nul au depart
    base = modele_jouet(0)
    base.eval()
    m.eval()
    with torch.no_grad():
        d = (m(input_ids=ex.ids[None], use_cache=False).logits - base(input_ids=ex.ids[None], use_cache=False).logits).abs().max()
    _ok("T3 LoRA a B=0 == modele de base", float(d) < 1e-6, float(d))
    m.train()
    (perte_exemple(m, ex, dev) / ex.wsum).backward()
    gB = [p.grad.abs().max().item() for n, p in m.named_parameters() if n.endswith("lora_B") and p.grad is not None]
    gA = [p.grad.abs().max().item() for n, p in m.named_parameters() if n.endswith("lora_A") and p.grad is not None]
    _ok("T3 tous les lora_B recoivent un gradient non nul", len(gB) == sum(1 for n, _ in m.named_parameters() if n.endswith("lora_B")) and min(gB) > 0, "min %.2e" % min(gB))
    _ok("T3 gradient de A nul quand B=0", max(gA) == 0.0, max(gA))
    for p in m.parameters():
        p.grad = None

    # ---- T4 : gradient avec recalcul == sans recalcul ; min_layer == meme gradient sur les couches hautes
    def charge_lora_aleatoire(model, graine):
        g = torch.Generator().manual_seed(graine)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)

    def grads(model):
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

    charge_lora_aleatoire(m, 5)
    (perte_exemple(m, ex, dev) / ex.wsum).backward()
    g_ckpt = grads(m)
    for p in m.parameters():
        p.grad = None
    m.gradient_checkpointing_disable()
    m.train()
    (perte_exemple(m, ex, dev) / ex.wsum).backward()
    g_plain = grads(m)
    for p in m.parameters():
        p.grad = None
    err = max(float((g_ckpt[k] - g_plain[k]).abs().max() / (g_plain[k].abs().max() + 1e-12)) for k in g_plain)
    _ok("T4 gradients identiques avec/sans recalcul", err < 1e-4, "ecart relatif max %.2e" % err)
    # min_layer : le modele avec LoRA seulement dans les couches >= 2 doit donner, sur ces couches, les memes gradients que
    # le modele complet dont la LoRA des couches < 2 est mise a zero (sinon les activations d'entree different).
    with torch.no_grad():
        for n, p in m.named_parameters():
            mm = re.search(r"layers\.(\d+)\.", n)
            if p.requires_grad and mm and int(mm.group(1)) < 2:
                p.zero_()
    (perte_exemple(m, ex, dev) / ex.wsum).backward()
    g_ref = grads(m)
    for p in m.parameters():
        p.grad = None
    m2 = modele_jouet(0)
    injecte_lora(m2, "attn+shared", 4, 8, 2, seed=0)  # LoRA seulement couches >= 2
    sd_full = etat_lora(m)
    charge_etat_lora(m2, {k: v for k, v in sd_full.items() if k in dict(m2.named_parameters())})
    active_recalcul(m2, 2)
    (perte_exemple(m2, ex, dev) / ex.wsum).backward()
    g_top = grads(m2)
    err2 = max(float((g_top[k] - g_ref[k]).abs().max() / (g_ref[k].abs().max() + 1e-12)) for k in g_top)
    _ok("T4b min_layer : memes gradients sur les couches hautes", err2 < 1e-4 and len(g_top) < len(g_ref), "ecart %.2e, %d/%d tenseurs" % (err2, len(g_top), len(g_ref)))

    # ---- T5 : fusion exacte : W + scaling*B@A reproduit la sortie du LoRA (fp32)
    m.eval()
    with torch.no_grad():
        sortie_lora = m(input_ids=ex.ids[None], use_cache=False).logits
        for mod in m.modules():
            if isinstance(mod, LoRALinear):
                mod.base.weight += mod.delta_poids()
        LORA_ACTIF[0] = False
        sortie_fusion = m(input_ids=ex.ids[None], use_cache=False).logits
        LORA_ACTIF[0] = True
    _ok("T5 fusion W+sBA == LoRA", float((sortie_lora - sortie_fusion).abs().max()) < 1e-4, float((sortie_lora - sortie_fusion).abs().max()))

    # ---- T6 : entrainement + reprise == entrainement continu (au bit pres sur CPU)
    import tempfile

    class A_:  # arguments factices
        pass

    def args_train(out, steps, stop_after=0):
        z = A_()
        z.stop_after = stop_after
        z.out, z.lr, z.wd, z.warmup, z.lr_min_ratio, z.clip, z.accum, z.epochs, z.steps = out, 5e-3, 0.0, 2, 0.1, 1.0, 3, 5, steps
        z.seed, z.ce_chunk, z.no_resume, z.eval_every, z.patience, z.min_delta = 7, 16, False, 2, 99, 0.0
        z.preflight, z.probe_len, z.save_minutes, z.time_budget_min, z.max_oom = True, 40, 999, 999, 2
        return z

    ev = train[:4]  # evaluation sur des exemples vus : la NLL doit baisser (sur-apprentissage)

    def nouveau():
        mm = modele_jouet(0)
        injecte_lora(mm, "attn+shared", 4, 8, 1, seed=3)
        active_recalcul(mm, 1)
        return mm

    d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    ARRET.clear()
    mA = nouveau()
    SA = entraine(mA, train, ev, None, args_train(d1, 8), dev)
    sdA = etat_lora(mA)
    mB = nouveau()
    entraine(mB, train, ev, None, args_train(d2, 8, stop_after=4), dev)  # interrompu apres 4 pas, point de controle ecrit
    mC = nouveau()
    SC = entraine(mC, train, ev, None, args_train(d2, 8), dev)  # reprend a 4, va jusqu'a 8
    sdC = etat_lora(mC)
    _ok("T6 pas finaux", SA["step"] == 8 and SC["step"] == 8, (SA["step"], SC["step"]))
    eq = all(torch.equal(sdA[k], sdC[k]) for k in sdA)
    _ok("T6 reprise identique a l'entrainement continu", eq, "max ecart %.2e" % max(float((sdA[k] - sdC[k]).abs().max()) for k in sdA))
    ev_rows = [json.loads(l) for l in open(os.path.join(d1, "eval.jsonl"))]
    _ok("T6 la NLL d'evaluation baisse (sur-apprentissage jouet)", ev_rows[-1]["nll"] < ev_rows[0]["nll"], (ev_rows[0]["nll"], ev_rows[-1]["nll"]))

    # ---- T7 : export fp32 et relecture
    from safetensors.torch import load_file
    p = os.path.join(d1, "lora.safetensors")
    exporte_safetensors(sdA, p, 4, 8)
    rel = load_file(p)
    _ok("T7 export/relecture", all(torch.equal(rel[k], sdA[k].float()) for k in sdA) and rel[next(iter(rel))].dtype == torch.float32)
    _ok("T7 noms = chemin du module + .lora_A/.lora_B", all(re.match(r"^model\.language_model\.layers\.\d+\..*\.(lora_A|lora_B)$", k) for k in rel), list(rel)[:2])

    # ---- T8 : sonde de logprobs (LoRA actif / coupe) et sonde du routeur
    ecrit_probe(mA, [ex.ids.tolist()], dev, os.path.join(d1, "probe.json"))
    pr = json.load(open(os.path.join(d1, "probe.json")))[0]
    _ok("T8 logprobs LoRA != base apres entrainement", max(abs(x - y) for x, y in zip(pr["lp_lora"], pr["lp_base"])) > 1e-4)
    sd_ = SondeRouteur(mA)
    r0 = sd_.mesure(mA, ex.ids[None])
    LORA_ACTIF[0] = False
    r1 = sd_.mesure(mA, ex.ids[None])
    LORA_ACTIF[0] = True
    moy, mini, _ = SondeRouteur.recouvrement(r0, r1)
    _ok("T8 sonde du routeur", 0.0 <= mini <= moy <= 1.0, "recouvrement moyen %.3f minimum %.3f" % (moy, mini))
    # ---- T9 : la ligne de commande `train --toy` (arguments, donnees jsonl, export, reprise)
    import subprocess
    dj = tempfile.mkdtemp()

    def ecrit_jsonl(chemin, exs):
        with open(chemin, "w") as f:
            for e in exs:
                mk = [0] * e.n
                for p_, c_ in zip(e.pos.tolist(), e.mask.tolist()):
                    mk[p_] = c_
                f.write(json.dumps({"ids": e.ids.tolist(), "mask": mk, "w": 1.0, "game": "toy", "level": 1, "id": e.uid}) + "\n")

    ecrit_jsonl(dj + "/train.jsonl", train)
    ecrit_jsonl(dj + "/eval.jsonl", train[:3])
    cmd = [sys.executable, "-I", os.path.abspath(__file__), "train", "--toy", "--data", dj + "/train.jsonl", "--eval", dj + "/eval.jsonl",
           "--out", dj + "/run", "--accum", "2", "--steps", "4", "--max_len", "128", "--eval_every", "2", "--lr", "5e-3",
           "--min_layer", "1", "--targets", "attn+shared", "--r", "4", "--alpha", "8", "--ce_chunk", "16", "--probe_len", "40",
           "--patience", "9"]
    r1 = subprocess.run(cmd + ["--stop_after", "2"], capture_output=True, text=True)
    _ok("T9 train --toy (1re execution, interrompue apres 2 pas)", r1.returncode == 0, (r1.stderr + r1.stdout)[-1200:])
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    _ok("T9 train --toy (reprise)", r2.returncode == 0 and "REPRISE" in r2.stdout, (r2.stderr + r2.stdout)[-1200:])
    res = json.load(open(dj + "/run/resume.json"))
    _ok("T9 4 pas faits et lora_final.safetensors ecrit", res["step"] == 4 and os.path.exists(dj + "/run/lora_final.safetensors"), res)
    r3 = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "export", "--ckpt", dj + "/run/latest.pt", "--out", dj + "/exp.safetensors"],
                        capture_output=True, text=True)
    _ok("T9 export depuis le point de controle (sans modele)", r3.returncode == 0 and os.path.exists(dj + "/exp.safetensors"), (r3.stderr + r3.stdout)[-800:])

    # ---- T10 : `bench --toy` (temps par composant, comparaison d'indexeurs, balayage, sur-apprentissage)
    cmdb = [sys.executable, "-I", os.path.abspath(__file__), "bench", "--toy", "--out", dj + "/bench", "--sizes", "32", "64", "--repeat", "2",
            "--components", "48", "--compare_indexer", "--compare_len", "48", "--overfit_steps", "4", "--overfit_len", "40",
            "--overfit_lr", "5e-3", "--min_layers", "1", "2", "--targets", "attn+shared", "--r", "4", "--alpha", "8", "--ce_chunk", "16"]
    rb = subprocess.run(cmdb, capture_output=True, text=True)
    _ok("T10 bench --toy", rb.returncode == 0, (rb.stderr + rb.stdout)[-1800:])
    bil = json.load(open(dj + "/bench/bilan_bench.json"))
    _ok("T10 indexeur rapide identique dans le bench", bil["comparaison_indexeur"]["identiques"], bil["comparaison_indexeur"])
    comp = bil["composants_48"]["par_composant_s_et_appels"]
    _ok("T10 composants chronometres", all(k in comp for k in ("indexeur", "gdn_attention_lineaire", "experts_routes", "couche(total)")), list(comp))
    _ok("T10 gradient atteint toutes les couches LoRA actives (min_layer 1 puis 2)",
        all(bil["balayage"]["L>=%d|32#0" % N]["modules_sans_gradient"] == 0 for N in (1, 2)), bil["balayage"])
    _ok("T10 le balayage couvre 2 valeurs de min_layer x 2 tailles x 2 essais", len(bil["balayage"]) == 8, list(bil["balayage"]))
    _ok("T10 sur-apprentissage : la perte baisse", bil["surapprentissage"]["baisse_relative"] > 0, bil["surapprentissage"])
    _ok("T10 noyau de l'attention lineaire detecte (repli torch sur CPU) et compare a lui-meme", bil["noyau_gdn"].startswith("torch") and
        bil["comparaison_gdn"]["ok"] and bil["comparaison_gdn"]["ecart_relatif_gradient_entree"] < 1e-6, bil["comparaison_gdn"])
    _ok("T10 experts 4 bits : absents du modele jouet", bil["experts_4_bits"] == {"present": False}, bil["experts_4_bits"])

    # ---- T11 : noms du checkpoint -> modules (table n-grammes) et chargement avec device_map explicite
    mj = modele_jouet(0)
    dck = tempfile.mkdtemp()
    mj.save_pretrained(dck)
    ple = modules_ple(dck)
    vrais = [n for n, _ in mj.named_modules() if n.endswith("ple_embedding.ngram_embedding")]
    _ok("T11 modules_ple(index) == modules reels", ple == vrais and len(ple) == 1, (ple, vrais))
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration as Q4
    m3 = Q4.from_pretrained(dck, dtype=torch.float32, device_map={"": "cpu", ple[0]: "cpu"})
    mj.eval()
    m3.eval()
    with torch.no_grad():
        dd = (mj(input_ids=ex.ids[None], use_cache=False).logits - m3(input_ids=ex.ids[None], use_cache=False).logits).abs().max()
    _ok("T11 from_pretrained(device_map dict) recharge le meme modele", float(dd) < 1e-5, float(dd))

    # ---- T14 (24/10) : la table n-grammes tenue hors de transformers donne EXACTEMENT le meme modele
    with table_externe():
        m4 = Q4.from_pretrained(dck, dtype=torch.float32, device_map={"": "cpu"})
    tabs = [x for x in m4.modules() if isinstance(x, TableNGrammes)]
    _ok("T14 table remplacee, aucun parametre n-grammes charge par transformers",
        len(tabs) == 1 and not any("ngram_embedding" in n for n, _ in m4.named_parameters()), [n for n, _ in m4.named_parameters() if "ngram" in n])
    charge_table_ngrammes(m4, dck, fils=4)
    m4.eval()
    with torch.no_grad():
        dd4 = (mj(input_ids=ex.ids[None], use_cache=False).logits - m4(input_ids=ex.ids[None], use_cache=False).logits).abs().max()
    _ok("T14 table externe : logits identiques au chargement normal", float(dd4) < 1e-5, float(dd4))
    m5 = Q4.from_pretrained(dck, dtype=torch.float32, device_map={"": "cpu"})
    _ok("T14 hors du contexte, le chargement d'origine est retabli", not any(isinstance(x, TableNGrammes) for x in m5.modules()))

    # ---- T15 (25/10) : les images du plateau entrent dans le passage avant ; leurs jetons sont controles ; le gradient
    # atteint la LoRA ; la tour de vision n'en recoit aucun
    from PIL import Image
    dimg = tempfile.mkdtemp()
    json.dump({"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
               "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessor",
               "merge_size": 2, "patch_size": 16, "resample": 3, "rescale_factor": 0.00392156862745098,
               "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "temporal_patch_size": 2},
              open(os.path.join(dimg, "preprocessor_config.json"), "w"))
    processeur_images(dimg)
    mi = modele_jouet(0)
    mi.config.image_token_id = 290
    injecte_lora(mi, "attn", 4, 8, 0)
    gi = torch.Generator().manual_seed(5)
    png = io.BytesIO()
    Image.fromarray((torch.rand(64, 64, 3, generator=gi) * 255).to(torch.uint8).numpy()).save(png, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    ids_i = torch.tensor([[5, 6, 7, 291] + [290] * 64 + [292, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        h_img = etats_caches(mi, ids_i, [url])
        h_txt = etats_caches(mi, ids_i)
    _ok("T15 images : le plateau change les etats apres l'image, pas avant",
        float((h_img[:4] - h_txt[:4]).abs().max()) < 1e-5 and float((h_img[70:] - h_txt[70:]).abs().max()) > 1e-4,
        (float((h_img[:4] - h_txt[:4]).abs().max()), float((h_img[70:] - h_txt[70:]).abs().max())))
    try:
        etats_caches(mi, torch.tensor([[5, 291] + [290] * 63 + [292, 8]]), [url])
        refus = False
    except ValueError:
        refus = True
    _ok("T15 images : un nombre de jetons d'image faux est refuse", refus)
    exi = Ex()
    exi.ids, exi.pos = ids_i[0], torch.tensor([71, 72, 73])
    exi.w, exi.images = torch.ones(3), [url]
    exi.wsum = 3.0
    mi.zero_grad(set_to_none=True)
    (perte_exemple(mi, exi, "cpu") / exi.wsum).backward()
    g_lora = [p_.grad for n_, p_ in mi.named_parameters() if "lora_" in n_ and p_.grad is not None]
    g_vis = [n_ for n_, p_ in mi.named_parameters() if n_.startswith("model.visual") and p_.grad is not None]
    _ok("T15 images : gradient sur la LoRA, aucun sur la vision",
        len(g_lora) > 0 and any(float(g.abs().max()) > 0 for g in g_lora) and not g_vis, (len(g_lora), g_vis[:2]))
    try:
        import torchvision  # noqa: F401
        from transformers import AutoImageProcessor
        hf = AutoImageProcessor.from_pretrained(dimg)
        ims = [Image.open(io.BytesIO(png.getvalue())), Image.fromarray((torch.rand(256, 256, 3, generator=gi) * 255).to(torch.uint8).numpy()),
               Image.fromarray((torch.rand(48, 80, 3, generator=gi) * 255).to(torch.uint8).numpy())]
        o_hf = hf(images=ims, return_tensors="pt")
        pv_, thw_ = pretraite_images(ims)
        e256 = float((pv_[64 * 4:64 * 8] - o_hf["pixel_values"][64 * 4:64 * 8]).abs().max())
        _ok("T15b pretraitement == Qwen2VLImageProcessor (grilles ; image sans redimension a 1e-5 pres)",
            torch.equal(thw_, o_hf["image_grid_thw"]) and pv_.shape == o_hf["pixel_values"].shape and e256 < 1e-5,
            (thw_.tolist(), o_hf["image_grid_thw"].tolist(), e256))
        log("T15b (info) ecart max avec redimension (PIL contre torchvision) : %.3g" % float((pv_ - o_hf["pixel_values"]).abs().max()))
    except ImportError:
        log("T15b saute : torchvision absent")

    # ---- T16 (25/10) : usage des experts (elagage) : chaque jeton choisit top_k experts dans chaque couche MoE
    dst = tempfile.mkdtemp()
    m16 = modele_jouet(0)
    ex16 = Ex()
    ex16.ids, ex16.n, ex16.images = torch.arange(3, 40), 37, None
    st16 = stats_experts(m16, [ex16], "cpu", os.path.join(dst, "stats.json"), 1)
    k16 = m16.config.text_config.num_experts_per_tok
    _ok("T16 usage des experts : 37 jetons x top_k choix par couche, masse = 37 par couche (poids normalises)",
        len(st16["couches"]) == m16.config.text_config.num_hidden_layers
        and all(abs(sum(v["n"]) - 37 * k16) < 1e-6 for v in st16["couches"].values())
        and os.path.exists(os.path.join(dst, "stats.json")),
        {c: (sum(v["n"]), round(sum(v["g"]), 3)) for c, v in st16["couches"].items()})

    # ---- T17 (26/10) : MoE rapide == boucle d'origine (QuantLinear torch_zp d'auto-round), sortie et gradients
    from auto_round_extension.torch.qlinear_torch_zp import QuantLinear as QLzp
    g17 = torch.Generator().manual_seed(17)
    E17, H17, I17, K17, T17n = 12, 256, 128, 4, 37

    def ql(kin, kout):
        q = QLzp(4, 128, kin, kout, False)
        q.qweight = torch.randint(-2 ** 31, 2 ** 31 - 1, q.qweight.shape, generator=g17, dtype=torch.int64).to(torch.int32)
        q.qzeros = torch.randint(-2 ** 31, 2 ** 31 - 1, q.qzeros.shape, generator=g17, dtype=torch.int64).to(torch.int32)
        q.scales = (torch.rand(q.scales.shape, generator=g17) * 0.004 + 0.001).to(torch.float16)
        return q

    class Conteneur(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E17
            for j in range(E17):
                ex = nn.Module()
                ex.gate_proj, ex.up_proj, ex.down_proj = ql(H17, I17), ql(H17, I17), ql(I17, H17)
                self.add_module(str(j), ex)

        def forward(self, x, idx, w):           # reference : la boucle d'origine, paire par paire
            y = torch.zeros_like(x)
            for t in range(x.shape[0]):
                for k in range(idx.shape[1]):
                    ex = self._modules[str(int(idx[t, k]))]
                    xt = x[t:t + 1]
                    y[t] = y[t] + w[t, k] * ex.down_proj(F.silu(ex.gate_proj(xt)) * ex.up_proj(xt))[0]
            return y
    c17 = Conteneur()
    x17 = torch.randn(T17n, H17, generator=g17)
    i17 = torch.stack([torch.randperm(E17, generator=g17)[:K17] for _ in range(T17n)])
    w17 = torch.rand(T17n, K17, generator=g17)
    w17 = w17 / w17.sum(-1, keepdim=True)
    proj = torch.randn(H17, generator=g17)
    res17 = {}
    i17[:25, 0] = 3                           # un expert tres demande (comme dans le vrai routage)
    i17[:25, 1] = torch.where(i17[:25, 1] == 3, torch.full_like(i17[:25, 1], 4), i17[:25, 1])
    i17[:25, 2] = torch.where(i17[:25, 2] == 3, torch.full_like(i17[:25, 2], 5), i17[:25, 2])
    i17[:25, 3] = torch.where(i17[:25, 3] == 3, torch.full_like(i17[:25, 3], 6), i17[:25, 3])
    for nom, f in (("ref", c17.forward), ("rapide", types.MethodType(_forward_experts_rapide, c17))):
        xr, wr = x17.clone().requires_grad_(True), w17.clone().requires_grad_(True)
        ETAT["moe_bloc"], ETAT["moe_lignes"] = 5, 40      # blocs par charge : l'expert charge seul, les autres a 5
        yr = f(xr, i17, wr)
        (yr * proj).sum().backward()
        res17[nom] = (yr.detach(), xr.grad.detach(), wr.grad.detach())
    e17 = [float((res17["rapide"][j] - res17["ref"][j]).abs().max() / res17["ref"][j].abs().max()) for j in range(3)]
    _ok("T17 MoE rapide == boucle d'origine (sortie, gradient de l'entree, gradient des poids de routage)", max(e17) < 1e-4, e17)
    W17 = dequant_bloc([c17._modules["3"].down_proj], torch.float32)[0]
    xx = torch.randn(2, I17, generator=g17)
    _ok("T17 dequant_bloc == forward de QuantLinear", float((xx @ W17 - c17._modules["3"].down_proj(xx)).abs().max()) < 1e-5)

    # ---- T18 (26/10) : attention par tranches == sdpa de transformers (masque booleen causal ET indexeur, GQA)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AAF
    g18 = torch.Generator().manual_seed(18)
    B18, H18, Hk18, L18, D18 = 1, 6, 2, 70, 16

    class FauxAttn(nn.Module):
        num_key_value_groups = H18 // Hk18
    FauxAttn.__name__ = "Qwen4ExpTextAttention"
    q18 = torch.randn(B18, H18, L18, D18, generator=g18)
    k18 = torch.randn(B18, Hk18, L18, D18, generator=g18)
    v18 = torch.randn(B18, Hk18, L18, D18, generator=g18)
    causal = torch.tril(torch.ones(L18, L18, dtype=torch.bool))
    sel = torch.rand(L18, L18, generator=g18) < 0.4
    sel |= torch.eye(L18, dtype=torch.bool)
    m18 = (causal & sel)[None, None]
    ETAT.setdefault("sdpa_origine", AAF["sdpa"])
    sorties18 = {}
    for nom, f in (("origine", ETAT["sdpa_origine"]), ("tranches", attention_par_tranches)):
        ETAT["tranche_attn"] = 16
        qq, kk_, vv = (t.clone().requires_grad_(True) for t in (q18, k18, v18))
        o, _ = f(FauxAttn(), qq, kk_, vv, m18, dropout=0.0, scaling=D18 ** -0.5)
        (o * torch.linspace(-1, 1, D18)).sum().backward()
        sorties18[nom] = (o.detach(), qq.grad, kk_.grad, vv.grad)
    e18 = [float((a_ - b_).abs().max()) for a_, b_ in zip(sorties18["tranches"], sorties18["origine"])]
    _ok("T18 attention par tranches == sdpa d'origine (sortie, gradients q, k, v)", max(e18) < 1e-4, e18)

    # ---- T12 : verifie_quantlinear sur un faux expert 4 bits (meme algorithme que qlinear_torch_zp) : bon decodage => ok, zero decale => alerte
    class FauxQL(nn.Module):
        def __init__(self, K, N, G, lire_plus_un):
            super().__init__()
            g = torch.Generator().manual_seed(3)
            self.infeatures, self.outfeatures, self.G, self.lire_plus_un = K, N, G, lire_plus_un
            self.register_buffer("qweight", torch.randint(1, 16, (K, N), generator=g, dtype=torch.int8))   # entiers 4 bits, moyenne 8
            self.register_buffer("qzeros", torch.full((K // G, N), 7, dtype=torch.int8))                   # stocke 7 = zero reel 8 - 1
            self.register_buffer("scales", (torch.rand(K // G, N, generator=g) * 0.02 + 0.005).to(torch.float16))

        def forward(self, x):
            z = self.qzeros.repeat_interleave(self.G, 0) + (1 if self.lire_plus_un else 0)
            w = self.scales.repeat_interleave(self.G, 0) * (self.qweight - z)
            return x @ w.to(x.dtype)

    bon = verifie_quantlinear(nn.Sequential(FauxQL(256, 64, 128, True)), dev, torch.float32)
    mauvais = verifie_quantlinear(nn.Sequential(FauxQL(256, 64, 128, False)), dev, torch.float32)
    _ok("T12 verifie_quantlinear : bon decodage => ok, gradient = dense", bon["ok"] and not bon["alerte_zero_decale"] and bon["erreur_relative_gradient_vs_dense"] < 1e-3, bon)
    _ok("T12 verifie_quantlinear : zero decale d'un niveau => alerte", mauvais["alerte_zero_decale"], mauvais)
    _ok("T12 modele sans QuantLinear => present False", verifie_quantlinear(modele_jouet(0), dev, torch.float32) == {"present": False})

    # ---- T13 : fenetres de texte generique, garde-fou de derive, LoRA retenue
    fen = fenetres_generiques(list(range(500)), 100, 10, 3)
    _ok("T13 fenetres generiques : 3 fenetres contigues de 100 jetons, 10 de contexte",
        len(fen) == 3 and all(len(w["ids"]) == 100 and w["n_ctx"] == 10 for w in fen) and fen[1]["ids"][0] == 100 and fen[2]["ids"][-1] == 299)
    rg_ = random.Random(5)
    with open(dj + "/generique.jsonl", "w") as f:
        for w_ in fenetres_generiques([rg_.randint(10, 290) for _ in range(200)], 40, 8, 4):
            f.write(json.dumps(w_) + "\n")
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        voc_ = {"[UNK]": 0}
        for i_, w_ in enumerate("le chat dort sur la table et mange".split(), 1):
            voc_[w_] = i_
        tk_ = Tokenizer(models.WordLevel(voc_, unk_token="[UNK]"))
        tk_.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tk_, unk_token="[UNK]").save_pretrained(dj + "/tok")
        open(dj + "/texte.txt", "w").write("le chat dort sur la table et mange " * 20)
        rg2 = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "mkgeneric", "--text", dj + "/texte.txt", "--tokenizer", dj + "/tok",
                              "--out", dj + "/g2.jsonl", "--len", "32", "--ctx", "4", "--n", "3"], capture_output=True, text=True)
        lg_ = [json.loads(l) for l in open(dj + "/g2.jsonl")] if rg2.returncode == 0 else []
        _ok("T13 commande mkgeneric (vrai tokenizer)", rg2.returncode == 0 and len(lg_) == 3 and all(len(d["ids"]) == 32 for d in lg_),
            (rg2.stderr + rg2.stdout)[-600:])
    except ImportError as e_:
        log("T13 mkgeneric : bibliotheque absente, test saute (%s)" % e_)
    cmd13 = [sys.executable, "-I", os.path.abspath(__file__), "train", "--toy", "--data", dj + "/train.jsonl", "--eval", dj + "/eval.jsonl",
             "--eval_generic", dj + "/generique.jsonl", "--accum", "2", "--steps", "8", "--max_len", "128", "--eval_every", "2", "--lr", "5e-3",
             "--min_layer", "1", "--targets", "attn+shared", "--r", "4", "--alpha", "8", "--ce_chunk", "16", "--probe_len", "40", "--patience", "9",
             "--probe_ids", dj + "/probe_ids.json"]
    json.dump([train[0].ids.tolist()], open(dj + "/probe_ids.json", "w"))
    # (a) seuil impossible (-100 %) : derive a chaque evaluation => arret apres la 2e, aucune LoRA retenue
    ra = subprocess.run(cmd13 + ["--out", dj + "/run_derive", "--max_generic_rise", "-1"], capture_output=True, text=True)
    resa = json.load(open(dj + "/run_derive/resume.json")) if os.path.exists(dj + "/run_derive/resume.json") else {}
    _ok("T13a derive : arret apres 2 evaluations hors seuil", ra.returncode == 0 and "ARRET DERIVE" in ra.stdout and resa.get("step") == 4, (ra.stderr + ra.stdout)[-900:])
    _ok("T13a derive : aucune LoRA retenue, ni sonde, mais la derniere est ecrite pour inspection",
        resa.get("retenue") == "aucune" and not os.path.exists(dj + "/run_derive/lora_retenue.safetensors")
        and not os.path.exists(dj + "/run_derive/probe_hf.json") and os.path.exists(dj + "/run_derive/lora_final.safetensors"), resa)
    # (b) seuil tres large : on va au bout, la meilleure est retenue, la sonde est ecrite
    rb_ = subprocess.run(cmd13 + ["--out", dj + "/run_ok", "--max_generic_rise", "1e9"], capture_output=True, text=True)
    resb = json.load(open(dj + "/run_ok/resume.json")) if os.path.exists(dj + "/run_ok/resume.json") else {}
    _ok("T13b sans derive : 8 pas, meilleure LoRA retenue, sonde ecrite",
        rb_.returncode == 0 and resb.get("step") == 8 and resb.get("retenue") == "meilleur" and os.path.exists(dj + "/run_ok/lora_retenue.safetensors")
        and os.path.exists(dj + "/run_ok/probe_hf.json") and len(open(dj + "/run_ok/eval_generic.jsonl").readlines()) == 4, (rb_.stderr + rb_.stdout)[-900:])
    lr_, lm_ = load_file(dj + "/run_ok/lora_retenue.safetensors"), load_file(dj + "/run_ok/lora_meilleur.safetensors")
    _ok("T13b lora_retenue == lora_meilleur", all(torch.equal(lr_[k], lm_[k]) for k in lm_) and len(lr_) == len(lm_))
    # (c) --retenir final : on prend la derniere, meme si la meilleure est plus ancienne
    rc_ = subprocess.run(cmd13 + ["--out", dj + "/run_final", "--max_generic_rise", "1e9", "--retenir", "final"], capture_output=True, text=True)
    lf_, lr2_ = load_file(dj + "/run_final/lora_final.safetensors"), load_file(dj + "/run_final/lora_retenue.safetensors")
    _ok("T13c --retenir final : lora_retenue == lora_final", rc_.returncode == 0 and all(torch.equal(lf_[k], lr2_[k]) for k in lf_), (rc_.stderr + rc_.stdout)[-600:])

    log("SELFTEST train_lora : TOUT PASSE")


# ====================================================================================================================
# 10. CLI
# ====================================================================================================================
def portes_g1(model, train, a, dev):
    """24/10 : le point d'arret G1 (CONCEPTION.md) DANS la session d'entrainement : un seul chargement du modele (~1 h sur
    les disques actuels de Kaggle) pour les controles ET l'entrainement. Rouge => arret immediat, sans entrainer."""
    res = {}
    vq = verifie_quantlinear(model, dev)
    res["experts_4_bits"] = vq
    ok_vq = bool(vq.get("present") and vq.get("poids_non_finis") == 0 and vq.get("erreur_relative_gradient_vs_dense", 1) < 1e-2
                 and abs(vq.get("moyenne_sur_ecart_type", 1)) < 0.1)
    plus_long = max(train, key=lambda e: e.n)
    ids = plus_long.ids[: min(768, plus_long.n)].to(dev)[None]
    res["indexeur"] = compare_indexeur(model, ids)
    res["gdn"] = compare_gdn(model, ids)
    res["fla"] = ETAT.get("fla")
    if any(hasattr(m, "_forward_origine") for _, m in modules_experts(model)):
        res["moe_rapide"] = compare_moe(model, dev)
        log("G1 MoE rapide :", res["moe_rapide"])
        if not res["moe_rapide"].get("ok"):
            for _, m in modules_experts(model):
                m.forward = m._forward_origine
            log("MoE rapide ECARTE (ecart a l'origine) : retour a la boucle d'origine")
    # 25/10 (session n° 1) : ces deux controles passent le modele en mode evaluation sans le remettre en mode
    # entrainement ; or transformers ne recalcule les couches (gradient checkpointing) qu'en mode entrainement : le pas
    # d'essai gardait toutes les activations des 48 couches, et la carte saturait (OOM a 12 k jetons)
    model.train()
    # un pas complet (avant + arriere) sur l'exemple le plus long : temps et pic de memoire reservee. 25/10 : au-dela des
    # seuils, plutot que d'arreter la session (~1 h de quota perdue), on retire les exemples trop longs (le temps et la
    # memoire croissent a peu pres comme la longueur) et on remesure, tant qu'il reste des sequences d'au moins 4 096 jetons
    res["reductions"] = []
    for essai in range(4):
        for p in model.parameters():
            p.grad = None
        cuda_empty()
        cuda_reset_peak()
        cuda_sync()
        t = time.time()
        oom = False
        try:
            (perte_exemple(model, plus_long, dev, a.ce_chunk) / plus_long.wsum).backward()
            cuda_sync()
        except torch.OutOfMemoryError:
            oom = True                               # traite hors du bloc except : ses cadres retiennent la memoire
            trace_oom = traceback.format_exc()[-1800:]
            res.setdefault("oom", []).append({"jetons": plus_long.n, "trace": trace_oom[-900:]})
        if oom:
            log("G1 : OOM a %d jetons ; ou :%s" % (plus_long.n, res["oom"][-1]["trace"][-600:].replace(chr(10), " | ")))
            for p in model.parameters():
                p.grad = None
            gc.collect()
            cuda_empty()
            dt, pic = float("inf"), float("inf")
        else:
            dt, pic = time.time() - t, cuda_peak_res() / 2 ** 30
        res["exemple_le_plus_long"] = {"jetons": plus_long.n, "s": round(dt, 1) if not oom else "OOM",
                                       "pic_reserve_gio": round(pic, 1) if not oom else "OOM"}
        for p in model.parameters():
            p.grad = None
        if dt <= a.max_s_seq and pic <= a.max_pic_gio:
            break
        lim = (int(plus_long.n * 0.66) if oom else
               int(plus_long.n * 0.9 * min(a.max_s_seq / max(dt, 1e-6), a.max_pic_gio / max(pic, 1e-6), 1.0)))
        if lim < 4096 or essai == 3:
            break
        avant = len(train)
        train[:] = [e for e in train if e.n <= lim]
        res["reductions"].append({"jetons_max": lim, "s": round(dt, 1), "pic": round(pic, 1), "exemples": [avant, len(train)]})
        log("G1 : %.1f s et %.1f Gio pour %d jetons ; on garde les exemples de %d jetons au plus (%d -> %d)"
            % (dt, pic, plus_long.n, lim, avant, len(train)))
        if not train:
            break
        plus_long = max(train, key=lambda e: e.n)
    # sur-apprentissage : 8 pas sur un exemple de longueur mediane, puis la LoRA est remise EXACTEMENT a son etat initial
    etat0 = etat_lora(model)
    ex0 = sorted(train, key=lambda e: e.n)[len(train) // 2]
    # 26/10 : a 2e-3 la perte sautait (0,73 -> 4,99 au 3e pas, sessions 2 et 3) ; 5e-4, 10 pas, verdict sur les 3 derniers
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
    pertes = []
    for _ in range(10):
        s = perte_exemple(model, ex0, dev, a.ce_chunk) / ex0.wsum
        s.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        pertes.append(round(s.item(), 4))
    charge_etat_lora(model, etat0)
    del opt
    res["surapprentissage"] = {"jetons": ex0.n, "pertes": pertes}
    res["verdicts"] = {
        "experts_4_bits": ok_vq,
        "indexeur_identique": bool(res["indexeur"]["identiques"]),
        "gdn_ok": bool(res["gdn"]["ok"]),
        "temps_par_sequence": dt <= a.max_s_seq,
        "pic_memoire": pic <= a.max_pic_gio,
        "surapprentissage": min(pertes[-3:]) <= 0.9 * pertes[0],
    }
    json.dump(res, open(os.path.join(a.out, "portes_g1.json"), "w"), indent=1, default=str)
    log("PORTES G1 :", json.dumps(res["verdicts"]), "; plus long :", res["exemple_le_plus_long"], "; sur-apprentissage :", pertes)
    rouges = [k for k, v in res["verdicts"].items() if not v]
    if rouges:
        raise SystemExit("G1 ROUGE (%s) : on n'entraine pas" % ", ".join(rouges))
    log("G1 VERT : on entraine")
    return res


def commande_train(a):
    global LOGFILE
    os.makedirs(a.out, exist_ok=True)
    LOGFILE = os.path.join(a.out, "train.log")
    log("arguments :", json.dumps(vars(a)))
    signal.signal(signal.SIGTERM, lambda *_: (ARRET.set(), log("SIGTERM recu : fin du pas puis sauvegarde")))
    v = Veilleur(60)
    v.start()
    dev = torch.device("cuda:0" if (torch.cuda.is_available() and not a.toy) else "cpu")
    random.seed(a.seed)
    if not a.ref_indexer:
        installe_indexeur_rapide()
    model = modele_jouet(0) if a.toy else charge_modele(a.model, a.backend)
    vocab = model.config.text_config.vocab_size
    log("EXPERTS 4 BITS (decodage + gradient d'entree) :", verifie_quantlinear(model, dev))
    if not a.toy:
        ETAT["fla"] = branche_fla()
        if a.moe_rapide:
            installe_moe_rapide(model, a.moe_bloc)
        if a.tranche_attn:
            installe_attention_tranches(a.tranche_attn)
    injecte_lora(model, a.targets, a.r, a.alpha, a.min_layer, a.targets_regex, a.seed)
    active_recalcul(model, a.min_layer)
    train = charge_donnees(a.data, a.max_len, a.w_think, a.w_call, vocab, "entrainement")
    evals = charge_donnees(a.eval, a.max_len, a.w_think, a.w_call, vocab, "evaluation") if a.eval else []
    longs = charge_donnees(a.eval_long, 10 ** 9, a.w_think, a.w_call, vocab, "evaluation longue") if a.eval_long else []
    if not train:
        raise SystemExit("aucun exemple d'entrainement")
    gen = charge_donnees(a.eval_generic, 10 ** 9, a.w_think, a.w_call, vocab, "evaluation generique") if a.eval_generic else []
    for e in gen:   # texte generique : tous les jetons cibles comptent pareil, quels que soient --w_think / --w_call
        e.w = torch.ones_like(e.w)
        e.wsum = float(e.w.sum())
    res_g1 = None
    if a.portes:
        echec = None
        try:
            res_g1 = portes_g1(model, train, a, dev)
        except (SystemExit, Exception) as e:
            # 25/10 : les images sont le chemin le moins eprouve ; si G1 echoue avec elles, on retente sur le jeu texte seul
            # (meme selection, images remplacees par « [image] », exemples qui parlent d'image retires), sans recharger
            if not (a.data_repli and any(getattr(x, "images", None) for x in train)):
                raise
            echec = "%s : %s" % (type(e).__name__, str(e)[:400])
        if echec is not None:
            # hors du bloc except : la trace de l'exception y retenait les tenseurs du passage rate (session n° 1)
            log("G1 avec images en echec (%s) ; repli sur le texte seul : %s" % (echec, a.data_repli))
            for p_ in model.parameters():
                p_.grad = None
            gc.collect()
            cuda_empty()
            model.train()
            train = charge_donnees(a.data_repli, a.max_len, a.w_think, a.w_call, vocab, "entrainement (texte seul)")
            if a.eval_repli:
                evals = charge_donnees(a.eval_repli, a.max_len, a.w_think, a.w_call, vocab, "evaluation (texte seul)")
            res_g1 = portes_g1(model, train, a, dev)
    if res_g1 and a.ajuste_budget and not a.steps:
        # 26/10 : le nombre d'exemples qui tient dans le budget, au temps mesure par G1 (pas sur l'exemple le plus long,
        # temps a peu pres proportionnel a la longueur) ; les mieux ponderes d'abord, pour que le programme du taux
        # d'apprentissage aille a son terme au lieu d'etre coupe par le budget
        pl = res_g1["exemple_le_plus_long"]
        if isinstance(pl.get("s"), (int, float)) and pl["s"] > 0:
            par_jeton = pl["s"] / max(1, pl["jetons"])
            budget_s = 0.9 * a.time_budget_min * 60 * a.epochs ** -1
            evals_s = (len(evals) * 0.35 * sum(e.n for e in evals) / max(1, len(evals)) * par_jeton) * max(1, 4)
            n_max = 0
            cumul = 0.0
            # 28/10 : les modeles du monde de D1 v2 (uid « d1v2/ », regle E97 : ils entrent au second tour) passent en
            # tete ; leur poids moyen par jeton (~0,6 : longue reflexion a 0,5) est sous le seuil du budget (~1,3), ils
            # seraient tous ecartes avant d'etre appris. Leur poids d'apprentissage ne change pas.
            def ordre(e):
                return (not str(e.uid or "").startswith("d1v2/"), -float(e.wsum) / max(1, len(e.pos)))
            for e in sorted(train, key=ordre):
                cumul += e.n * par_jeton
                if cumul > max(60.0, budget_s - evals_s):
                    break
                n_max += 1
            if n_max < len(train):
                garde = set(id(e) for e in sorted(train, key=ordre)[:n_max])
                avant = len(train)
                train = [e for e in train if id(e) in garde]
                log("BUDGET : %.2f s par jeton mesure ; %d exemples sur %d tiennent dans %.0f min" % (par_jeton, len(train), avant, a.time_budget_min))
    S = entraine(model, train, evals, longs, a, dev, gen)
    sd = etat_lora(model)
    meta = {"targets": a.targets, "min_layer": a.min_layer, "pas": S["step"]}
    exporte_safetensors(sd, os.path.join(a.out, "lora_final.safetensors"), a.r, a.alpha, meta)
    chemin_best = os.path.join(a.out, "lora_meilleur.pt")
    sd_best = torch.load(chemin_best) if os.path.exists(chemin_best) else None
    if sd_best is not None:
        exporte_safetensors(sd_best, os.path.join(a.out, "lora_meilleur.safetensors"), a.r, a.alpha, meta)
    # --- LoRA retenue : celle que l'on fusionne et que la sonde decrit
    if a.retenir == "final" or not a.eval:
        retenue = "final"
        if a.retenir != "final":
            log("ATTENTION : pas de jeu d'evaluation (--eval) => aucune garantie que la LoRA finale ne soit pas pire que le modele de base")
    elif sd_best is not None:
        retenue = "meilleur"
        charge_etat_lora(model, sd_best)
    else:
        retenue = "aucune"
    if retenue == "aucune":
        log("AUCUNE LoRA RETENUE : aucune evaluation n'a battu le modele de base (marge --min_delta %g) sans faire deriver le texte "
            "generique. Rien a fusionner : le modele de base reste le meilleur choix." % a.min_delta)
    else:
        exporte_safetensors(sd_best if retenue == "meilleur" else sd, os.path.join(a.out, "lora_retenue.safetensors"), a.r, a.alpha,
                            dict(meta, retenue=retenue))
        log("LoRA retenue : %s -> %s" % (retenue, os.path.join(a.out, "lora_retenue.safetensors")))
        if a.probe_ids and os.path.exists(a.probe_ids):
            seqs = json.load(open(a.probe_ids))
            ecrit_probe(model, seqs, dev, os.path.join(a.out, "probe_hf.json"), a.probe_gain)
    if a.stats_experts:
        # avec la LoRA retenue chargee (le routage que verra le serveur), sur entrainement et evaluation melanges
        try:
            stats_experts(model, (train[::2] + evals)[: a.stats_experts], dev, os.path.join(a.out, "stats_experts.json"),
                          a.stats_experts)
        except Exception as e:
            log("stats_experts en echec : %s : %s" % (type(e).__name__, str(e)[:300]))
    json.dump(dict({k: v for k, v in S.items() if not k.startswith("_")}, retenue=retenue), open(os.path.join(a.out, "resume.json"), "w"), indent=1)
    v.fin.set()


def fenetres_generiques(ids, n, ctx, nmax):
    """Fenetres de n jetons ; les `ctx` premiers servent de contexte, le reste est cible (code 2)."""
    out = []
    for s_ in range(0, len(ids) - n + 1, n):
        out.append({"ids": ids[s_:s_ + n], "n_ctx": ctx, "w": 1.0, "game": "generique", "level": 0, "id": "g%d" % len(out)})
        if len(out) >= nmax:
            break
    return out


def commande_mkgeneric(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ids = tok(open(a.text, encoding="utf-8").read()).input_ids
    fen = fenetres_generiques(ids, a.len, a.ctx, a.n)
    with open(a.out, "w", encoding="utf-8") as f:
        for d in fen:
            f.write(json.dumps(d) + "\n")
    log("%d fenetres de %d jetons ecrites -> %s" % (len(fen), a.len, a.out))


def commande_export(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    exporte_safetensors(ck["lora"], a.out, a.r or ar.get("r", 16), a.alpha or ar.get("alpha", 32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")

    def commun(p):
        p.add_argument("--model", default=None, help="dossier du checkpoint (inutile avec --toy)")
        p.add_argument("--toy", action="store_true", help="modele jouet aleatoire sur CPU (tests de la mecanique)")
        p.add_argument("--backend", default="torch")
        p.add_argument("--targets", default="attn", choices=sorted(CIBLES))
        p.add_argument("--targets_regex", default=None)
        p.add_argument("--r", type=int, default=16)
        p.add_argument("--alpha", type=float, default=32)
        p.add_argument("--min_layer", type=int, default=0, help="LoRA seulement dans les couches >= N (24 = moitie haute)")
        p.add_argument("--ce_chunk", type=int, default=512)
        p.add_argument("--ref_indexer", action="store_true", help="indexeur de reference (boucle Python, TRES lent)")

    b = sp.add_parser("bench")
    commun(b)
    b.add_argument("--out", default="/kaggle/working/bench")
    b.add_argument("--sample", default=None, help="texte de Qwen (echantillon.txt)")
    b.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    b.add_argument("--repeat", type=int, default=2)
    b.add_argument("--min_layers", type=int, nargs="+", default=None, help="balaye plusieurs valeurs de min_layer dans la meme execution (ex. 0 24)")
    b.add_argument("--max_size_s", type=float, default=300, help="arrete le balayage si la taille suivante est projetee au-dela de N secondes")
    b.add_argument("--no_check_experts", action="store_true")
    b.add_argument("--no_compare_gdn", action="store_true")
    b.add_argument("--components", type=int, default=2048, help="longueur du passage avant chronometre par composant (0 = non)")
    b.add_argument("--compare_indexer", action="store_true")
    b.add_argument("--compare_len", type=int, default=768)
    b.add_argument("--overfit_steps", type=int, default=10)
    b.add_argument("--overfit_len", type=int, default=1536)
    b.add_argument("--overfit_lr", type=float, default=2e-3)

    t = sp.add_parser("train")
    commun(t)
    t.add_argument("--data", required=True)
    t.add_argument("--eval", default=None)
    t.add_argument("--data_repli", default=None, help="25/10 : jeu texte seul, pris si G1 echoue avec les images")
    t.add_argument("--eval_repli", default=None, help="25/10 : evaluation texte seul, avec --data_repli")
    t.add_argument("--eval_long", default=None)
    t.add_argument("--eval_generic", default=None, help="jsonl de textes generiques de Qwen (voir la commande mkgeneric) : garde-fou de derive")
    t.add_argument("--max_generic_rise", type=float, default=0.03, help="hausse relative tolerée de la NLL generique (0,03 = +3 %%) ; 2 depassements de suite => arret")
    t.add_argument("--retenir", choices=["meilleur", "final"], default="meilleur",
                   help="quelle LoRA ecrire dans lora_retenue.safetensors : la meilleure (defaut ; rien si aucune ne bat la base) ou la derniere")
    t.add_argument("--out", required=True)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.0)
    t.add_argument("--warmup", type=int, default=5)
    t.add_argument("--lr_min_ratio", type=float, default=0.1)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--steps", type=int, default=0, help="nombre de pas (remplace epochs)")
    t.add_argument("--max_len", type=int, default=12288)
    t.add_argument("--w_think", type=float, default=0.5)
    t.add_argument("--w_call", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no_resume", action="store_true")
    t.add_argument("--preflight", action="store_true", default=True)
    t.add_argument("--eval_every", type=int, default=20)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--min_delta", type=float, default=0.002)
    t.add_argument("--probe_len", type=int, default=2048)
    t.add_argument("--probe_ids", default=None, help="json : liste de listes d'ids pour les logprobs de reference (test a 3 voies)")
    t.add_argument("--probe_gain", type=float, default=1.0, help="gain de la LoRA dans la probe (4 = effet amplifie ; fusion_push merge --gain 4 ensuite)")
    t.add_argument("--save_minutes", type=float, default=10)
    t.add_argument("--time_budget_min", type=float, default=200)
    t.add_argument("--max_oom", type=int, default=3)
    t.add_argument("--stop_after", type=int, default=0, help="s'arrete proprement apres N pas de CETTE execution (0 = non)")
    t.add_argument("--ajuste_budget", type=int, default=1, help="26/10 : garder les exemples qui tiennent dans le budget, au temps mesure par G1")
    t.add_argument("--tranche_attn", type=int, default=1024, help="26/10 : attention texte par tranches de N requetes (0 = celle de transformers)")
    t.add_argument("--moe_rapide", type=int, default=1, help="26/10 : experts par blocs dequantifies + bmm (1) ou boucle d'origine (0)")
    t.add_argument("--moe_bloc", type=int, default=64, help="experts dequantifies ensemble")
    t.add_argument("--stats_experts", type=int, default=0, help="25/10 : apres l'entrainement, usage des experts sur N exemples (elagage)")
    t.add_argument("--portes", action="store_true", help="24/10 : controles G1 avant d'entrainer, dans la meme session (rouge => arret)")
    t.add_argument("--max_s_seq", type=float, default=25.0, help="G1 : secondes au plus pour un pas sur l'exemple le plus long")
    t.add_argument("--max_pic_gio", type=float, default=90.0, help="G1 : pic de memoire reservee au plus (Gio)")

    g = sp.add_parser("mkgeneric", help="fabrique le jeu de texte generique (garde-fou de derive) a partir d'un texte de Qwen")
    g.add_argument("--text", required=True)
    g.add_argument("--tokenizer", required=True, help="dossier du modele (tokenizer)")
    g.add_argument("--out", required=True)
    g.add_argument("--len", type=int, default=1024)
    g.add_argument("--ctx", type=int, default=128)
    g.add_argument("--n", type=int, default=40)

    e = sp.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--r", type=int, default=0)
    e.add_argument("--alpha", type=float, default=0)

    a = ap.parse_args()
    if a.cmd in ("bench", "train") and not a.toy and not a.model:
        ap.error("--model est obligatoire (sauf avec --toy)")
    {"selftest": commande_selftest, "bench": commande_bench, "train": commande_train, "export": commande_export,
     "mkgeneric": commande_mkgeneric}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        log("EXCEPTION NON GEREE :\n" + traceback.format_exc())
        raise
