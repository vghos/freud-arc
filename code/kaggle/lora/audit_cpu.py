#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_cpu.py : audit d'un checkpoint safetensors Qwen4Exp W4A16, SANS GPU et SANS torch (stdlib seule).

A lancer avant la sonde (quelques secondes, aucun quota GPU) :
    python audit_cpu.py /kaggle/input/.../intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1
    python audit_cpu.py --selftest

Il tranche, a partir des EN-TETES des fichiers .safetensors (les 8 premiers octets donnent la taille de l'en-tete JSON,
rien d'autre n'est lu) :
  - combien d'octets par categorie (experts 4 bits, BF16, table n-grammes, MTP, vision...) et par dtype ;
  - si la somme colle a model.safetensors.index.json (metadata.total_size) et a la taille des fichiers ;
  - quels modules portent une table n-grammes (a mettre sur "cpu" dans device_map) et combien de RAM elle demande ;
  - la forme exacte des tenseurs d'un expert (qweight/qzeros/scales) : bits, taille de groupe, K, N ;
  - le contenu de config.json utile (couches, experts, indexeur, PLE, quantization_config) ;
  - comment le chat template traite <think> (lignes qui contiennent "think") ;
  - la machine : RAM (meminfo ET cgroup), CPU, disques, GPU (nvidia-smi), versions des paquets.
Sortie : texte lisible + JSON (--out, defaut audit_cpu.json dans le dossier courant).
"""
import argparse
import collections
import glob
import importlib.metadata as md
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

GB = 1e9
GIB = 2 ** 30
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "U16": 2,
               "U32": 4, "U64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}

# (nom, regex) : la premiere qui correspond gagne
CATEGORIES = [
    ("table_ngrammes_PLE", r"\.ple\.ple_embedding\.ngram_embedding\."),
    ("mtp", r"(^|\.)mtp(\.|$)|\.mtp_"),
    ("vision", r"(^|\.)(visual|vision_tower|vision_model)(\.|$)"),
    ("experts_routes_qweight", r"\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.qweight$"),
    ("experts_routes_qzeros", r"\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.qzeros$"),
    ("experts_routes_scales", r"\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.scales$"),
    ("experts_routes_g_idx", r"\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.g_idx$"),
    ("experts_routes_autre", r"\.experts\.\d+\."),
    ("experts_fusionnes", r"\.mlp\.experts\.(gate_up_proj|down_proj)"),
    ("expert_partage_gate", r"\.shared_expert_gate\."),
    ("expert_partage", r"\.shared_expert\."),
    ("routeur", r"\.mlp\.gate\.weight$"),
    ("indexeur_QSA", r"\.self_attn\.indexer\."),
    ("attention_pleine", r"\.self_attn\."),
    ("attention_lineaire", r"\.linear_attn\."),
    ("hyper_connexions", r"hyper_connection"),
    ("ple_autres", r"\.ple\."),
    ("embed_tokens", r"embed_tokens"),
    ("lm_head", r"(^|\.)lm_head\."),
    ("normes", r"norm"),
]
CATEGORIES = [(n, re.compile(r)) for n, r in CATEGORIES]


def lire_entete(chemin):
    with open(chemin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 512 * 1024 * 1024:
            raise ValueError("taille d'en-tete absurde (%d) : %s n'est pas un safetensors ?" % (n, chemin))
        h = json.loads(f.read(n).decode("utf-8"))
    meta = h.pop("__metadata__", None) or {}
    return h, 8 + n, meta


def categorie(nom):
    for c, rx in CATEGORIES:
        if rx.search(nom):
            return c
    return "autre"


def ram_info():
    info = {}
    try:
        mem = {}
        for ligne in open("/proc/meminfo"):
            k, v = ligne.split(":")
            mem[k] = int(v.split()[0]) * 1024
        info["meminfo_total_gib"] = round(mem["MemTotal"] / GIB, 1)
        info["meminfo_disponible_gib"] = round(mem.get("MemAvailable", 0) / GIB, 1)
        info["meminfo_cache_gib"] = round(mem.get("Cached", 0) / GIB, 1)
        info["swap_total_gib"] = round(mem.get("SwapTotal", 0) / GIB, 1)
    except Exception as e:  # pragma: no cover
        info["meminfo_erreur"] = str(e)
    # dans un conteneur, c'est la limite du cgroup qui tue, pas meminfo
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            info["cgroup_limite_" + os.path.basename(p)] = v if v == "max" else round(int(v) / GIB, 1)
        except Exception:
            pass
    # RAM reellement utilisable = minimum de meminfo et des limites cgroup v2 / v1 (v1 sans limite : ~9e18 octets)
    cands = [info.get("meminfo_total_gib")] + [v for k, v in info.items() if k.startswith("cgroup_limite_")]
    cands = [c for c in cands if isinstance(c, (int, float)) and 0 < c < 1e6]
    if cands:
        info["ram_utilisable_gib"] = min(cands)
    return info


def machine():
    m = {"python": sys.version.split()[0], "cpu_os": os.cpu_count()}
    try:
        m["cpu_utilisables"] = len(os.sched_getaffinity(0))
    except Exception:
        pass
    m.update(ram_info())
    disques = {}
    for p in ("/kaggle/working", "/kaggle/input", "/tmp", "/dev/shm", os.getcwd()):
        if os.path.exists(p):
            try:
                u = shutil.disk_usage(p)
                disques[p] = {"total_gib": round(u.total / GIB, 1), "libre_gib": round(u.free / GIB, 1)}
            except Exception:
                pass
    m["disques"] = disques
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        m["nvidia_smi"] = (r.stdout or r.stderr).strip()
    except Exception as e:
        m["nvidia_smi"] = "indisponible : %s" % e
    paquets = {}
    for p in ("torch", "triton", "transformers", "auto-round", "auto_round", "peft", "fla-core", "flash-linear-attention",
              "safetensors", "huggingface-hub", "tokenizers", "accelerate", "kernels", "causal-conv1d", "flash-attn",
              "sglang", "sgl-kernel", "numpy", "py-cpuinfo", "einops", "psutil"):
        try:
            paquets[p] = md.version(p)
        except Exception:
            pass
    m["paquets"] = paquets
    return m


def trouve_modele(racine="/kaggle/input"):
    cands = []
    for p in glob.glob(os.path.join(racine, "**", "config.json"), recursive=True):
        d = os.path.dirname(p)
        if glob.glob(os.path.join(d, "*.safetensors")) and "drafter" not in d.lower():
            cands.append(d)
    return sorted(cands)


def lit_octets(chemin, debut, fin, max_octets=None):
    n = fin - debut
    if max_octets is not None:
        n = min(n, max_octets)
    with open(chemin, "rb") as f:
        f.seek(debut)
        return f.read(n)


def histo_nibbles(b):
    """Histogramme des 16 valeurs de 4 bits contenues dans des octets (mots int32 little-endian : l'ordre n'importe pas)."""
    h = [0] * 16
    for x in b:
        h[x & 15] += 1
        h[x >> 4] += 1
    return h


FORMATS_ZP = ("auto_round:auto_gptq", "auto_round:gptq", "auto")          # zeros stockes = zero reel - 1 (noyau qlinear_torch_zp)
FORMATS_BRUTS = ("auto_round", "auto_round:gptqmodel")                      # zeros stockes = zero reel (noyau qlinear_torch)


def convention_zeros(tenseurs, offsets, qcfg):
    """Lit quelques `qzeros` d'experts (quelques Ko) : valeur dominante des quartets. Symetrique 4 bits : zero reel = 8,
    donc 7 (0x77777777) si le format retranche 1 (auto_round:auto_gptq -> noyau torch_zp, qui rajoute 1), 8 (0x88888888) sinon.
    Verifie dans auto-round 0.15 : une erreur de convention donne ~20-27 % d'erreur relative PAR MATRICE (sonde n° 4 : perte enorme)."""
    cands = sorted(n for n in tenseurs if n.endswith(".qzeros") and ".experts." in n)
    if not cands:
        return {}
    pris = sorted({cands[0], cands[len(cands) // 2], cands[-1]})
    detail, doms = {}, []
    for nom in pris:
        f, a, b = offsets[nom]
        h = histo_nibbles(lit_octets(f, a, b, 1 << 16))
        tot = max(1, sum(h))
        dom = max(range(16), key=lambda i: h[i])
        detail[nom] = {"valeur_dominante": dom, "part": round(h[dom] / tot, 4)}
        doms.append((dom, h[dom] / tot))
    mode = doms[0][0] if len({d for d, _ in doms}) == 1 and all(p > 0.99 for _, p in doms) else None
    pf = (qcfg or {}).get("packing_format")
    attendu = 7 if (pf is None or pf in FORMATS_ZP) else (8 if pf in FORMATS_BRUTS else None)
    verdict = ("COHERENT" if mode == attendu else "INCOHERENT") if (mode is not None and attendu is not None) else "A LIRE (asymetrique, mixte ou format inconnu)"
    return {"packing_format": pf, "mode_quartets_qzeros": mode, "attendu_selon_packing_format": attendu, "verdict": verdict,
            "noyau_torch_attendu": ("auto_round:torch_zp (zeros + 1)" if attendu == 7 else "auto_round:torch (zeros bruts)" if attendu == 8 else None),
            "detail": detail}


def stats_echelles(tenseurs, offsets, nom_fin=".scales"):
    """Echelles fp16 d'un expert : finies, positives, ordre de grandeur."""
    cands = sorted(n for n in tenseurs if n.endswith(nom_fin) and ".experts." in n)
    if not cands:
        return {}
    f, a, b = offsets[cands[0]]
    raw = lit_octets(f, a, b, 1 << 16)
    n = len(raw) // 2
    v = struct.unpack("<%de" % n, raw[: 2 * n])
    fin = [x for x in v if math.isfinite(x)]
    fin.sort()
    return {"tenseur": cands[0], "n_lues": n, "non_finies": n - len(fin), "min": fin[0] if fin else None,
            "mediane": fin[len(fin) // 2] if fin else None, "max": fin[-1] if fin else None,
            "negatives": sum(1 for x in fin if x < 0)}


def audit(dossier):
    res = {"dossier": dossier}
    fichiers = sorted(glob.glob(os.path.join(dossier, "*.safetensors")))
    if not fichiers:
        raise SystemExit("aucun .safetensors dans %s" % dossier)
    tenseurs = {}  # nom -> (dtype, shape, octets, fichier)
    offsets = {}   # nom -> (chemin, debut absolu, fin absolue)
    taille_fichiers = 0
    taille_entetes = 0
    for f in fichiers:
        h, ent, _ = lire_entete(f)
        taille_fichiers += os.path.getsize(f)
        taille_entetes += ent
        for nom, d in h.items():
            b = d["data_offsets"][1] - d["data_offsets"][0]
            att = DTYPE_BYTES.get(d["dtype"])
            n = 1
            for s in d["shape"]:
                n *= s
            if att is not None and abs(n * att - b) > 1e-6 * max(b, 1):
                res.setdefault("incoherences_taille", []).append(nom)
            tenseurs[nom] = (d["dtype"], tuple(d["shape"]), b, os.path.basename(f))
            offsets[nom] = (f, ent + d["data_offsets"][0], ent + d["data_offsets"][1])
    res["n_fichiers"] = len(fichiers)
    res["n_tenseurs"] = len(tenseurs)
    somme = sum(v[2] for v in tenseurs.values())
    res["octets_tenseurs_go"] = round(somme / GB, 2)
    res["taille_fichiers_go"] = round(taille_fichiers / GB, 2)
    idx = os.path.join(dossier, "model.safetensors.index.json")
    if os.path.exists(idx):
        j = json.load(open(idx))
        ts = (j.get("metadata") or {}).get("total_size")
        res["index_total_size_go"] = round(ts / GB, 2) if ts else None
        wm = j.get("weight_map", {})
        res["index_n_cles"] = len(wm)
        manque = [k for k in wm if k not in tenseurs]
        en_trop = [k for k in tenseurs if k not in wm]
        res["index_cles_absentes_des_fichiers"] = manque[:10]
        res["fichiers_cles_absentes_de_index"] = en_trop[:10]
    # categories x dtype
    par_cat = collections.OrderedDict()
    for nom, (dt, sh, b, fic) in tenseurs.items():
        c = categorie(nom)
        e = par_cat.setdefault(c, {"n": 0, "octets": 0, "dtypes": collections.Counter()})
        e["n"] += 1
        e["octets"] += b
        e["dtypes"][dt] += b
    res["categories"] = {c: {"n_tenseurs": e["n"], "go": round(e["octets"] / GB, 3),
                             "dtypes_go": {k: round(v / GB, 3) for k, v in e["dtypes"].items()}}
                         for c, e in sorted(par_cat.items(), key=lambda kv: -kv[1]["octets"])}
    par_dt = collections.Counter()
    for dt, sh, b, fic in tenseurs.values():
        par_dt[dt] += b
    res["dtypes_go"] = {k: round(v / GB, 2) for k, v in par_dt.most_common()}
    # structure
    couches = set()
    types_couche = {}
    experts_par_couche = collections.defaultdict(set)
    for nom in tenseurs:
        m = re.search(r"\.layers\.(\d+)\.", nom)
        if m:
            l = int(m.group(1))
            couches.add(l)
            if ".linear_attn." in nom:
                types_couche[l] = "lineaire"
            elif ".self_attn." in nom:
                types_couche[l] = "pleine"
            m2 = re.search(r"\.experts\.(\d+)\.", nom)
            if m2:
                experts_par_couche[l].add(int(m2.group(1)))
    res["n_couches"] = (max(couches) + 1) if couches else 0
    res["couches_attention_pleine"] = sorted(l for l, t in types_couche.items() if t == "pleine")
    res["n_couches_lineaires"] = sum(1 for t in types_couche.values() if t == "lineaire")
    if experts_par_couche:
        res["experts_par_couche"] = sorted({len(v) for v in experts_par_couche.values()})
    # un expert type
    ex = {}
    for nom, (dt, sh, b, fic) in tenseurs.items():
        m = re.search(r"\.layers\.0\.mlp\.experts\.0\.(gate_proj|up_proj|down_proj)\.(\w+)$", nom)
        if m:
            ex[m.group(1) + "." + m.group(2)] = {"dtype": dt, "shape": list(sh)}
    res["expert_0_couche_0"] = ex
    for proj in ("gate_proj", "up_proj", "down_proj"):
        qw, sc, qz = (ex.get(proj + ".qweight"), ex.get(proj + ".scales"), ex.get(proj + ".qzeros"))
        if qw and sc and qz:
            kn, n = qw["shape"]
            gs_lignes = sc["shape"][0]
            # 4 bits : 8 valeurs par int32 ; K = 8 * kn
            k = kn * 8
            res["expert_" + proj] = {"K": k, "N": n, "groupes": gs_lignes, "taille_groupe": k // gs_lignes if gs_lignes else None,
                                     "qzeros_colonnes_x8": qz["shape"][1] * 8, "bits_si_4": 4,
                                     "coherent_4bits": qz["shape"][1] * 8 == n}
    # convention des zeros (decisif pour la sonde n° 4) et echelles
    qcfg_pre = None
    cfgp0 = os.path.join(dossier, "config.json")
    if os.path.exists(cfgp0):
        try:
            c0 = json.load(open(cfgp0))
            qcfg_pre = c0.get("quantization_config") or c0.get("text_config", {}).get("quantization_config")
        except Exception:
            pass
    res["convention_zeros"] = convention_zeros(tenseurs, offsets, qcfg_pre)
    res["echelles_experts"] = stats_echelles(tenseurs, offsets)
    # tables n-grammes : transformers 5.16 les ecrit en morceaux ...ngram_embedding.shard_N.weight (config.split_ngram_parts)
    agr = collections.OrderedDict()
    for nom, (dt, sh, b, fic) in tenseurs.items():
        m = re.match(r"^(.*\.ple\.ple_embedding\.ngram_embedding)(?:\.shard_(\d+))?\.weight$", nom)
        if m:
            e = agr.setdefault(m.group(1), {"octets": 0, "morceaux": 0, "lignes": 0, "dtype": dt, "dim": sh[-1] if sh else None,
                                            "fichiers": set()})
            e["octets"] += b
            e["morceaux"] += 1
            e["lignes"] += sh[0] if sh else 0
            e["fichiers"].add(fic)
    tables = [{"module": k, "dtype": e["dtype"], "morceaux": e["morceaux"], "lignes": e["lignes"], "dim": e["dim"],
               "go": round(e["octets"] / GB, 2), "n_fichiers": len(e["fichiers"])} for k, e in agr.items()]
    res["tables_ngrammes"] = tables
    mtp_go = res["categories"].get("mtp", {}).get("go", 0.0)
    ple_go = sum(t["go"] for t in tables)
    vis_go = res["categories"].get("vision", {}).get("go", 0.0)
    total_go = res["octets_tenseurs_go"]
    res["estimation_carte_go"] = round(total_go - ple_go - mtp_go, 1)
    res["estimation_ram_table_go_si_dtype_fichier"] = round(ple_go, 1)
    res["estimation_ram_table_go_si_cast_bf16"] = round(sum(
        (t["go"] * 2 / DTYPE_BYTES[t["dtype"]]) if t["dtype"] in DTYPE_BYTES else t["go"] for t in tables), 1)
    res["vision_go"] = vis_go
    # config
    cfgp = os.path.join(dossier, "config.json")
    if os.path.exists(cfgp):
        c = json.load(open(cfgp))
        t = c.get("text_config", c)
        garde = ["hidden_size", "num_hidden_layers", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                 "shared_expert_intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                 "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                 "hc_count", "hc_lowrank", "ple_layer_ids", "ple_embed_dim", "ngram_size", "heads_per_ngram",
                 "ngram_vocab_size_base", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget",
                 "indexer_compress_ratio", "vocab_size", "tie_word_embeddings", "max_position_embeddings",
                 "eos_token_id", "pad_token_id", "rope_parameters", "rope_scaling", "partial_rotary_factor",
                 "hidden_act", "norm_topk_prob", "rms_norm_eps", "output_gate_type"]
        res["config_texte"] = {k: t[k] for k in garde if k in t}
        lt = t.get("layer_types")
        if lt:
            res["config_layer_types"] = dict(collections.Counter(lt))
        res["config_architectures"] = c.get("architectures")
        res["config_dtype"] = c.get("dtype", c.get("torch_dtype"))
        res["quantization_config"] = c.get("quantization_config") or t.get("quantization_config")
    # chat template
    tpl = None
    jinja = os.path.join(dossier, "chat_template.jinja")
    if os.path.exists(jinja):
        tpl = open(jinja, encoding="utf-8").read()
        res["chat_template_source"] = "chat_template.jinja"
    else:
        tk = os.path.join(dossier, "tokenizer_config.json")
        if os.path.exists(tk):
            ct = json.load(open(tk, encoding="utf-8")).get("chat_template")
            if isinstance(ct, list):
                ct = "\n".join(x.get("template", "") for x in ct)
            tpl = ct
            res["chat_template_source"] = "tokenizer_config.json"
    if tpl:
        lignes = tpl.split("\n")
        res["chat_template_lignes_think"] = ["%d: %s" % (i + 1, l.strip()[:200]) for i, l in enumerate(lignes)
                                             if "think" in l.lower() or "reasoning" in l.lower()][:40]
        res["chat_template_indices"] = {
            "contient_<think>": "<think>" in tpl,
            "contient_reasoning_content": "reasoning_content" in tpl,
            "contient_last_query_index": "last_query_index" in tpl,
            "contient_split_</think>": "</think>" in tpl and "split" in tpl,
            "contient_enable_thinking": "enable_thinking" in tpl,
        }
    res["fichiers_utiles"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dossier, "*"))
                                    if not p.endswith(".safetensors"))[:40]
    return res


def imprime(res, mach):
    P = print
    P("=" * 100)
    P("AUDIT CPU de", res["dossier"])
    P("=" * 100)
    P("fichiers : %d ; tenseurs : %d" % (res["n_fichiers"], res["n_tenseurs"]))
    P("octets des tenseurs : %.2f Go ; taille des fichiers : %.2f Go ; index total_size : %s Go" %
      (res["octets_tenseurs_go"], res["taille_fichiers_go"], res.get("index_total_size_go")))
    if res.get("incoherences_taille"):
        P("ATTENTION : taille de tenseur incoherente avec forme x dtype :", res["incoherences_taille"][:5])
    if res.get("index_cles_absentes_des_fichiers") or res.get("fichiers_cles_absentes_de_index"):
        P("ATTENTION : index et fichiers different :", res.get("index_cles_absentes_des_fichiers"),
          res.get("fichiers_cles_absentes_de_index"))
    P("\nPar dtype (Go) :", res["dtypes_go"])
    P("\nPar categorie :")
    for c, e in res["categories"].items():
        P("  %-26s %5d tenseurs  %9.3f Go   %s" % (c, e["n_tenseurs"], e["go"], e["dtypes_go"]))
    P("\nStructure : %d couches ; %d lineaires ; attention pleine aux couches %s ; experts par couche %s" %
      (res["n_couches"], res["n_couches_lineaires"], res["couches_attention_pleine"], res.get("experts_par_couche")))
    P("Expert 0 de la couche 0 :", json.dumps(res["expert_0_couche_0"]))
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if "expert_" + proj in res:
            P("  %s : %s" % (proj, res["expert_" + proj]))
    cz = res.get("convention_zeros") or {}
    if cz:
        P("\nConvention des zeros 4 bits (qzeros d'experts) : quartet dominant %s ; packing_format du config %r ; attendu %s -> %s" %
          (cz.get("mode_quartets_qzeros"), cz.get("packing_format"), cz.get("attendu_selon_packing_format"), cz.get("verdict")))
        P("  noyau torch d'auto-round attendu :", cz.get("noyau_torch_attendu"), "; detail :", json.dumps(cz.get("detail")))
    if res.get("echelles_experts"):
        P("  echelles fp16 d'un expert :", json.dumps(res["echelles_experts"]))
    P("\nTables n-grammes (a mettre sur 'cpu' dans device_map) :")
    for t in res["tables_ngrammes"]:
        P("  ", t)
    P("\nEstimations :")
    P("  poids sur la carte (total - table - MTP) : %.1f Go (vision comprise : %.1f Go)" %
      (res["estimation_carte_go"], res["vision_go"]))
    P("  RAM pour la table : %.1f Go (dtype du fichier) ; %.1f Go si transformers la convertit en BF16" %
      (res["estimation_ram_table_go_si_dtype_fichier"], res["estimation_ram_table_go_si_cast_bf16"]))
    if "config_texte" in res:
        P("\nconfig.json (texte) :", json.dumps(res["config_texte"], ensure_ascii=False))
        P("types de couches :", res.get("config_layer_types"), "; architectures :", res.get("config_architectures"),
          "; dtype :", res.get("config_dtype"))
        P("quantization_config :", json.dumps(res.get("quantization_config"), ensure_ascii=False)[:1500])
    if "chat_template_indices" in res:
        P("\nchat template (%s) : %s" % (res["chat_template_source"], res["chat_template_indices"]))
        for l in res["chat_template_lignes_think"]:
            P("   ", l)
    P("\nFichiers du dossier :", res["fichiers_utiles"])
    P("\nMachine :")
    for k, v in mach.items():
        P("  %s : %s" % (k, v))
    P("")
    # verdicts simples
    P("VERDICTS A LIRE :")
    ecart = abs(res["octets_tenseurs_go"] - (res.get("index_total_size_go") or res["octets_tenseurs_go"]))
    P("  - somme des tenseurs = total_size de l'index (ecart %.2f Go) : %s" % (ecart, "OUI" if ecart < 0.5 else "NON"))
    P("  - table n-grammes presente : %s ; poids sur la carte estimes : %.1f Go (il restera %.1f Go sur 96 Go moins ~1,5 Go de contexte CUDA)" %
      ("OUI" if res["tables_ngrammes"] else "NON", res["estimation_carte_go"], 96 * 1.0 - 1.5 - res["estimation_carte_go"]))
    if cz:
        P("  - convention des zeros des experts coherente avec le packing_format : %s" % cz.get("verdict"))
    ram = mach.get("ram_utilisable_gib")
    P("  - RAM utilisable (cgroup ou meminfo) : %s Gio ; la table demande %.0f Go : %s" %
      (ram, res["estimation_ram_table_go_si_cast_bf16"],
       "A VERIFIER (RAM insuffisante ?)" if isinstance(ram, (int, float)) and ram < res["estimation_ram_table_go_si_cast_bf16"] * 1.1 else "ok"))


# --------------------------------------------------------------------------------------------------------------------
def _ecrit_safetensors(chemin, tenseurs, remplir=None):
    """Ecrit un safetensors (zeros) a la main : tenseurs = {nom: (dtype, shape)} ; remplir = {suffixe: motif d'octets repete}."""
    ent, off = {}, 0
    for nom, (dt, sh) in tenseurs.items():
        n = 1
        for s in sh:
            n *= s
        b = n * DTYPE_BYTES[dt]
        ent[nom] = {"dtype": dt, "shape": list(sh), "data_offsets": [off, off + b]}
        off += b
    h = json.dumps(ent).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(chemin, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.truncate(8 + len(h) + off)
        for nom, d in ent.items():
            for suf, motif in (remplir or {}).items():
                if nom.endswith(suf):
                    n = d["data_offsets"][1] - d["data_offsets"][0]
                    f.seek(8 + len(h) + d["data_offsets"][0])
                    f.write((motif * (n // len(motif) + 1))[:n])
    return 8 + len(h) + off


def selftest():
    d = tempfile.mkdtemp(prefix="audit_selftest_")
    K, N, E, gs = 256, 128, 4, 128
    t0, t1 = {}, {}
    for l in range(4):
        p = "model.language_model.layers.%d." % l
        dst = t0 if l < 2 else t1
        if l % 4 == 3:
            for x in ("q_proj", "k_proj", "v_proj", "o_proj"):
                dst[p + "self_attn." + x + ".weight"] = ("BF16", (64, 64))
            dst[p + "self_attn.indexer.index_qk_proj.weight"] = ("BF16", (48, 64))
        else:
            for x in ("in_proj_qkv", "in_proj_z", "out_proj"):
                dst[p + "linear_attn." + x + ".weight"] = ("BF16", (64, 64))
        for e in range(E):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                dst[p + "mlp.experts.%d.%s.qweight" % (e, proj)] = ("I32", (K // 8, N))
                dst[p + "mlp.experts.%d.%s.qzeros" % (e, proj)] = ("I32", (K // gs, N // 8))
                dst[p + "mlp.experts.%d.%s.scales" % (e, proj)] = ("F16", (K // gs, N))
        dst[p + "mlp.gate.weight"] = ("BF16", (E, 64))
        dst[p + "mlp.shared_expert.gate_proj.weight"] = ("BF16", (32, 64))
        dst[p + "input_layernorm.weight"] = ("BF16", (64,))
        dst[p + "attn_hyper_connection.hc_norm.weight"] = ("BF16", (256,))
    t0["model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ("BF16", (500, 8))
    t0["model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight"] = ("BF16", (500, 8))
    t0["model.language_model.embed_tokens.weight"] = ("BF16", (300, 64))
    t1["lm_head.weight"] = ("BF16", (300, 64))
    t1["mtp.layers.0.proj.weight"] = ("BF16", (64, 64))
    t1["model.visual.blocks.0.attn.qkv.weight"] = ("BF16", (96, 32))
    remplir = {".qzeros": b"\x77\x77\x77\x77", ".scales": b"\x1e\x21"}   # zeros 7 (convention zp), echelles ~0,01
    s0 = _ecrit_safetensors(os.path.join(d, "model-00001-of-00002.safetensors"), t0, remplir)
    s1 = _ecrit_safetensors(os.path.join(d, "model-00002-of-00002.safetensors"), t1, remplir)
    wm = {k: "model-00001-of-00002.safetensors" for k in t0}
    wm.update({k: "model-00002-of-00002.safetensors" for k in t1})
    json.dump({"metadata": {"total_size": s0 + s1 - 16 - 0}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump({"architectures": ["Qwen4ExpForConditionalGeneration"],
               "text_config": {"hidden_size": 64, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                               "num_experts": E},
               "quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": gs, "sym": True,
                                       "packing_format": "auto_round:auto_gptq"}}, open(os.path.join(d, "config.json"), "w"))
    open(os.path.join(d, "chat_template.jinja"), "w").write(
        "{%- if enable_thinking %}<think>\n{%- endif %}\n{{ message.reasoning_content }}\n{%- set last_query_index = 3 %}\n")
    res = audit(d)
    imprime(res, machine())
    assert res["n_tenseurs"] == len(t0) + len(t1), res["n_tenseurs"]
    assert res["tables_ngrammes"][0]["module"] == "model.language_model.layers.2.ple.ple_embedding.ngram_embedding"
    assert res["tables_ngrammes"][0]["morceaux"] == 2 and res["tables_ngrammes"][0]["lignes"] == 1000
    assert res["categories"]["mtp"]["n_tenseurs"] == 1 and res["categories"]["vision"]["n_tenseurs"] == 1
    assert res["expert_gate_proj"]["taille_groupe"] == gs and res["expert_gate_proj"]["coherent_4bits"]
    assert res["couches_attention_pleine"] == [3] and res["n_couches"] == 4 and res["experts_par_couche"] == [E]
    assert res["chat_template_indices"]["contient_last_query_index"]
    assert res["convention_zeros"]["mode_quartets_qzeros"] == 7 and res["convention_zeros"]["verdict"] == "COHERENT", res["convention_zeros"]
    assert res["echelles_experts"]["non_finies"] == 0 and 0.009 < res["echelles_experts"]["mediane"] < 0.011, res["echelles_experts"]
    assert abs(res["octets_tenseurs_go"] * GB - sum(v for v in [s0 - 8 - 0, s1 - 8]) ) < 1e9  # ordre de grandeur
    shutil.rmtree(d)
    print("\nSELFTEST audit_cpu : OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dossier", nargs="?", help="dossier du modele (defaut : cherche sous /kaggle/input)")
    ap.add_argument("--out", default="audit_cpu.json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    dossier = a.dossier
    if not dossier:
        c = trouve_modele()
        print("modeles candidats :", c)
        if not c:
            raise SystemExit("aucun modele trouve ; passez le dossier en argument")
        dossier = c[0]
    res = audit(dossier)
    mach = machine()
    imprime(res, mach)
    res["machine"] = mach
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\necrit :", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
