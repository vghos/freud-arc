# -*- coding: utf-8 -*-
"""F7 : F5 (poids d'Intel) + cache KV NVFP4 pour QSA + 16 places et 18 parties actives (29-30/10/2026).

30/10 : F6 (F5 + ThinkingCap) = 16,62 contre 24,09 pour F5 ; selon la regle ecrite avant (E110 : F6 <= F5 - 3),
ThinkingCap est abandonne. F7 garde donc les poids d'Intel de F5 ; --thinkingcap regenere l'ancienne variante.

POURQUOI (E111, synthese du n° 16). Mesure sur nos journaux (meme modele, meme moteur, MTP, KV FP8) : debit total
~800 jetons/s a 10 requetes simultanees, ~1 010 a 16 (+26 %) ; c'est la memoire KV qui bloque. De 50 min a 2 h sur les
memes jeux, x2,39 jetons donnent x3,03 de score : chaque jeton gagne rapporte. Le NVFP4 coute ~1,7 fois moins par jeton.

LA VOIE : la surcouche publique de Lesilva pour Pennyroyal 2.5.3 (kaggle/kv4/lesilva_253, Apache-2.0), en production sur
notre moteur : decodage 0,989, acceptation MTP 2,297 -> 2,315, NLL sans difference mesurable (8-128 k), 1,5 M jetons.
Les trois correctifs s'appliquent a blanc sur notre roue exacte. Notre correctif (kaggle/kv4/correctif_kv4_qsa.py) ne
sert plus que de comparaison : il ignorait le module FlashInfer construit avant QSA.

  F7 = F5 octet pour octet (version soumise), poids d'Intel compris
       + Lesilva 0001-0003 appliques au moteur juste apres son installation (verifies a blanc, puis appliques ensemble) ;
         s'ils echouent : repli FP8 et 10 parties
       + si appliques : --kv-cache-dtype nvfp4 (drafter en FP8), --max-total-tokens 1 600 000 (obligatoire : le
         planificateur de serie reserve encore un espace de travail FP8), 16 requetes, graphes CUDA 12/14/16, Mamba
         extra_buffer_lazy et 72 etats, SGLANG_QSA_NVFP4_KV=1, SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=true,
         ARC3_MAX_ACTIVE_STREAMS=18 (surreservation : ~11 % de places vides mesurees)
       + PAS d'echelle d'effort (Sonnet, n° 17 : elle reecrirait le prompt systeme, donc tout le cache)
       + fraction memoire 0,97 si le NVFP4 est actif (30/10) : le moteur plafonne le cache a sa valeur profilee, sans le dire
         ailleurs que dans le journal, et ne le reduit jamais apres la capture des graphes ; la sonde sur Intel a donne
         1 516 928 jetons et 5,20 Go libres (10 places, 60 etats Mamba, fraction 0,96). Avec 72 etats (+0,67 Go), le plafond
         tomberait a ~1,43 M, trop juste pour 16 requetes en cours (~1,2 a 1,4 M), et la sauvegarde de 8 min ne le verrait
         pas. A 0,97 : ~1,55 M jetons, ~3,6 Go libres. Mesure : controles de la sauvegarde.
  La sauvegarde joue 18 jeux de front 8 min : capture des graphes, decodage NVFP4, 16 places, memoire KV, Mamba.

    python kaggle/franzen_f7/genere.py                 (poids d'Intel)
    python kaggle/franzen_f7/genere.py --thinkingcap   (ancienne variante, abandonnee le 30/10)
"""
import argparse
import ast
import copy
import importlib.util
import json
import os

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCE = os.path.join(RACINE, "kaggle", "franzen_f5", "notebook")
SORTIE = os.path.join(RACINE, "kaggle", "franzen_f7", "notebook")
SLUG = "freud-arc-franzen-f7"
CORRECTIF = os.path.join(RACINE, "kaggle", "kv4", "correctif_kv4_qsa.py")
LESILVA = os.path.join(RACINE, "kaggle", "kv4", "lesilva_253")
PATCHS_LESILVA = ["0001-qsa-nvfp4-kv.patch", "0002-optional-mamba-pingpong-fix.patch", "0003-optional-recoverssm-budget.patch"]
SAUVEGARDE_EXCLUS = ['bp35', 'dc22', 'g50t', 'lf52', 'm0r0', 'sk48', 'tn36']
JETONS_KV4 = 1600000          # Sonnet (n° 17) : 18 jeux x 87 k = 1,57 M ; sonde Colab : 7,17 Go libres a 1,3 M, 0,74 Gio par 0,1 M

MODELE_BASE = "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround"
MODELE_TC = "lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround"


def _module(nom, chemin):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F2 = _module("f2", os.path.join(RACINE, "kaggle", "franzen_f2", "genere.py"))
F6 = _module("f6", os.path.join(RACINE, "kaggle", "franzen_f6", "genere.py"))

APPLICATION = '''
# ---- FREUD-ARC F7 : cache KV NVFP4 pour QSA (surcouche de Lesilva, E111) ; repli FP8 et 10 parties si elle echoue ----
FREUD_KV4 = False
try:
    _sp = sorted(p for p in Path(VENV).glob("lib/python*/site-packages") if (p / "sglang").is_dir())
    if len(_sp) != 1:
        raise RuntimeError("site-packages avec sglang introuvable : %r" % (_sp,))
    for _m in freud_kv4_applique(str(_sp[0])):
        print("FREUD-ARC KV4 :", _m, flush=True)
    FREUD_KV4 = True
except Exception as _e:
    print("FREUD-ARC KV4 : surcouche NON appliquee, repli FP8 et 10 parties :", repr(_e), flush=True)
if FREUD_KV4:
    # fraction 0,97 (F5 : 0,96) : a 0,96, les 12 etats Mamba de plus ramenent le plafond du moteur a ~1,43 M jetons
    CFG.update(KVDTYPE="nvfp4", MAXREQ=16, CUDAGRAPH_MAXBS=16, MAMBA_CACHE=72, MAMBA_RADIX="extra_buffer_lazy", MEMFRAC=0.97)
    os.environ["ARC3_MAX_ACTIVE_STREAMS"] = "18"   # surreservation : 18 parties actives pour 16 places
else:
    os.environ["ARC3_MAX_ACTIVE_STREAMS"] = "10"
if FREUD_KV4 and FREUD_REAP_K and freud_reap_applique():
    # FREUD-ARC E125 : moins d'experts, donc plus de cache, donc plus de places. Tout echec garde 512 experts et 16 places.
    CFG.update(MAXREQ=FREUD_REAP_PLACES, CUDAGRAPH_MAXBS=FREUD_REAP_PLACES, MAMBA_CACHE=FREUD_REAP_MAMBA)
    os.environ["ARC3_MAX_ACTIVE_STREAMS"] = str(FREUD_REAP_ACTIVES)
    env["FREUD_REAP_MANIFESTE"] = os.environ["FREUD_REAP_MANIFESTE"]   # env a ete copie plus haut : le serveur ne voit que lui (Sonnet, n° 19)
    FREUD_REAP_ACTIF = True
# FREUD-ARC (Sonnet, n° 17) : PAS d'echelle d'effort : changer reasoning_effort reecrit le prompt systeme (gabarit Qwen),
# donc tout le prefixe en cache (~11 s de GPU par changement, deux par reponse coupee)
print("FREUD-ARC KV4 :", CFG["KVDTYPE"], "| requetes", CFG["MAXREQ"], "| etats Mamba", CFG["MAMBA_CACHE"],
      CFG["MAMBA_RADIX"], "| parties actives", os.environ["ARC3_MAX_ACTIVE_STREAMS"], "| experts", FREUD_REAP_K if FREUD_REAP_ACTIF else 512, flush=True)
# ---- FREUD-ARC E124 : copie parallele de la table PLE au chargement (Leszek Gra, fil 754206). safetensors rend un mmap paresseux :
# 102 Go de defauts de page venus d'un seul fil. Memes octets, chargement ~4 fois plus court. Bloc introuvable : copie d'origine. ----
try:
    _ple = Path(VENV).glob("lib/python*/site-packages/sglang/srt/models/qwen4_exp.py").__next__()
    _ple_t = _ple.read_text()
    if _ple_t.count(FREUD_PLE_VIEUX) == 1:
        _ple.write_text(_ple_t.replace(FREUD_PLE_VIEUX, FREUD_PLE_NEUF))
        print("FREUD-ARC PLE : copie parallele appliquee", flush=True)
    else:
        print("FREUD-ARC PLE : bloc introuvable (%d), copie d'origine" % _ple_t.count(FREUD_PLE_VIEUX), flush=True)
except Exception as _e:
    print("FREUD-ARC PLE : non appliquee, copie d'origine :", repr(_e), flush=True)

'''

# le corps de copy_ple_rows_to_tp_embedding dans srt/models/qwen4_exp.py, avant et apres (Leszek Gra, fil 754206, E124)
PLE_VIEUX = '''                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )
'''
PLE_NEUF = '''                _dst = emb.weight.data[local_start : local_start + n_rows]
                _src = loaded_weight[src_start : src_start + n_rows]
                if (
                    n_rows >= 65536
                    and _dst.device.type == "cpu"
                    and _src.device.type == "cpu"
                    and _src.dtype == _dst.dtype
                ):
                    # FREUD-ARC E124 : memcpy sur des pages mmap, sans conversion : les defauts de page se recouvrent
                    from concurrent.futures import ThreadPoolExecutor

                    _pas = (n_rows + 15) // 16
                    _morceaux = [(i, min(i + _pas, n_rows)) for i in range(0, n_rows, _pas)]

                    def _copie(m):
                        _dst[m[0] : m[1]].copy_(_src[m[0] : m[1]])

                    with ThreadPoolExecutor(max_workers=len(_morceaux)) as _ex:
                        list(_ex.map(_copie, _morceaux))
                else:
                    _dst.copy_(_src.to(device=emb.weight.device, dtype=emb.weight.dtype))
'''

ECHEANCE_VIEILLE = "        bm.solver.max_runtime_s_per_game = 532*60\n"
ECHEANCE_NEUVE = '''        bm.solver.max_runtime_s_per_game = 532*60
        # FREUD-ARC F7 : la plateforme lance le notebook ~40 min apres le conteneur et ce temps compte dans les 9 h
        # (Tufa, fil 753843 : sonde /proc/uptime, runs de 9 h et non 9 h 40). L'echeance de Franzen (532 min apres le
        # debut des parties) tomberait apres la coupure et sa phase de fin (dernier cinquieme) serait tronquee : on la
        # recale sur le temps reellement restant (garde-fou : un uptime invraisemblable laisse l'echeance de Franzen).
        try:
            _up = float(open('/proc/uptime').read().split()[0])
        except Exception:
            _up = 0.0
        if 300 < _up < 7200:
            bm.solver.max_runtime_s_per_game = max(6 * 3600, min(532 * 60, 32400 - _up - 6 * 60))
        _msg = 'FREUD-ARC : conteneur demarre depuis %.0f s ; echeance par partie %.0f min' % (
            _up, bm.solver.max_runtime_s_per_game / 60)
        print(_msg, flush=True)
'''

LANCEMENT = '''if FREUD_KV4:   # FREUD-ARC F7 : obligatoire avec la surcouche (le planificateur de serie reserve un espace FP8)
    args += ["--max-total-tokens", str(FREUD_REAP_JETONS) if FREUD_REAP_ACTIF else "@JETONS@"]
if FREUD_REAP_ACTIF:   # FREUD-ARC E125 : K experts pour le modele principal, le drafter garde les siens
    assert os.path.isfile(env.get("FREUD_REAP_MANIFESTE", "")), "manifeste REAP absent de l'environnement du serveur"
    args += ["--json-model-override-args", json.dumps({"text_config": {"num_experts": FREUD_REAP_K}}),
             "--speculative-draft-model-override-args", "{}"]
# ---- launch detached and wait for health ----
'''

CELLULE_LESILVA = r'''# FREUD-ARC F7 : surcouche NVFP4 de Lesilva pour Pennyroyal 2.5.3 (github.com/Lesilva/qwen38-flashnext-nvfp4-kv,
# patches/pennyroyal-2.5.3, Apache-2.0 ; copie : kaggle/kv4/lesilva_253). Appliquee dans la cellule suivante, au paquet
# sglang installe : les trois correctifs sont d'abord verifies a blanc, puis appliques ensemble (rien de partiel).
import hashlib as _hl, shutil as _sh, subprocess as _subp, tempfile as _tf
FREUD_KV4_PATCHS = @PATCHS@
FREUD_KV4_EMPREINTES = @EMPREINTES@


def freud_kv4_applique(site_packages):
    """Applique 0001-0003 sous site_packages (qui contient sglang/). Leve une exception si l'un echoue a blanc."""
    d = _tf.mkdtemp(prefix="freud_kv4_")
    chemins = []
    for nom, texte in FREUD_KV4_PATCHS:
        if _hl.sha256(texte.encode("utf-8")).hexdigest() != FREUD_KV4_EMPREINTES[nom]:
            raise RuntimeError("empreinte inattendue pour " + nom)
        p = d + "/" + nom
        open(p, "w", encoding="utf-8", newline="\n").write(texte)
        chemins.append(p)
    outil = _sh.which("patch")
    def lance(p, essai):
        if outil:
            cmd = [outil, "-p2", "--forward", "--batch"] + (["--dry-run"] if essai else []) + ["-i", p]
        else:
            cmd = ["git", "apply", "-p2"] + (["--check"] if essai else []) + [p]
        r = _subp.run(cmd, cwd=site_packages, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("%s %s : %s" % ("essai" if essai else "application", p, (r.stdout + r.stderr)[-800:]))
        return (r.stdout + r.stderr).strip()
    for p in chemins:
        lance(p, True)
    return ["%s applique (%s)" % (p.rsplit("/", 1)[-1], "patch" if outil else "git apply") for p in chemins if lance(p, False) is not None]
'''


CELLULE_REAP = r"""
# FREUD-ARC E125 : elagage REAP au chargement (saillance de sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit). Applique au paquet installe,
# jamais partiellement ; un echec laisse 512 experts et 16 places.
FREUD_REAP_K, FREUD_REAP_PLACES, FREUD_REAP_JETONS, FREUD_REAP_MAMBA, FREUD_REAP_ACTIVES = @K@, @PLACES@, @JETONS@, @MAMBA@, @ACTIVES@
FREUD_REAP_ACTIF = False
FREUD_REAP_ORDRE, FREUD_REAP_VIEUX, FREUD_REAP_NEUF, FREUD_REAP_FONCTION = @ORDRE@, @VIEUX@, @NEUF@, @FONCTION@
FREUD_REAP_COUCHE_VIEUX, FREUD_REAP_COUCHE_NEUF = @COUCHE_VIEUX@, @COUCHE_NEUF@


def freud_reap_applique():
    try:
        moteur = next(Path(VENV).glob("lib/python*/site-packages/sglang/srt/models/qwen4_exp.py"))
        couche = next(Path(VENV).glob("lib/python*/site-packages/sglang/srt/layers/moe/fused_moe_triton/layer.py"))
        t, c = moteur.read_text(), couche.read_text()
        if t.count(FREUD_REAP_VIEUX) != 1 or c.count(FREUD_REAP_COUCHE_VIEUX) != 1:
            raise RuntimeError("chargeurs introuvables (%d, %d)" % (t.count(FREUD_REAP_VIEUX), c.count(FREUD_REAP_COUCHE_VIEUX)))
        chemin = "/kaggle/working/reap_ordre.json"
        open(chemin, "w", encoding="utf-8").write(FREUD_REAP_ORDRE)
        moteur.write_text(t.replace(FREUD_REAP_VIEUX, FREUD_REAP_NEUF) + FREUD_REAP_FONCTION)
        couche.write_text(c.replace(FREUD_REAP_COUCHE_VIEUX, FREUD_REAP_COUCHE_NEUF))
        os.environ["FREUD_REAP_MANIFESTE"] = chemin
        print("FREUD-ARC REAP : filtre applique,", FREUD_REAP_K, "experts,", FREUD_REAP_PLACES, "places", flush=True)
        return True
    except Exception as e:
        print("FREUD-ARC REAP : NON applique, 512 experts et 16 places :", repr(e), flush=True)
        return False
"""


def cellule_reap(reap):
    """L'elagage dans le notebook (kaggle/franzen_f7/reap.py, E125) ; sans reap, FREUD_REAP_K = 0 et rien ne bouge."""
    R = _module("reap", os.path.join(os.path.dirname(os.path.abspath(__file__)), "reap.py"))
    r = reap or dict(k=0, places=16, jetons=JETONS_KV4, mamba=72, actives=18)
    ordre = R.manifeste(r["k"]) if r["k"] else {}
    return (CELLULE_REAP.replace("@ORDRE@", repr(json.dumps(ordre, separators=(",", ":")))).replace("@VIEUX@", repr(R.BOUCLE_VIEUX))
            .replace("@NEUF@", repr(R.BOUCLE_NEUF)).replace("@FONCTION@", repr(R.FONCTION)).replace("@K@", str(r["k"]))
            .replace("@COUCHE_VIEUX@", repr(R.COUCHE_VIEUX)).replace("@COUCHE_NEUF@", repr(R.COUCHE_NEUF))
            .replace("@PLACES@", str(r["places"])).replace("@JETONS@", str(r["jetons"])).replace("@MAMBA@", str(r["mamba"]))
            .replace("@ACTIVES@", str(r["actives"])))


def cellule_lesilva(reap=None):
    """reap : dict(k, places, jetons, mamba, actives), ou None : le filtre reste dans le notebook sans s'activer."""
    import hashlib
    patchs, empreintes = [], {}
    for nom in PATCHS_LESILVA:
        t = open(os.path.join(LESILVA, nom), encoding="utf-8").read()
        patchs.append((nom, t))
        empreintes[nom] = hashlib.sha256(t.encode("utf-8")).hexdigest()
    return (CELLULE_LESILVA.replace("@PATCHS@", repr(patchs)).replace("@EMPREINTES@", repr(empreintes))
            + "\nFREUD_PLE_VIEUX = %r\nFREUD_PLE_NEUF = %r\n" % (PLE_VIEUX, PLE_NEUF) + cellule_reap(reap))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinkingcap", action="store_true", help="poids ThinkingCap (abandonnes le 30/10, E110)")
    ap.add_argument("--reap", type=int, default=0, help="E125 : experts gardes par couche (0 : pas d'elagage)")
    ap.add_argument("--places", type=int, default=16)
    ap.add_argument("--jetons", type=int, default=JETONS_KV4)
    ap.add_argument("--mamba", type=int, default=72)
    ap.add_argument("--actives", type=int, default=18)
    ap.add_argument("--memoire", type=float, default=3.5, help="Go libres attendus apres la capture des graphes")
    ap.add_argument("--strategie", default="extra_buffer_lazy", help="E129 : extra_buffer rend le cache de prefixe de F5 (94 %% contre 60 %%)")
    ap.add_argument("--sans-saut", action="store_true", help="E130 : sans SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK, comme F5 ; 5 etats Mamba par place")
    ap.add_argument("--mem-niveaux", action="store_true", help="E134 : memoire des niveaux de lalalia9 dans le notebook d'envoi lui-meme")
    ap.add_argument("--variante", default="", help="ecrit a part (notebook_<nom>, freud-arc-franzen-f7-<nom>) : la F7 poussee ne bouge pas")
    a = ap.parse_args()
    sortie = SORTIE + "_" + a.variante if a.variante else SORTIE
    slug = SLUG + "-" + a.variante if a.variante else SLUG
    tc = a.thinkingcap
    reap = dict(k=a.reap, places=a.places, jetons=a.jetons, mamba=a.mamba, actives=a.actives) if a.reap else None
    nb = json.load(open(os.path.join(SOURCE, "freud-arc-franzen-f5.ipynb"), encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])
    assert len(cells) == 31, len(cells)

    entete = ("# FREUD-ARC F7 : F5 + cache KV NVFP4 pour QSA + 16 places, 18 parties actives\n\n"
              "**F5** avec : (1) %s ; (2) le cache KV en **NVFP4** par la surcouche "
              "publique de **Lesilva** pour Pennyroyal 2.5.3 (Apache-2.0 ; décodage 0,989, acceptation MTP inchangée, "
              "NLL sans différence mesurable chez lui) ; (3) la mémoire libérée sert **16 requêtes simultanées** au lieu "
              "de 10 (débit mesuré +26 %%), avec **18 parties actives** pour remplir les places vides ; (4) l'échéance recalée "
              "sur le temps réellement restant. Si la surcouche ne s'applique pas, le notebook reste en FP8 "
              "et à 10 parties.\n\n"
              "La sauvegarde joue 18 jeux de front pendant 8 min. La réexécution du concours est celle de F5 avec ces changements.\n\n"
              "---\n\n" % ("les poids ThinkingCap (comme F6)" if tc else
                           "les **poids d'Intel de F5** (ThinkingCap abandonné : F6 = 16,62 contre 24,09)"))
    t0 = F2.source(cells[0])
    assert t0.startswith("# FREUD-ARC F5"), t0[:40]
    cells[0] = F2.cellule_md(entete + t0)

    t4 = F2.source(cells[4])
    if tc:
        t4 = F2.remplace_une_fois(
            t4, "MODEL_DIR         = '/kaggle/input/models/%s/transformers/default/1'\n" % MODELE_BASE,
            "MODEL_DIR         = '/kaggle/input/models/%s/transformers/default/1'   # FREUD-ARC : ThinkingCap\n" % MODELE_TC,
            "MODEL_DIR")
    t4 = F2.remplace_une_fois(t4, "    'ARC3_MAX_ACTIVE_STREAMS': 10,\n",
                              "    'ARC3_MAX_ACTIVE_STREAMS': 10,   # FREUD-ARC F7 : 16 si le cache NVFP4 est actif\n",
                              "parties de front")
    cells[4] = F2.cellule_code(t4)

    t14 = F2.source(cells[14])
    t14 = F2.remplace_une_fois(t14, "# ---- validate target and create the read-only draft's SGLang view ----\n",
                               APPLICATION + "# ---- validate target and create the read-only draft's SGLang view ----\n",
                               "application du correctif")
    t14 = F2.remplace_une_fois(t14, '        "--speculative-draft-kv-cache-dtype", CFG["KVDTYPE"],',
                               '        "--speculative-draft-kv-cache-dtype", "fp8_e4m3",  # FREUD-ARC : le drafter reste en FP8',
                               "cache du drafter")
    t14 = F2.remplace_une_fois(t14, 'graph_bs = sorted({1, 2, 4, 7, 8, 9, 10, CFG["MAXREQ"], CFG["CUDAGRAPH_MAXBS"]})',
                               'graph_bs = sorted({1, 2, 4, 7, 8, 9, 10, 12, 14, CFG["MAXREQ"], CFG["CUDAGRAPH_MAXBS"]} | set(range(16, CFG["MAXREQ"] + 1, 2)))',
                               "tailles des graphes CUDA")
    t14 = F2.remplace_une_fois(
        t14, "    proc = subprocess.Popen(args, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n",
        "    if FREUD_KV4:   # FREUD-ARC : active la surcouche de Lesilva et son correctif Mamba dans le serveur\n"
        "        env[\"SGLANG_QSA_NVFP4_KV\"] = \"1\"\n"
        "        env[\"SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK\"] = \"true\"\n"
        "    proc = subprocess.Popen(args, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n",
        "drapeaux du serveur")
    t14 = F2.remplace_une_fois(t14, "# ---- launch detached and wait for health ----\n",
                               LANCEMENT.replace("@JETONS@", str(JETONS_KV4)), "capacite explicite")
    cells[14] = F2.cellule_code(t14)

    t18 = F2.source(cells[18])
    t18 = F2.remplace_une_fois(t18, ECHEANCE_VIEILLE, ECHEANCE_NEUVE, "echeance recalee sur /proc/uptime")
    # sauvegarde : 18 jeux de front pendant 8 min (Sonnet, n° 17 : eprouver 16 places, la memoire KV et le correctif
    # Mamba avant l'envoi ; F5 ne jouait que ft09 4 min). On ecarte 7 jeux, parmi les plus durs.
    import re as _re
    vieux = _re.search(r"demo_excluded_games = \[\] if TRUE_SUBMISSION else \[[^\]]*\]", t18).group(0)
    t18 = F2.remplace_une_fois(t18, vieux, "demo_excluded_games = [] if TRUE_SUBMISSION else %r" % (SAUVEGARDE_EXCLUS,),
                               "jeux de la sauvegarde")
    t18 = F2.remplace_une_fois(t18, "bm.solver.max_runtime_s_per_game = 4*60   # FREUD-ARC",
                               "bm.solver.max_runtime_s_per_game = 8*60   # FREUD-ARC F7 : 18 jeux 8 min ;", "duree de la sauvegarde")
    cells[18] = F2.cellule_code(t18)

    lesilva = cellule_lesilva(reap)
    compile(lesilva, "f7_lesilva", "exec")
    for i in (4, 14, 18):
        F6.verifie_syntaxe(F2.source(cells[i]), "f7_cellule_%d" % i)
    cells[14:14] = [F2.cellule_md("## 5a. Cache KV NVFP4 pour QSA : surcouche de Lesilva (Pennyroyal 2.5.3, Apache-2.0)"),
                    F2.cellule_code(lesilva)]

    if a.strategie != "extra_buffer_lazy":
        cibles = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'MAMBA_RADIX="extra_buffer_lazy"' in F2.source(c)]
        assert len(cibles) == 1, cibles
        cells[cibles[0]] = F2.cellule_code(F2.source(cells[cibles[0]]).replace('MAMBA_RADIX="extra_buffer_lazy"', 'MAMBA_RADIX="%s"' % a.strategie))
    if a.sans_saut:
        saut = '        env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] = "true"\n'
        cibles = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and saut in F2.source(c)]
        assert len(cibles) == 1, cibles
        cells[cibles[0]] = F2.cellule_code(F2.source(cells[cibles[0]]).replace(saut, ""))
    if a.mamba != 72 and not a.reap:
        cibles = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "MAMBA_CACHE=72, MAMBA_RADIX" in F2.source(c)]
        assert len(cibles) == 1, cibles
        cells[cibles[0]] = F2.cellule_code(F2.source(cells[cibles[0]]).replace("MAMBA_CACHE=72, MAMBA_RADIX", "MAMBA_CACHE=%d, MAMBA_RADIX" % a.mamba))
    if a.mem_niveaux:
        # E134 : apres les corrections de texte, qui balayent les methodes de ToolAgent (E132)
        cibles = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "#FREUD_CORRECTIONS" in F2.source(c)]
        assert len(cibles) == 1, cibles
        memoire = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "franzen_banc", "memoire_niveaux.py"), encoding="utf-8").read()
        cells[cibles[0]] = F2.cellule_code(F2.source(cells[cibles[0]]).rstrip("\n") + "\n\n" + memoire)
    tout = "\n".join(F2.source(c) for c in cells)
    if tc:
        assert MODELE_BASE not in tout.replace(MODELE_TC, ""), "le modele de base est encore reference"
    else:
        assert MODELE_TC not in tout and tout.count("MODEL_DIR         = '/kaggle/input/models/%s/" % MODELE_BASE) == 1
    assert tout.count("freud_kv4_applique(") == 2 and "SGLANG_QSA_NVFP4_KV" in tout and "--max-total-tokens" in tout

    meta = json.load(open(os.path.join(SOURCE, "kernel-metadata.json"), encoding="utf-8"))
    sources = [MODELE_TC + "/Transformers/default/1" if tc and s == MODELE_BASE + "/Transformers/default/1" else s
               for s in meta["model_sources"]]
    assert (MODELE_TC if tc else MODELE_BASE) + "/Transformers/default/1" in sources
    meta.update(id="cakpovital/" + slug, title="FREUD-ARC Franzen F7 " + a.variante if a.variante else "FREUD-ARC Franzen F7",
                code_file=slug + ".ipynb", model_sources=sources)

    os.makedirs(sortie, exist_ok=True)
    nb["cells"] = cells
    with open(os.path.join(sortie, slug + ".ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    with open(os.path.join(sortie, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # les seuils de controles.py suivent le notebook : avec REAP, plus de places et plus de capacite (E125)
    attendus = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attendus_%s.json" % a.variante if a.variante else "attendus.json")
    if os.path.dirname(os.path.abspath(sortie)).startswith(os.path.dirname(attendus)):
        with open(attendus, "w", encoding="utf-8") as f:
            json.dump(dict(bs=a.places, capacite=int(a.jetons * 0.92) if a.reap else 1500000, memoire=a.memoire), f)
    print("ecrit", sortie, "|", len(cells), "cellules | modeles :", sources)


if __name__ == "__main__":
    main()
