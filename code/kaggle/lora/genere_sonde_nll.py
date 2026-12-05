#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""genere_sonde_nll.py (26/10, nuit) : notebook cakpovital/freud-arc-sonde-nll-lora = installation et serveur de S8 (cellules 1 et 2,
au caractere pres sauf REPETITION = True), puis la sonde sonde_nll_serveur.py (NLL des reponses reservees, base / LoRA / familles /
temoins). Rien n'est envoye : la commande de poussee est imprimee a la fin.

    python kaggle/lora/genere_sonde_nll.py [--kv nvfp4]
"""
import argparse
import json
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
S8 = os.path.join(RACINE, "kaggle", "soumission_v5", "soumission_s8")
SORTIE = os.path.join(ICI, "sonde_nll")
NOM_NB = "freud-arc-sonde-nll.ipynb"

CELLULE_SONDE = r"""SONDE_W = '/kaggle/working/sonde_nll'
os.makedirs(SONDE_W, exist_ok=True)
open(SONDE_W + '/sonde_nll_serveur.py', 'w', encoding='utf-8').write(@@SONDE@@)
FP = sorted(glob.glob('/kaggle/input/**/fusion_push.py', recursive=True))[0]
LORA_F = sorted(glob.glob('/kaggle/input/**/lora_retenue.safetensors', recursive=True))[0]
EVAL = sorted(glob.glob('/kaggle/input/**/eval_petit_texte.jsonl', recursive=True))[0]
print('fusion_push', FP, '| lora', LORA_F, '| eval', EVAL, flush=True)
env_cli = dict(env)
env_cli.pop('PYTORCH_CUDA_ALLOC_CONF', None)
env_cli.update({'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})
OVERLAY = '/tmp/sgl/overlay_nll'
FIN_FUSION = SONDE_W + '/fusion_terminee'
fusion = subprocess.Popen([str(PY), FP, 'merge', '--model', str(MODELE), '--lora', LORA_F, '--out', OVERLAY, '--round', 'rn'],
                          env=env_cli, stdout=open(SONDE_W + '/fusion.log', 'w'), stderr=subprocess.STDOUT)
import threading as _th_s
def _guette_fusion():
    c = fusion.wait()
    open(FIN_FUSION, 'w').write(str(c))
_th_s.Thread(target=_guette_fusion, daemon=True).start()
t0 = time.time(); pret = False
while time.time() - t0 < 3300 and serveur.poll() is None:
    try:
        urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read(); pret = True; break
    except Exception:
        time.sleep(10)
print('serveur pret :', pret, '(%.0f s dans la cellule, %.0f s depuis le debut)' % (time.time() - t0, time.time() - DEBUT), flush=True)
if pret:
    r = subprocess.run([str(PY), SONDE_W + '/sonde_nll_serveur.py', '--url', 'http://127.0.0.1:8000', '--fusion_push', FP,
                        '--model', str(MODELE), '--overlay', OVERLAY, '--fusion_terminee', FIN_FUSION, '--eval', EVAL,
                        '--out', SONDE_W], env=env_cli, capture_output=True, text=True, timeout=5400)
    open(SONDE_W + '/sonde.log', 'w', encoding='utf-8').write(r.stdout + NL + r.stderr)
    print(r.stdout[-20000:])
    print(r.stderr[-5000:])
else:
    print(open(JOURNAL, encoding='utf-8', errors='replace').read()[-6000:])
try:
    os.killpg(serveur.pid, signal.SIGTERM)
except Exception:
    pass
_res = SONDE_W + '/resultats.json'
print(open(_res).read()[:8000] if os.path.exists(_res) else 'pas de resultats.json')
"""

NOTE = """# FREUD-ARC - sonde NLL de la LoRA servie (26/10)

Le modele SERVI (SGLang, poids BF16 fusionnes, cache KV FP8) gagne-t-il en NLL sur les reponses des 5 jeux reserves, comme HF
(-8,03 %) ? Base x2 (bruit), LoRA entiere, LoRA par famille (attention lineaire seule, attention complete seule), retour a la base,
temoins (famille x 0,9 : le serveur prend-il ce qu'on pousse ?), debit MTP. Installation et serveur : cellules de S8
(`soumission_s8`), au caractere pres sauf REPETITION = True. Code : kaggle/lora/sonde_nll_serveur.py. Sorties : /kaggle/working/sonde_nll/."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default="fp8_e4m3", help="27/10 : type du cache KV du modele principal (nvfp4 : cache 4 bits, a tester)")
    ap.add_argument("--correctif-kv4", action="store_true",
                    help="29/10 (E111) : applique kaggle/kv4/correctif_kv4_qsa.py au moteur avant le serveur (avec --kv nvfp4)")
    ap.add_argument("--temoin-court", action="store_true",
                    help="29/10 (E111) : sonde FP8 en mode court, temoin de la sonde NVFP4 sur les memes donnees")
    a = ap.parse_args()
    if a.correctif_kv4 and a.kv != "nvfp4":
        ap.error("--correctif-kv4 va avec --kv nvfp4")
    nb = json.load(open(os.path.join(S8, "freud-arc-soumission.ipynb"), encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert src[1].count("REPETITION = False") == 1
    c1 = src[1].replace("REPETITION = False", "REPETITION = True")
    c2 = src[2]
    assert c2.startswith("if SOUMISSION or REPETITION:") and "serveur = subprocess.Popen(" in c2
    # 27/10 : la sonde n° 1 a tue le serveur (OOM dans les logprobs d'entree : tranches de 2 048 positions x 248 320 mots = 1,9 Gio,
    # 1,78 Gio libres). Comme la sonde d'elagage : tranches de 512 (~0,5 Gio), seul ajout a l'environnement du serveur de S8
    vieux = "'NUMPY_MADVISE_HUGEPAGE': '0'})"
    assert c2.count(vieux) == 1
    c2 = c2.replace(vieux, "'NUMPY_MADVISE_HUGEPAGE': '0', 'SGLANG_LOGPROB_CHUNK_SIZE': '512'})")
    suffixe, court = "", ""
    if a.kv != "fp8_e4m3":
        # 27/10 : cache KV 4 bits (LMSYS, 16/09 : x1,69 de jetons sur RTX PRO 6000). Seul le cache du modele principal change ;
        # celui du brouillon reste en fp8. Sonde courte : base x2, LoRA, debit MTP (a comparer a E92, memes 60 sequences)
        vk = "'--kv-cache-dtype', 'fp8_e4m3',"
        assert c2.count(vk) == 1
        c2 = c2.replace(vk, "'--kv-cache-dtype', %r," % a.kv)
        suffixe, court = "-kv-" + a.kv.replace("_", "-"), " '--court',"
    elif a.temoin_court:
        suffixe, court = "-kv-fp8-temoin", " '--court',"
    if a.correctif_kv4:
        # 29/10 (E111) : le correctif QSA du moteur, applique dans le venv juste avant le serveur ; meme reglage que S8
        # (10 requetes, 60 etats Mamba) : capacite et NLL directement comparables a E92 (FP8)
        import importlib.util
        spec = importlib.util.spec_from_file_location("f7", os.path.join(RACINE, "kaggle", "franzen_f7", "genere.py"))
        f7 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(f7)
        vp = "    serveur = subprocess.Popen("
        assert c2.count(vp) == 1
        # 29/10 (synthese du n° 16) : la sonde teste ce que F7 utilise, la surcouche de Lesilva (meme capacite explicite)
        bloc = ("    # FREUD-ARC E111 : surcouche NVFP4 de Lesilva (kaggle/kv4/lesilva_253), comme F7\n"
                "    exec(compile(%r, 'surcouche_lesilva', 'exec'), globals())\n"
                "    _sp = sorted(p for p in VENV.glob('lib/python*/site-packages') if (p / 'sglang').is_dir())\n"
                "    for _m in freud_kv4_applique(str(_sp[0])):\n"
                "        print('FREUD-ARC KV4 :', _m, flush=True)\n"
                "    env['SGLANG_QSA_NVFP4_KV'] = '1'\n"
                "    env['SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK'] = 'true'\n"
                "    args += ['--max-total-tokens', '%d']\n") % (f7.cellule_lesilva(), f7.JETONS_KV4)
        c2 = c2.replace(vp, bloc + vp)
        suffixe += "-qsa"
    sonde = open(os.path.join(ICI, "sonde_nll_serveur.py"), encoding="utf-8").read()
    c3 = CELLULE_SONDE.replace("@@SONDE@@", repr(sonde))
    if court:
        vo = "'--out', SONDE_W],"
        assert c3.count(vo) == 1
        c3 = c3.replace(vo, "'--out', SONDE_W," + court + "],")
    for i, c in enumerate((c1, c2, c3)):
        compile(c, "cellule %d" % (i + 1), "exec")
    cellules = [{"cell_type": "markdown", "metadata": {}, "source": NOTE}]
    for i, c in enumerate((c1, c2, c3)):
        cellules.append({"cell_type": "code", "metadata": {}, "source": c, "execution_count": None, "outputs": []})
    nb["cells"] = cellules
    sortie = SORTIE + suffixe.replace("-", "_")
    os.makedirs(sortie, exist_ok=True)
    json.dump(nb, open(os.path.join(sortie, NOM_NB), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(S8, "kernel-metadata.json"), encoding="utf-8"))
    meta.update(id="cakpovital/freud-arc-sonde-nll-lora" + suffixe, title="FREUD-ARC sonde NLL LoRA" + suffixe.replace("-", " "),
                code_file=NOM_NB)
    meta["dataset_sources"] = ["dfranzen/pennyroyal-v253", "cakpovital/freud-arc-donnees-lora"]
    meta["kernel_sources"] = ["cakpovital/freud-arc-entrainement-lora"]
    json.dump(meta, open(os.path.join(sortie, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
    print("ecrit :", sortie, "|", meta["id"], "|", meta["dataset_sources"], meta["kernel_sources"])
    print("poussee : .venv\\Scripts\\kaggle.exe kernels push -p kaggle\\lora\\sonde_nll")


if __name__ == "__main__":
    main()
