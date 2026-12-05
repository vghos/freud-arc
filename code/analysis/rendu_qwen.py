# -*- coding: utf-8 -*-
"""RENDU DES CONTEXTES COMME LE SERVEUR (25/10) : gabarit de conversation de Qwen3.8-Flash-Next, tel que SGLang 0.5.19
l'applique a nos requetes (my_agent.py : enable_thinking, preserve_thinking ; outils ; images).

SGLang, avant le gabarit (serving_chat.py) : les arguments d'appel d'outil passes en chaine JSON deviennent des dicts ;
`reasoning_content` est rendu par le gabarit (<think>...</think> pour TOUS les messages assistant : preserve_thinking).
Chaque image devient <|vision_start|><|image_pad|><|vision_end|>, et le processeur d'images etend <|image_pad|> en
(h/32)*(w/32) jetons (patch 16, fusion 2x2 ; une image 256x256 : 64 jetons).

Utilise transformers (tokenizer + gabarit jinja du modele, dans data/lora/tokenizer_qwen38)."""
import base64
import copy
import io
import json
import os

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSSIER_TOK = os.path.join(RACINE, "data", "lora", "tokenizer_qwen38")
KW = dict(enable_thinking=True, preserve_thinking=True)

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(DOSSIER_TOK)
    return _TOK


def taille_image(url):
    """(largeur, hauteur) d'une image en data URL."""
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


def jetons_image(l, h, patch=16, fusion=2, min_px=65536, max_px=16777216):
    """Le redimensionnement de Qwen2VLImageProcessor (smart_resize), puis le nombre de jetons apres fusion."""
    import math
    f = patch * fusion
    hb, lb = max(f, round(h / f) * f), max(f, round(l / f) * f)
    if hb * lb > max_px:
        b = math.sqrt(h * l / max_px)
        hb, lb = max(f, math.floor(h / b / f) * f), max(f, math.floor(l / b / f) * f)
    elif hb * lb < min_px:
        b = math.sqrt(min_px / (h * l))
        hb, lb = math.ceil(h * b / f) * f, math.ceil(l * b / f) * f
    return (hb // patch) * (lb // patch) // (fusion * fusion)


def prepare(messages):
    """Les messages comme SGLang les donne au gabarit : arguments d'outil en dicts, contenu None -> ''."""
    out = []
    for m in messages:
        m = copy.deepcopy(m)
        if m.get("content") is None:
            m["content"] = ""
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    f["arguments"] = {"code": f["arguments"]}
        out.append(m)
    return out


def images_de(messages):
    """Les data URL des images, dans l'ordre ou le gabarit les rend."""
    urls = []
    for m in messages:
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image_url" or "image_url" in p:
                    u = p.get("image_url")
                    urls.append(u.get("url") if isinstance(u, dict) else u)
    return urls


def outils_sglang(outils):
    """Les outils tels que SGLang les passe au gabarit (`Tool.model_dump()` : ordre description, name, parameters,
    plus strict et defer_loading). Verifie le 25/10 : avec eux, le compte de jetons egale prompt_tokens du serveur
    (sans eux : 22 jetons de moins pour nos 2 outils)."""
    out = []
    for t in outils or []:
        f = t.get("function") or {}
        out.append({"type": t.get("type", "function"),
                    "function": {"description": f.get("description"), "name": f.get("name"),
                                 "parameters": f.get("parameters"), "strict": bool(f.get("strict", False))},
                    "defer_loading": None})
    return out


def rend(messages, outils, generation=True):
    """Le texte du prompt (jinja du modele)."""
    return tokenizer().apply_chat_template(prepare(messages), tools=outils_sglang(outils) or None, tokenize=False,
                                           add_generation_prompt=generation, **KW)


def ids_avec_images(texte, urls):
    """Les ids du texte, chaque <|image_pad|> etendu au nombre de jetons de son image ; et ce nombre par image."""
    tok = tokenizer()
    ids = tok(texte, add_special_tokens=False)["input_ids"]
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    n_img = [jetons_image(*taille_image(u)) for u in urls]
    if ids.count(pad) != len(n_img):
        raise ValueError("%d <|image_pad|> pour %d images" % (ids.count(pad), len(n_img)))
    out, k = [], 0
    for t in ids:
        if t == pad:
            out += [pad] * n_img[k]
            k += 1
        else:
            out.append(t)
    return out, n_img


def compte_prompt(messages, outils):
    """Le nombre de jetons d'entree que le serveur aurait compte pour ce contexte."""
    texte = rend(messages, outils)
    ids, _ = ids_avec_images(texte, images_de(messages))
    return len(ids)
