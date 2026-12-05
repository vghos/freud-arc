# -*- coding: utf-8 -*-
"""REJEU DES CONTEXTES EXACTS (25/10) : les donnees du post-entrainement (dossier n° 13).

Pour entrainer Qwen sur ses propres reussites, il faut le contexte EXACT de chaque appel : ce que le harnais lui a envoye
(consigne, messages d'etape, images du plateau, sorties d'outil, conversation passee). Le journal ne le garde pas. Mais le
jeu et le harnais sont deterministes : un raisonneur REJOUE, qui rend a chaque appel la reponse journalisee, fait
reconstruire au harnais les memes contextes, que l'on capture tels qu'ils lui sont passes.

Deux controles a chaque appel (une divergence arrete la partie ; seuls les contextes surs sont gardes) :
  - les sorties d'outil rejouees doivent egaler celles du journal (3 000 premiers caracteres, comme le journal), aux
    adresses memoire et aux nombres a virgule pres (temps mesures par le code du modele) ;
  - les compactions de la conversation doivent tomber apres les memes appels.

v2 (25/10 apres-midi) : ce qui faisait diverger le premier rejeu de l74r (972 appels sur 1 795).
  - LES TAILLES. Le journal tronque la reflexion a 3 000 caracteres ; le harnais rejoue sous-estimait donc la conversation
    et compactait au mauvais moment. Le facteur jetons/estimation (k) du harnais est reconstruit appel par appel depuis
    le journal (jetons_estimes, jetons_entree), et chaque reflexion tronquee recoit un supplement de taille : estime
    d'abord depuis les jetons de sortie comptes par le serveur, puis cale exactement sur la taille du contexte suivant.
    Les decisions de rangement, d'elagage et de compaction sont alors celles de la partie d'origine.
  - LES REFLEXIONS ENTIERES (bras de par2) : FREUD_JOURNAL_CONTEXTE=1 y journalise le contexte du premier appel de chaque
    niveau, avec la reflexion entiere des appels passes de l'epoque. Ces reflexions remplacent les tronquees : contexte
    et cible exacts. L'instantane sert aussi de controle (texte de chaque message).
  - L'ENVIRONNEMENT : chemins de Kaggle dans les sorties AVANT la coupe du harnais (la fenetre `...[cut]...` ne bouge
    plus), echeance du REPL portee a 30 min sauf la ou le journal montre qu'elle avait coupe (90 s, comme a l'origine),
    scipy installe, /tmp present.

Les limites, assumees et marquees dans la sortie :
  - une reponse dont la reflexion est tronquee et non recuperee n'est pas une cible (`pensee_complete`) ; dans les
    contextes, une reflexion passee tronquee le reste (`contexte_exact` faux), de meme qu'un resume de compaction dont
    la « derniere reflexion » vient d'une reflexion tronquee ;
  - un code d'outil de 3 000 caracteres ou plus est tronque dans les journaux de par1 : le rejeu diverge juste apres.

Sorties : une ligne par partie (json.gz), messages dedoublonnes par empreinte (`pool`), un enregistrement par appel :
contexte (`msgs` = empreintes), outils, reponse journalisee, niveau, jetons d'entree comptes par le serveur.

    python analyse/rejoue_contextes.py --banc resultats_kaggle/par_24/par1 \\
        --notebook kaggle/soumission_v5/rep-par1/freud-arc-rep-par1.ipynb --bras l74r [--jeux ar25,bp35] [--paralleles 3]
    python analyse/rejoue_contextes.py --travail JOURNAL --sortie FICHIER.json.gz      (un seul jeu ; reglages dans l'env)
"""
import argparse
import ast
import copy
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALE = os.path.join(RACINE, "analyse", "cale_windows")
TOKENIZER = os.path.join(RACINE, "data", "lora", "tokenizer_qwen38", "tokenizer.json")
SORTIE_JOURNAL = 3000              # le journal garde les 3 000 premiers caracteres des sorties d'outil et des reflexions
PENSEE_JOURNAL, TEXTE_JOURNAL = 3000, 2000
K_INITIAL = 1.28                   # K_JETONS_A_PRIORI du harnais (FREUD_JETONS_REELS=1)
ARRET_REPL = "your code was stopped after"
ECHEANCE_REPL_REJEU = 1800         # s ; le CPU local est plus lent que celui de Kaggle


class Divergence(Exception):
    pass


# 25/10 : au rejeu, les messages d'erreur du REPL citent nos fichiers sous E:\arc-agi-3\... ; sur Kaggle, sous
# /kaggle/working/... (seuls nos fichiers apparaissent dans les journaux). Les contextes doivent etre ceux de Kaggle.
_CHEMIN_LOCAL = re.compile(re.escape(RACINE) + r"((?:[\\/][\w.\-]+)+)", re.I)
_ADRESSE = re.compile(r"0x[0-9a-fA-F]{6,}")
_FLOTTANT = re.compile(r"\d+\.\d+(?:e[+-]?\d+)?")


def chemins_kaggle(objet):
    """Les chemins locaux remplaces par ceux de Kaggle, dans une chaine ou dans toute une structure (messages)."""
    if isinstance(objet, str):
        return _CHEMIN_LOCAL.sub(lambda m: "/kaggle/working" + m.group(1).replace("\\", "/"), objet)
    if isinstance(objet, list):
        return [chemins_kaggle(x) for x in objet]
    if isinstance(objet, dict):
        return {k: chemins_kaggle(v) for k, v in objet.items()}
    return objet


def equivalentes(a, b):
    """'exacte', 'adresses' (objets Python affiches), 'flottants' (temps mesures par le code), ou None."""
    if a == b:
        return "exacte"
    a, b = _ADRESSE.sub("0x?", a), _ADRESSE.sub("0x?", b)
    if a == b:
        return "adresses"
    if _FLOTTANT.sub("<f>", a) == _FLOTTANT.sub("<f>", b):
        return "flottants"
    return None


def _cle_reponse(raisonnement, appels):
    return raisonnement[:PENSEE_JOURNAL], tuple(x[:200] for x in appels)


def lit_journal(f):
    """Les appels dans l'ordre (reponse journalisee, sorties d'outil qui l'ont suivie) ; pour chaque compaction et chaque
    elagage, le nombre d'appels deja passes ; les instantanes de contexte (par2), par indice d'appel."""
    appels, cur, compactions, elagages, instantanes = [], None, [], [], {}
    for l in open(f, encoding="utf-8", errors="replace"):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if "jetons_sortie" in d:
            cur = dict(niveau=int(d.get("niveau") or 0), texte=d.get("texte") or "", raisonnement=d.get("raisonnement") or "",
                       appels=list(d.get("appels") or []), fin=d.get("fin"), jetons_entree=d.get("jetons_entree"),
                       jetons_sortie=d.get("jetons_sortie"), jetons_estimes=d.get("jetons_estimes"), sorties=[],
                       sortie_permise=d.get("sortie_permise"), gestes=[], pensee_recuperee=False, texte_recupere=False)
            appels.append(cur)
        elif "sortie" in d and cur is not None:
            cur["sorties"].append(d.get("sortie") or "")
            cur["gestes"].append(d.get("gestes"))
        elif "compaction" in d:
            compactions.append(len(appels))
        elif "elagage" in d:
            elagages.append(dict(position=len(appels), avant=d.get("avant"), apres=d.get("apres")))
        elif "contexte" in d and d.get("appel"):
            instantanes[int(d["appel"]) - 1] = d["contexte"]           # appels_modele : compte avant l'appel, a partir de 1
    # les instantanes gardent la reflexion ENTIERE des appels passes de l'epoque : elle remplace la tronquee
    entieres = {}
    for ctx in instantanes.values():
        for m in ctx:
            if m.get("role") == "assistant":
                args = [tc.get("function", {}).get("arguments", "") for tc in m.get("tool_calls") or []]
                entieres[_cle_reponse(m.get("reasoning_content") or "", args)] = (m.get("reasoning_content") or "",
                                                                                 m.get("content") or "")
    for a in appels:
        e = entieres.get(_cle_reponse(a["raisonnement"], a["appels"]))
        if not e:
            continue
        if len(a["raisonnement"]) >= PENSEE_JOURNAL and len(e[0]) > len(a["raisonnement"]):
            a["raisonnement"], a["pensee_recuperee"] = e[0], True
        if len(a["texte"]) >= TEXTE_JOURNAL and len(e[1]) > len(a["texte"]) and e[1].startswith(a["texte"]):
            a["texte"], a["texte_recupere"] = e[1], True
    return appels, compactions, elagages, instantanes


def k_origine(appels):
    """Le facteur jetons/estimation du harnais d'origine AVANT chaque appel (et apres le dernier) : meme mise a jour que
    harnais_v4 (FREUD_JETONS_REELS=1), a partir de ce que le journal en garde."""
    K = [K_INITIAL]
    for a in appels:
        k = K[-1]
        j, p = a.get("jetons_estimes"), a.get("jetons_entree")
        if j and p:
            k = min(2.0, max(0.8, 0.5 * k + 0.5 * float(p) / max(1.0, float(int(j / k)))))
        K.append(k)
    return K


def tronquee(a):
    return ((len(a["raisonnement"]) >= PENSEE_JOURNAL and not a["pensee_recuperee"])
            or (len(a["texte"]) >= TEXTE_JOURNAL and not a["texte_recupere"]))


def estime_supplement(a, tok):
    """Jetons BRUTS (estimation du harnais : 3,6 caracteres par jeton de reflexion) qui manquent a une reponse tronquee :
    les jetons de sortie comptes par le serveur, moins ceux du debut garde, du texte et des appels d'outil, convertis
    en caracteres au rapport du debut garde."""
    r = a["raisonnement"]
    n_r = len(tok.encode(r).ids) if r else 0
    n_t = len(tok.encode(a["texte"]).ids) if a["texte"] else 0
    n_c = 0
    for x in a["appels"]:
        try:
            vals = list(json.loads(x).values())
            n_c += 12 + sum(len(tok.encode(v if isinstance(v, str) else json.dumps(v)).ids) for v in vals)
        except (ValueError, AttributeError):
            n_c += 12 + len(tok.encode(x).ids)
    reste = (a["jetons_sortie"] or 0) - n_r - n_t - n_c - 6
    if reste <= 50 and a.get("sortie_permise") and len(r) >= PENSEE_JOURNAL:
        # reponse FORCEE (plafond, par2) : le journal compte les jetons du second appel ; la reflexion gardee est celle du
        # premier, coupee a sa limite de sortie (sortie_permise jetons)
        reste = a["sortie_permise"] - n_r
    car_par_jeton = len(r) / max(1, n_r) if n_r > 50 else 3.9
    return max(0, reste) * car_par_jeton / 3.6


def empreinte(objet):
    return hashlib.sha1(json.dumps(objet, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def nom_outil(arguments, outils):
    """Le journal garde les arguments, pas le nom de l'outil : celui dont les parametres couvrent les cles des arguments."""
    try:
        cles = set(json.loads(arguments).keys())
    except (ValueError, AttributeError):
        cles = set()
    for o in outils or []:
        f = o.get("function") or {}
        props = set(((f.get("parameters") or {}).get("properties") or {}).keys())
        if cles and cles <= props:
            return f.get("name", "python")
    return "python"


def _texte_message(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "[IMAGE]") if p.get("type") == "text" else "[IMAGE]" for p in c)
    return c or ""


def compare_instantane(rejeu, origine):
    """Le contexte rejoue (sans images) contre l'instantane journalise : indices des messages qui different (texte,
    appels d'outil, debut de la reflexion)."""
    diff = []
    if len(rejeu) != len(origine):
        diff.append(("nombre", len(rejeu), len(origine)))
    for j, (a, b) in enumerate(zip(rejeu, origine)):
        ta, tb = _texte_message(a), _texte_message(b)
        ok = a.get("role") == b.get("role") and (ta == tb or equivalentes(ta, tb) is not None)
        aa = [tc.get("function", {}).get("arguments", "") for tc in a.get("tool_calls") or []]
        ab = [tc.get("function", {}).get("arguments", "") for tc in b.get("tool_calls") or []]
        ra, rb = a.get("reasoning_content") or "", b.get("reasoning_content") or ""
        if not (ok and aa == ab and rb.startswith(ra)):
            diff.append(j)
    return diff


class RaisonneurRejoue(object):
    """Rend, appel par appel, la reponse journalisee ; capture le contexte exact ; verifie qu'on ne diverge pas ; cale
    la taille des reflexions tronquees."""

    def __init__(self, appels, compactions, elagages, instantanes, tok):
        self.appels, self.compactions_journal, self.elagages_journal = appels, compactions, elagages
        self.instantanes = instantanes
        self.tok = tok
        self.K = k_origine(appels)
        self.i = 0
        self.captures = []
        self.sorties_rejeu, self.compactions_rejeu, self.elagages_rejeu = [], [], []
        self.attendues = []                      # sorties du journal attendues AVANT l'appel i (cumul)
        tot, gestes = [], []
        for a in appels:
            self.attendues.append(list(tot))
            tot += a["sorties"]
            gestes += a["gestes"]
        self.plat, self.gestes_plat = tot, gestes
        self.sorties_rejeu_brutes, self.substitutions = 0, 0
        self.partie = None                       # le PartieV4 rejoue (pour corriger sa conversation)
        self.appels_faits = 0
        self.supplement = {}                     # reflexion (ou texte) tronquee -> jetons bruts manquants
        self.a_caler = None                      # (cle, estimation) de la derniere reponse tronquee rendue
        self.calages, self.ecarts_taille = [], []
        self.tolerances = {"adresses": 0, "flottants": 0, "substituee": 0}
        self.inexacts = set()                    # id() des contenus de resumes batis sur une reflexion tronquee

    # --------------------------------------------------------------- tailles
    def jetons(self, base):
        sup = self.supplement

        def _jetons_rejeu(m, avec_pensee=True):
            n = base(m, avec_pensee)
            p = m.get("reasoning_content") if avec_pensee else None
            if p and p in sup:
                n += sup[p]
            elif m.get("role") in ("assistant", "system") and isinstance(m.get("content"), str) and m["content"] in sup:
                n += sup[m["content"]]
            return n
        return _jetons_rejeu

    def _cale(self, messages, jetons):
        """La taille du contexte rejoue contre celle du contexte d'origine (jetons_estimes / k) ; l'ecart va au
        supplement de la derniere reponse tronquee, encore estime."""
        c = self.appels[self.i]
        if not c.get("jetons_estimes"):
            return
        n_orig = (c["jetons_estimes"] + 0.5) / self.K[self.i]
        n_rejeu = sum(jetons(m) for m in messages)
        residu = n_orig - n_rejeu
        if self.a_caler is not None:
            cle, estime = self.a_caler
            self.a_caler = None
            presente = any(m.get("reasoning_content") == cle or m.get("content") == cle for m in messages
                           if m.get("role") == "assistant")
            if presente:
                self.supplement[cle] = self.supplement.get(cle, 0.0) + residu
                self.calages.append(dict(i=self.i, estime=round(estime, 1), cale=round(self.supplement[cle], 1)))
                return
        if abs(residu) > 2.0 + 1e-4 * n_orig:
            self.ecarts_taille.append(dict(i=self.i, residu=round(residu, 1), n=int(n_orig)))
            if abs(residu) > 200:
                raise Divergence("appel %d : contexte de %d jetons bruts estimes, %d a l'origine" % (self.i, n_rejeu, n_orig))
            # petit ecart qui s'accumule (adresses memoire de 16 chiffres sous Windows, 12 sous Linux, dans les messages
            # composes par le REPL) : absorbe dans la taille de la consigne, pour que les decisions de taille restent
            # celles de l'origine ; remis a zero a la compaction
            sys_ = messages[0].get("content") if messages and messages[0].get("role") == "system" else None
            if isinstance(sys_, str):
                self.supplement[sys_] = self.supplement.get(sys_, 0.0) + residu
                self.consigne = sys_

    # --------------------------------------------------------------- controles
    def sortie_notee(self, a, gestes):
        """Une sortie d'outil vient d'etre ajoutee a la conversation du harnais. Les gestes joues doivent etre ceux du
        journal (sinon le jeu lui-meme a diverge). Une sortie differente est remplacee, tout de suite, par celle du
        journal quand il la garde entiere : le code du modele affiche parfois des valeurs non reproductibles (ordre d'un
        ensemble, hash, adresse, temps) ; le contexte redevient celui de Kaggle."""
        k = len(self.sorties_rejeu)
        if k >= len(self.plat):
            raise Divergence("appel %d : sortie d'outil n° %d en trop" % (self.i, k))
        b = self.plat[k]
        gestes = json.loads(json.dumps(gestes or None))          # comme le journal : listes, entiers
        if gestes != (self.gestes_plat[k] or None):
            raise Divergence("appel %d : sortie d'outil n° %d : gestes %s au rejeu, %s au journal"
                             % (self.i, k, str(gestes)[:80], str(self.gestes_plat[k])[:80]))
        if a != b:
            e = equivalentes(a, b)
            if e is None and len(b) >= SORTIE_JOURNAL:
                p = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                self.ecart = dict(sortie=k, position=p, rejeu=a[max(0, p - 300): p + 300], journal=b[max(0, p - 300): p + 300])
                raise Divergence("appel %d : sortie d'outil n° %d differente (tronquee au journal)" % (self.i, k))
            m = self.partie.messages[-1] if self.partie is not None and self.partie.messages else {}
            if len(b) < SORTIE_JOURNAL and m.get("role") == "tool":
                self.partie.messages[-1] = dict(m, content=b)
                self.substitutions += 1
            self.tolerances[e or "substituee"] += 1
            a = b
        self.sorties_rejeu.append(a)

    def _controle(self):
        att = self.attendues[self.i]
        if len(self.sorties_rejeu) != len(att):
            raise Divergence("appel %d : %d sorties d'outil rejouees, %d au journal" % (self.i, len(self.sorties_rejeu), len(att)))
        cj = [c for c in self.compactions_journal if c <= self.i]
        cr = [c for c in self.compactions_rejeu if c <= self.i]
        if cj != cr:
            raise Divergence("appel %d : compactions apres les appels %s au journal, %s au rejeu" % (self.i, cj, cr))
        ej = [e["position"] for e in self.elagages_journal if e["position"] <= self.i]
        er = [e["position"] for e in self.elagages_rejeu if e["position"] <= self.i]
        if ej != er:
            raise Divergence("appel %d : elagages apres les appels %s au journal, %s au rejeu" % (self.i, ej, er))

    def message(self, messages, outils=None, max_jetons=None, sans_reflexion=False, **k):
        if sans_reflexion:
            # second appel force (plafond) : s'il avait reussi, la reponse journalisee porterait deja l'appel d'outil ;
            # le harnais ne le demande donc ici que s'il avait echoue a l'origine
            return dict(texte="", appels=[], raisonnement="", fin="stop", usage={})
        if self.i >= len(self.appels):
            raise Divergence("plus d'appel journalise (le rejeu en demande un %de)" % (self.i + 1))
        self._controle()
        import freud_arc.repl.harnais_v4 as H
        self._cale(messages, H._jetons)
        c = self.appels[self.i]
        ctx = chemins_kaggle(copy.deepcopy(messages))
        exact = True
        for m in messages:
            if m.get("role") == "assistant" and ((m.get("reasoning_content") or "") in self.supplement
                                                 or (m.get("content") or "") in self.supplement):
                exact = False
            elif id(m.get("content")) in self.inexacts:
                exact = False
        inst = None
        if self.i in self.instantanes:
            from freud_arc.repl.harnais_v4 import _sans_images
            inst = compare_instantane(_sans_images(ctx), self.instantanes[self.i])
        self.captures.append(dict(i=self.i, messages=ctx, outils=copy.deepcopy(outils), max_jetons=max_jetons,
                                  exact=exact, instantane=inst, substitutions=self.substitutions))
        tool_calls = [{"id": "call_%d_%d" % (self.i, j), "type": "function",
                       "function": {"name": nom_outil(arg, outils), "arguments": arg}} for j, arg in enumerate(c["appels"])]
        if tronquee(c):
            cle = c["raisonnement"] if c["raisonnement"] else c["texte"]
            est = estime_supplement(c, self.tok)
            self.supplement[cle] = est
            self.a_caler = (cle, est)
        self.i += 1
        self.appels_faits += 1
        return dict(texte=c["texte"], appels=tool_calls, raisonnement=c["raisonnement"],
                    fin=c["fin"] or ("tool_calls" if tool_calls else "stop"),
                    usage={"prompt_tokens": c["jetons_entree"] or 0, "completion_tokens": c["jetons_sortie"] or 0})

    def bilan(self):
        return dict(appels=self.appels_faits)


def options_v4():
    """Copie exacte de _options_v4() de l'agent de soumission (kaggle/code_freud_arc/my_agent.py, code h20)."""
    g = os.environ.get
    return dict(actions_max=int(g("FREUD_ACTIONS_MAX", "400")), tours_max=int(g("FREUD_LLM_APPELS", "300")),
                jetons=int(g("FREUD_LLM_JETONS", "8192")), images=g("FREUD_IMAGES", "1") == "1",
                noms=g("FREUD_NOMS_PARLANTS", "1") == "1", pensee=int(g("FREUD_PENSEE", "1")),
                contexte=int(g("FREUD_CONTEXTE", "65536")), sortie=int(g("FREUD_SORTIE_MAX", "16384")),
                plafond=int(g("FREUD_PLAFOND", "0")), priorite=g("FREUD_PRIORITE", "0") == "1",
                registre=g("FREUD_REGISTRE", "1") == "1", conventions=g("FREUD_CONVENTIONS", "1") == "1",
                coarse=g("FREUD_COARSE", "1") == "1", monde=g("FREUD_MONDE", "1") == "1",
                epoques=g("FREUD_EPOQUES", "0") == "1", agrandi=int(g("FREUD_AGRANDI", "4")),
                image_diff=g("FREUD_IMAGE_DIFF", "0") == "1", ranger=float(g("FREUD_RANGER", "0.62")),
                couper=float(g("FREUD_COUPER", "0.80")), propositions=g("FREUD_PROPOSITIONS", "0") == "1",
                jetons_reels=g("FREUD_JETONS_REELS", "0") == "1", ordo=g("FREUD_ORDO", "classes"),
                bibliotheque=g("FREUD_BIBLIOTHEQUE", "0") == "1", reset_niveau=g("FREUD_RESET_NIVEAU", "0") == "1")


def travail(journal, sortie):
    """Rejoue UNE partie (les reglages du bras sont dans l'environnement) et ecrit ses contextes."""
    sys.path.insert(0, RACINE)
    sys.path.insert(0, os.path.join(RACINE, "analyse"))
    import logging
    logging.disable(logging.INFO)
    from tokenizers import Tokenizer
    import freud_arc.repl.harnais_v4 as H
    from rejoue_journal import arcade
    appels, compactions, elagages, instantanes = lit_journal(journal)
    nom = os.path.basename(journal)[: -len(".jsonl")]
    jeu = nom.split("-")[0]
    meta = os.path.join(RACINE, "kaggle", "jeux_meta")            # 28/10 : les jeux perturbes (par4m : ar25m...)
    env = (arcade(meta) if jeu.endswith("m") and os.path.isdir(os.path.join(meta, jeu)) else arcade()).make(jeu)
    r = RaisonneurRejoue(appels, compactions, elagages, instantanes, Tokenizer.from_file(TOKENIZER))
    jetons_base = H._jetons
    H._jetons = r.jetons(jetons_base)          # le harnais compte la taille de ses messages par ce nom de module
    o = options_v4()
    p = H.PartieV4(env, nom, raisonneur=r, actions_max=o["actions_max"], tours_max=len(appels), echeance_jeu_s=10 ** 7,
                   journal=None, images=o["images"], noms=o["noms"], pensee=o["pensee"], contexte_max=o["contexte"],
                   sortie_max=o["sortie"], plafond=o["plafond"], priorite=o["priorite"], registre=o["registre"],
                   conventions=o["conventions"], coarse=o["coarse"], monde=o["monde"], epoques=o["epoques"],
                   agrandi=o["agrandi"], image_diff=o["image_diff"], ranger=o["ranger"], couper=o["couper"],
                   propositions=o["propositions"], jetons_reels=o["jetons_reels"], ordo=o["ordo"],
                   bibliotheque=o["bibliotheque"], reset_niveau=o["reset_niveau"])

    def note(**k):
        if "sortie" in k:
            r.sorties_rejeu_brutes += 1
            r.sortie_notee(k["sortie"], k.get("gestes"))
        if "compaction" in k:
            r.compactions_rejeu.append(r.i)
        if "elagage" in k:
            r.elagages_rejeu.append(dict(position=r.i, avant=k.get("avant"), apres=k.get("apres")))
        if "jetons_sortie" in k:
            p.k_jetons = r.K[r.i]                 # apres sa mise a jour par l'appel r.i - 1 : celui d'origine
    p._note = note
    r.partie = p

    execute = p._execute

    def execute_rejeu(code):
        # l'echeance du REPL : celle d'origine (90 s) la ou le journal montre qu'elle a coupe ; large ailleurs
        n = len(r.sorties_rejeu)
        p.echeance_code_s = 90 if (n < len(r.plat) and ARRET_REPL in r.plat[n]) else ECHEANCE_REPL_REJEU
        s, err, k = execute(code)
        return chemins_kaggle(s), chemins_kaggle(err), k        # avant la coupe du harnais, comme sur Kaggle
    p._execute = execute_rejeu

    compacter = p._compacter

    def compacter_rejeu():
        derniere = next((m for m in reversed(p.messages) if m["role"] == "assistant"
                         and (m.get("reasoning_content") or m.get("content"))), None)
        douteuse = derniere is not None and ((derniere.get("reasoning_content") or derniere.get("content") or "")
                                             in r.supplement)
        compacter()
        if getattr(r, "consigne", None):
            r.supplement[r.consigne] = 0.0       # les messages qui portaient l'ecart sont partis
        if douteuse and len(p.messages) > 1:
            r.inexacts.add(id(p.messages[1].get("content")))     # « YOUR LAST REASONING (end) » vient d'une tronquee
    p._compacter = compacter_rejeu

    t = time.time()
    fin, erreur = "fin", None
    try:
        p.joue()
    except Divergence as e:
        fin = "divergence : %s" % e
    except Exception as e:                              # une panne du rejeu ne doit pas tuer le lot
        import traceback
        fin, erreur = "erreur", traceback.format_exc()[-2000:]
    finally:
        H._jetons = jetons_base
    # chaque contexte n'a ete capture qu'APRES le controle des sorties qui le precedent : toutes les captures sont sures
    pool, outils_pool, enregs = {}, {}, []
    for cap in r.captures:
        i = cap["i"]
        a = appels[i]
        hs = []
        for m in cap["messages"]:
            h = empreinte(m)
            pool.setdefault(h, m)
            hs.append(h)
        ho = empreinte(cap["outils"] or [])
        outils_pool.setdefault(ho, cap["outils"])
        enregs.append(dict(i=i, niveau=a["niveau"], msgs=hs, outils=ho, max_jetons=cap["max_jetons"],
                           reponse=dict(texte=a["texte"], raisonnement=a["raisonnement"], appels=a["appels"]), fin=a["fin"],
                           jetons_entree=a["jetons_entree"], jetons_sortie=a["jetons_sortie"],
                           pensee_complete=not tronquee(a), pensee_recuperee=a["pensee_recuperee"],
                           code_complet=all(len(x) < H.JOURNAL_CODE_MAX for x in a["appels"]),
                           contexte_exact=cap["exact"], instantane=cap["instantane"],
                           substitutions_avant=cap["substitutions"],
                           estime=int(sum(jetons_base(m) for m in cap["messages"]))))
    res = dict(partie=nom, bras=os.environ.get("FREUD_REJEU_BRAS", ""), n_appels_journal=len(appels), n_captures=len(enregs),
               fin=fin, erreur=erreur, ecart=getattr(r, "ecart", None), tolerances=r.tolerances,
               calages=r.calages, ecarts_taille=r.ecarts_taille,
               compactions_journal=compactions, compactions_rejeu=r.compactions_rejeu,
               elagages_journal=elagages, elagages_rejeu=r.elagages_rejeu,
               duree_s=round(time.time() - t, 1), pool=pool, outils=outils_pool, appels=enregs)
    with gzip.open(sortie, "wt", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("%s : %d/%d appels captures en %.0f s (%s)" % (nom, len(enregs), len(appels), time.time() - t, fin[:120]), flush=True)


def reglages_bras(notebook, bras):
    """Les reglages FREUD_* du bras, tels que le banc parallele les a poses (BRAS_PAR du notebook genere)."""
    nb = json.load(open(notebook, encoding="utf-8"))
    src = "\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"])
    m = re.search(r"BRAS_PAR = (\[.*?\])\n", src, re.S)
    if not m:
        raise SystemExit("BRAS_PAR introuvable dans %s" % notebook)
    d = dict(ast.literal_eval(m.group(1)))
    if bras not in d:
        raise SystemExit("bras %s absent de %s (%s)" % (bras, notebook, sorted(d)))
    return d[bras]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--travail", help="(interne) rejoue ce journal")
    ap.add_argument("--sortie")
    ap.add_argument("--banc")
    ap.add_argument("--notebook")
    ap.add_argument("--bras")
    ap.add_argument("--jeux", default="", help="prefixes de jeux, separes par des virgules (defaut : tous)")
    ap.add_argument("--dest", default=os.path.join(RACINE, "data", "lora", "contextes"))
    ap.add_argument("--paralleles", type=int, default=3)
    ap.add_argument("--refaire", action="store_true", help="rejouer aussi les parties deja ecrites")
    a = ap.parse_args()
    if a.travail:
        return travail(a.travail, a.sortie)
    regl = reglages_bras(a.notebook, a.bras)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in regl.items()})
    # le banc parallele posait aussi ces reglages ; pour le rejeu : sans ordonnanceur, sans journal, sans flux
    env.update(FREUD_FLUX="0", FREUD_PLACES="0", FREUD_JOURNAL="", FREUD_LLM_FAUX="0", FREUD_REJEU_BRAS=a.bras,
               PYTHONIOENCODING="utf-8", FREUD_REJEU_PLAFOND_REPL="1")     # plafond memoire du REPL (cale_windows)
    env["PYTHONPATH"] = os.pathsep.join([CALE, RACINE, env.get("PYTHONPATH", "")])
    jdir = os.path.join(a.banc, a.bras, "journal")
    jeux = sorted(f for f in os.listdir(jdir) if f.endswith(".jsonl"))
    if a.jeux:
        pref = a.jeux.split(",")
        jeux = [f for f in jeux if any(f.startswith(p) for p in pref)]
    dest = os.path.join(a.dest, os.path.basename(a.banc.rstrip("/\\")) + "_" + a.bras)
    os.makedirs(dest, exist_ok=True)
    attente, actifs = list(jeux), []
    t = time.time()
    while attente or actifs:
        while attente and len(actifs) < a.paralleles:
            f = attente.pop(0)
            out = os.path.join(dest, f[: -len(".jsonl")] + ".json.gz")
            if os.path.exists(out) and not a.refaire:
                continue
            journal_p = open(out + ".log", "w", encoding="utf-8")
            pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--travail", os.path.join(jdir, f), "--sortie", out],
                                  env=env, cwd=RACINE, stdout=journal_p, stderr=subprocess.STDOUT)
            actifs.append((pr, f, journal_p))
        for x in list(actifs):
            if x[0].poll() is not None:
                x[2].close()
                actifs.remove(x)
                print(open(x[2].name, encoding="utf-8", errors="replace").read().strip().splitlines()[-1:] or [x[1] + " : (rien)"],
                      flush=True)
        time.sleep(1)
    print("bras %s : %d parties en %.0f s -> %s" % (a.bras, len(jeux), time.time() - t, dest))


if __name__ == "__main__":
    main()
