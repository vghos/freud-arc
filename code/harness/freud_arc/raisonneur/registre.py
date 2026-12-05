# -*- coding: utf-8 -*-
"""
LE REGISTRE DES EFFETS — CE QUE LE CODE A MESURE, RESUME POUR LE RAISONNEUR

POURQUOI (lecon du premier essai sur Kaggle, 12/10/2026, agent v1 : 0,07 %,
contre 0,26 % pour l'explorateur seul au meme budget de 400 actions)
  Le raisonneur recevait l'etat et UNE transition, et rendait UN geste par
  appel : 30 appels de ~140 s ont joue ~30 actions, et ses « regles » ne
  faisaient que repeter la consigne (« le but est un objet a cliquer »). Il
  n'avait pas la matiere pour induire quoi que ce soit.
  Un humain qui decouvre un jeu essaie chaque bouton, note ce qui se passe, puis
  reflechit sur l'ENSEMBLE de ses notes. Le registre est ce carnet de notes :
  tenu par le code, a chaque action, sans rien couter en temps de GPU.

CE QU'IL NOTE, PAR CATEGORIE D'ACTION
  (ACTION1..7 ; pour le clic, la categorie de l'objet clique : couleur et taille)
  - essais, et combien ont change l'image HORS interface ;
  - deplacement de l'avatar (par OBJETS apparies, pas par couleur) ;
  - objets apparus / disparus, cases changees (mediane) ;
  - niveaux franchis et GAME_OVER qui l'ont suivie.
  Et, a part :
  - l'INTERFACE : les LIGNES (ou colonnes) qui changent a presque chaque action.
    Par lignes et non par cases (defaut trouve le 12/10 sur ls20) : la jauge
    d'energie raccourcit de 2 cases a chaque geste, mais jamais aux memes
    cases ; aucune case prise seule ne change souvent, la ligne, si ;
  - les EVENEMENTS : les gestes qui ont precede chaque niveau franchi et chaque
    GAME_OVER. C'est la que se lit le but.
"""

from collections import Counter, defaultdict, deque

import numpy as np

from .. import perception as P

HEX = "0123456789abcdef"
DIRECTIONNELLES = ("ACTION1", "ACTION2", "ACTION3", "ACTION4")


def deplacement_objets(o0, o1):
    """Les OBJETS qui se sont deplaces ensemble : l'avatar.

    Par objets et non par couleur (defaut trouve le 12/10 sur ls20) : l'avatar y
    porte deux couleurs (c et 9), et la couleur 9 existe aussi dans des objets
    immobiles — la moyenne par couleur diluait le pas (2 cases au lieu de 5).
    Chaque objet d'avant est apparie a l'objet d'apres de meme couleur et meme
    taille le plus proche ; le deplacement le plus frequent parmi ceux qui ont
    bouge est celui de l'avatar. Rend (parties [(couleur, taille, boite)], (dl, dc))
    ou ([], None)."""
    libres = list(range(len(o1)))
    bouges = []
    for a in o0:
        cand = [j for j in libres if o1[j]["couleur"] == a["couleur"] and o1[j]["taille"] == a["taille"]]
        if not cand:
            continue
        j = min(cand, key=lambda k: abs(o1[k]["boite"][0] - a["boite"][0]) + abs(o1[k]["boite"][1] - a["boite"][1]))
        libres.remove(j)
        d = (o1[j]["boite"][0] - a["boite"][0], o1[j]["boite"][1] - a["boite"][1])
        if d != (0, 0):
            bouges.append((o1[j], d))
    if not bouges:
        return [], None
    ds = [d for _, d in bouges]
    d = max(set(ds), key=ds.count)
    return [(b["couleur"], b["taille"], b["boite"]) for b, dd in bouges if dd == d], d


def union_boites(boites):
    return (min(b[0] for b in boites), min(b[1] for b in boites), max(b[2] for b in boites), max(b[3] for b in boites))


class Registre(object):
    def __init__(self):
        self.stats = defaultdict(lambda: dict(essais=0, effet=0, cases=[], dep=Counter(), apparus=0, disparus=0,
                                              niveaux=0, game_over=0))
        self.freq_lignes = None          # combien de transitions ont change chaque ligne
        self.freq_cols = None
        self.n_trans = 0
        self.recents = deque(maxlen=12)  # (geste, resume court)
        self.evenements = []             # niveau franchi / GAME_OVER + gestes qui precedent
        self.avatar_parties = []         # [(couleur, taille)] des objets qui forment l'avatar
        self.avatar_boite = None         # derniere boite connue de l'avatar (union des parties)
        self.pas_avatar = {}             # action -> (dl, dc) le plus frequent

    # ------------------------------------------------------------ categorie
    @staticmethod
    def categorie(g0, action_nom, data):
        if action_nom == "ACTION6" and data:
            x, y = int(data["x"]), int(data["y"])
            if 0 <= y < g0.shape[0] and 0 <= x < g0.shape[1]:
                col = int(g0[y, x])
                if col == P.couleur_de_fond(g0):
                    return "click on background"
                for o in P.objets(g0):
                    if o["boite"][0] <= y <= o["boite"][2] and o["boite"][1] <= x <= o["boite"][3]:
                        if any((o["cases"][:, 0] == y) & (o["cases"][:, 1] == x)):
                            return "click on color=%s size=%d" % (HEX[o["couleur"] % 16], o["taille"])
                return "click on color=%s" % HEX[col % 16]
        return action_nom

    def interface(self, forme=None):
        """Masque de l'interface : lignes (ou colonnes) changees a plus de 70 % des
        transitions, apres 8 transitions. Plafond : si plus d'un quart des lignes
        changent ainsi, c'est le jeu lui-meme qui bouge, pas une interface."""
        if self.freq_lignes is None or self.n_trans < 8:
            return None
        h, w = len(self.freq_lignes), len(self.freq_cols)
        lig = (self.freq_lignes / self.n_trans) > 0.7
        col = (self.freq_cols / self.n_trans) > 0.7
        if lig.sum() > h / 4:
            lig[:] = False
        if col.sum() > w / 4:
            col[:] = False
        if not lig.any() and not col.any():
            return None
        return lig[:, None] | col[None, :]

    # ------------------------------------------------------------ noter
    def note(self, g0, g1, action_nom, data, niveau0, niveau1, etat1):
        cat = self.categorie(g0, action_nom, data)
        s = self.stats[cat]
        s["essais"] += 1
        geste = action_nom + ("(x=%d,y=%d)" % (data["x"], data["y"]) if data else "")
        if niveau1 > niveau0:
            s["niveaux"] += 1
            self.evenements.append("LEVEL %d WON right after: %s"
                                   % (niveau0 + 1, " ; ".join(g for g, _ in list(self.recents)[-8:] + [(geste, "")])))
            self.recents.clear()
            self.freq_lignes = self.freq_cols = None
            self.n_trans = 0
            self.avatar_boite = None
            return
        if etat1 == "GAME_OVER":
            s["game_over"] += 1
            self.evenements.append("GAME OVER right after: %s"
                                   % " ; ".join(g for g, _ in list(self.recents)[-8:] + [(geste, "")]))
            self.recents.append((geste, "game over"))
            return
        if g0.shape != g1.shape:
            self.recents.append((geste, "board changed size"))
            s["effet"] += 1
            return
        m = g0 != g1
        if self.freq_lignes is None or len(self.freq_lignes) != m.shape[0] or len(self.freq_cols) != m.shape[1]:
            self.freq_lignes, self.freq_cols, self.n_trans = np.zeros(m.shape[0]), np.zeros(m.shape[1]), 0
        self.freq_lignes += m.any(axis=1)
        self.freq_cols += m.any(axis=0)
        self.n_trans += 1
        hud = self.interface()
        n_hors = int((m & ~hud).sum()) if hud is not None else int(m.sum())
        s["cases"].append(n_hors)
        if n_hors > 0:
            s["effet"] += 1
        fond = P.couleur_de_fond(g1)
        o0 = P.objets(g0, fond, taille_max=400)
        o1 = P.objets(g1, fond, taille_max=400)
        parties, d = deplacement_objets(o0, o1) if n_hors > 0 else ([], None)
        resume = "%d cells" % n_hors
        if d is not None:
            s["dep"][d] += 1
            resume += ", objects %s moved by (dr=%+d, dc=%+d)" % (
                "+".join("%s/%d" % (HEX[c % 16], t) for c, t, _ in parties), d[0], d[1])
            if action_nom in DIRECTIONNELLES:
                self.avatar_parties = [(c, t) for c, t, _ in parties]
                self.avatar_boite = union_boites([b for _, _, b in parties])
                self.pas_avatar[action_nom] = s["dep"].most_common(1)[0][0]
        if len(o1) > len(o0):
            s["apparus"] += 1
        elif len(o1) < len(o0):
            s["disparus"] += 1
        self.recents.append((geste, resume))

    # ------------------------------------------------------------ resumer
    def resume(self):
        lignes = ["MEASURED EFFECTS (by the code, over all actions so far; 'cells' excludes the interface):"]
        for cat, s in sorted(self.stats.items(), key=lambda kv: -kv[1]["essais"])[:24]:
            med = int(np.median(s["cases"])) if s["cases"] else 0
            dep = ""
            if s["dep"]:
                (d, k), = s["dep"].most_common(1)
                dep = ", main move (dr=%+d, dc=%+d) in %d/%d" % (d[0], d[1], k, s["essais"])
            extra = []
            if s["apparus"]:
                extra.append("objects appeared %dx" % s["apparus"])
            if s["disparus"]:
                extra.append("objects disappeared %dx" % s["disparus"])
            if s["niveaux"]:
                extra.append("LEVEL WON %dx" % s["niveaux"])
            if s["game_over"]:
                extra.append("GAME OVER %dx" % s["game_over"])
            lignes.append("- %s: tried %d, changed the board %d times (median %d cells)%s%s"
                          % (cat, s["essais"], s["effet"], med, dep, (", " + ", ".join(extra)) if extra else ""))
        hud = self.interface()
        if hud is not None and hud.any():
            r, c = np.nonzero(hud)
            lignes.append("INTERFACE: rows %d-%d / cols %d-%d change at almost every action (a counter, timer or energy bar)."
                          % (r.min(), r.max(), c.min(), c.max()))
        if self.avatar_parties:
            lignes.append("AVATAR (objects moved by ACTION1-4): %s ; last box %s ; steps: %s"
                          % ("+".join("color %s size %d" % (HEX[c % 16], t) for c, t in self.avatar_parties),
                             "(r%d-%d, c%d-%d)" % (self.avatar_boite[0], self.avatar_boite[2], self.avatar_boite[1],
                                                   self.avatar_boite[3]) if self.avatar_boite else "?",
                             ", ".join("%s=(%+d,%+d)" % (a, d[0], d[1]) for a, d in sorted(self.pas_avatar.items()))))
        if self.evenements:
            lignes.append("EVENTS:")
            lignes += ["- " + e for e in self.evenements[-6:]]
        if self.recents:
            lignes.append("LAST ACTIONS (oldest first): " + " | ".join("%s -> %s" % gr for gr in self.recents))
        return chr(10).join(lignes)
