# -*- coding: utf-8 -*-
"""
L'APPRENANT DE REGLES TENU PAR LE CODE (17/10, v0) — relecture n° 6 (Argon et Sonnet, convergents)

POURQUOI
  Le banc C (17/10) l'a montre : Qwen ne conclut pas seul un long raisonnement (0 `predict` sur 42, 41 reponses coupees
  a 32 768 jetons). Les raisonneurs de pointe, eux, retrouvent la regle exacte de 40 transitions (Sonnet 79/80, Argon
  78/80). Leur methode (etudiee le 16/10) est en grande partie de la COMPTABILITE : ce qui change, de combien, a quel
  cout, dans quel etat. Cette comptabilite, le code la fait sans se tromper ; le modele n'aura plus qu'a nommer et
  choisir. « Le modele nomme et choisit, le code ajuste, compte, departage et planifie » (Sonnet).

CE QUE FAIT LA v0 : trois GABARITS, ajustes par le code sur les transitions observees (g0, action, x, y, g1)
  1. LA JAUGE : un groupe de cases qui passe d'une couleur a une autre, un pas a la fois, le long d'une ligne ; le
     code apprend le groupe, le pas, et quelles actions la font avancer.
  2. LES OBJETS QUI SE DEPLACENT : un objet (une ou plusieurs couleurs) translate d'un vecteur fixe par action, sauf
     s'il est bloque ; le code apprend le vecteur, les couleurs qu'il peut recouvrir, et ce qu'il laisse derriere lui.
  3. LE CLIC QUI RECOLORE : l'objet clique change de couleur selon une table apprise (bascule, cycle).
  Le reste du plateau ne change pas. predit(g0, action, x, y) -> g1 compose les trois.

LA MESURE (analyse/banc_apprenant.py) : 25 jeux, 40 transitions pour apprendre, 20 RETENUES pour juger, a l'image
exacte, sans aucun modele de langage. Critere de Sonnet pour aller plus loin : >= 90 % sur >= 40 % des jeux.
"""
import collections

import numpy as np

DIRECTIONS = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}


def composantes(g, couleurs=None):
    """Composantes 4-connexes de meme couleur : liste de (couleur, tableau des cases (n, 2))."""
    h, w = g.shape
    vu = np.zeros((h, w), bool)
    out = []
    for r in range(h):
        for c in range(w):
            if vu[r, c]:
                continue
            col = int(g[r, c])
            if couleurs is not None and col not in couleurs:
                vu[r, c] = True
                continue
            pile, cases = [(r, c)], []
            vu[r, c] = True
            while pile:
                a, b = pile.pop()
                cases.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and not vu[x, y] and g[x, y] == col:
                        vu[x, y] = True
                        pile.append((x, y))
            out.append((col, np.array(cases)))
    return out


def _forme(cases):
    m = cases.min(0)
    return frozenset(map(tuple, (cases - m).tolist()))


class Apprenant(object):
    def __init__(self):
        self.jauge = None              # dict(groupe, pas, avant, apres, depart, actions)
        self.mobiles = {}              # action -> list of dict(couleurs, forme, v, passables, fond)
        self.clics = {}                # couleur cliquee -> couleur nouvelle
        self.tailles_clic = {}         # couleur cliquee -> tailles d'objets vues recolorees
        self.notes = []

    # ------------------------------------------------------------------ apprendre
    def ajuste(self, T):
        """T : liste de dict(g0, a, x, y, g1) (numpy), dans l'ordre du jeu (des trous possibles) ; t = nombre
        d'actions deja jouees sur le niveau avant la transition (sinon : sa place dans la liste)."""
        self.barre = None
        # ce qu'il y a SOUS les objets (g50t : la case liberee redevient celle d'avant, pas un fond unique) : la
        # couleur la plus frequente de chaque case dans l'historique (l'objet ne fait qu'y passer)
        cpt = np.zeros((16,) + T[0]["g0"].shape, np.int32)
        for t in T:
            for g in (t["g0"], t["g1"]):
                np.add.at(cpt, (np.clip(g, 0, 15), *np.indices(g.shape)), 1)
        self.dessous = cpt.argmax(0)
        self._ajuste_barre(T)
        if self.barre is None:
            self._ajuste_jauge(T)
        reste = [self._sans_jauge(t) for t in T]
        self._ajuste_mobiles(T, reste)
        self._ajuste_jumeaux(T, reste)
        self._ajuste_clics(T, reste)
        return self

    def _ajuste_jumeaux(self, T, masques):
        """PLUSIEURS OBJETS IDENTIQUES, chacun son vecteur (m0r0 : la fleche droite rapproche deux carres en miroir,
        la fleche bas les descend ensemble). Chaque objet est repere par son RANG (tri par colonne puis ligne) ; le
        code apprend, par action, la couleur, la forme et le vecteur de chaque rang."""
        obs = collections.defaultdict(list)
        for t, m in zip(T, masques):
            a = int(t["a"])
            if a == 6 or not m.any() or a in self.mobiles:
                continue
            g0, g1 = t["g0"], t["g1"]
            for col in set(int(v) for v in g0[m]) & set(int(v) for v in g1[m]):
                c0 = [cs for cc, cs in composantes(np.where(g0 == col, 1, 0)) if cc == 1 and m[tuple(cs.T)].any()]
                c1 = [cs for cc, cs in composantes(np.where(g1 == col, 1, 0)) if cc == 1 and m[tuple(cs.T)].any()]
                if len(c0) < 2 or len(c0) != len(c1) or len(c0) > 6:
                    continue
                formes = set(_forme(cs) for cs in c0) | set(_forme(cs) for cs in c1)
                if len(formes) != 1 or int((g0 == col).sum()) > sum(len(cs) for cs in c0) + 4:
                    continue                          # des objets identiques, et pas un decor de la meme couleur
                c0 = sorted(c0, key=lambda cs: (int(cs[:, 1].min()), int(cs[:, 0].min())))
                vs, libres = [], list(c1)
                for cs in c0:                          # appariement au plus proche
                    j = min(range(len(libres)), key=lambda k: abs(libres[k].min(0) - cs.min(0)).sum())
                    vs.append(tuple(int(x) for x in libres.pop(j).min(0) - cs.min(0)))
                if any(v != (0, 0) for v in vs):
                    obs[a].append((col, next(iter(formes)), tuple(vs)))
        self.jumeaux = {}
        for a, L in obs.items():
            (col, forme, vs), n = collections.Counter(L).most_common(1)[0]
            if n >= 2:
                self.jumeaux[a] = dict(couleur=col, forme=forme, vs=vs)
                self.notes.append("ACTION%d moves %d identical objects of color %d by %s" % (a, len(vs), col,
                                                                                            list(vs)))

    def _ajuste_jauge(self, T):
        """Un groupe de k cases (avant -> apres), qui avance d'un pas fixe d'une transition a l'autre."""
        evts = []
        for i, t in enumerate(T):
            ch = np.argwhere(t["g0"] != t["g1"])
            paires = collections.defaultdict(list)
            for r, c in ch:
                paires[(int(t["g0"][r, c]), int(t["g1"][r, c]))].append((int(r), int(c)))
            evts.append(paires)
        # candidats : une paire de couleurs (a -> b) jamais inversee (b -> a), qui touche peu de cases a la fois
        compte = collections.Counter()
        for p in evts:
            for (a, b), cases in p.items():
                if len(cases) <= 8:
                    compte[(a, b)] += 1
        meilleur = None
        for (a, b), n in compte.most_common():
            if n < max(3, len(T) // 4):
                break
            if any((b, a) in p and len(p[(b, a)]) <= 8 for p in evts):
                continue
            groupes = [(i, sorted(p[(a, b)])) for i, p in enumerate(evts) if (a, b) in p and len(p[(a, b)]) <= 8]
            k = collections.Counter(len(g) for _, g in groupes).most_common(1)[0][0]
            groupes = [(i, g) for i, g in groupes if len(g) == k]
            if len(groupes) < 3:
                continue
            # pas entre deux groupes successifs observes (rapporte au nombre de transitions entre eux)
            pas = collections.Counter()
            for (i, g), (j, h) in zip(groupes, groupes[1:]):
                d = (h[0][0] - g[0][0], h[0][1] - g[0][1])
                n_av = j - i
                if n_av > 0 and d[0] % n_av == 0 and d[1] % n_av == 0:
                    pas[(d[0] // n_av, d[1] // n_av)] += 1
            if not pas:
                continue
            u, nu = pas.most_common(1)[0]
            if u == (0, 0) or nu < max(2, (len(groupes) - 1) // 2):
                continue
            forme = [(r - groupes[0][1][0][0], c - groupes[0][1][0][1]) for r, c in groupes[0][1]]
            meilleur = dict(avant=a, apres=b, pas=u, forme=forme, depart=groupes[0][1][0], k=k,
                            vus=set(i for i, _ in groupes))
            break
        if meilleur is None:
            return
        # quelles actions la font avancer
        par_action = collections.defaultdict(lambda: [0, 0])
        for i, t in enumerate(T):
            par_action[self._sorte(t)][0] += 1
            par_action[self._sorte(t)][1] += i in meilleur["vus"]
        meilleur["actions"] = {s: (v[1] / float(v[0])) >= 0.5 for s, v in par_action.items()}
        self.jauge = meilleur
        self.notes.append("GAUGE: %d cell(s) %d->%d per step, moving by %s" % (meilleur["k"], meilleur["avant"],
                                                                                 meilleur["apres"], meilleur["pas"]))

    def _ajuste_barre(self, T, n_paires=10, n_q=241, n_phi=100):
        """LA BARRE A L'ECHELLE (17/10) : une jauge de L unites qui se vide en M actions n'avance pas d'un pas fixe,
        mais de floor(q t + phi) unites apres t actions (ka59 : q ~ 0,68, d'ou des +0 intercales ; sp80 : ~2,1 ;
        g50t : 0,5 ; tu93 : ~1,27). Le code apprend la barre (axe, epaisseur, sens), puis q, phi et l'origine, sur
        le nombre d'unites videes apres chaque transition ; t est le compteur d'actions du niveau."""
        compte, cases = collections.Counter(), collections.defaultdict(set)
        for t in T:
            ch = np.argwhere(t["g0"] != t["g1"])
            par = collections.defaultdict(list)
            for r, c in ch:
                par[(int(t["g0"][r, c]), int(t["g1"][r, c]))].append((int(r), int(c)))
            for p, cs in par.items():
                if len(cs) <= 12:
                    compte[p] += 1
                    cases[p] |= set(cs)
        for (a, b), n in compte.most_common(n_paires):
            if n < max(4, len(T) // 4):
                break
            tout = np.array(sorted(cases[(a, b)]))
            if len(tout) < 3:
                continue
            for axe in (1, 0):                       # 1 : barre horizontale (unites = colonnes) ; 0 : verticale
                travers = 1 - axe
                # la ligne dominante (ka59, g50t : la meme paire de couleurs change aussi ailleurs)
                mode = collections.Counter(tout[:, travers].tolist()).most_common(1)[0][0]
                B = tout[np.abs(tout[:, travers] - mode) <= 3]
                if len(B) < 3 or B[:, travers].max() - B[:, travers].min() > 3:
                    continue
                bande = list(range(int(B[:, travers].min()), int(B[:, travers].max()) + 1))
                g = T[0]["g0"]

                def unite(p):
                    return [(p, q) if axe == 0 else (q, p) for q in bande]

                def etat(gr, p):
                    v = [int(gr[x, y]) for x, y in unite(p)]
                    return "plein" if all(x == a for x in v) else ("vide" if all(x == b for x in v) else None)
                lo, hi = int(B[:, axe].min()), int(B[:, axe].max())
                n_ax = g.shape[axe]
                while lo - 1 >= 0 and etat(g, lo - 1):
                    lo -= 1
                while hi + 1 < n_ax and etat(g, hi + 1):
                    hi += 1
                # sens : les unites videes d'abord sont celles d'un bout
                prem = {}
                for i, t in enumerate(T):
                    for x, y in np.argwhere((t["g0"] == a) & (t["g1"] == b)):
                        p = int(y) if axe == 1 else int(x)
                        prem.setdefault(p, i)
                if len(prem) < 2:
                    continue
                ps = sorted(prem)
                montant = np.corrcoef(ps, [prem[p] for p in ps])[0, 1] > 0 if len(set(prem.values())) > 1 else True
                ordre = list(range(lo, hi + 1)) if montant else list(range(hi, lo - 1, -1))

                def videes(gr):
                    k = 0
                    for p in ordre:
                        e = etat(gr, p)
                        if e == "vide":
                            k += 1
                        elif e == "plein":
                            break
                        else:
                            return None
                    return k
                obs = []
                for i, t in enumerate(T):
                    s = videes(t["g1"])
                    if s is not None:
                        obs.append((int(t.get("t", i)) + 1, s))
                if len(obs) < max(4, len(T) // 3):
                    continue
                ts = np.array([o[0] for o in obs], float)
                ss = np.array([o[1] for o in obs], float)
                if np.ptp(ts) == 0:
                    continue
                pente = np.polyfit(ts, ss, 1)[0]
                if pente < 0.1:
                    continue                         # une barre qui n'avance presque pas n'est pas une jauge
                meilleur = None
                for q in np.linspace(max(0.05, pente * 0.9), pente * 1.1 + 0.01, n_q):
                    for phi in np.linspace(0, 0.999, n_phi):
                        base = ss - np.floor(q * ts + phi)
                        c0 = collections.Counter(base.astype(int)).most_common(1)[0][0]
                        bons = int((base == c0).sum())
                        if meilleur is None or bons > meilleur[0]:
                            meilleur = (bons, float(q), float(phi), int(c0))
                if meilleur and meilleur[0] >= 0.85 * len(obs):
                    self.barre = dict(avant=a, apres=b, axe=axe, bande=bande, ordre=ordre, q=meilleur[1],
                                      phi=meilleur[2], c0=meilleur[3], ajuste="%d/%d" % (meilleur[0], len(obs)))
                    self.jauge = dict(avant=a, apres=b)            # pour retirer ses cases du reste
                    self.notes.append("GAUGE BAR %d->%d, %d units, %.3f units per action (fit %s)" % (
                        a, b, len(ordre), meilleur[1], self.barre["ajuste"]))
                    return

    def reste_barre(self, g):
        """Unites encore pleines de la barre dans g, et le pas moyen par action (q) : de quoi dire au modele combien
        d'actions il lui reste avant le GAME OVER. (None si aucune barre n'a ete apprise.)"""
        br = self.barre
        if br is None:
            return None
        pleines = 0
        for p in br["ordre"]:
            cs = [(p, q) if br["axe"] == 0 else (q, p) for q in br["bande"]]
            if all(int(g[x, y]) == br["avant"] for x, y in cs):
                pleines += 1
        return pleines, br["q"], len(br["ordre"])

    def _predit_barre(self, g0, g, t):
        br = self.barre
        s = br["c0"] + int(np.floor(br["q"] * (t + 1) + br["phi"]))
        for k, p in enumerate(br["ordre"]):
            v = br["apres"] if k < s else br["avant"]
            for q in br["bande"]:
                x, y = (p, q) if br["axe"] == 0 else (q, p)
                if g0[x, y] in (br["avant"], br["apres"]):
                    g[x, y] = v

    @staticmethod
    def _sorte(t):
        return int(t["a"])

    def _cases_jauge(self, g):
        """Les cases du prochain pas de la jauge dans g (ou None si elle est finie)."""
        j = self.jauge
        h, w = g.shape

        def groupe(s):
            r, c = j["depart"][0] + s * j["pas"][0], j["depart"][1] + s * j["pas"][1]
            cs = [(r + dr, c + dc) for dr, dc in j["forme"]]
            return cs if all(0 <= a < h and 0 <= b < w for a, b in cs) else None

        def etat(cs):
            if cs is None:
                return None
            v = [int(g[a, b]) for a, b in cs]
            if all(x == j["avant"] for x in v):
                return "plein"
            if all(x == j["apres"] for x in v):
                return "vide"
            return None
        s = 0
        while s > -64 and etat(groupe(s - 1)):
            s -= 1                                   # le debut de la barre
        while s < 64 and etat(groupe(s)):
            if etat(groupe(s)) == "plein":
                return groupe(s)                     # le premier groupe encore plein, dans le sens de la progression
            s += 1
        return None

    def _sans_jauge(self, t):
        """Le masque des cases changees, sans celles de la jauge."""
        m = t["g0"] != t["g1"]
        if self.jauge:
            j = self.jauge
            m &= ~((t["g0"] == j["avant"]) & (t["g1"] == j["apres"]))
        return m

    def _ajuste_mobiles(self, T, masques):
        """Pour chaque fleche (et espace) : les objets qui ont translate, de quel vecteur."""
        obs = collections.defaultdict(list)
        for t, m in zip(T, masques):
            a = int(t["a"])
            if a == 6 or not m.any():
                obs[a].append(None)
                continue
            g0, g1 = t["g0"], t["g1"]
            couleurs0 = set(int(v) for v in g0[m])
            couleurs1 = set(int(v) for v in g1[m])
            trouve = []
            for col in couleurs0 & couleurs1:
                # les composantes de cette couleur qui touchent le changement, avant et apres ; meme nombre de cases
                # et meme boite (la forme peut changer : tu93 tourne sa marque d'orientation en avancant)
                c0 = [cs for cc, cs in composantes(np.where(g0 == col, 1, 0)) if cc == 1 and m[tuple(cs.T)].any()]
                c1 = [cs for cc, cs in composantes(np.where(g1 == col, 1, 0)) if cc == 1 and m[tuple(cs.T)].any()]
                if len(c0) != 1 or len(c1) != 1 or len(c0[0]) != len(c1[0]) or len(c0[0]) > 600:
                    continue
                v = tuple(int(x) for x in (c1[0].min(0) - c0[0].min(0)))
                if v != (0, 0) and tuple(np.ptp(c0[0], 0)) == tuple(np.ptp(c1[0], 0)):
                    trouve.append((col, v, c0[0], c1[0]))
            if not trouve:
                obs[a].append(None)
                continue
            # le vecteur de la couleur la plus RARE sur le plateau (tu93 : le chemin, couleur 0, s'echange avec
            # l'avatar et « bouge » en sens inverse ; l'avatar, lui, est unique) ; les couleurs qui le partagent
            # forment l'objet ; sa BOITE est le sprite
            uniques = [x for x in trouve if int((g0 == x[0]).sum()) <= 2 * len(x[2])]   # pas un decor repete
            if uniques:
                poids = collections.Counter()
                for x in uniques:
                    poids[x[1]] += len(x[2])
                v = poids.most_common(1)[0][0]       # le vecteur porte par le plus de cases (pas une marque)
            else:
                v = min(trouve, key=lambda x: int((g0 == x[0]).sum()))[1]
            objet = [x for x in trouve if x[1] == v]
            cases0 = np.vstack([x[2] for x in objet])
            (r0, c0_), (r1, c1_) = cases0.min(0), cases0.max(0)
            boite0 = [(r, c) for r in range(r0, r1 + 1) for c in range(c0_, c1_ + 1)]
            boite1 = [(r + v[0], c + v[1]) for r, c in boite0]
            if any(not (0 <= r < g0.shape[0] and 0 <= c < g0.shape[1]) for r, c in boite1):
                obs[a].append(None)
                continue
            dedans = set(boite0)
            nouvelles = [p for p in boite1 if p not in dedans]
            liberees = [p for p in boite0 if p not in set(boite1)]
            sprite = np.array([g1[r, c] for r, c in boite1]).reshape(r1 - r0 + 1, c1_ - c0_ + 1)
            obs[a].append(dict(couleurs=tuple(sorted(x[0] for x in objet)), v=v, taille=len(cases0),
                               forme=_forme(cases0), passables=set(int(g0[r, c]) for r, c in nouvelles),
                               sprite=sprite.tobytes() + bytes(sprite.shape),
                               sprite_arr=sprite,
                               fond=collections.Counter(int(g1[r, c]) for r, c in liberees).most_common(1)[0][0]
                               if liberees else None))
        for a, L in obs.items():
            vus = [x for x in L if x]
            if not vus:
                continue
            cle = collections.Counter((x["couleurs"], x["v"]) for x in vus).most_common(1)[0][0]
            bons = [x for x in vus if (x["couleurs"], x["v"]) == cle]
            passables = set()
            for x in bons:
                passables |= x["passables"]
            fond = collections.Counter(x["fond"] for x in bons if x["fond"] is not None).most_common(1)
            sp = collections.Counter(x["sprite"] for x in bons).most_common(1)[0]
            sprite = next(x["sprite_arr"] for x in bons if x["sprite"] == sp[0]) if sp[1] >= 2 else None
            self.mobiles[a] = dict(couleurs=cle[0], v=cle[1], forme=bons[-1]["forme"], taille=bons[-1]["taille"],
                                   passables=passables, fond=fond[0][0] if fond else None, n=len(bons), sur=len(L),
                                   sprite=sprite)
            self.notes.append("ACTION%d moves the object of colors %s by %s (%d/%d), over colors %s" % (
                a, list(cle[0]), cle[1], len(bons), len(L), sorted(passables)))

    def _ajuste_clics(self, T, masques):
        table = collections.defaultdict(collections.Counter)
        for t, m in zip(T, masques):
            if int(t["a"]) != 6 or not m.any():
                continue
            x, y = int(t["x"]), int(t["y"])
            if not (0 <= y < t["g0"].shape[0] and 0 <= x < t["g0"].shape[1]):
                continue
            c0, c1 = int(t["g0"][y, x]), int(t["g1"][y, x])
            if c0 != c1:
                table[c0][c1] += 1
                # la taille de l'objet clique (lf52 : un clic sur le fond ne recolore pas tout le fond)
                for col, cs in composantes(np.where(t["g0"] == c0, 1, 0)):
                    if col == 1 and any(r == y and c == x for r, c in cs.tolist()):
                        self.tailles_clic.setdefault(c0, set()).add(len(cs))
                        break
        for c0, cpt in table.items():
            self.clics[c0] = cpt.most_common(1)[0][0]
        if self.clics:
            self.notes.append("CLICK recolors the clicked object: %s" % dict(self.clics))

    # ------------------------------------------------------------------ predire
    def predit(self, g0, a, x=None, y=None, t=None):
        g = g0.copy()
        a = int(a)
        if self.barre is not None and t is not None:
            self._predit_barre(g0, g, int(t))
        if a in self.mobiles:
            self._deplace(g0, g, self.mobiles[a])
        elif a in getattr(self, "jumeaux", {}):
            self._deplace_jumeaux(g0, g, self.jumeaux[a])
        if a == 6 and x is not None and y is not None and 0 <= int(y) < g.shape[0] and 0 <= int(x) < g.shape[1]:
            c0 = int(g0[int(y), int(x)])
            if c0 in self.clics:
                for col, cs in composantes(np.where(g0 == c0, 1, 0)):
                    if col == 1 and any((r == int(y) and c == int(x)) for r, c in cs.tolist()):
                        tailles = self.tailles_clic.get(c0, set())
                        if not tailles or min(abs(len(cs) - s) for s in tailles) <= max(2, 0.25 * len(cs)):
                            g[tuple(cs.T)] = self.clics[c0]
                        break
        if self.jauge and self.barre is None and self.jauge["actions"].get(a, True):
            cases = self._cases_jauge(g0)
            if cases:
                for r, c in cases:
                    g[r, c] = self.jauge["apres"]
        return g

    def _deplace_jumeaux(self, g0, g, j):
        cs_all = [cs for cc, cs in composantes(np.where(g0 == j["couleur"], 1, 0)) if cc == 1 and _forme(cs) == j["forme"]]
        if len(cs_all) != len(j["vs"]):
            return
        cs_all = sorted(cs_all, key=lambda cs: (int(cs[:, 1].min()), int(cs[:, 0].min())))
        h, w = g0.shape
        for cs in cs_all:                              # on efface d'abord, puis on pose (les objets peuvent se croiser)
            for r, c in cs.tolist():
                g[r, c] = int(self.dessous[r, c]) if int(self.dessous[r, c]) != j["couleur"] else g0[r, c]
        for cs, v in zip(cs_all, j["vs"]):
            dest = cs + np.array(v)
            if (dest < 0).any() or (dest[:, 0] >= h).any() or (dest[:, 1] >= w).any():
                dest = cs
            g[tuple(dest.T)] = j["couleur"]

    def _deplace(self, g0, g, mob):
        cols = set(mob["couleurs"])
        masque = np.isin(g0, list(cols))
        cands = []
        for col, cs in composantes(masque.astype(np.int8)):
            if col != 1:
                continue
            if _forme(cs) == mob["forme"] or (len(cs) == mob["taille"] and
                                               tuple(np.ptp(cs, 0)) == tuple(np.ptp(np.array(list(mob["forme"])), 0))):
                cands.append(cs)
        if len(cands) != 1:
            return
        cs = cands[0]
        (r0, c0), (r1, c1) = cs.min(0), cs.max(0)
        boite0 = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        v = mob["v"]
        boite1 = [(r + v[0], c + v[1]) for r, c in boite0]
        h, w = g0.shape
        if any(not (0 <= r < h and 0 <= c < w) for r, c in boite1):
            return
        dedans = set(boite0)
        if any(int(g0[p]) not in mob["passables"] for p in boite1 if p not in dedans):
            return                                   # bloque
        sprite = mob.get("sprite")
        if sprite is None or sprite.shape != (r1 - r0 + 1, c1 - c0 + 1):
            sprite = g0[r0:r1 + 1, c0:c1 + 1].copy()
        arrivee = set(boite1)
        if mob["fond"] is not None:
            objet = set(mob["couleurs"]) | set(int(v) for v in np.unique(sprite))
            for p in boite0:
                if p not in arrivee:
                    d = int(self.dessous[p]) if getattr(self, "dessous", None) is not None else mob["fond"]
                    g[p] = d if d not in objet else mob["fond"]
        g[r0 + v[0]:r1 + v[0] + 1, c0 + v[1]:c1 + v[1] + 1] = sprite
