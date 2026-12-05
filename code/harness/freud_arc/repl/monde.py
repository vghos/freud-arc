# -*- coding: utf-8 -*-
"""
LE MODELE DU MONDE TENU PAR LE CODE (v4.5) — L'AVATAR, SON PAS, CE QUI LE BLOQUE

POURQUOI (relectures n° 2, unanimes, 13/10/2026)
  Deux modeles (Qwen3.6-35B-A3B, Qwen3.8-27B), treize jeux : ZERO appel spontane a
  check(predict) ou plan(). « Ne le lui demandez pas : inversez le controle » (Kimi).
  C'est donc le CODE qui apprend, apres chaque transition, ce qui se laisse apprendre
  sans comprendre le but : quel objet suit les fleches, de combien de cases, sur quelles
  couleurs il passe, contre lesquelles il bute. Le LLM n'a plus qu'a choisir OU aller ;
  goto(ligne, colonne) calcule le plus court chemin dans ce modele et le joue.

C'EST NOTRE LECTURE DE JEPA, A L'ECHELLE DE CE PROBLEME
  - la representation abstraite : l'avatar (un motif de cases) et la carte des couleurs
    passables / bloquantes, pas les 4 096 cases ;
  - le predicteur : « la fleche d deplace l'avatar de pas(d) si les cases d'arrivee sont
    passables » ;
  - la verification : chaque mouvement joue confirme ou corrige le modele (un pas bloque
    apprend une couleur bloquante) ;
  - la planification : une recherche en largeur sur les positions de l'avatar.
  Le modele survit aux niveaux (memes avatar et couleurs, plateau plus grand) : c'est le
  transfert qui paie, puisque le niveau k pese k.

CE QUE LE MODELE NE FAIT PAS (VOLONTAIREMENT)
  Il suppose le plateau immobile pendant le trajet (portes, objets pousses, ennemis : le
  premier pas qui ne fait pas ce qu'il prevoit arrete la sequence — act() s'en charge — et
  la transition observee corrige le modele). Il ne devine aucun but.
"""

from collections import Counter, deque

import numpy as np

DIRECTIONS = {"ACTION1": (-1, 0), "ACTION2": (1, 0), "ACTION3": (0, -1), "ACTION4": (0, 1)}


def _composantes(g, fond):
    """Composantes 4-connexes par couleur, hors fond : [(couleur, [(r, c), ...])]."""
    L = np.asarray(g).tolist()
    h = len(L)
    w = len(L[0]) if h else 0
    vu = [[False] * w for _ in range(h)]
    out = []
    for r in range(h):
        for c in range(w):
            if vu[r][c] or L[r][c] == fond:
                continue
            col = L[r][c]
            pile, cases = [(r, c)], []
            vu[r][c] = True
            while pile:
                a, b = pile.pop()
                cases.append((a, b))
                for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= x < h and 0 <= y < w and not vu[x][y] and L[x][y] == col:
                        vu[x][y] = True
                        pile.append((x, y))
            out.append((col, cases))
    return out


def _signature(cases):
    r0 = min(a for a, _ in cases)
    c0 = min(b for _, b in cases)
    return tuple(sorted((a - r0, b - c0) for a, b in cases)), (r0, c0)


def objets_deplaces(g0, g1, masque=None):
    """Les objets (couleur + forme) presents dans g0 et retrouves deplaces dans g1 : [(couleur, cases0, dr, dc)].
    Seules les composantes qui touchent un changement comptent ; la jauge (masque) est ignoree."""
    g0, g1 = np.asarray(g0), np.asarray(g1)
    if g0.shape != g1.shape:
        return []
    m = g0 != g1
    if masque is not None:
        m &= ~masque
    if not m.any():
        return []
    v, n = np.unique(g0, return_counts=True)
    fond = int(v[np.argmax(n)])
    ml = m.tolist()
    avant = [(c, cs) for c, cs in _composantes(g0, fond) if any(ml[r][q] for r, q in cs)]
    apres = [(c, cs) for c, cs in _composantes(g1, fond) if any(ml[r][q] for r, q in cs)]
    index = {}
    for c, cs in apres:
        sig, pos = _signature(cs)
        index.setdefault((c, sig), []).append(pos)
    out = []
    for c, cs in avant:
        sig, pos = _signature(cs)
        cands = [p for p in index.get((c, sig), []) if p != pos]
        if cands:
            p = min(cands, key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
            out.append((c, cs, p[0] - pos[0], p[1] - pos[1]))
    return out


class ModeleAvatar(object):
    """Ce que le code sait de l'avatar : motif, pas par fleche, couleurs passables et bloquantes."""

    def __init__(self):
        self.pas = {}                      # code d'action -> (dr, dc) le plus frequent
        self._votes = {}                   # code -> Counter((dr, dc))
        self.motif = None                  # {(dr, dc) relatif: couleur} : l'apparence de l'avatar
        self.pos = None                    # coin haut-gauche courant du motif
        self.passables = Counter()         # couleur -> fois ou l'avatar est arrive dessus
        self.bloquantes = Counter()        # couleur -> fois ou elle etait devant un pas bloque
        self.mouvements = 0                # pas reussis observes
        self.blocages = 0

    # ---------------------------------------------------------------- apprendre
    def observe(self, g0, code, g1, masque=None):
        """Une transition jouee. Rend True si elle a appris quelque chose sur l'avatar."""
        if code not in DIRECTIONS:
            return False
        g0, g1 = np.asarray(g0), np.asarray(g1)
        sens = DIRECTIONS[code]
        bouges = [(c, cs, dr, dc) for c, cs, dr, dc in objets_deplaces(g0, g1, masque)
                  if (dr, dc) != (0, 0) and _meme_sens((dr, dc), sens)]
        if bouges:
            # l'avatar : les objets qui ont fait le deplacement le plus frequent de cette transition
            d = Counter((dr, dc) for _, _, dr, dc in bouges).most_common(1)[0][0]
            cases = [(r, c) for col, cs, dr, dc in bouges if (dr, dc) == d for r, c in cs]
            couleurs = {(r, c): int(g0[r, c]) for r, c in cases}
            r0 = min(r for r, _ in cases)
            c0 = min(c for _, c in cases)
            self.motif = {(r - r0, c - c0): v for (r, c), v in couleurs.items()}
            self.pos = (r0 + d[0], c0 + d[1])
            self._votes.setdefault(code, Counter())[d] += 1
            self.pas[code] = self._votes[code].most_common(1)[0][0]
            self.mouvements += 1
            # les cases d'arrivee qui n'etaient pas deja sous l'avatar : leur couleur AVANT est passable
            avant = set(cases)
            for (r, c) in cases:
                rr, cc = r + d[0], c + d[1]
                if (rr, cc) not in avant and 0 <= rr < g0.shape[0] and 0 <= cc < g0.shape[1]:
                    self.passables[int(g0[rr, cc])] += 1
            return True
        # aucun deplacement : si l'avatar est connu, il a bute ; les cases devant lui sont bloquantes
        if self.motif is not None:
            pos = self.localise(g0)
            pas = self.pas.get(code) or _pas_suppose(self.pas, sens)
            if pos is not None and pas is not None:
                self.pos = pos
                devant = self._cases_neuves(pos, pas)
                h, w = g0.shape
                for r, c in devant:
                    if 0 <= r < h and 0 <= c < w:
                        self.bloquantes[int(g0[r, c])] += 1
                self.blocages += 1
                return True
        return False

    # ---------------------------------------------------------------- se reperer
    def localise(self, g):
        """Ou est l'avatar dans g (motif exact) ; la position connue d'abord, puis la plus proche."""
        if self.motif is None:
            return None
        g = np.asarray(g)
        h, w = g.shape
        if self.pos is not None and self._est_en(g, self.pos):
            return self.pos
        hm = max(r for r, _ in self.motif) + 1
        wm = max(c for _, c in self.motif) + 1
        (ra, ca), va = next(iter(self.motif.items()))
        cands = []
        for r in range(0, h - hm + 1):
            for c in range(0, w - wm + 1):
                if g[r + ra, c + ca] == va and self._est_en(g, (r, c)):
                    cands.append((r, c))
        if not cands:
            return None
        if self.pos is None:
            return cands[0]
        return min(cands, key=lambda p: abs(p[0] - self.pos[0]) + abs(p[1] - self.pos[1]))

    def _est_en(self, g, pos):
        h, w = g.shape
        for (dr, dc), v in self.motif.items():
            r, c = pos[0] + dr, pos[1] + dc
            if not (0 <= r < h and 0 <= c < w) or g[r, c] != v:
                return False
        return True

    def _cases_neuves(self, pos, pas):
        """Les cases que l'avatar occuperait apres le pas et qu'il n'occupe pas avant."""
        avant = {(pos[0] + dr, pos[1] + dc) for (dr, dc) in self.motif}
        apres = {(pos[0] + pas[0] + dr, pos[1] + pas[1] + dc) for (dr, dc) in self.motif}
        return apres - avant

    # ---------------------------------------------------------------- planifier
    def passable(self, couleur):
        p, b = self.passables.get(couleur, 0), self.bloquantes.get(couleur, 0)
        if p == 0 and b == 0:
            return None                      # jamais vue : inconnue
        return p > b

    def chemin(self, g, cible, toucher=False, inconnu_ok=True, max_etats=40000, actions=None):
        """Plus court chemin (liste de codes d'action) amenant l'avatar a couvrir la case cible (ou a la toucher par
        un cote si toucher=True). Recherche en largeur sur les positions, plateau suppose immobile ; une couleur
        jamais vue est tentee si inconnu_ok (le premier blocage reel l'apprendra). None si aucun chemin connu."""
        g = np.asarray(g)
        h, w = g.shape
        depart = self.localise(g)
        if depart is None or not self.pas:
            return None
        # une fleche disponible mais jamais jouee : on suppose le pas symetrique des autres (le premier vrai pas
        # le verifie ; s'il bute, act() arrete la sequence et la transition corrige le modele)
        pas_connus = dict(self.pas)
        for code in (actions or []):
            if code in DIRECTIONS and code not in pas_connus:
                p = _pas_suppose(self.pas, DIRECTIONS[code])
                if p is not None:
                    pas_connus[code] = p
        avatar0 = {(depart[0] + dr, depart[1] + dc) for (dr, dc) in self.motif}
        tr, tc = cible

        def atteint(pos):
            cases = {(pos[0] + dr, pos[1] + dc) for (dr, dc) in self.motif}
            if (tr, tc) in cases:
                return True
            return toucher and any((tr + a, tc + b) in cases for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))

        if atteint(depart):
            return []
        vus = {depart}
        file = deque([(depart, [])])
        while file and len(vus) < max_etats:
            pos, chemin = file.popleft()
            for code, pas in pas_connus.items():
                nouv = (pos[0] + pas[0], pos[1] + pas[1])
                if nouv in vus:
                    continue
                ok = True
                for (r, c) in self._cases_neuves(pos, pas):
                    if not (0 <= r < h and 0 <= c < w):
                        ok = False
                        break
                    if (r, c) in avatar0:            # la case quittee par l'avatar au depart : son sol est inconnu
                        continue
                    p = self.passable(int(g[r, c]))
                    if p is False or (p is None and not inconnu_ok):
                        ok = False
                        break
                if not ok:
                    continue
                vus.add(nouv)
                if atteint(nouv):
                    return chemin + [code]
                file.append((nouv, chemin + [code]))
        return None

    # ---------------------------------------------------------------- dire
    def resume(self, noms):
        """Une ou deux lignes pour le modele ; vide tant que l'avatar n'est pas etabli (2 pas reussis)."""
        if self.motif is None or self.mouvements < 2:
            return ""
        couleurs = Counter(self.motif.values())
        hm = max(r for r, _ in self.motif) + 1
        wm = max(c for _, c in self.motif) + 1
        pas = ", ".join("%s (%+d,%+d)" % (noms.get(k, k), d[0], d[1]) for k, d in sorted(self.pas.items()))
        pass_ = sorted(c for c in self.passables if self.passable(c))
        bloq = sorted(c for c in self.bloquantes if self.passable(c) is False)
        return ("AVATAR (learned by the code from %d moves, %d blocked): a %dx%d block of colors %s, at rows %s-%s cols "
                "%s-%s; steps: %s; walks on colors %s; blocked by colors %s. goto(row, col) plays the shortest known "
                "path to cover that cell (goto(row, col, touch=True) to stop next to it)."
                % (self.mouvements, self.blocages, hm, wm, sorted(couleurs), self.pos[0] if self.pos else "?",
                   (self.pos[0] + hm - 1) if self.pos else "?", self.pos[1] if self.pos else "?",
                   (self.pos[1] + wm - 1) if self.pos else "?", pas, pass_, bloq))


def _meme_sens(d, sens):
    """Le deplacement d va-t-il dans le sens de la fleche ? (UP : dr < 0 et dc == 0, etc.)"""
    if sens[0]:
        return d[1] == 0 and d[0] * sens[0] > 0
    return d[0] == 0 and d[1] * sens[1] > 0


def _pas_suppose(pas, sens):
    """Pas inconnu pour cette fleche : on suppose la meme longueur que les autres fleches."""
    longueurs = [abs(d[0]) + abs(d[1]) for d in pas.values()]
    if not longueurs:
        return None
    k = Counter(longueurs).most_common(1)[0][0]
    return (sens[0] * k, sens[1] * k)
