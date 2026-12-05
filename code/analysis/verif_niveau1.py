"""Rejoue, sans lire l'etat interne, les solutions du niveau 1 trouvees a la main
pour ar25, bp35, cd82, cn04, dc22, et compare au nombre d'actions humain de reference.

Lancer : E:/arc-agi-3/.venv/Scripts/python.exe verif_niveau1.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from outil import ENV_DIR, Partie  # noqa: E402

# (action, x, y) ; x = colonne, y = ligne, seulement pour l'action 6
SOLUTIONS = {
    # piece noire : 5 a gauche, 10 en bas -> son reflet gris couvre les cases jaunes
    "ar25": [(3,)] * 5 + [(2,)] * 10,
    # 4 a droite (chute vers le HAUT de l'ecran), puis clics sur les blocs verts
    "bp35": [(4,)] * 4 + [(6, 45, 33), (3,), (3,), (6, 27, 39), (3,), (6, 27, 33), (6, 27, 33),
                          (4,), (6, 33, 33), (3,), (3,)],
    # panier : droite, bas, bas, gauche (position du bas), puis verser
    "cd82": [(4,), (2,), (2,), (3,), (5,)],
    # selection de la piece verte, rotation, 10 a gauche, 1 en haut
    "cn04": [(6, 42, 30), (5,)] + [(3,)] * 10 + [(1,)],
    # bouton bleu, 5 haut, 5 droite, bouton rouge, 3 haut, bouton bleu, 2 haut, 2 droite
    "dc22": [(6, 48, 36)] + [(1,)] * 5 + [(4,)] * 5 + [(6, 48, 19)] + [(1,)] * 3
            + [(6, 48, 36)] + [(1,)] * 2 + [(4,)] * 2,
}


def base(gid):
    meta = next(Path(ENV_DIR, gid).glob("*/metadata.json"))
    return json.loads(meta.read_text())["baseline_actions"]


def main():
    for gid, seq in SOLUTIONS.items():
        p = Partie(gid)
        fin = None
        for i, a in enumerate(seq, 1):
            f = p.act(*a, quiet=True)
            if f.levels_completed >= 1:
                fin = i
                break
        h = base(gid)[0]
        if fin is None:
            print(f"{gid}: ECHEC, niveau 1 non termine apres {len(seq)} actions")
        else:
            score = min(1.0, h / fin) ** 2
            print(f"{gid}: niveau 1 en {fin} actions (humain {h}) -> score niveau {score:.2f}")


if __name__ == "__main__":
    main()
