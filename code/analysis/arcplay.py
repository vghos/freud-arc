"""Small helper to play ARC-AGI-3 games offline and inspect frames.

Usage (Git Bash):
  E:/arc-agi-3/.venv/Scripts/python.exe -i arcplay.py   (then call functions)
"""
import logging
logging.disable(logging.INFO)
import numpy as np
from arc_agi import Arcade, OperationMode
from arcengine.enums import GameAction

ENV_DIR = 'E:/arc-agi-3/data/competition/environment_files'
HEX = '0123456789abcdef'
ACT = {
    'R': GameAction.RESET, '1': GameAction.ACTION1, '2': GameAction.ACTION2,
    '3': GameAction.ACTION3, '4': GameAction.ACTION4, '5': GameAction.ACTION5,
    '6': GameAction.ACTION6, '7': GameAction.ACTION7,
}

_arc = None


def make(gid):
    global _arc
    if _arc is None:
        _arc = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=ENV_DIR)
    return _arc.make(gid)


def grid(f):
    if not f.frame:
        return None
    return np.array(f.frame[-1], copy=True)  # copy: some games (lf52) return a view of an internal buffer


def show(g, rows=None, cols=None, title=None):
    if title:
        print(title)
    r0, r1 = rows if rows else (0, g.shape[0])
    c0, c1 = cols if cols else (0, g.shape[1])
    hdr = ''.join(str((c // 10) % 10) for c in range(c0, c1))
    hdr2 = ''.join(str(c % 10) for c in range(c0, c1))
    print('    ' + hdr)
    print('    ' + hdr2)
    for r in range(r0, r1):
        print(f'{r:3d} ' + ''.join(HEX[int(v)] if v >= 0 else '.' for v in g[r, c0:c1]))


def diff(a, b, maxlist=40):
    if a is None or b is None:
        print('diff: missing frame')
        return []
    d = np.argwhere(a != b)
    if len(d) == 0:
        print('no change')
        return []
    r0, c0 = d.min(0)
    r1, c1 = d.max(0)
    print(f'{len(d)} cells changed, bbox rows {r0}-{r1} cols {c0}-{c1}')
    if len(d) <= maxlist:
        for r, c in d:
            print(f'  ({r},{c}) {a[r, c]}->{b[r, c]}')
    return d


def step(env, a, x=None, y=None):
    act = ACT[a] if isinstance(a, str) else a
    if act == GameAction.ACTION6:
        return env.step(act, data={'x': int(x), 'y': int(y)})
    return env.step(act)


def info(f):
    return f'state={f.state.name if hasattr(f.state, "name") else f.state} lv={f.levels_completed}/{f.win_levels} nframes={len(f.frame)} avail={f.available_actions}'


def colors(g):
    u, c = np.unique(g, return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def jump(env, i):
    """ANALYSIS ONLY: jump the underlying game to level index i and return the rendered frame."""
    game = env._game
    game.set_level(i)
    return np.asarray(game.camera.render(game.current_level.get_sprites()))
