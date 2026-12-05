"""Verified level-1 action sequences for ft09, g50t, ka59, lf52, lp85 (found by reading + playing).

Use: regression test for the local bench (scoring, action plumbing, click coordinates).
Run:  E:/arc-agi-3/.venv/Scripts/python.exe solutions_l1.py
Each entry: list of (action, x, y); x = column, y = row in the 64x64 display.
"""
import json
from arcplay import make, step, info

def clicks(*pts):
    return [('6', x, y) for x, y in pts]

def keys(s):
    return [(a, None, None) for a in s]

LF52_CELL = lambda cx, cy: (12 + 6 * cx, 7 + 6 * cy)

SOLUTIONS = {
    # 4 tile clicks: the centre glyph says which neighbours must equal (white cell) / differ (grey cell) from red.
    'ft09': clicks((37, 37), (37, 45), (53, 45), (37, 53)),
    # walk onto the plate (4), ACTION5 = rewind + ghost replays the walk and holds the door open, walk to goal (12).
    'g50t': keys('4444' + '5' + '2222222' + '44444'),
    # kick block B across the purple gulch, select B and park it, select A and park it.
    'ka59': keys('444') + clicks((43, 31)) + keys('41') + clicks((25, 31)) + keys('33332'),
    # peg solitaire: 4 jumps, 2 clicks each (select peg, click landing marker).
    'lf52': clicks(*[LF52_CELL(*p) for p in [(1, 2), (3, 2), (3, 2), (5, 2), (5, 2), (5, 4), (5, 4), (5, 6)]]),
    # rotate the ring counter-clockwise 5 times (red button, left side).
    'lp85': clicks(*[(4, 31)] * 5),
}

if __name__ == '__main__':
    base = {}
    for gid in SOLUTIONS:
        import glob
        meta = glob.glob(f'E:/arc-agi-3/data/competition/environment_files/{gid}/*/metadata.json')[0]
        base[gid] = json.load(open(meta))['baseline_actions'][0]
    for gid, seq in SOLUTIONS.items():
        env = make(gid)
        f = env.reset()
        for i, (a, x, y) in enumerate(seq, 1):
            f = step(env, a, x, y)
            if f.levels_completed >= 1:
                break
        ok = f.levels_completed >= 1
        score = min(1.0, base[gid] / i) ** 2 if ok else 0.0
        print(f'{gid}: solved={ok} actions={i} human_baseline={base[gid]} level1_score={score:.2f}  {info(f)}')
