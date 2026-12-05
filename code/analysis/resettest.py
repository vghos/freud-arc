"""RESET semantics: right after a level-up, and after GAME_OVER on level 2 (lp85)."""
import os, sys
from arcplay import *
mode = sys.argv[1] if len(sys.argv) > 1 else 'default'
if mode == 'only_levels':
    os.environ['ONLY_RESET_LEVELS'] = 'true'
env = make('lp85'); f = env.reset()
for i in range(5):
    f = step(env, '6', 4, 31)
print(mode, '| after 5 left rotations:', info(f))
fr = env.step(ACT['R'])
print(mode, '| RESET immediately after level-up ->', info(fr), 'full_reset flag', getattr(fr, 'full_reset', None))
# second scenario: reach level 2 again, take actions until game over, then RESET
env = make('lp85'); f = env.reset()
for i in range(5):
    f = step(env, '6', 4, 31)
g = grid(f)
n = 0
while f.state.name == 'NOT_FINISHED' and n < 200:
    # click every button-ish pixel? use first ring button of level 2: find by scanning for colour 8 (button colour)
    ys, xs = np.where(g == 8)
    f = step(env, '6', int(xs[0]), int(ys[0])); n += 1
print(mode, '| level 2 button clicks until end:', n, info(f))
fr = env.step(ACT['R'])
print(mode, '| RESET after GAME_OVER on level 2 ->', info(fr))
