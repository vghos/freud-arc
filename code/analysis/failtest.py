"""Exhaust each game's level-1 budget with a harmless action; report when GAME_OVER happens and what RESET does."""
from arcplay import *
import sys

tests = {
    'ft09': ('6', 45, 37),   # toggle a tile (costs energy)
    'g50t': ('1', None, None),  # blocked move up (still costs time)
    'ka59': ('1', None, None),  # move selected block up
    'lf52': ('1', None, None),  # arrow key: no platform on level 1
    'lp85': ('6', 58, 31),   # rotate ring right
}
for gid, (a, x, y) in tests.items():
    env = make(gid); f = env.reset()
    n = 0
    while n < 400:
        f = step(env, a, x, y); n += 1
        if f.state.name != 'NOT_FINISHED' or f.levels_completed:
            break
    g = grid(f)
    print(f'{gid}: after {n} x action{a}: {info(f)}')
    if g is not None:
        print('   last frame colours', colors(g))
    f2 = step(env, a, x, y)
    print('   one more action ->', info(f2))
    fr = env.step(ACT['R'])
    print('   RESET ->', info(fr), 'levels_completed', fr.levels_completed)
