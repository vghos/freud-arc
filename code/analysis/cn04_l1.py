from outil import *
import sys
p = Partie('cn04')
G = p.env._game
def sp():
    for s in G.current_level.get_sprites(): print('   ', s.name, s.x, s.y, s.rotation, 'sel' if s is G.xseexqzst else '')
p.act(6, 42, 30); sp()      # selection de la piece verte
mode = sys.argv[1]
if mode == 'mauvais':
    for _ in range(3): p.act(5, quiet=True)   # rotation 270 : connecteurs en bas, types inverses
    sp()
    tx, ty = 2, 5  # le bas (ligne 3) en y=8
else:
    p.act(5); sp()   # rotation 90 : connecteurs en haut
    tx, ty = 2, 8
s = [s for s in G.current_level.get_sprites() if s.name.startswith('0001')][0]
while s.x > tx: p.act(3, quiet=True)
while s.y > ty: p.act(1, quiet=True)
while s.y < ty: p.act(2, quiet=True)
sp()
print(p.hist[-1])
p.show((0,0,63,40))
