from outil import *
p = Partie('dc22')
G = p.env._game
def pl(): return (G.qnnpcoyzd.x, G.qnnpcoyzd.y, 'steps', G.ujotjblwn.current_steps)
print(pl())
p.act(1); print(pl())          # bloque : passerelle hachuree
p.act(6, 48, 36); print(pl())  # bouton b (bleu)
for _ in range(5): p.act(1, quiet=True)
print(pl())
for _ in range(5): p.act(4, quiet=True)
print(pl())
p.act(6, 48, 19); print(pl())  # bouton a (rouge)
for _ in range(3): p.act(1, quiet=True)
print(pl())
p.act(6, 48, 36); print(pl())  # bouton b
for _ in range(2): p.act(1, quiet=True)
print(pl())
for _ in range(2): p.act(4)
print(pl(), p.f.state, p.f.levels_completed)
p.show((0,0,63,63))
