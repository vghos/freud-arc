from outil import *
p = Partie('bp35')
G = p.env._game
def W(): return G.oztjzzyqoek
def st():
    w = W()
    print('   player', w.twdpowducb.qumspquyus, 'cam', w.camera.rczgvgfsfb, 'grav_up', w.vivnprldht, 'steps', G.hbqwwgceeqp)
def click_tile(c, g):
    cy = W().camera.rczgvgfsfb[1]
    return p.act(6, 6*c+3, 6*g - cy + 3)
for a in [4,4,4,4]:
    p.act(a, quiet=True)
st()
click_tile(7, 19); st()          # bloc vert au-dessus (sens de la gravite)
p.act(3); st(); p.act(3); st()   # gauche x2
click_tile(4, 16); st()          # bloc lateral
p.act(3); st()
click_tile(4, 15); st()
click_tile(4, 12); st()
p.act(4); st()
click_tile(5, 9); st()
p.act(3); st()
print(p.f.state, p.f.levels_completed)
p.act(3); st()
print(p.f.state, p.f.levels_completed)
p.show()
