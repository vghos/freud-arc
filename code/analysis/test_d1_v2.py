# -*- coding: utf-8 -*-
"""test_d1_v2.py (27/10) : la chaine D1 v2 de bout en bout, sans GPU : faux serveur compatible OpenAI (n reponses par
requete), niveaux synthetiques (un avatar 2x2 que les fleches deplacent), puis tire -> verifie -> corrige -> verifie ->
bilan -> donnees. Premier jet : sur cd82 (evaluation) un modele juste, un constant, une reponse coupee ; sur ar25
(entrainement) un modele FAUX (gauche et droite inversees), le constant, la coupee. Verifie : le juste est VALIDE (y compris
sur les 2 transitions cachees), le constant rejete (trivial), la coupee sans code ; la correction ne vise que ar25, met le
non trivial en premier parent, ne montre au modele que les transitions montrees (jamais les 2 cachees), rattrape le niveau ;
la reprise ne redemande rien ; l'exemple d'entrainement a le format de fabrique_donnees.py (masque 1 = reflexion, 2 =
reponse ; ids = invite + cible), et une correction garde son essai et son retour dans l'invite.

    <python avec transformers 5.16 : scratchpad/venv_test> analyse/test_d1_v2.py
"""
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.dirname(ICI))
import d1_v2                                                  # noqa: E402
from freud_arc.d1 import invite                               # noqa: E402

HEX = "0123456789abcdef"
JUSTE = ("Let me think about the avatar.\n", "The 2x2 block of color 9 moves one cell per arrow.\n```python\n"
         "import numpy as np\n"
         "def abstract(grid):\n    rs, cs = np.nonzero(grid == 9)\n    return (int(rs.min()), int(cs.min()))\n"
         "def step(state, action, row, col):\n    r, c = state\n"
         "    d = {'UP': (-1, 0), 'DOWN': (1, 0), 'LEFT': (0, -1), 'RIGHT': (0, 1)}.get(action, (0, 0))\n"
         "    return (r + d[0], c + d[1])\n```")
FAUX = ("Left moves right, I think.\n", JUSTE[1].replace("'LEFT': (0, -1), 'RIGHT': (0, 1)",
                                                         "'LEFT': (0, 1), 'RIGHT': (0, -1)"))
CONSTANT = ("Hmm.\n", "```python\ndef abstract(grid):\n    return 0\ndef step(state, action, row, col):\n    return 0\n```")
assert FAUX[1] != JUSTE[1]


def grille(r, c):
    g = [[0] * 64 for _ in range(64)]
    for a in (r, r + 1):
        for b in (c, c + 1):
            g[a][b] = 9
    return ["".join(HEX[v] for v in ligne) for ligne in g]


def niveau(nom, split, gestes):
    r, c, tr = 10, 10, []
    for a in gestes:
        d = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}[a]
        tr.append(dict(g0=grille(r, c), g1=grille(r + d[0], c + d[1]), action=a, row=None, col=None))
        r, c = r + d[0], c + d[1]
    lignes = ["%d. %s: the 9 block moved" % (i, t["action"]) for i, t in enumerate(tr)]
    return dict(id=nom, jeu=nom.split("/")[1], niveau=0, bras="essai", split=split, depart=tr[0]["g0"], resumes=lignes,
                transitions=tr)


def niveaux_essai():
    # ar25 : transitions montrees 0-3 (LEFT en 2 : la seule fausse pour FAUX), cachees 4-5 (RIGHT : fausses aussi)
    niveaux = [niveau("essai/cd82/n1", "eval", ["UP", "RIGHT", "RIGHT", "DOWN", "LEFT", "UP", "UP"]),
               niveau("essai/ar25/n1", "train", ["DOWN", "DOWN", "LEFT", "UP", "RIGHT", "RIGHT"])]
    invs = [dict(id=n["id"], jeu=n["jeu"], niveau=0, bras="essai", split=n["split"], invite=invite(n)) for n in niveaux]
    return niveaux, invs


def faux_serveur(port=0):
    """Le faux serveur du modele ; rend (serveur, url, liste des conversations de correction recues)."""
    corrections = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self._json({"data": [{"id": "freud-essai"}]})

        def do_POST(self):
            corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert corps["model"] == "freud-essai" and corps["chat_template_kwargs"]["enable_thinking"]
            ms = corps["messages"]
            coupe = dict(message=dict(reasoning_content="very long thinking", content=""), finish_reason="length")
            if len(ms) == 1:                          # premier jet
                premier = FAUX if "0. DOWN:" in ms[0]["content"] else JUSTE
                ch = [dict(message=dict(reasoning_content=premier[0], content=premier[1]), finish_reason="stop"),
                      dict(message=dict(reasoning_content=CONSTANT[0], content=CONSTANT[1]), finish_reason="stop"),
                      coupe]
            else:                                     # correction : u, a, u
                assert len(ms) == 3 and [m["role"] for m in ms] == ["user", "assistant", "user"], ms
                corrections.append(ms)
                ch = [dict(message=dict(reasoning_content="Now I see: LEFT goes left.\n", content=JUSTE[1]),
                           finish_reason="stop"),
                      dict(message=dict(reasoning_content=CONSTANT[0], content=CONSTANT[1]), finish_reason="stop")]
            self._json({"choices": ch[:corps["n"]], "usage": {"completion_tokens": 123}})

        def _json(self, d):
            b = json.dumps(d).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d/v1" % srv.server_address[1], corrections


def main():
    tmp = tempfile.mkdtemp(prefix="test_d1v2_")
    niveaux, invs = niveaux_essai()
    fn, fi = os.path.join(tmp, "niveaux.json"), os.path.join(tmp, "invites.json")
    json.dump(niveaux, open(fn, "w"))
    json.dump(invs, open(fi, "w"))
    srv, url, corrections = faux_serveur()
    py, script = sys.executable, os.path.join(ICI, "d1_v2.py")
    ft, fv = os.path.join(tmp, "tirages.jsonl"), os.path.join(tmp, "verif.jsonl")

    def lance(*args):
        r = subprocess.run([py, script] + list(args), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    print(lance("tire", "--serveur", url, "--invites", fi, "--sortie", ft, "--n", "3", "--fils", "2").strip().splitlines()[-1])
    tirs = [json.loads(l) for l in open(ft)]
    assert len(tirs) == 6 and {t["fin"] for t in tirs} == {"stop", "length"}, tirs
    # reprise : un second passage ne retire rien
    lance("tire", "--serveur", url, "--invites", fi, "--sortie", ft, "--n", "3")
    assert len([l for l in open(ft)]) == 6, "la reprise a retire des invites deja faites"
    sortie = lance("verifie", "--tirages", ft, "--niveaux", fn, "--verif", fv, "--fils", "2")
    print(sortie.strip())
    vs = {(v["id"], v["k"]): v for v in (json.loads(l) for l in open(fv))}
    juste, const, coupe = vs[("essai/cd82/n1", 0)], vs[("essai/cd82/n1", 1)], vs[("essai/cd82/n1", 2)]
    assert juste["bilan"]["valide"] and juste["bilan"]["gardees"] == 2, juste
    faux = vs[("essai/ar25/n1", 0)]
    assert faux["bilan"] and not faux["bilan"]["valide"] and faux["bilan"]["non_trivial"], faux
    assert faux["bilan"]["exactes"] == 3 and faux["bilan"]["gardees"] == 0, faux
    for nid in ("essai/cd82/n1", "essai/ar25/n1"):
        const, coupe = vs[(nid, 1)], vs[(nid, 2)]
        assert const["bilan"] and not const["bilan"]["valide"] and not const["bilan"]["non_trivial"], const
        assert not coupe["code"] and coupe["bilan"] is None, coupe
    assert "eval  : 1 niveaux" in sortie and "niveaux avec >= 1 modele valide : 1 (100 %)" in sortie, sortie
    assert "niveaux avec >= 1 modele valide : 0 (0 %)" in sortie, sortie
    print("tire / verifie / bilan : ok (le juste valide, le faux et le constant rejetes, la coupee sans code)")

    # correction : seul ar25 (cd82 a deja un modele valide) ; deux parents (la coupee n'a pas de code)
    print(lance("corrige", "--serveur", url, "--tirages", ft, "--verif", fv, "--invites", fi, "--niveaux", fn,
                "--tour", "1", "--parents", "2", "--n", "2", "--fils", "2").strip().splitlines()[-1])
    tirs = [json.loads(l) for l in open(ft)]
    neufs = [t for t in tirs if t.get("tour") == 1]
    assert sorted(t["k"] for t in neufs) == [100, 101, 110, 111], [t["k"] for t in neufs]
    assert {t["id"] for t in neufs} == {"essai/ar25/n1"} and len(corrections) == 2
    par_k = {t["k"]: t for t in neufs}
    assert par_k[100]["parent"] == 0 and par_k[110]["parent"] == 1, "le non trivial (FAUX) d'abord, puis le constant"
    r_faux = par_k[100]["historique"][2]["content"]
    r_const = par_k[110]["historique"][2]["content"]
    assert "step was exact on 3 of them" in r_faux and "transition 2 (LEFT)" in r_faux, r_faux
    assert "your step gives (12, 11)" in r_faux and "but abstract(after) = (12, 9)" in r_faux, r_faux
    for r in (r_faux, r_const):
        assert "transition 4" not in r and "transition 5" not in r, "une transition cachee est montree : " + r
    assert "abstract(before) == abstract(after) = 0" in r_const, r_const
    assert par_k[100]["historique"][1]["content"].startswith("```python\nimport numpy"), par_k[100]["historique"][1]
    print("correction : ok (seul le niveau sans modele valide ; non trivial d'abord ; retour sur les transitions montrees "
          "seulement)")
    # reprise du meme tour : rien de neuf
    lance("corrige", "--serveur", url, "--tirages", ft, "--verif", fv, "--invites", fi, "--niveaux", fn, "--tour", "1",
          "--parents", "2", "--n", "2")
    assert len([l for l in open(ft)]) == 10 and len(corrections) == 2, "la reprise de la correction a redemande"
    sortie = lance("verifie", "--tirages", ft, "--niveaux", fn, "--verif", fv, "--fils", "2")
    print(sortie.strip())
    vs = {(v["id"], v["k"]): v for v in (json.loads(l) for l in open(fv))}
    assert vs[("essai/ar25/n1", 100)]["bilan"]["valide"] and vs[("essai/ar25/n1", 110)]["bilan"]["valide"]
    assert "train : correction 1 : 1 niveaux, 4 tirages" in sortie and "niveaux rattrapes 1 ; cumul : 1 niveaux sur 1 " \
        "(100 %)" in sortie, sortie
    # tour 2 : plus aucun niveau sans modele valide
    out = lance("corrige", "--serveur", url, "--tirages", ft, "--verif", fv, "--invites", fi, "--niveaux", fn,
                "--tour", "2")
    assert "tour 2 : 0 parents" in out and len(corrections) == 2, out
    print("verification des corrections et bilan par tour : ok (ar25 rattrape ; tour 2 vide)")
    try:
        import transformers  # noqa: F401
    except ImportError:
        print("transformers absent : etape donnees non testee (lancer avec scratchpad/venv_test)")
        shutil.rmtree(tmp, ignore_errors=True)
        return
    dd = os.path.join(tmp, "donnees")
    print(lance("donnees", "--tirages", ft, "--verif", fv, "--invites", fi, "--sortie-donnees", dd).strip())
    ex = [json.loads(l) for l in open(os.path.join(dd, "modele_du_monde_train.jsonl"))]
    ev = [json.loads(l) for l in open(os.path.join(dd, "modele_du_monde_eval.jsonl"))]
    assert len(ex) == 2 and len(ev) == 1, (len(ex), len(ev))
    import rendu_qwen as R
    tok = R.tokenizer()
    for e in ex + ev:
        assert len(e["ids"]) == len(e["mask"]) == e["n_prompt"] + e["n_cible"]
        m = e["mask"][e["n_prompt"]:]
        assert set(e["mask"][:e["n_prompt"]]) == {0} and m[0] == 1 and m[-1] == 2 and m == sorted(m), m[:5]
        assert e["images"] == []
    assert ev[0]["role"] == "modele_du_monde" and ev[0]["tour"] == 0 and ev[0]["game"] == "cd82"
    txt = tok.decode(ev[0]["ids"][ev[0]["n_prompt"]:])
    assert txt.startswith("Let me think") and "</think>" in txt and txt.endswith("<|im_end|>"), txt[:80]
    e = ex[0]
    assert e["role"] == "modele_du_monde_correction" and e["tour"] == 1 and e["game"] == "ar25", e["role"]
    invite_txt = tok.decode(e["ids"][:e["n_prompt"]])
    assert "Your world model was checked" in invite_txt and "'LEFT': (0, 1)" in invite_txt, invite_txt[-400:]
    assert invite_txt.endswith("<|im_start|>assistant\n<think>\n"), invite_txt[-60:]
    txt = tok.decode(e["ids"][e["n_prompt"]:])
    assert txt.startswith("Now I see") and "'LEFT': (0, -1)" in txt and txt.endswith("<|im_end|>"), txt[:80]
    print("donnees : ok (format de fabrique_donnees ; la correction garde l'essai et le retour dans l'invite)")
    srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print("TEST D1 V2 : TOUT PASSE")


if __name__ == "__main__":
    main()
