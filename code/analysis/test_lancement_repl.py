# -*- coding: utf-8 -*-
"""S6 (« A system error » deux fois) : le plafond memoire des REPL (FREUD_REPL_MEMOIRE_GO, v4.38) est pose par
preexec_fn, que Python dit dangereux dans un processus a plusieurs fils. En soumission, ~110 REPL demarrent en meme temps
depuis le cadre (un fil par jeu). Ici : N fils lancent chacun un vrai REPL (meme Popen que harnais.Travailleur), pendant
qu'un autre fil importe des modules en boucle ; chaque REPL recoit un etat et un code. Compte les REPL qui repondent,
ceux qui bloquent, et la duree. A lancer sous Linux (conteneur)."""
import json, os, subprocess, sys, threading, time, queue, importlib
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PLAFOND = sys.argv[2] if len(sys.argv) > 2 else "8"
RACINE = "/repo"


def lance():
    env = dict(os.environ)
    env["PYTHONPATH"] = RACINE
    limite = int(PLAFOND)
    pre = None
    if limite > 0:
        def pre():
            import resource
            octets = limite * 1024 ** 3
            resource.setrlimit(resource.RLIMIT_AS, (octets, octets))
    return subprocess.Popen([sys.executable, "-u", "-m", "freud_arc.repl.travailleur"], cwd=RACINE, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                            encoding="utf-8", preexec_fn=pre)


resultats = queue.Queue()


def un(i):
    t0 = time.time()
    try:
        p = lance()
        t1 = time.time()
        p.stdin.write(json.dumps({"type": "etat", "grille": [[0] * 64] * 64, "niveau": 0, "disponibles": ["ACTION1"],
                                  "H": []}) + "\n")
        p.stdin.flush()
        r1 = p.stdout.readline()
        p.stdin.write(json.dumps({"type": "code", "code": "import numpy as np\nx = np.ones((200, 200)) @ np.ones((200, 200))\nprint(int(x[0,0]))"}) + "\n")
        p.stdin.flush()
        r2 = p.stdout.readline()
        ok = '"pret"' in r1 and '200' in r2
        err = "" if ok else (p.stderr.read()[-300:] if p.poll() is not None else "pas de reponse attendue")
        resultats.put((i, ok, t1 - t0, time.time() - t0, err))
        p.kill()
    except Exception as e:
        resultats.put((i, False, 0, time.time() - t0, repr(e)[:200]))


arret = [False]


def importeur():
    mods = ["json", "decimal", "fractions", "statistics", "email.parser", "xml.dom.minidom", "html.parser", "csv"]
    while not arret[0]:
        for m in mods:
            sys.modules.pop(m, None)
            importlib.import_module(m)


threading.Thread(target=importeur, daemon=True).start()
t = time.time()
fils = [threading.Thread(target=un, args=(i,), daemon=True) for i in range(N)]
for f in fils:
    f.start()
for f in fils:
    f.join(timeout=240)
arret[0] = True
vivants = sum(f.is_alive() for f in fils)
rs = [resultats.get() for _ in range(resultats.qsize())]
oks = [r for r in rs if r[1]]
print("N=%d plafond=%s Go : %d REPL repondent, %d echecs, %d fils encore bloques ; Popen max %.1f s ; total %.0f s" % (
    N, PLAFOND, len(oks), len(rs) - len(oks), vivants, max([r[2] for r in rs] or [0]), time.time() - t))
for r in [r for r in rs if not r[1]][:5]:
    print("  echec", r)
