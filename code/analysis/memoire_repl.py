# -*- coding: utf-8 -*-
"""S6 EN ERREUR DEUX FOIS (« A system error », 19/10) : la memoire des REPL est-elle en cause ?

S6 tient 110 REPL vivants (un par jeu, crees quand le modele est pret) et passe a FREUD_EFFACE=2 (les variables du
modele vivent tout un NIVEAU, au lieu d'etre effacees a chaque appel dans S4d). On rejoue, appel par appel, le code
reel d'un banc (journaux de f1 : deja en EFFACE=2 ; de l74 : plus long) dans un vrai REPL, avec les reglages de S6 et
le moteur local, et on releve la memoire privee du processus REPL apres chaque appel.

    python analyse/memoire_repl.py f1 2        (journaux de f1, FREUD_EFFACE=2)
    python analyse/memoire_repl.py l74 1
"""
import ctypes
import json
import logging
import os
import sys
import time
from ctypes import wintypes

logging.disable(logging.INFO)
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "analyse"))
BRAS, EFFACE = sys.argv[1], sys.argv[2]
REGLAGES = json.load(open(os.path.join(RACINE, "kaggle", "soumission_v5", "soumission_s6", "reglages_agent.json")))
REGLAGES.update(FREUD_EFFACE=EFFACE, FREUD_AGIR="0", FREUD_FLUX="0", FREUD_JOURNAL_CONTEXTE="0")
for k in [k for k in os.environ if k.startswith("FREUD_")]:
    os.environ.pop(k)
os.environ.update(REGLAGES)
from rejoue_journal import arcade                                      # noqa: E402
from freud_arc.repl.harnais_v4 import PartieV4                         # noqa: E402


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


class PE32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_char * 260)]


def enfant(pid):
    """Sous Windows, le python.exe d'un venv est un lanceur : le vrai interpreteur est son enfant."""
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snap = k.CreateToolhelp32Snapshot(0x2, 0)
    e = PE32()
    e.dwSize = ctypes.sizeof(e)
    trouve = None
    ok = k.Process32First(snap, ctypes.byref(e))
    while ok:
        if e.th32ParentProcessID == pid:
            trouve = e.th32ProcessID
            break
        ok = k.Process32Next(snap, ctypes.byref(e))
    k.CloseHandle(snap)
    return trouve or pid


def memoire(pid):
    """(memoire privee, pic de l'ensemble de travail), en Mo, du vrai interpreteur."""
    pid = enfant(pid)
    h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return None, None
    c = PMC()
    c.cb = ctypes.sizeof(c)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    ctypes.windll.kernel32.CloseHandle(h)
    return (c.PrivateUsage / 1e6, c.PeakWorkingSetSize / 1e6) if ok else (None, None)


def codes(f):
    """Le code de chaque appel du journal ; un appel `play` devient act([...])."""
    out = []
    for l in open(f, encoding="utf-8"):
        x = json.loads(l)
        if "jetons_sortie" not in x:
            continue
        for a in (x.get("appels") or []):
            try:
                d = json.loads(a)
            except (ValueError, TypeError):
                continue
            if "code" in d:
                out.append(d["code"])
            elif "actions" in d:
                out.append("print(act(%r))" % (list(d["actions"]),))
    return out


class Script(object):
    def __init__(self, pas):
        self.pas, self.n, self.p, self.mesures = pas, 0, None, []

    def message(self, messages, outils=None, max_jetons=None, **k):
        if self.p is not None and getattr(self.p, "repl", None) is not None and self.n:
            self.mesures.append(memoire(self.p.repl.proc.pid))
        if self.n >= len(self.pas):
            return dict(texte="fin", appels=[], raisonnement="", fin="stop")
        x = self.pas[self.n]
        self.n += 1
        return dict(texte="", raisonnement="r", fin="tool_calls", appels=[{
            "id": "c%d" % self.n, "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": x})}}])


def main():
    arc = arcade()
    d = os.path.join(RACINE, "resultats_kaggle", "vague_samedi" if BRAS != "f1" else "", BRAS, "journal")
    d = os.path.normpath(d)
    lignes = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".jsonl"):
            continue
        jeu = f.split("-")[0]
        pas = codes(os.path.join(d, f))
        m = Script(pas)
        p = PartieV4(arc.make(jeu), jeu, raisonneur=m, actions_max=3000, tours_max=len(pas) + 2, echeance_jeu_s=1800,
                     images=False, noms=True, pensee=1, contexte_max=10 ** 7, epoques=False)
        m.p = p
        t0 = time.time()
        try:
            p.joue()
        except Exception as e:
            print(jeu, "exception", e)
        prive = [a for a, _ in m.mesures if a]
        pic = max([b for _, b in m.mesures if b] or [0])
        if prive:
            lignes.append((jeu, len(pas), prive[0], max(prive), prive[-1], pic, time.time() - t0, p.niveau))
            print("%-5s %3d appels  memoire privee : debut %6.0f Mo, max %6.0f, fin %6.0f ; pic ens. de travail %6.0f ; "
                  "%3.0f s ; niveau %d" % lignes[-1], flush=True)
    if lignes:
        maxi = sorted(l[3] for l in lignes)
        print("\n%s, EFFACE=%s : %d jeux ; memoire privee max par REPL : mediane %.0f Mo, 90e centile %.0f, max %.0f ; "
              "somme des max sur les jeux %.1f Go (x 110/%d = %.1f Go si 110 jeux s'y comportent pareil)" % (
                  BRAS, EFFACE, len(lignes), maxi[len(maxi) // 2], maxi[int(len(maxi) * 0.9)], maxi[-1],
                  sum(maxi) / 1e3, len(lignes), sum(maxi) / 1e3 * 110 / len(lignes)))


if __name__ == "__main__":
    main()
