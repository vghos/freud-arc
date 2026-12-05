# -*- coding: utf-8 -*-
"""CALE WINDOWS POUR LE REJEU DES CONTEXTES (25/10) : le REPL (freud_arc/repl/travailleur.py) borne certains calculs par
SIGALRM / setitimer / alarm, qui n'existent que sous Linux. Pour REJOUER des parties sous Windows, ces minuteries deviennent
inertes (aucune echeance : le rejeu ne doit pas couper un calcul que la partie d'origine a mene a terme). Charge par Python
au demarrage quand ce dossier est dans PYTHONPATH (rejoue_contextes.py le pose pour le rejeu et pour le REPL qu'il lance).
Sans effet sous Linux.

25/10 soir : le plafond de memoire du REPL (FREUD_REPL_MEMOIRE_GO, RLIMIT_AS sous Linux) n'existait pas sous Windows ; un BFS
de lp85 (l76) a monte a 7,2 Go et fait ramer la machine, la ou Kaggle levait une MemoryError a 8 Go. Ici, un objet de
travail Windows plafonne la memoire engagee du REPL (FREUD_REJEU_MEMOIRE_GO, defaut 6 : la machine locale n'a que 12 Go)."""
import os
import signal
import sys

if sys.platform == "win32" and not hasattr(signal, "SIGALRM"):
    signal.SIGALRM = 14
    signal.ITIMER_REAL = 0
    _signal_d_origine = signal.signal

    def _signal(numero, gestion):
        if numero == 14:
            return signal.SIG_DFL                 # minuterie inerte : rien n'est installe
        return _signal_d_origine(numero, gestion)

    signal.signal = _signal
    signal.setitimer = lambda *a, **k: (0.0, 0.0)
    signal.alarm = lambda secondes: 0

def plafonne_memoire(go):
    """Le processus courant dans un objet de travail Windows dont la memoire engagee est plafonnee a `go` Go : une allocation
    au-dela echoue, et Python leve MemoryError (comme RLIMIT_AS sous Linux)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                      "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x00000100          # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(go * 2 ** 30)
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))   # JobObjectExtendedLimitInformation
    return bool(k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()))


if (sys.platform == "win32" and os.environ.get("FREUD_REJEU_PLAFOND_REPL") == "1" and os.environ.get("FREUD_REPL_MEMOIRE_GO")
        and "freud_arc.repl.travailleur" in " ".join(getattr(sys, "orig_argv", []))):     # le REPL seul, pas le rejeu
    try:
        plafonne_memoire(float(os.environ.get("FREUD_REJEU_MEMOIRE_GO", "6")))
    except Exception:
        pass
