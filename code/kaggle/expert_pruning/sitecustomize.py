# -*- coding: utf-8 -*-
"""sitecustomize.py : Python l'importe tout seul au demarrage de CHAQUE processus quand son dossier est dans PYTHONPATH
(donc aussi dans les sous-processus "spawn" du scheduler SGLang, ce qu'un import fait dans le script de lancement ne
couvrirait pas). Il ne fait quelque chose que si FREUD_ELAGAGE_PLAN est defini ; voir freud_elagage.py et README.md.

Deux precautions :
  * un autre sitecustomize place plus loin dans sys.path (celui de l'image, de Colab, de Kaggle...) serait MASQUE par
    celui-ci ; on l'execute donc nous-memes, sous un autre nom de module ;
  * rien ici ne doit jamais empecher Python de demarrer : toute exception est ecrite sur stderr puis ignoree.
"""
import os
import sys


def _suivant():
    try:
        ici = os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(__file__))))
        for dossier in list(sys.path):
            base = dossier or os.getcwd()
            try:
                if os.path.normcase(os.path.realpath(base)) == ici:
                    continue
                chemin = os.path.join(base, "sitecustomize.py")
                if not os.path.isfile(chemin):
                    continue
            except OSError:
                continue
            import importlib.util

            spec = importlib.util.spec_from_file_location("sitecustomize_suivant", chemin)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return
    except Exception as e:  # le sitecustomize suivant est en echec : on le dit, on ne bloque pas Python
        sys.stderr.write("[elagage] sitecustomize suivant ignore : %r\n" % (e,))


def _elagage():
    if not os.environ.get("FREUD_ELAGAGE_PLAN"):
        return
    try:
        ici = os.path.dirname(os.path.abspath(__file__))
        if ici not in sys.path:
            sys.path.insert(0, ici)
        import freud_elagage

        freud_elagage.installer()
    except Exception as e:
        sys.stderr.write("[elagage] ERREUR a l'installation des crochets : %r\n" % (e,))


_suivant()
_elagage()
