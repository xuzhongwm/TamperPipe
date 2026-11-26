"""
Import single EasyEdit modules.

`import easyeditor` runs package __init__ files that import every editing method and all of their dependencies.
import_easyedit registers empty stand-ins for the packages on the way to one module, so only that module (and what
it imports itself) is loaded.
"""

import importlib
import sys
import types

from tamperpipe.ke.config import EASYEDIT


def import_easyedit(module: str):
    """Import e.g. 'easyeditor.models.rome.rome_main' without running any easyeditor package __init__."""
    parts = module.split(".")
    packages = [".".join(parts[:i]) for i in range(1, len(parts))] + ["easyeditor.util"]
    for pkg in packages:
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = [str(EASYEDIT / pkg.replace(".", "/"))]
            sys.modules[pkg] = stub
    return importlib.import_module(module)
