"""Environment compatibility shims. Import before torch.load / DCGAT imports.

numpy 2.x pickles reference `numpy._core`, which does not exist in numpy 1.x.
The shipped `data/serialized/*.pt` feature files were written under numpy 2,
so loading them on a numpy 1 environment fails with

    ModuleNotFoundError: No module named 'numpy._core'

which reads like a corrupt file but is purely a version mismatch. The right
fix is numpy>=2 (see scripts/setup_env.ps1); this alias keeps things working
on a numpy 1 environment and is a no-op on numpy 2.
"""

from __future__ import annotations

import sys


def install_numpy2_unpickle_shim() -> bool:
    """Alias numpy._core -> numpy.core on numpy 1.x. True if applied."""
    import numpy
    if numpy.__version__.startswith("2."):
        return False
    applied = False
    for sub in ("", ".multiarray", ".umath", ".numeric", "._multiarray_umath"):
        name = "numpy._core" + sub
        if name in sys.modules:
            continue
        try:
            sys.modules[name] = __import__("numpy.core" + sub, fromlist=["x"])
            applied = True
        except Exception:
            pass
    return applied


class _MissingModule:
    """Placeholder that defers the ImportError until the module is *used*.

    Attribute access returns another placeholder, so `from openbabel import
    pybel` and `pybel.readstring` both succeed at import time. The error is
    raised only when something is actually called - which is the point: the
    import happens for every dataset, the call happens for one.
    """

    def __init__(self, name, reason):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_reason", reason)

    def _fail(self):
        raise ImportError(
            f"'{self._name}' is required here but is not installed.\n"
            f"{self._reason}")

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _MissingModule(f"{self._name}.{attr}", self._reason)

    def __call__(self, *args, **kwargs):
        self._fail()

    def __iter__(self):
        self._fail()


class _PybelShim:
    """`openbabel.pybel` with the one function DCGAT's SDF path calls.

    DrugBank preprocessing reads two text fields per molecule out of
    `structures.sdf` and does no chemistry with the parsed structure, so
    common/sdf.py serves them directly. Everything else on this module still
    raises the install instructions, because everything else really would need
    OpenBabel.
    """

    def __init__(self, reason):
        self._reason = reason

    def readfile(self, fmt, filename, *args, **kwargs):
        from . import sdf
        return sdf.readfile(fmt, filename)

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _MissingModule(f"openbabel.pybel.{attr}", self._reason)


class _OpenBabelShim:
    """`openbabel` whose only resolvable attribute is the pybel shim."""

    def __init__(self, reason):
        self.pybel = _PybelShim(reason)
        self._reason = reason

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _MissingModule(f"openbabel.{attr}", self._reason)


def stub_optional_imports() -> list:
    """Stub heavy optional deps that DCGAT imports eagerly but rarely uses.

    `utils/preprocess.py` imports every dataset processor at module load, so
    preprocessing Luo pulls in `openbabel` via process_bindingDB.py even
    though it is not used there - and openbabel has no pip wheel on Windows.

    openbabel is a special case: it is not merely imported, it is *called*, by
    DrugBank preprocessing (utils/process_DB.py:55) to pull `DATABASE_ID` and
    `SMILES` out of the SDF property block. A stub that raises there fails
    every DrugBank run, which is what it did until this shim was added, so the
    replacement reads that block itself (common/sdf.py) rather than raising.
    A real openbabel, if installed, is used in preference to either.

    Returns the names stubbed.
    """
    _ob_reason = ("Needed for SDF parsing beyond the property block. "
                  "Install with:\n"
                  "    conda install -c conda-forge openbabel")
    stubbed = []
    if "openbabel" not in sys.modules:
        try:
            __import__("openbabel.pybel")
        except ImportError:
            ob = _OpenBabelShim(_ob_reason)
            sys.modules["openbabel"] = ob
            sys.modules["openbabel.pybel"] = ob.pybel
            stubbed += ["openbabel", "openbabel.pybel"]

    for name, reason in [
        # utils/utils.py imports ray at module level, but it is only reached
        # by DCGAT's own Optuna path in run.py, which we never call - our
        # sweep is tune.py. Stubbing avoids a ~100 MB dependency and its
        # transitive tree (msgpack, jsonschema, attrs, referencing, rpds).
        ("ray", "Only DCGAT's run.py Optuna path uses it; v_14 uses tune.py.\n"
                "    pip install ray   (only if you need run.py itself)"),
        ("ray.tune", "Only DCGAT's run.py Optuna path uses it."),
    ]:
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = _MissingModule(name, reason)
            stubbed.append(name)
    return stubbed
