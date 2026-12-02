from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def mcscf_integral_options():
    """Use the Python reference integrals for small response tests in an unbuilt checkout."""
    engines = ("pyqed.qchem._basis_cy", "pyqed.qchem._integrals_cpp")
    if any(find_spec(name) is None for name in engines):
        return {"eri_backend": "python", "one_electron_cache": False}
    return {}
