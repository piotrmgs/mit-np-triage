"""The result files shipped in results/ are consistent (checksums, report manifest, regenerated tables/macros)."""
import importlib.util
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")


@pytest.mark.skipif(not os.path.isfile(os.path.join(RES, "SHA256SUMS")), reason="results/ not present")
def test_shipped_results_are_consistent():
    spec = importlib.util.spec_from_file_location("check_results", os.path.join(REPO, "scripts", "check_results.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check(RES) == []
