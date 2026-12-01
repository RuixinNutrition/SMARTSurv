"""Smoke test: one Cox cell on PBC2 full data, split 0.

Runs offline against the bundled public cohort CSVs. A real run of the full grid
is handled by the CLI (``smartsurv run``).
"""
import numpy as np

from smartsurv import datasets, runner


def test_one_cell_runs():
    data = datasets.load_cohort("PBC2")
    row = runner.evaluate_cell("PBC2", data, 0.0, "full", "-", 0.0, "cox", repeat=0)
    assert row is not None
    assert row["model"] == "cox"
    assert np.isfinite(row["auc"])
    assert 0.0 <= row["auc"] <= 1.0
