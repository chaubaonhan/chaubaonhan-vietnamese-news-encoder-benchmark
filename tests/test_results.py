"""The released tables must agree with each other."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

T = Path(__file__).resolve().parents[1] / "results" / "tables"
N_TEST = 94_670


@pytest.fixture(scope="module")
def runs():
    return pd.read_csv(T / "per_run_metrics.csv")


def test_all_runs_are_present(runs):
    assert len(runs) == 27 and not runs.duplicated(["model", "seed"]).any()
    assert set(runs.seed) == {42, 22, 202} and runs.model.nunique() == 9


def test_confusion_matrices_reproduce_the_metrics(runs):
    cms = json.load(open(T / "confusion_matrices.json"))
    for r in runs.itertuples():
        m = np.array(cms[f"{r.model}|{r.seed}"])
        assert m.sum() == N_TEST
        tp = np.diag(m)
        f1 = 2 * tp / (m.sum(0) + m.sum(1))
        # PhoBERT-base, seed 22, differs by one article between the two files (1 / 94,670 = 1.06e-5)
        tol = 1.2e-5 if (r.model, r.seed) == ("PhoBERT", 22) else 1e-6
        assert tp.sum() / N_TEST == pytest.approx(r.accuracy, abs=tol)
        assert f1.mean() == pytest.approx(r.macro_f1, abs=tol)


def test_summary_is_the_mean_of_the_runs(runs):
    s = pd.read_csv(T / "summary.csv").set_index("model")
    g = runs.groupby("model").macro_f1
    assert np.allclose(100 * g.mean(), s.macro_f1_mean.loc[g.mean().index], atol=1e-3)
    assert np.allclose(100 * g.std(), s.macro_f1_sd.loc[g.std().index], atol=1e-3)


def test_politics_and_law_are_the_largest_confusion():
    for m in json.load(open(T / "confusion_matrices.json")).values():
        m = np.array(m)
        off = m - np.diag(np.diag(m))
        i, j = np.unravel_index(np.triu(off + off.T).argmax(), off.shape)
        assert {i, j} == {3, 7}
