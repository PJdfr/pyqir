import numpy as np
import pandas as pd
import pytest
from pyqir.portfolio import nested_cluster_optimisation


def _simple_cov(n: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    cov = A @ A.T + np.eye(n)
    cols = [f"a{i}" for i in range(n)]
    return pd.DataFrame(cov, index=cols, columns=cols)


def test_nco_weights_sum_to_one():
    cov = _simple_cov()
    w = nested_cluster_optimisation(cov)
    assert abs(w.sum() - 1.0) < 1e-6


def test_nco_weights_are_non_negative():
    cov = _simple_cov()
    w = nested_cluster_optimisation(cov)
    assert (w >= -1e-8).all()


def test_nco_with_clusters():
    cov = _simple_cov(6)
    cols = list(cov.columns)
    clusters = {0: cols[:3], 1: cols[3:]}
    w = nested_cluster_optimisation(cov, clusters=clusters)
    assert abs(w.sum() - 1.0) < 1e-6
    assert w.index.tolist() == cols
