import numpy as np
import pandas as pd
import pytest
from pyqir.clustering import cluster_kmeans_base, cluster_kmeans_top


def _block_corr(n_blocks: int = 3, block_size: int = 5, noise: float = 0.1) -> pd.DataFrame:
    """Create a block-diagonal correlation matrix."""
    rng = np.random.default_rng(42)
    n = n_blocks * block_size
    corr = np.eye(n)
    for b in range(n_blocks):
        idx = slice(b * block_size, (b + 1) * block_size)
        block = rng.uniform(0.6, 0.9, (block_size, block_size))
        block = (block + block.T) / 2
        np.fill_diagonal(block, 1.0)
        corr[idx, idx] = block
    corr += rng.uniform(0, noise, (n, n))
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1.0)
    cols = [f"asset_{i}" for i in range(n)]
    return pd.DataFrame(corr, index=cols, columns=cols)


def test_cluster_kmeans_base_returns_valid_clusters():
    corr = _block_corr()
    corr_sorted, clusters, sil = cluster_kmeans_base(corr, max_clusters=6)
    all_assets = set(corr.columns)
    clustered = set(a for members in clusters.values() for a in members)
    assert clustered == all_assets, "All assets should be assigned to a cluster"
    assert len(clusters) >= 2


def test_cluster_kmeans_base_sorted_output():
    corr = _block_corr()
    corr_sorted, clusters, _ = cluster_kmeans_base(corr)
    expected_order = [a for members in clusters.values() for a in members]
    assert list(corr_sorted.columns) == expected_order


def test_cluster_kmeans_top_consistency():
    corr = _block_corr()
    _, clusters, sil = cluster_kmeans_top(corr, max_clusters=6)
    assert len(sil) == len(corr)
    all_assets = set(corr.columns)
    clustered = set(a for members in clusters.values() for a in members)
    assert clustered == all_assets
