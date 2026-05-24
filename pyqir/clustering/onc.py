"""
Optimal Number of Clusters (ONC) algorithm.

The ONC algorithm selects k via silhouette score over multiple k-means
initialisations, then applies a quality-gate: clusters that reduce the
average intra-cluster correlation compared to the overall mean are split
further in a second pass.

References: Lopez de Prado (2020), ch. 4.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples


def cluster_kmeans_base(
    corr: pd.DataFrame,
    max_clusters: int | None = None,
    n_init: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Run k-means over a correlation matrix and select k via silhouette score.

    Parameters
    ----------
    corr : pd.DataFrame
        Correlation matrix (N × N).
    max_clusters : int, optional
        Upper bound on k. Defaults to N // 2.
    n_init : int
        Number of k-means initialisations per k.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    corr_sorted : pd.DataFrame
        Correlation matrix with rows/columns reordered by cluster.
    clusters : dict
        Mapping {cluster_id: [column_names]}.
    silhouette : pd.Series
        Per-observation silhouette scores.
    """
    x = _corr_to_distance_matrix(corr)
    n = x.shape[0]
    max_k = min(max_clusters or max(2, n // 2), n - 1)  # silhouette requires k < n_samples

    best_score = -1.0
    best_km = None

    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(x)
        if len(np.unique(labels)) < 2:
            continue
        sil = silhouette_samples(x, labels)
        score = sil.mean()
        if score > best_score:
            best_score = score
            best_km = km
            best_labels = labels
            best_sil = sil

    if best_km is None:
        raise RuntimeError("Could not find a valid clustering with k >= 2.")

    clusters = _labels_to_clusters(corr.columns, best_labels)
    corr_sorted = _sort_corr_by_clusters(corr, clusters)
    silhouette = pd.Series(best_sil, index=corr.columns)
    return corr_sorted, clusters, silhouette


def cluster_kmeans_top(
    corr: pd.DataFrame,
    max_clusters: int | None = None,
    n_init: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Two-pass ONC: base clustering followed by a quality-gated re-cluster.

    Clusters whose average intra-cluster correlation falls below the
    global mean are flagged as low quality and re-clustered independently.

    Parameters
    ----------
    corr : pd.DataFrame
        Correlation matrix.
    max_clusters : int, optional
        Upper bound on k (passed to base clustering).
    n_init : int
        K-means initialisations per k.
    random_state : int
        Random seed.

    Returns
    -------
    corr_sorted : pd.DataFrame
        Reordered correlation matrix.
    clusters : dict
        Final cluster assignments.
    silhouette : pd.Series
        Per-observation silhouette scores.
    """
    corr_sorted, clusters, silhouette = cluster_kmeans_base(
        corr, max_clusters, n_init, random_state
    )

    cluster_quality = {
        k: corr.loc[members, members].values[
            np.triu_indices(len(members), k=1)
        ].mean()
        for k, members in clusters.items()
        if len(members) > 1
    }

    if not cluster_quality:
        return corr_sorted, clusters, silhouette

    global_mean = np.mean(list(cluster_quality.values()))
    low_quality = [k for k, q in cluster_quality.items() if q < global_mean]

    if not low_quality:
        return corr_sorted, clusters, silhouette

    # Collect members of low-quality clusters for re-clustering
    redo_cols = [m for k in low_quality for m in clusters[k]]
    good_clusters = {k: v for k, v in clusters.items() if k not in low_quality}

    if len(redo_cols) >= 4:
        sub_corr = corr.loc[redo_cols, redo_cols]
        _, sub_clusters, sub_sil = cluster_kmeans_base(
            sub_corr, max_clusters, n_init, random_state
        )
        # Re-number sub-clusters to avoid key collisions
        offset = max(good_clusters.keys(), default=-1) + 1
        sub_clusters = {k + offset: v for k, v in sub_clusters.items()}
        good_clusters.update(sub_clusters)
        silhouette.update(sub_sil)

    corr_sorted = _sort_corr_by_clusters(corr, good_clusters)
    return corr_sorted, good_clusters, silhouette


def make_new_outputs(
    corr: pd.DataFrame,
    clusters: dict,
    clusters2: dict,
) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Merge two sets of cluster assignments and re-sort the correlation matrix.

    Utility used when combining results from multiple clustering passes.
    """
    merged = {**clusters}
    offset = max(clusters.keys(), default=-1) + 1
    for k, v in clusters2.items():
        merged[k + offset] = v
    corr_sorted = _sort_corr_by_clusters(corr, merged)
    x = _corr_to_distance_matrix(corr)
    all_labels = _clusters_to_labels(corr.columns, merged)
    sil = pd.Series(silhouette_samples(x, all_labels), index=corr.columns)
    return corr_sorted, merged, sil


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _corr_to_distance_matrix(corr: pd.DataFrame) -> np.ndarray:
    """Angular distance: d = sqrt(0.5 * (1 - rho))."""
    return np.sqrt(np.clip(0.5 * (1.0 - corr.values), 0.0, 1.0))


def _labels_to_clusters(columns, labels: np.ndarray) -> dict:
    clusters = {}
    for col, label in zip(columns, labels):
        clusters.setdefault(int(label), []).append(col)
    return clusters


def _clusters_to_labels(columns, clusters: dict) -> np.ndarray:
    col_to_label = {col: k for k, members in clusters.items() for col in members}
    return np.array([col_to_label[c] for c in columns])


def _sort_corr_by_clusters(corr: pd.DataFrame, clusters: dict) -> pd.DataFrame:
    order = [col for members in clusters.values() for col in members]
    return corr.loc[order, order]
