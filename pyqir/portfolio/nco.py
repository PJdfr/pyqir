"""
Nested Cluster Optimisation (NCO).

NCO decomposes portfolio construction into two sequential mean-variance
optimisations:

  1. Intra-cluster: optimise weights within each cluster independently.
     Since assets within a cluster are highly correlated, the sub-covariance
     matrices are well-conditioned.

  2. Inter-cluster: treat each cluster as a meta-asset (a synthetic asset with
     the intra-cluster returns). Optimise weights across clusters.

The final weight of asset i in cluster c is:
    w_i = w_intra[i, c] * w_inter[c]

This avoids inverting the full ill-conditioned N×N covariance matrix, which
is the root cause of instability in classical mean-variance optimisation.

References: Lopez de Prado (2020), ch. 7.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def nested_cluster_optimisation(
    cov: pd.DataFrame,
    mu: pd.Series | None = None,
    clusters: dict | None = None,
    risk_aversion: float = 1.0,
) -> pd.Series:
    """Compute NCO portfolio weights.

    Parameters
    ----------
    cov : pd.DataFrame
        Covariance matrix (N × N, assets as index/columns).
    mu : pd.Series, optional
        Expected returns. If None, minimum-variance weights are used.
    clusters : dict, optional
        Pre-computed cluster assignments {cluster_id: [asset_names]}.
        If None, a single cluster containing all assets is used (equivalent
        to standard mean-variance).
    risk_aversion : float
        Scalar multiplier on expected returns in the utility function.

    Returns
    -------
    pd.Series
        Portfolio weights indexed by asset name. Weights sum to 1.
    """
    assets = list(cov.columns)

    if clusters is None:
        clusters = {0: assets}

    if mu is None:
        mu = pd.Series(0.0, index=assets)

    # Step 1: intra-cluster weights
    intra_w = {}  # {cluster_id: pd.Series of weights}
    cluster_returns = pd.DataFrame(index=mu.index if hasattr(mu, "index") else None)

    for cid, members in clusters.items():
        sub_cov = cov.loc[members, members]
        sub_mu = mu.loc[members]
        w = _mean_variance(sub_cov, sub_mu, risk_aversion)
        intra_w[cid] = pd.Series(w, index=members)

    # Step 2: synthetic cluster returns & covariance
    #   The synthetic return of cluster c is the weighted average of its members.
    #   We build a T-consistent proxy via the covariance algebra:
    #   Var(w'r) = w' Σ w,  Cov(w_c'r, w_d'r) = w_c' Σ_{c,d} w_d
    cluster_ids = list(clusters.keys())
    n_c = len(cluster_ids)
    meta_cov = np.zeros((n_c, n_c))
    meta_mu = np.zeros(n_c)

    for i, ci in enumerate(cluster_ids):
        wi = intra_w[ci].values
        members_i = clusters[ci]
        meta_mu[i] = wi @ mu.loc[members_i].values
        for j, cj in enumerate(cluster_ids):
            members_j = clusters[cj]
            wj = intra_w[cj].values
            cross_cov = cov.loc[members_i, members_j].values
            meta_cov[i, j] = wi @ cross_cov @ wj

    meta_cov_df = pd.DataFrame(meta_cov, index=cluster_ids, columns=cluster_ids)
    meta_mu_s = pd.Series(meta_mu, index=cluster_ids)

    # Inter-cluster weights
    inter_w_arr = _mean_variance(meta_cov_df, meta_mu_s, risk_aversion)
    inter_w = pd.Series(inter_w_arr, index=cluster_ids)

    # Combine
    final_w = pd.Series(0.0, index=assets)
    for cid, members in clusters.items():
        final_w.loc[members] = intra_w[cid] * inter_w[cid]

    return final_w / final_w.sum()


def intra_cluster_weights(
    cov: pd.DataFrame,
    clusters: dict,
    mu: pd.Series | None = None,
    risk_aversion: float = 1.0,
) -> dict:
    """Return the intra-cluster mean-variance weights per cluster.

    Returns
    -------
    dict : {cluster_id: pd.Series of weights}
    """
    if mu is None:
        mu = pd.Series(0.0, index=cov.columns)

    return {
        cid: pd.Series(
            _mean_variance(cov.loc[m, m], mu.loc[m], risk_aversion), index=m
        )
        for cid, m in clusters.items()
    }


def inter_cluster_weights(
    cov: pd.DataFrame,
    clusters: dict,
    intra_w: dict,
    mu: pd.Series | None = None,
    risk_aversion: float = 1.0,
) -> pd.Series:
    """Return the inter-cluster mean-variance weights given intra-cluster weights.

    Returns
    -------
    pd.Series indexed by cluster_id.
    """
    if mu is None:
        mu = pd.Series(0.0, index=cov.columns)

    cluster_ids = list(clusters.keys())
    n_c = len(cluster_ids)
    meta_cov = np.zeros((n_c, n_c))
    meta_mu = np.zeros(n_c)

    for i, ci in enumerate(cluster_ids):
        wi = intra_w[ci].values
        members_i = clusters[ci]
        meta_mu[i] = wi @ mu.loc[members_i].values
        for j, cj in enumerate(cluster_ids):
            wj = intra_w[cj].values
            members_j = clusters[cj]
            meta_cov[i, j] = wi @ cov.loc[members_i, members_j].values @ wj

    meta_cov_df = pd.DataFrame(meta_cov, index=cluster_ids, columns=cluster_ids)
    meta_mu_s = pd.Series(meta_mu, index=cluster_ids)
    w = _mean_variance(meta_cov_df, meta_mu_s, risk_aversion)
    return pd.Series(w, index=cluster_ids)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _mean_variance(
    cov: pd.DataFrame,
    mu: pd.Series,
    risk_aversion: float,
) -> np.ndarray:
    """Solve a constrained mean-variance problem: max μ'w - (λ/2) w'Σw.

    Constraints: w >= 0, sum(w) = 1  (long-only, fully invested).
    """
    n = len(mu)
    Sigma = cov.values
    m = mu.values

    def neg_utility(w):
        return -(risk_aversion * m @ w - 0.5 * w @ Sigma @ w)

    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}
    bounds = [(0.0, 1.0)] * n
    w0 = np.full(n, 1.0 / n)

    result = minimize(
        neg_utility,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )
    return result.x
