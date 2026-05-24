"""
Covariance matrix denoising via Random Matrix Theory (Marcenko-Pastur).

Key ideas
---------
A sample covariance matrix built from T observations of N assets has noise
eigenvalues that follow the Marcenko-Pastur distribution when T >> N.
Eigenvalues above the theoretical maximum λ+ carry signal; those below are
noise and should be replaced by their average (constant residual variance).

Optionally, the market factor (largest eigenvalue) can be *detoned* so that
the residual correlation reflects only idiosyncratic co-movement.

References: Lopez de Prado (2020), ch. 2-3.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cov_to_corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a covariance matrix to a correlation matrix.

    Returns (corr, std) where std is the vector of standard deviations so
    that the original covariance can be recovered via corr_to_cov.
    """
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    return corr, std


def corr_to_cov(corr: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Recover a covariance matrix from a correlation matrix and std vector."""
    return corr * np.outer(std, std)


# ---------------------------------------------------------------------------
# Marcenko-Pastur distribution
# ---------------------------------------------------------------------------

def marchenko_pastur_pdf(
    var: float,
    q: float,
    pts: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Theoretical Marcenko-Pastur probability density function.

    Parameters
    ----------
    var : float
        Variance of the underlying distribution (σ²).
    q : float
        Ratio T/N (observations / variables). Must be >= 1.
    pts : int
        Number of evaluation points.

    Returns
    -------
    eigenvalues : np.ndarray
        Grid of eigenvalue values in [λ-, λ+].
    pdf : np.ndarray
        Corresponding density values.
    """
    if q < 1:
        raise ValueError("q = T/N must be >= 1")
    lambda_minus = var * (1 - 1.0 / q**0.5) ** 2
    lambda_plus = var * (1 + 1.0 / q**0.5) ** 2
    evals = np.linspace(lambda_minus + 1e-10, lambda_plus, pts)
    pdf = (
        q
        / (2 * np.pi * var * evals)
        * np.sqrt((lambda_plus - evals) * (evals - lambda_minus))
    )
    return evals, pdf


# ---------------------------------------------------------------------------
# Fitting the Marcenko-Pastur distribution to observed eigenvalues
# ---------------------------------------------------------------------------

def _mp_pdf_on_grid(evals_obs: np.ndarray, var: float, q: float) -> np.ndarray:
    """Evaluate the MP pdf at the observed eigenvalue locations."""
    lambda_minus = var * (1 - 1.0 / q**0.5) ** 2
    lambda_plus = var * (1 + 1.0 / q**0.5) ** 2
    in_support = (evals_obs >= lambda_minus) & (evals_obs <= lambda_plus)
    pdf = np.zeros_like(evals_obs, dtype=float)
    x = evals_obs[in_support]
    pdf[in_support] = (
        q
        / (2 * np.pi * var * x)
        * np.sqrt((lambda_plus - x) * (x - lambda_minus))
    )
    return pdf


def find_max_eval(
    evals_obs: np.ndarray,
    q: float,
    bandwidth: float = 0.25,
) -> tuple[float, float]:
    """Fit the Marcenko-Pastur distribution and return (λ+, fitted σ²).

    Uses kernel density estimation of the empirical eigenvalue distribution
    and minimises the sum-of-squared errors against the MP pdf to find the
    best-fit variance σ².

    Parameters
    ----------
    evals_obs : np.ndarray
        Observed eigenvalues (from the sample correlation matrix).
    q : float
        T / N ratio.
    bandwidth : float
        KDE bandwidth (Scott's rule if 0, otherwise fixed).

    Returns
    -------
    lambda_plus : float
        Theoretical maximum noise eigenvalue under the fitted σ².
    var : float
        Fitted variance (σ²).
    """
    from scipy.stats import gaussian_kde

    kde = gaussian_kde(evals_obs, bw_method=bandwidth)
    eval_grid = np.linspace(evals_obs.min(), evals_obs.max(), 1000)
    empirical_pdf = kde(eval_grid)

    def objective(params):
        var = params[0]
        if var <= 0:
            return 1e10
        theoretical = _mp_pdf_on_grid(eval_grid, var, q)
        return np.sum((empirical_pdf - theoretical) ** 2)

    result = minimize(objective, x0=[1.0], bounds=[(1e-5, None)], method="L-BFGS-B")
    var_fitted = result.x[0]
    lambda_plus = var_fitted * (1 + 1.0 / q**0.5) ** 2
    return lambda_plus, var_fitted


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------

def denoise_covariance(
    cov: np.ndarray,
    q: float,
    bandwidth: float = 0.25,
    alpha: float = 0.0,
) -> np.ndarray:
    """Denoise a covariance matrix via the constant-residual method.

    Eigenvalues below λ+ (noise) are replaced by their mean, preserving
    the trace. Signal eigenvalues are left intact.

    Parameters
    ----------
    cov : np.ndarray
        Sample covariance matrix (N × N).
    q : float
        T / N ratio (observations / variables).
    bandwidth : float
        KDE bandwidth for MP fitting.
    alpha : float
        Blend between full denoising (0) and no denoising (1). Allows a
        shrinkage-style partial correction.

    Returns
    -------
    np.ndarray
        Denoised covariance matrix of the same shape.
    """
    corr, std = cov_to_corr(cov)
    evals, evecs = eigh(corr)  # sorted ascending, real-symmetric guaranteed
    evals = evals[::-1]        # descending
    evecs = evecs[:, ::-1]

    lambda_plus, _ = find_max_eval(evals, q, bandwidth)

    # Replace noise eigenvalues with their mean
    n_signal = int(np.sum(evals > lambda_plus))
    n_signal = max(n_signal, 1)  # keep at least one signal component

    evals_denoised = evals.copy()
    noise_mean = evals[n_signal:].mean()
    evals_denoised[n_signal:] = noise_mean

    # Blend (alpha=0 → full denoising, alpha=1 → no change)
    evals_final = alpha * evals + (1 - alpha) * evals_denoised

    corr_denoised = evecs @ np.diag(evals_final) @ evecs.T
    # Re-normalise diagonal to 1
    corr_denoised = _rescale_diagonal(corr_denoised)
    return corr_to_cov(corr_denoised, std)


def detone_covariance(
    cov: np.ndarray,
    q: float,
    n_market_factors: int = 1,
    bandwidth: float = 0.25,
) -> np.ndarray:
    """Denoise and then detone a covariance matrix.

    Detoning removes the market factor(s) — the largest eigenvalue(s) —
    so that residual correlations reflect only idiosyncratic co-movement.
    This yields a matrix that is better conditioned for portfolio optimisation.

    Parameters
    ----------
    cov : np.ndarray
        Sample covariance matrix.
    q : float
        T / N ratio.
    n_market_factors : int
        Number of leading eigenvectors to remove (usually 1).
    bandwidth : float
        KDE bandwidth for MP fitting.

    Returns
    -------
    np.ndarray
        Detoned (and denoised) covariance matrix.
    """
    cov_denoised = denoise_covariance(cov, q, bandwidth)
    corr, std = cov_to_corr(cov_denoised)
    evals, evecs = eigh(corr)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]

    # Remove market factors from the spectral decomposition
    evals_detoned = evals[n_market_factors:]
    evecs_detoned = evecs[:, n_market_factors:]

    corr_detoned = evecs_detoned @ np.diag(evals_detoned) @ evecs_detoned.T
    corr_detoned = _rescale_diagonal(corr_detoned)
    return corr_to_cov(corr_detoned, std)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rescale_diagonal(corr: np.ndarray) -> np.ndarray:
    """Rescale a near-correlation matrix so its diagonal is exactly 1."""
    d = np.sqrt(np.diag(corr))
    d[d == 0] = 1.0
    return corr / np.outer(d, d)
