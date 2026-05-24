import numpy as np
import pytest
from pyqir.covariance import (
    cov_to_corr,
    corr_to_cov,
    marchenko_pastur_pdf,
    denoise_covariance,
    detone_covariance,
)


def _random_cov(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return A @ A.T / n + np.eye(n) * 0.1


def test_cov_corr_roundtrip():
    cov = _random_cov(10)
    corr, std = cov_to_corr(cov)
    assert np.allclose(np.diag(corr), 1.0), "diagonal of corr should be 1"
    recovered = corr_to_cov(corr, std)
    assert np.allclose(recovered, cov, atol=1e-10)


def test_marchenko_pastur_pdf_shape():
    evals, pdf = marchenko_pastur_pdf(var=1.0, q=2.0)
    assert len(evals) == len(pdf)
    assert np.all(pdf >= 0)


def test_marchenko_pastur_pdf_invalid_q():
    with pytest.raises(ValueError):
        marchenko_pastur_pdf(var=1.0, q=0.5)


def test_denoise_preserves_shape():
    cov = _random_cov(20)
    denoised = denoise_covariance(cov, q=5.0)
    assert denoised.shape == cov.shape


def test_denoise_is_positive_semidefinite():
    cov = _random_cov(20)
    denoised = denoise_covariance(cov, q=5.0)
    evals = np.linalg.eigvalsh(denoised)
    assert np.all(evals >= -1e-9), f"Not PSD: min eigenvalue = {evals.min()}"


def test_detone_preserves_shape():
    cov = _random_cov(20)
    detoned = detone_covariance(cov, q=5.0)
    assert detoned.shape == cov.shape
