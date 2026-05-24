"""
Covariance estimation: denoising and detoning.

References: Lopez de Prado (2020), ch. 2-3.
"""
from .denoising import (
    marchenko_pastur_pdf,
    find_max_eval,
    denoise_covariance,
    detone_covariance,
    corr_to_cov,
    cov_to_corr,
)

__all__ = [
    "marchenko_pastur_pdf",
    "find_max_eval",
    "denoise_covariance",
    "detone_covariance",
    "corr_to_cov",
    "cov_to_corr",
]
