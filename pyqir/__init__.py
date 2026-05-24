"""
pyqir — quantitative techniques for asset management.

Modules:
  covariance        — denoising and detoning (ch. 2-3, Lopez de Prado 2020)
  clustering        — optimal number of clusters / ONC (ch. 4)
  feature_importance — MDI, MDA, SFI feature importance (ch. 6)
  portfolio         — nested cluster optimisation / NCO (ch. 7)
"""
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("pyqir")
except PackageNotFoundError:
    __version__ = "dev"
