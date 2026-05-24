# pyqir

A personal quantitative library centralising techniques from asset management books and papers.

## Current coverage

| Module | Technique | Source |
|---|---|---|
| `covariance` | Marcenko-Pastur denoising & detoning | Lopez de Prado (2020) ch. 2-3 |
| `clustering` | ONC (Optimal Number of Clusters) | Lopez de Prado (2020) ch. 4 |
| `feature_importance` | MDI, MDA, SFI | Lopez de Prado (2020) ch. 6 |
| `portfolio` | NCO (Nested Cluster Optimisation) | Lopez de Prado (2020) ch. 7 |

## Install

```bash
pip install -e ".[dev]"
```

## Run tests

```bash
pytest
```

## Structure

```
pyqir/
├── pyqir/
│   ├── covariance/          # Denoising/detoning via RMT
│   ├── clustering/          # ONC
│   ├── feature_importance/  # MDI, MDA, SFI
│   └── portfolio/           # NCO
├── tests/
└── notebooks/               # Worked examples per chapter
```
