"""
Feature importance methods for financial ML.

Three complementary approaches:

MDI (Mean Decrease Impurity)
    In-sample, uses the impurity reduction at each tree node. Fast but
    biased toward high-cardinality and continuous features.

MDA (Mean Decrease Accuracy)
    Out-of-sample, uses permutation. Slower, but unbiased and accounts for
    substitution effects. Preferred when computational budget allows.

SFI (Single Feature Importance)
    Trains a separate model for each feature in isolation, measuring the
    CV score. Conservative: ignores interactions. Good as a sanity check.

References: Lopez de Prado (2020), ch. 6.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.inspection import permutation_importance


# ---------------------------------------------------------------------------
# MDI
# ---------------------------------------------------------------------------

def mean_decrease_impurity(
    model: RandomForestClassifier | RandomForestRegressor,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract MDI feature importance from a fitted random forest.

    Parameters
    ----------
    model : fitted RandomForest{Classifier,Regressor}
    feature_names : list of str

    Returns
    -------
    pd.DataFrame with columns ['mean', 'std'], index = feature names,
    sorted descending by mean importance.
    """
    imp = {
        name: [] for name in feature_names
    }
    for tree in model.estimators_:
        for name, importance in zip(feature_names, tree.feature_importances_):
            imp[name].append(importance)

    df = pd.DataFrame(
        {"mean": {k: np.mean(v) for k, v in imp.items()},
         "std":  {k: np.std(v)  for k, v in imp.items()}}
    )
    df /= df["mean"].sum()  # normalise
    return df.sort_values("mean", ascending=False)


# ---------------------------------------------------------------------------
# MDA
# ---------------------------------------------------------------------------

def mean_decrease_accuracy(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    scoring: str = "neg_log_loss",
    random_state: int = 42,
) -> pd.DataFrame:
    """Permutation-based feature importance (MDA).

    Fits the model on each CV fold, then measures the drop in score when
    each feature is randomly shuffled — larger drops indicate higher importance.

    Parameters
    ----------
    model : estimator with fit/predict_proba.
    X : pd.DataFrame — feature matrix.
    y : pd.Series — target labels.
    cv : int — number of CV folds.
    scoring : str — sklearn scoring metric.
    random_state : int

    Returns
    -------
    pd.DataFrame with columns ['mean', 'std'], sorted descending.
    """
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    baseline_scores = cross_val_score(model, X, y, cv=cv_splitter, scoring=scoring)
    baseline = baseline_scores.mean()

    imp = {col: [] for col in X.columns}

    for train_idx, test_idx in cv_splitter.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        model.fit(X_train, y_train)

        result = permutation_importance(
            model, X_test, y_test,
            scoring=scoring,
            n_repeats=1,
            random_state=random_state,
        )
        for i, col in enumerate(X.columns):
            imp[col].append(result.importances_mean[i])

    df = pd.DataFrame(
        {"mean": {k: np.mean(v) for k, v in imp.items()},
         "std":  {k: np.std(v)  for k, v in imp.items()}}
    )
    return df.sort_values("mean", ascending=False)


# ---------------------------------------------------------------------------
# SFI
# ---------------------------------------------------------------------------

def single_feature_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    scoring: str = "neg_log_loss",
    random_state: int = 42,
) -> pd.DataFrame:
    """Single Feature Importance (SFI).

    Trains the model using only one feature at a time and records the
    CV score. Captures the standalone predictive power of each feature,
    without interaction effects.

    Parameters
    ----------
    model : sklearn estimator.
    X : pd.DataFrame — feature matrix.
    y : pd.Series — target.
    cv : int — CV folds.
    scoring : str — sklearn scoring metric.
    random_state : int

    Returns
    -------
    pd.DataFrame with columns ['mean', 'std'], sorted descending.
    """
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    results = {}

    for col in X.columns:
        scores = cross_val_score(
            model, X[[col]], y, cv=cv_splitter, scoring=scoring
        )
        results[col] = {"mean": scores.mean(), "std": scores.std()}

    df = pd.DataFrame(results).T
    return df.sort_values("mean", ascending=False)
