"""General utility functions for model evaluation and data manipulation."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import GridSearchCV


def bin_classification_metrics(
    title: str, y: np.ndarray, y_hat_proba: np.ndarray
) -> None:
    """Calculate and display binary classification performance metrics."""
    y_hat: np.ndarray = y_hat_proba > 0.5
    print(f"=== {title} metrics ===")
    print(f"F1-score: {f1_score(y, y_hat):.2f}")
    print(f"AUC-score: {roc_auc_score(y, y_hat_proba):.2f}")
    print(f"Accuracy: {accuracy_score(y, y_hat):.2f}")


def get_best_params_cv(
    estimator: object,
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
    scoring: str,
    **kwargs,
) -> dict:
    """Run grid search cross-validation and return optimal parameters."""
    grid_search_cv = GridSearchCV(
        estimator, params, scoring=scoring, refit=False, **kwargs
    )

    grid_search_cv.fit(X, y)
    return grid_search_cv.best_params_


def dict_key_replace(dictionary: dict, oldvalue: str, newvalue: str = "") -> dict:
    """Replace substring in all dictionary keys."""
    return {k.replace(oldvalue, newvalue): v for k, v in dictionary.items()}
