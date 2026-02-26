"""Custom transformer classes for scikit-learn pipelines."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def check_column_names_are_valid(column_name_list: list[str], X: pd.DataFrame) -> None:
    """Validate that specified columns exist in DataFrame."""
    for column_name in column_name_list:
        if column_name not in set(X.columns):
            raise ValueError(
                f"DataFrame does not contain a column named: '{column_name}'"
            )


class DTypeFeatureConverter(BaseEstimator, TransformerMixin):
    """Convert specified features to a target data type."""

    def __init__(self, feature_list: list[str], dtype: type, inplace: bool = False):
        self.feature_list = feature_list
        self.dtype = dtype
        self.inplace = inplace

    def fit(self, X: pd.DataFrame, y=None):
        """Validate features and mark transformer as fitted."""
        check_column_names_are_valid(self.feature_list, X)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Convert feature columns to specified dtype."""
        check_is_fitted(self)
        check_column_names_are_valid(self.feature_list, X)
        if not self.inplace:
            X = X.copy()

        for column in self.feature_list:
            X[column] = X[column].astype(self.dtype)
        return X


class FeatureValueReplacer(BaseEstimator, TransformerMixin):
    """Replace feature values using a mapping dictionary."""

    def __init__(self, feature_list: list[str], mapping: dict, inplace: bool = False):
        self.feature_list = feature_list
        self.mapping = mapping
        self.inplace = inplace

    def fit(self, X: pd.DataFrame, y=None):
        """Validate features and mark transformer as fitted."""
        check_column_names_are_valid(self.feature_list, X)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply value mapping to specified feature columns."""
        check_is_fitted(self)
        check_column_names_are_valid(self.feature_list, X)
        if not self.inplace:
            X = X.copy()

        for column in self.feature_list:
            X[column] = X[column].replace(self.mapping)
        return X
