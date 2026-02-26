"""Concise utilities for DataFrame preview in notebooks."""

import pandas as pd
from IPython.display import display


def dataset_sample(
    df_name: str, df_data: pd.DataFrame, seed: int | None = None
) -> None:
    """Display a random sample of DataFrame rows."""
    print(f"=== {df_name} dataset sample ===\n")
    display(df_data.sample(5, random_state=seed))
    print("\n")


def dataset_shape(df_name: str, df_data: pd.DataFrame) -> None:
    """Print the DataFrame's row and column count."""
    print(
        f"{df_name} dataframe shape: {df_data.shape[0]} rows, {df_data.shape[1]} columns"
    )


def dataset_columns_dtypes(df_name: str, df_data: pd.DataFrame) -> None:
    """Show column data types for schema verification."""
    print(f"=== {df_name} datatypes ===\n")
    display(df_data.dtypes)
    print("\n")


def dataset_columns_nunique(df_name: str, df_data: pd.DataFrame) -> None:
    """Display unique value counts per column."""
    print(f"=== {df_name} number of unique values ===\n")
    display(df_data.nunique())
    print("\n")


def dataset_columns_nnan(df_name: str, df_data: pd.DataFrame) -> None:
    """Report NaN counts per column for missing data overview."""
    print(f"=== {df_name} number of NaN values ===\n")
    display(df_data.isna().sum())
    print("\n")
