from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List, Optional

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import DATA_URL, COLUMN_NAMES_UCI


@dataclass(frozen=True)
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    scaler: StandardScaler


def load_dataset(data_url: str = DATA_URL) -> pd.DataFrame:
    """
    Load a breast cancer dataset from a URL.

    Supports:
    - UCI `wdbc.data` (no header, 32 columns)
    - CSVs with a `diagnosis` column and optional `id` / `Unnamed: 32`.
    """
    # First attempt: header-aware read (works for CSVs with proper column names).
    df = pd.read_csv(data_url)
    if any(str(c).strip().lower() == "diagnosis" for c in df.columns):
        return df

    # Fallback: headerless read (works for UCI wdbc.data).
    df_no_header = pd.read_csv(data_url, header=None)
    if df_no_header.shape[1] != len(COLUMN_NAMES_UCI):
        raise ValueError(
            f"Unexpected dataset shape/columns. Got {df_no_header.shape[1]} columns "
            f"but expected {len(COLUMN_NAMES_UCI)}."
        )
    df_no_header.columns = COLUMN_NAMES_UCI
    return df_no_header


def clean_and_prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    df = df.copy()

    # Remove columns that are fully empty.
    df = df.dropna(axis=1, how="all")

    # Standardize column lookup.
    lower_to_original = {str(c).strip().lower(): c for c in df.columns}

    # Drop irrelevant identifier columns.
    for candidate in ["id", "unnamed: 32", "unnamed:32"]:
        if candidate in lower_to_original:
            df = df.drop(columns=[lower_to_original[candidate]])

    # Identify diagnosis/target column.
    diagnosis_col: Optional[str] = None
    if "diagnosis" in lower_to_original:
        diagnosis_col = lower_to_original["diagnosis"]
    else:
        # Best-effort fallback: locate a column that looks like an M/B target.
        mb_values = {"m", "b"}
        for c in df.columns:
            vals = df[c].dropna().astype(str).str.strip().str.upper().unique()
            if len(vals) > 0 and set(vals).issubset({"M", "B"}):
                diagnosis_col = c
                break

    if diagnosis_col is None:
        raise ValueError("Could not find diagnosis/target column (expected values M/B).")

    # Encode target: M=1, B=0.
    y_raw = df[diagnosis_col]
    y_str = y_raw.astype(str).str.strip().str.upper()
    if set(y_str.dropna().unique()).issubset({"M", "B"}):
        # Handles pandas object/StringDtype as well as mixed string columns.
        y_enc = y_str.map({"M": 1, "B": 0})
    else:
        # Assume already numeric/binary-like.
        y_enc = y_raw

    df = df.drop(columns=[diagnosis_col])
    df = df.dropna(axis=0)

    # After dropping rows with missing feature values, align y.
    # (We do it explicitly to avoid index mismatch.)
    y_enc = y_enc.loc[df.index]

    # Ensure y is integer 0/1 (raises if unexpected labels are present).
    y_enc = y_enc.astype(int)

    feature_names = list(df.columns)
    if len(feature_names) != 30:
        # The user request expects 30 input features.
        raise ValueError(
            f"Expected 30 numeric features after cleaning, but found {len(feature_names)}. "
            "Check the dataset format/columns."
        )

    return df, y_enc, feature_names


def split_and_scale(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 42,
) -> PreparedData:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    return PreparedData(
        X_train=X_train_df,
        X_test=X_test_df,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(X.columns),
        scaler=scaler,
    )

