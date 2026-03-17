"""
preprocessing.py – Data cleaning pipeline for UNISPEND_AI.

Cleans and prepares raw transaction DataFrames before feature
engineering or model inference.
"""

import pandas as pd

from src.config import REQUIRED_COLUMNS
from src.logger import logger


def _validate_columns(df: pd.DataFrame) -> None:
    """
    Raise ValueError if any required column is missing from *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transaction DataFrame to validate.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Transaction data is missing required column(s): {missing}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalise a raw transaction DataFrame.

    Steps applied (in order):
    1. Validate that required columns are present.
    2. Drop exact duplicate rows.
    3. Parse timestamps safely; drop rows with unparseable dates.
    4. Drop rows with missing, zero, or negative amounts.
    5. Normalise the ``category`` column to lowercase stripped strings;
       drop rows with missing or empty categories.
    6. Derive ``date`` (date only) and ``hour`` (0–23) helper columns.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transactions with at least ``time``, ``amount``, and
        ``category`` columns.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for feature engineering.

    Raises
    ------
    ValueError
        If a required column is absent or if the cleaned DataFrame
        contains fewer than 1 valid row.
    """
    logger.info("Starting data cleaning. Input rows: %d", len(df))

    # 1 – Validate required columns
    _validate_columns(df)

    # 2 – Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        logger.info("Removed %d duplicate row(s).", dropped)

    # 3 – Parse timestamps; coerce bad values to NaT then drop them
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    bad_timestamps = df["time"].isna().sum()
    if bad_timestamps:
        logger.warning("Dropping %d row(s) with invalid timestamps.", bad_timestamps)
    df = df.dropna(subset=["time"])

    # 4 – Remove invalid amounts (missing, zero, or negative)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["amount"])
    df = df[df["amount"] > 0]
    removed = before - len(df)
    if removed:
        logger.warning("Dropped %d row(s) with invalid amount values.", removed)

    # 5 – Normalise categories
    df["category"] = df["category"].astype(str).str.strip().str.lower()
    df = df[df["category"].notna() & (df["category"] != "") & (df["category"] != "nan")]

    # 6 – Derive helper columns
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    df = df.reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(
            "No valid transactions remain after cleaning. "
            "Please check your input data."
        )

    logger.info("Cleaning complete. Remaining rows: %d", len(df))
    return df


def clean_transactions_signed(df: pd.DataFrame) -> tuple:
    """
    Return both a positive-only cleaned DataFrame AND a signed DataFrame.

    The positive-only DataFrame is produced by the existing
    ``clean_transactions()`` and is used by all legacy pipeline steps.
    The signed DataFrame retains negative amounts (income rows) and is
    used exclusively by the new cashflow module.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transactions (may contain negative amounts for income).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(cleaned_positive_df, signed_df)``
    """
    try:
        # Build the signed DataFrame (light cleaning, keep negatives)
        df_signed = df.copy()
        df_signed["amount"] = pd.to_numeric(df_signed["amount"], errors="coerce")
        df_signed = df_signed.dropna(subset=["amount"])
        df_signed = df_signed[df_signed["amount"] != 0]
        df_signed["time"] = pd.to_datetime(df_signed["time"], errors="coerce")
        df_signed = df_signed.dropna(subset=["time"])

        # For the positive-only path, convert negatives to positives
        # so existing clean_transactions works correctly
        df_positive = df.copy()
        df_positive["amount"] = pd.to_numeric(df_positive["amount"], errors="coerce")
        df_positive["amount"] = df_positive["amount"].abs()
        cleaned = clean_transactions(df_positive)
    except Exception as exc:
        logger.warning(
            "clean_transactions_signed fallback: %s. Using standard cleaner.", exc
        )
        # Fallback: just run existing cleaner on the original data
        cleaned = clean_transactions(df)
        df_signed = cleaned.copy()

    return cleaned, df_signed