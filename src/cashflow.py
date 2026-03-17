"""
cashflow.py – Cashflow computation for UNISPEND_AI.

Provides income vs expense separation and balance-aware runway
analysis.  Entirely additive — no existing modules are affected.
"""

from typing import Any, Dict, Optional

import pandas as pd

from src.logger import logger


def calculate_cashflow(
    df: pd.DataFrame,
    balance: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute cashflow metrics from a *signed* transaction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least ``amount`` and ``time`` columns.
        Positive amounts = income, negative amounts = expense.
    balance : float or None
        Current account balance.  When provided the function also
        computes ``daily_burn_rate`` and ``days_of_runway``.

    Returns
    -------
    dict
        Keys: ``total_income``, ``total_expense``, ``net_cashflow``,
        and optionally ``daily_burn_rate``, ``days_of_runway``.
        Returns safe defaults on any error.
    """
    try:
        income_mask = df["amount"] > 0
        expense_mask = df["amount"] < 0

        total_income = float(df.loc[income_mask, "amount"].sum())
        total_expense = float(df.loc[expense_mask, "amount"].sum())  # negative
        total_expense_abs = abs(total_expense)
        net_cashflow = total_income - total_expense_abs

        result: Dict[str, Any] = {
            "total_income": round(total_income, 2),
            "total_expense": round(total_expense_abs, 2),
            "net_cashflow": round(net_cashflow, 2),
        }

        # Balance-aware runway calculation
        if balance is not None:
            try:
                # Number of unique calendar days in the dataset
                if "time" in df.columns:
                    num_days = max(
                        (df["time"].max() - df["time"].min()).days + 1, 1
                    )
                else:
                    num_days = max(df["date"].nunique(), 1)
            except Exception:
                num_days = max(len(df), 1)
            try:

                daily_burn = total_expense_abs / num_days if num_days > 0 else 0.0
                days_left = (balance / daily_burn) if daily_burn > 0 else float("inf")

                result["daily_burn_rate"] = round(daily_burn, 2)
                result["days_of_runway"] = (
                    round(days_left, 1) if days_left != float("inf") else None
                )
            except Exception:
                result["daily_burn_rate"] = 0.0
                result["days_of_runway"] = None

        # Optional savings rate (safe, additive)
        try:
            if total_income > 0:
                result["savings_rate"] = round(
                    (total_income - total_expense_abs) / total_income, 4
                )
        except Exception:
            pass

        logger.info(
            "Cashflow computed: income=%.2f, expense=%.2f, net=%.2f",
            total_income,
            total_expense_abs,
            net_cashflow,
        )
        return result

    except Exception as exc:
        logger.warning("Cashflow calculation failed (%s). Returning defaults.", exc)
        return {
            "total_income": 0.0,
            "total_expense": 0.0,
            "net_cashflow": 0.0,
        }
