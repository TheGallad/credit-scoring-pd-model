from pathlib import Path

import numpy as np
import pandas as pd


def load_table(raw_dir: Path, prefix: str) -> pd.DataFrame:
    """Load a dataset table from Parquet (single file or partitioned directory)."""
    matches = list(raw_dir.glob(f"{prefix}*"))
    if not matches:
        raise FileNotFoundError(f"Table matching '{prefix}*' not found in {raw_dir}")
    return pd.read_parquet(matches[0])


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean anomalies and create domain-specific credit risk features."""
    data = df.copy()

    # Clean DAYS_EMPLOYED anomaly (365243 days -> ~1000 years)
    anom_mask = data["DAYS_EMPLOYED"] == 365243
    data["DAYS_EMPLOYED_ANOM"] = anom_mask.astype(int)
    data["DAYS_EMPLOYED"] = data["DAYS_EMPLOYED"].replace(365243, np.nan)

    # Financial burden and credit ratios
    data["CREDIT_INCOME_RATIO"] = data["AMT_CREDIT"] / (data["AMT_INCOME_TOTAL"] + 1.0)
    data["ANNUITY_INCOME_RATIO"] = data["AMT_ANNUITY"] / (data["AMT_INCOME_TOTAL"] + 1.0)
    data["CREDIT_TERM_MONTHS"] = data["AMT_CREDIT"] / (data["AMT_ANNUITY"] + 1.0)
    data["GOODS_CREDIT_RATIO"] = data["AMT_GOODS_PRICE"] / (data["AMT_CREDIT"] + 1.0)

    # Age and employment ratios
    data["AGE_YEARS"] = -data["DAYS_BIRTH"] / 365.25
    data["EMPLOYED_YEARS"] = -data["DAYS_EMPLOYED"] / 365.25
    data["EMPLOYED_TO_AGE_RATIO"] = data["DAYS_EMPLOYED"] / (data["DAYS_BIRTH"] - 1.0)

    # External scoring aggregations
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    data["EXT_SOURCE_MEAN"] = data[ext_cols].mean(axis=1)
    data["EXT_SOURCE_STD"] = data[ext_cols].std(axis=1)
    data["EXT_SOURCE_PROD"] = (
        data["EXT_SOURCE_1"] * data["EXT_SOURCE_2"] * data["EXT_SOURCE_3"]
    )

    return data


def aggregate_previous_applications(prev_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate historical loan applications per client (SK_ID_CURR)."""
    prev = prev_df.copy()
    prev["IS_APPROVED"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    prev["IS_REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    prev["APP_CREDIT_RATIO"] = prev["AMT_APPLICATION"] / (prev["AMT_CREDIT"] + 1.0)

    agg_df = (
        prev.groupby("SK_ID_CURR", as_index=False)
        .agg(
            PREV_APP_COUNT=("SK_ID_PREV", "count"),
            PREV_APPROVED_COUNT=("IS_APPROVED", "sum"),
            PREV_REFUSED_COUNT=("IS_REFUSED", "sum"),
            PREV_APPROVAL_RATE=("IS_APPROVED", "mean"),
            PREV_REFUSAL_RATE=("IS_REFUSED", "mean"),
            PREV_CREDIT_MEAN=("AMT_CREDIT", "mean"),
            PREV_CREDIT_MAX=("AMT_CREDIT", "max"),
            PREV_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
            PREV_APP_CREDIT_RATIO_MEAN=("APP_CREDIT_RATIO", "mean"),
        )
    )
    return agg_df


def build_feature_matrix(raw_dir: Path) -> pd.DataFrame:
    """Build complete feature matrix combining main applications and historical aggregates."""
    app_df = load_table(raw_dir, "application_train")
    app_df = add_domain_features(app_df)

    prev_df = load_table(raw_dir, "previous_application")
    prev_agg = aggregate_previous_applications(prev_df)

    merged = app_df.merge(prev_agg, on="SK_ID_CURR", how="left")
    merged["PREV_APP_COUNT"] = merged["PREV_APP_COUNT"].fillna(0)
    return merged
