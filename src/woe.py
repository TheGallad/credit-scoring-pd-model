import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WoEEncoder(BaseEstimator, TransformerMixin):
    """Compute WoE and IV for features"""

    def __init__(self, bins: int = 10, min_iv: float = 0.02, eps: float = 1e-6):
        self.bins = bins
        self.min_iv = min_iv
        self.eps = eps
        self.woe_maps_: dict[str, dict] = {}
        self.bin_edges_: dict[str, np.ndarray] = {}
        self.iv_summary_: pd.DataFrame = pd.DataFrame()
        self.selected_features_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEEncoder":
        iv_records = []
        total_bad = (y == 1).sum()
        total_good = (y == 0).sum()

        for col in X.columns:
            series = X[col]
            if pd.api.types.is_numeric_dtype(series) and series.nunique() > self.bins:
                _, edges = pd.qcut(series, q=self.bins, retbins=True, duplicates="drop")
                edges[0] = -np.inf
                edges[-1] = np.inf
                self.bin_edges_[col] = edges
                binned = pd.cut(series, bins=edges.tolist()).astype(str).fillna("MISSING")
            else:
                binned = series.astype(str).fillna("MISSING")

            df_tmp = pd.DataFrame({"bin": binned, "target": y})
            grouped = df_tmp.groupby("bin", observed=False)["target"].agg(
                total="count", bad="sum"
            )
            grouped["good"] = grouped["total"] - grouped["bad"]

            dist_good = (grouped["good"] + self.eps) / (total_good + self.eps)
            dist_bad = (grouped["bad"] + self.eps) / (total_bad + self.eps)

            grouped["woe"] = np.log(dist_good / dist_bad)
            grouped["iv"] = (dist_good - dist_bad) * grouped["woe"]

            total_iv = grouped["iv"].sum()
            self.woe_maps_[col] = grouped["woe"].to_dict()
            iv_records.append({"feature": col, "iv": total_iv})

        self.iv_summary_ = (
            pd.DataFrame(iv_records)
            .sort_values(by="iv", ascending=False)
            .reset_index(drop=True)
        )
        self.selected_features_ = self.iv_summary_[
            (self.iv_summary_["iv"] >= self.min_iv) & (self.iv_summary_["iv"] <= 0.6)
        ]["feature"].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)
        for col in self.selected_features_:
            series = X[col]
            if col in self.bin_edges_:
                binned = pd.cut(series, bins=self.bin_edges_[col].tolist()).astype(str).fillna("MISSING")
            else:
                binned = series.astype(str).fillna("MISSING")
            X_out[col] = binned.map(self.woe_maps_[col]).fillna(0.0)
        return X_out
