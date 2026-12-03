"""Data loading, record normalisation and the base-paper preprocessing pipeline.

Preprocessing follows Section 3.2 of the base paper:
  * missing values -> mean (numeric) / most frequent (categorical)
  * one-hot dummies with the redundant first level removed
  * multicollinearity removal: drop features with |r| > 0.7
  * standard scaling
plus sentinel handling for "never happened" day counts and log-scaling of skewed cell doses.
All statistics are learned on the training split only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from config import RAW_CSV
from .schema import (CATEGORICAL_FEATURES, DAY_FEATURES, DERIVED_DROP, FEATURE_MAP, NUMERIC_FEATURES,
                     SENTINEL, SENTINEL_CUTOFF, TARGET, input_features)

DAY_CAPS = {"ANC_recovery": 40.0, "PLT_recovery": 300.0, "time_to_acute_GvHD_III_IV": 400.0}
LOG_COLS = ["CD34_x1e6_per_kg", "CD3_x1e8_per_kg", "CD3_to_CD34_ratio"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, na_values="?")
    df = df.drop(columns=[c for c in DERIVED_DROP if c in df.columns])
    for c in CATEGORICAL_FEATURES:
        if c in df.columns:
            df[c] = df[c].astype(object).where(df[c].notna(), None)
            df[c] = df[c].map(lambda v: None if v is None else str(v))
    return df


# --------------------------------------------------------------------------- records
def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() == "")


def normalise_record(rec: dict | None) -> dict:
    """Coerce UI/API/extracted values into dataset conventions and derive dependent fields."""
    rec = dict(rec or {})
    out: dict = {}
    for name, spec in FEATURE_MAP.items():
        v = rec.get(name)
        if _is_missing(v):
            out[name] = None
            continue
        if spec["type"] in ("num", "day"):
            if isinstance(v, str) and v.strip().lower() in ("never", "not achieved", "none"):
                out[name] = SENTINEL
                continue
            try:
                out[name] = float(v)
            except (TypeError, ValueError):
                out[name] = None
        else:
            s = str(v).strip()
            if name in ("recipient_ABO", "donor_ABO") and s.upper() == "O":
                s = "0"
            opts = {o.lower(): o for o in spec["options"]}
            out[name] = opts.get(s.lower())
    return derive_fields(out)


def derive_fields(r: dict) -> dict:
    d, rc = r.get("donor_CMV"), r.get("recipient_CMV")
    if r.get("CMV_status") is None and d and rc:
        r["CMV_status"] = float({("absent", "absent"): 0, ("present", "absent"): 1,
                                 ("absent", "present"): 2, ("present", "present"): 3}[(d, rc)])
    if r.get("ABO_match") is None and r.get("donor_ABO") and r.get("recipient_ABO"):
        r["ABO_match"] = "matched" if r["donor_ABO"] == r["recipient_ABO"] else "mismatched"
    if r.get("disease_group") is None and r.get("disease"):
        r["disease_group"] = "nonmalignant" if r["disease"] == "nonmalignant" else "malignant"
    cd34, cd3 = r.get("CD34_x1e6_per_kg"), r.get("CD3_x1e8_per_kg")
    if r.get("CD3_to_CD34_ratio") is None and cd34 and cd3:
        r["CD3_to_CD34_ratio"] = round(cd34 / cd3, 4)
    if r.get("acute_GvHD_III_IV") == "yes":
        r["acute_GvHD_II_III_IV"] = "yes"
    if r.get("acute_GvHD_III_IV") == "no" and r.get("time_to_acute_GvHD_III_IV") is None:
        r["time_to_acute_GvHD_III_IV"] = SENTINEL
    if r.get("HLA_match") and r.get("HLA_group_1") is None and r["HLA_match"] == "10/10":
        r["HLA_group_1"] = "matched"
    return r


def records_to_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for name in FEATURE_MAP:
        if name not in df.columns:
            df[name] = None
    return df


# --------------------------------------------------------------------------- preprocessing
def engineer(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in columns:
        if c in NUMERIC_FEATURES:
            X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        else:
            X[c] = df[c].astype(object)
    for c in DAY_FEATURES:
        if c in X.columns:
            v = X[c]
            never = v >= SENTINEL_CUTOFF
            X[c + "_never"] = np.where(v.isna(), np.nan, never.astype(float))
            X[c] = v.where(~never, DAY_CAPS[c])
    for c in LOG_COLS:
        if c in X.columns:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


class BMTPreprocessor:
    def __init__(self, protocol: str = "B", corr_threshold: float = 0.7):
        self.protocol = protocol
        self.corr_threshold = corr_threshold
        self.input_columns = input_features(protocol)

    # raw engineered column -> original clinical feature
    @staticmethod
    def source_feature(col: str) -> str:
        base = col.split("=", 1)[0]
        return base[:-6] if base.endswith("_never") else base

    def _encode(self, E: pd.DataFrame) -> pd.DataFrame:
        parts = {}
        for c in self.num_cols:
            parts[c] = E[c].astype(float).fillna(self.num_fill[c])
        for c in self.cat_cols:
            s = E[c].where(E[c].notna(), self.cat_fill[c]).astype(str)
            for level in self.categories[c][1:]:
                parts[f"{c}={level}"] = (s == level).astype(float)
        return pd.DataFrame(parts, index=E.index)

    def fit(self, df: pd.DataFrame) -> "BMTPreprocessor":
        E = engineer(df, self.input_columns)
        self.num_cols = [c for c in E.columns if c not in CATEGORICAL_FEATURES]
        self.cat_cols = [c for c in E.columns if c in CATEGORICAL_FEATURES]
        self.num_fill = E[self.num_cols].mean().fillna(0.0).to_dict()
        self.cat_fill, self.categories = {}, {}
        for c in self.cat_cols:
            observed = E[c].dropna().astype(str)
            mode = observed.mode()
            self.cat_fill[c] = str(mode.iloc[0]) if len(mode) else FEATURE_MAP[c]["options"][0]
            levels = [o for o in FEATURE_MAP[c]["options"] if o in set(observed)]
            self.categories[c] = levels or [self.cat_fill[c]]
        D = self._encode(E)
        D = D.loc[:, D.std(ddof=0) > 0]
        corr = D.corr().abs().fillna(0.0)
        cols = list(D.columns)
        dropped = set()
        for i, a in enumerate(cols):
            if a in dropped:
                continue
            for b in cols[i + 1:]:
                if b not in dropped and corr.loc[a, b] > self.corr_threshold:
                    dropped.add(b)
        self.dropped_correlated = sorted(dropped)
        self.columns = [c for c in cols if c not in dropped]
        self.mean_ = D[self.columns].mean().values.astype(np.float32)
        std = D[self.columns].std(ddof=0).values.astype(np.float32)
        self.std_ = np.where(std > 0, std, 1.0).astype(np.float32)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        E = engineer(df, self.input_columns)
        D = self._encode(E)
        for c in self.columns:
            if c not in D.columns:
                D[c] = 0.0
        X = D[self.columns].values.astype(np.float32)
        return (X - self.mean_) / self.std_

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def feature_names(self) -> list[str]:
        return list(self.columns)


def target(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].astype(int).values
