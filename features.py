"""features.py -- the ONE place where model features are defined and built.

Both part_b_churn.py (training) and copilot.py (re-scoring a single subscriber) import from here,
so the model always sees features computed exactly the same way (no training/serving skew).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AS_OF = pd.Timestamp("2026-03-31")           # observation window ends here; churn is measured in April 2026
WINDOW_START = pd.Timestamp("2025-10-01")    # "last six months" = Oct 2025 .. Mar 2026

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"
# Columns that only exist AFTER the subscriber has started leaving -> data leakage, never used as features
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]


def recharge_features(recharges):
    """Per-subscriber recharge features as of 2026-03-31.

    n_success_6m / n_failed_6m : counts of successful / failed recharges in the window
    recency_days               : days from AS_OF to the last successful recharge (NaN if none)
    Subscribers with no recharge rows at all are NOT in the result; callers reindex and fill counts with 0.
    """
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[(r["recharge_date"] >= WINDOW_START) & (r["recharge_date"] <= AS_OF)]
    g = r.groupby("subscriber_id")
    out = pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda s: int((s == "success").sum())),
        "n_failed_6m": g["status"].apply(lambda s: int((s == "failed").sum())),
    })
    last_ok = r[r["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (AS_OF - last_ok).dt.days          # missing when there is no successful recharge
    return out


def build_model_table(subscribers, recharges):
    """Join the three recharge features onto the clean subscriber table (one row per subscriber).

    Missing values are deliberately LEFT as NaN; the imputers inside the sklearn pipeline fill them
    after the split. Only the recharge counts are set to 0 for subscribers with no recharge rows.
    """
    feats = recharge_features(recharges)
    df = subscribers.merge(feats, how="left", left_on="subscriber_id", right_index=True)
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return df


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """ColumnTransformer: numeric -> median impute + scale; categorical -> most-frequent impute + one-hot.

    Always used INSIDE a Pipeline, so it is fitted on training rows only.
    """
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, list(numeric)), ("cat", cat, list(categorical))])


def clean_for_model(df):
    """Convert Python None (what SQLite returns for NULL) to NaN so imputers treat it as 'missing'."""
    return df.replace({None: np.nan})
