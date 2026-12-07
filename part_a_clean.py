"""Part A -- Data Foundation: audit, clean, store in SQLite, query.

Run:  python part_a_clean.py
Reads : data/raw/*.csv                      (written by generate_data.py)
Writes: data/clean/{subscribers,recharges,plans}.csv, data/tataplay.db
Rule  : NO missing value is filled here. Imputation happens later inside the Part B
        pipeline, *after* the train/validation/test split, so that no test row can
        influence a statistic (median, mean ...) used to fill gaps.
"""
import os
import re
import sqlite3

import pandas as pd

RAW, CLEAN = os.path.join("data", "raw"), os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
os.makedirs(CLEAN, exist_ok=True)
os.makedirs("sql", exist_ok=True)


def title(text):
    """Print a section banner so the console log reads like a report."""
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def audit(df, name):
    """Print shape, dtypes and missing-value count/percent for every column of a raw table."""
    title(f"AUDIT: {name}")
    print("shape:", df.shape)
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())


# ----------------------------------------------------------------------------- 1. load raw
# keep_default_na=True means blank cells become NaN; everything else stays as read
subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"))
plans = pd.read_csv(os.path.join(RAW, "plans.csv"))

# ----------------------------------------------------------------------------- 2. audit
audit(subs_raw, "subscribers.csv (raw)")
audit(rech_raw, "recharges.csv (raw)")

title("AUDIT: headline figures")
amount_numeric = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
print("subscribers rows                      :", len(subs_raw))
print("subscribers exact duplicate rows      :", int(subs_raw.duplicated().sum()))
print("distinct subscriber_id                :", subs_raw["subscriber_id"].nunique())
print("blank age                             :", int(subs_raw["age"].isna().sum()))
print("age outside 10-100                    :", int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum()))
print("blank payment_mode                    :", int(subs_raw["payment_mode"].isna().sum()))
print("distinct raw city spellings           :", subs_raw["city"].nunique())
print("distinct raw auto_renew spellings     :", subs_raw["auto_renew"].nunique())
print("blank next_cycle_recharge_inr         :", int(subs_raw["next_cycle_recharge_inr"].isna().sum()))
print("recharges rows                        :", len(rech_raw))
print("recharges exact duplicate rows        :", int(rech_raw.duplicated().sum()))
print("distinct recharge_id                  :", rech_raw["recharge_id"].nunique())
print("amount_inr not a plain number         :", int(amount_numeric.isna().sum()))
print("distinct raw status spellings         :", rech_raw["status"].nunique())
print("recharge rows with unknown subscriber :", int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()))

# ----------------------------------------------------------------------------- 3. clean subscribers
title("CLEAN: subscribers")
subs = subs_raw.drop_duplicates().copy()          # rule 1: drop exact duplicate rows
print("rule 1 duplicate rows removed         :", len(subs_raw) - len(subs), "->", len(subs), "rows")

# rule 2: standardise city -> exactly seven cities (trim, ignore case, map old/alias names)
CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
city_key = subs["city"].str.strip().str.lower()
before = subs["city"].copy()
subs["city"] = city_key.map(CITY_MAP).fillna(city_key.str.title())   # unmapped names just get Title Case
print("rule 2 city values changed            :", int((before != subs["city"]).sum()))
print(subs["city"].value_counts().to_string())

# rule 3: auto_renew -> Yes / No
AUTO_MAP = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
before = subs["auto_renew"].copy()
subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
print("rule 3 auto_renew values changed      :", int((before != subs["auto_renew"]).sum()))
print(subs["auto_renew"].value_counts().to_string())

# rule 4: impossible ages become missing (NOT imputed -- see module docstring)
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
subs.loc[bad_age, "age"] = float("nan")
print("rule 4 impossible ages set to missing :", int(bad_age.sum()))
print("remaining missing age / payment_mode  :", int(subs["age"].isna().sum()), "/", int(subs["payment_mode"].isna().sum()))
print(f"churned: {int(subs['churned'].sum())} of {len(subs)} ({subs['churned'].mean() * 100:.2f}%)")
assert len(subs) == 2400 and subs["city"].nunique() == 7

# ----------------------------------------------------------------------------- 4. clean recharges
title("CLEAN: recharges")
rech = rech_raw.drop_duplicates().copy()          # rule 1: exact duplicates
print("rule 1 duplicate rows removed         :", len(rech_raw) - len(rech))
n = len(rech)
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()   # rule 2: orphan rows
print("rule 2 orphan rows removed            :", n - len(rech), "->", len(rech), "rows")
rech["status"] = rech["status"].str.strip().str.lower()                 # rule 3: spelling of status
print("rule 3 status lower-cased             :", rech["status"].value_counts().to_dict())

# rule 4: amount_inr -> number; text such as "INR 498" is rebuilt from the subscriber's monthly_recharge_inr
amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
bad_amt = amt.isna()
monthly = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
rech["amount_inr"] = amt.where(~bad_amt, monthly)
print("rule 4 amounts rebuilt                :", int(bad_amt.sum()))
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.date    # rule 5: real dates
rech = rech.reset_index(drop=True)
total_ok = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print(f"total successful recharge amount      : INR {total_ok:,.0f}")
assert len(rech) == 12985

# ----------------------------------------------------------------------------- 5. save clean files + database
subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
rech.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
plans.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)      # copied unchanged

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)                                           # rebuild from scratch -> reproducible
con = sqlite3.connect(DB_PATH)
for name, df in [("subscribers", subs), ("recharges", rech), ("plans", plans)]:
    out = df.copy()
    if name == "recharges":
        out["recharge_date"] = out["recharge_date"].astype(str)  # SQLite stores dates as ISO text
    out.to_sql(name, con, index=False)
print("\nsaved data/clean/*.csv and", DB_PATH)

# ----------------------------------------------------------------------------- 6. SQL queries
# sql/queries.sql holds Q1..Q4, each preceded by a "-- Q<n>" marker line; we split on those markers.
sql_text = open(os.path.join("sql", "queries.sql")).read()
queries = {m.group(1): m.group(2).strip() for m in re.finditer(r"-- (Q\d)[^\n]*\n(.*?)(?=-- Q\d|\Z)", sql_text, re.S)}
pd.set_option("display.width", 200)

title("Q1 revenue by plan (successful recharges only)")
q1 = pd.read_sql_query(queries["Q1"], con)
print(q1.to_string(index=False))
# cross-check one row with pandas groupby
pm = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
g = pm.groupby("plan_name")["amount_inr"].agg(["sum", "mean"])
g["subs"] = pm.groupby("plan_name")["subscriber_id"].nunique()
print("\npandas groupby check (Premium):", g.loc["Premium"].round(2).to_dict())

title("Q2 subscribers who never successfully recharged (LEFT JOIN ... IS NULL)")
q2 = pd.read_sql_query(queries["Q2"], con)
print("subscribers:", len(q2), "| of which tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

title("Q3 ranking within a city: RANK / DENSE_RANK / ROW_NUMBER")
q3 = pd.read_sql_query(queries["Q3"], con)
print("subscribers with RANK() = 1 per city:\n", q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("ROW_NUMBER() = 1 per city:\n", q3[q3["row_num"] == 1].groupby("city").size().to_string())
print("\nKolkata first four rows:\n", q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

title("Q4 running total for TP00010")
q4 = pd.read_sql_query(queries["Q4"], con)
print(q4.to_string(index=False))
con.close()
