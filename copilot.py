"""copilot.py -- the Retention Copilot: one validated, policy-grounded retention brief per at-risk subscriber.

Run:  python copilot.py        (writes outputs/retention_briefs.jsonl for the 15 subscribers of outputs/retention_priority.csv)

Pipeline per subscriber (everything from earlier Parts is reused):
  Part A  SQLite  -> tenure, failed recharges, full feature row
  Part B  joblib  -> re-score with the saved churn model and cross-check against outputs/retention_priority.csv
  Part C  csv     -> segment name
  Part D  RAG     -> top-3 retention-policy chunks -> model writes a JSON brief -> Pydantic validates it
"""
import json
import sqlite3
from typing import Literal

import joblib
import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from features import FEATURES, build_model_table, clean_for_model
from llm_client import call_llm, reset_stats, stats
from rag import PolicyIndex, load_policies

DB = "data/tataplay.db"
RETRIES = 2


class RetentionBrief(BaseModel):
    """Schema the model's JSON reply must satisfy."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write retention briefs for the retention desk. Reply with one JSON object only, "
          "with the keys subscriber_id, risk_band, recommended_action, policy_source. "
          "Use only the policy context provided; do not invent offers.")

# the offer rule stated in retention_offers_policy.txt (used to VERIFY the model's answer)
RULE_TEXT = {"setup": "auto-renew setup call", "discount": "loyalty discount of 15 percent",
             "addon": "free add-on pack", "none": "No retention offer applies"}

_model = joblib.load("outputs/churn_model.joblib")           # Part B pipeline (imputer + scaler + encoder + forest)
_segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
_priority = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
_index = PolicyIndex(400, 60)                                # policy chunks in the vector store


def risk_band(p):
    """High if probability >= 0.40, Medium if >= 0.20, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_offer(band, tenure, n_failed):
    """The offer the policy text prescribes, as one of the keys of RULE_TEXT."""
    if band != "High":
        return "none"
    if n_failed >= 3:
        return "setup"
    return "discount" if tenure >= 12 else "addon"


def load_facts(sid):
    """Read one subscriber from SQLite and build the model's feature row with the shared features.py code.

    Returns (feature_row_dataframe, tenure_months, n_failed_6m).
    """
    con = sqlite3.connect(DB)
    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    # failed recharges counted directly in SQL (NULL sum -> 0), as a cross-check on the pandas feature
    n_failed_sql = con.execute("SELECT COALESCE(SUM(status = 'failed'), 0) FROM recharges WHERE subscriber_id = ?",
                               (sid,)).fetchone()[0]
    con.close()
    row = clean_for_model(build_model_table(sub, rech))      # SQLite NULL arrives as None -> must become NaN
    assert int(row["n_failed_6m"].iloc[0]) == int(n_failed_sql), "SQL and pandas failed-recharge counts disagree"
    return row, int(row["tenure_months"].iloc[0]), int(n_failed_sql)


def check_consistency(brief, sid, band):
    """Our own checks on top of the schema: echoed id and band must match what we sent; source must be a real file."""
    problems = []
    if brief.subscriber_id != sid:
        problems.append(f"subscriber_id {brief.subscriber_id} != {sid}")
    if brief.risk_band != band:
        problems.append(f"risk_band {brief.risk_band} != {band}")
    if brief.policy_source not in load_policies():
        problems.append(f"policy_source {brief.policy_source!r} is not a policy file")
    return problems


def build_brief(sid):
    """Build, validate and return the full record (facts + validated brief) for one subscriber."""
    row, tenure, n_failed = load_facts(sid)

    # probability from the file (Part B/C) and a fresh re-score from the saved model must agree to 4 decimals
    p_file = float(_priority.loc[sid, "churn_probability"])
    p_live = float(_model.predict_proba(row[FEATURES])[:, 1][0])
    assert abs(p_file - p_live) < 1e-4, f"{sid}: file {p_file:.6f} vs re-scored {p_live:.6f}"
    band, segment = risk_band(p_file), _segments[sid]

    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = _index.retrieve(query, k=3)
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    facts = (f"FACTS:\nsubscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
             f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": facts}]

    brief, attempts = None, 0
    for attempts in range(1, RETRIES + 2):                    # same parse-and-retry idea as the ticket extractor
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
            problems = check_consistency(brief, sid, band)
            if not problems:
                break
            error = "; ".join(problems)
        except OutputParserException as e:
            error = str(e)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {error}"}]
        brief = None
    rule_key = expected_offer(band, tenure, n_failed)
    rule_ok = bool(brief) and RULE_TEXT[rule_key] in brief.recommended_action and (
        rule_key == "none" or brief.policy_source == "retention_offers_policy.txt")
    return {"subscriber_id": sid, "churn_probability": round(p_file, 4), "risk_band": band, "tenure_months": tenure,
            "failed_recharges_6m": n_failed, "segment": segment, "attempts": attempts,
            "valid": brief is not None, "expected_offer": rule_key, "follows_rule": rule_ok,
            "brief": json.loads(brief.model_dump_json()) if brief else None}


if __name__ == "__main__":
    mock_llm.reset(); reset_stats()
    records = [build_brief(sid) for sid in _priority.index]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in records) + "\n")

    df = pd.DataFrame(records)
    print("briefs written:", len(df), "| valid + consistent:", int(df["valid"].sum()),
          "| follow the policy rule:", int(df["follows_rule"].sum()), "| rate limits recovered:", stats["rate_limited"])
    print("\nper risk band:\n", df["risk_band"].value_counts().to_string())
    df["action"] = df["brief"].apply(lambda b: b["recommended_action"] if b else None)
    print("\nper recommended action:\n", df["action"].value_counts().to_string())
    print("\nrule check (High & >=3 failed -> setup call; else High & tenure>=12 -> 15% discount; else High -> free add-on; Medium/Low -> none):")
    print(df[["subscriber_id", "churn_probability", "risk_band", "tenure_months", "failed_recharges_6m",
              "expected_offer", "follows_rule"]].to_string(index=False))
    print("sources used:", df["brief"].apply(lambda b: b["policy_source"]).value_counts().to_dict())
