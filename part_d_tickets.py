"""Part D, tasks 2 and 3 -- ticket classification (3 prompts) and validated structured extraction.

Run:  python part_d_tickets.py
Reads : data/raw/tickets.csv, data/raw/few_shot_examples.csv
Writes: outputs/ticket_classification.csv, outputs/ticket_extractions.jsonl
"""
import json
from typing import Literal, Optional

import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm, llm_from_prompt, reset_stats, stats, to_openai_messages

LABELS = ["billing", "signal", "plan_change", "cancellation"]


def title(t):
    """Print a banner so the log reads like a report."""
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


tickets = pd.read_csv("data/raw/tickets.csv")
shots = pd.read_csv("data/raw/few_shot_examples.csv")

# =============================================================================== TASK 2: prompts + few-shot classification
title("TASK 2: CLASSIFICATION WITH THREE PROMPTS (146 readable tickets)")
readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
print("readable tickets:", len(readable))

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV operator. "
          "Your task is to classify each customer ticket into exactly one of these labels: "
          "billing, signal, plan_change, cancellation. "
          "Respond with only the label, nothing else. Do not create new labels.")
# few-shot = strong prompt + the 13 labelled examples in the exact "Ticket: ...\nLabel: ..." shape the mock reads
FEW = STRONG + "\n\nExamples:\n" + "\n\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in shots.itertuples())

# LangChain pipe: prompt template -> plain Python function (calls the API) -> string parser
template = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("human", "{ticket}")])
classifier = template | llm_from_prompt | StrOutputParser()

results = {}
for name, system in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
    mock_llm.reset(); reset_stats()                                  # independent, reproducible run
    outs = [classifier.invoke({"system_prompt": system, "ticket": t}).strip() for t in readable["text"]]
    valid = sum(o in LABELS for o in outs)
    correct = sum(o == t for o, t in zip(outs, readable["true_category"]))
    results[name] = outs
    print(f"{name:<10}: valid labels {valid}/146 | correct {correct} ({correct / 146 * 100:.2f}%) | "
          f"rate limits recovered {stats['rate_limited']}")

out = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"],
                    "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out.to_csv("outputs/ticket_classification.csv", index=False)
wrong = readable[out["few_shot"] != out["true_category"]]
print("\nTickets the few-shot prompt still gets wrong:")
for i, r in wrong.iterrows():
    print(f"  {r.ticket_id} true={r.true_category:<13} predicted={out.loc[i, 'few_shot']:<13} | {r.text}")

# =============================================================================== TASK 3: structured extraction
title("TASK 3: VALIDATED EXTRACTION WITH RETRY AND GRACEFUL FAILURE")


class TicketRecord(BaseModel):
    """The structured record we want out of every free-text ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


print("Pydantic by hand:")
for label, kwargs in [("urgency='3' (string)", dict(category="billing", urgency="3", wants_refund=False)),
                      ("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                      ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        rec = TicketRecord(**kwargs)
        print(f"  {label:<22} -> accepted, urgency is now {rec.urgency!r} ({type(rec.urgency).__name__})")
    except ValidationError as e:
        err = e.errors()[0]
        print(f"  {label:<22} -> ValidationError: field={err['loc'][0]!r}, type={err['type']!r}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
ext_template = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Read the support ticket and reply with ONE JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),                                            # exactly the ticket text, nothing else
]).partial(format_instructions=parser.get_format_instructions())      # partial(): braces in the schema are not re-parsed
extract_chain = ext_template | llm_from_prompt | parser               # the plain chain: prompt -> model -> validated record

MAX_RETRIES = 2


def extract(ticket_text):
    """Run the extraction; if parsing fails, retry up to 2 times feeding the bad reply + error back to the model.

    Returns (status, attempts, record_or_None, first_failure_kind_or_None).
    A ticket that never validates is returned as 'manual_review' instead of crashing the run.
    """
    messages = to_openai_messages(ext_template.invoke({"ticket": ticket_text}).to_messages())
    first_failure = None
    for attempt in range(1, MAX_RETRIES + 2):
        reply = call_llm(messages)
        try:
            return "valid", attempt, parser.parse(reply), first_failure
        except OutputParserException as e:
            if attempt == 1:                                       # classify the first-attempt failure
                first_failure = "invalid_json" if "Invalid json output" in str(e) else "schema_violation"
            # the model has no memory: re-send its bad reply and the error text so it can correct itself
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return "manual_review", MAX_RETRIES + 1, None, first_failure


mock_llm.reset(); reset_stats()
rows, first_fail = [], []
for t in tickets.itertuples():                                         # file order
    status, attempts, rec, fail = extract(t.text)
    rows.append({"ticket_id": t.ticket_id, "status": status, "attempts": attempts,
                 "record": json.loads(rec.model_dump_json()) if rec else None})
    if fail:
        first_fail.append((t.ticket_id, fail, t.text.strip() == "..."))
with open("outputs/ticket_extractions.jsonl", "w") as f:
    f.write("\n".join(json.dumps(r) for r in rows) + "\n")

valid_rows = [r for r in rows if r["status"] == "valid"]
print("\noutcomes:")
print("  valid on first attempt :", sum(r["attempts"] == 1 for r in valid_rows))
print("  valid after one retry  :", sum(r["attempts"] == 2 for r in valid_rows))
print("  valid after two retries:", sum(r["attempts"] == 3 for r in valid_rows))
print("  manual_review          :", sum(r["status"] == "manual_review" for r in rows),
      [r["ticket_id"] for r in rows if r["status"] == "manual_review"])
inv = [f for f in first_fail if f[1] == "invalid_json"]
print(f"first-attempt failures: {len(first_fail)} total | not valid JSON: {len(inv)} "
      f"({sum(not f[2] for f in inv)} chatty prose + {sum(f[2] for f in inv)} unreadable tickets) | "
      f"valid JSON but breaks schema: {len(first_fail) - len(inv)}")
print("rate limits recovered:", stats["rate_limited"])
recs = [r["record"] for r in valid_rows]
print(f"among the {len(recs)} valid records: wants_refund true = {sum(r['wants_refund'] for r in recs)}, "
      f"null subscriber_id = {sum(r['subscriber_id'] is None for r in recs)}")
