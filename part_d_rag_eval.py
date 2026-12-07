"""Part D, task 4 -- evaluate the policy assistant on the 16 questions of policy_eval.csv.

Run:  python part_d_rag_eval.py
Writes: outputs/rag_eval.csv
"""
import re

import mock_llm
import pandas as pd

from rag import FALLBACK, PolicyIndex, chunk_text, load_policies


def title(t):
    """Print a banner so the log reads like a report."""
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def norm(s):
    """Collapse whitespace/line breaks: the mock may return a sentence fragment with stray newlines."""
    return re.sub(r"\s+", " ", s).strip().lower()


ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
answerable = ev["expected_file"] != ""

# =============================================================================== (a) chunking
title("(a) CHUNKS (size 400, overlap 60)")
pol = load_policies()
for name, text in pol.items():
    print(f"  {name:<34} {len(text):>5} chars -> {len(chunk_text(text))} chunks")
print("  total chunks:", sum(len(chunk_text(t)) for t in pol.values()))

# =============================================================================== (b)+(c) retrieval quality
title("(b)/(c) RETRIEVAL QUALITY (cosine similarity = 1 - distance, ONNX MiniLM-L6-v2)")
idx0 = PolicyIndex(400, 60)                                    # no threshold yet: we use it to measure
tops = [idx0.retrieve(q) for q in ev["question"]]
top1_sim = [h[0]["similarity"] for h in tops]
top1_src = [h[0]["source"] for h in tops]
hit3 = [(e in [x["source"] for x in h]) if e else None for e, h in zip(ev["expected_file"], tops)]
print("answerable: file in top-3 =", sum(h for h in hit3 if h is not None), "of", int(answerable.sum()),
      "| top-1 file correct =", sum(s == e for s, e in zip(top1_src, ev["expected_file"]) if e), "of", int(answerable.sum()))
sim_ans = [s for s, a in zip(top1_sim, answerable) if a]
sim_un = [s for s, a in zip(top1_sim, answerable) if not a]
print(f"answerable top-1 similarity: {min(sim_ans):.3f} .. {max(sim_ans):.3f} (mean {sum(sim_ans) / len(sim_ans):.3f})")
print("unanswerable top-1 similarity:", [round(s, 3) for s in sim_un])
for q, s, src in zip(ev["question"][~answerable], sim_un, [x for x, a in zip(top1_src, answerable) if not a]):
    print(f"     {s:+.3f}  -> {src:<32} {q}")

# keyword baseline: words shared with each policy file (stop-words removed), ties -> alphabetically first file
STOP = mock_llm.STOP
words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - STOP
correct_kw = 0
for q, e in zip(ev["question"], ev["expected_file"]):
    if not e:
        continue
    overlap = {name: len(words(q) & words(text)) for name, text in pol.items()}
    best = max(sorted(overlap), key=lambda n: overlap[n])      # sorted() + max keeps the first (alphabetical) tie
    correct_kw += best == e
print("keyword baseline top-1 correct:", correct_kw, "of", int(answerable.sum()))

# =============================================================================== (d) threshold + grounded answers
title("(d) REJECTION THRESHOLD AND GROUNDED vs UNGROUNDED ANSWERS")
lo, hi = min(sim_ans), max(sim_un)
threshold = round((lo + hi) / 2, 3)                            # midpoint of the gap between the two ranges
print(f"lowest answerable {lo:.3f}, highest unanswerable {hi:.3f} -> threshold {threshold} (window only {lo - hi:.3f} wide)")
idx = PolicyIndex(400, 60, threshold=threshold)
mock_llm.reset()
rows, g_ok, fb = [], 0, 0
for q, e, fact, top, s, h in zip(ev["question"], ev["expected_file"], ev["expected_fact"], top1_src, top1_sim, hit3):
    g, _ = idx.answer(q, grounded=True)
    u, _ = idx.answer(q, grounded=False)
    if e:
        g_ok += norm(fact) in norm(g)
    else:
        fb += g == FALLBACK
    rows.append({"question": q, "expected_file": e, "top1_source": top, "top1_similarity": round(s, 3),
                 "hit_at_3": h, "grounded_answer": g.replace("\n", " "), "ungrounded_answer": u})
pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)
print("grounded answers containing the expected fact:", g_ok, "of 12")
print("unanswerable questions given the fallback sentence:", fb, "of 4")
print("distinct ungrounded answers across all 16 questions:", len({r['ungrounded_answer'] for r in rows}))
print("ungrounded answer (same for all):", rows[0]["ungrounded_answer"])

# =============================================================================== (e) chunk size matters
title("(e) SMALLER CHUNKS: size 200, overlap 30")
small = PolicyIndex(200, 30, threshold=threshold)
mock_llm.reset()
in_top3 = ans_ok = 0
for q, e, fact in zip(ev["question"], ev["expected_file"], ev["expected_fact"]):
    if not e:
        continue
    in_top3 += norm(fact) in norm(" ".join(h["text"] for h in small.retrieve(q)))
    ans_ok += norm(fact) in norm(small.answer(q)[0])
print(f"chunks: {small.n_chunks} | expected fact within top-3 chunks: {in_top3} of 12 | grounded answers containing it: {ans_ok} of 12")
big_top3 = sum(norm(f) in norm(" ".join(h["text"] for h in idx.retrieve(q))) for q, e, f in
               zip(ev["question"], ev["expected_file"], ev["expected_fact"]) if e)
print(f"(400/60 for comparison: {idx.n_chunks} chunks, fact in top-3 chunks {big_top3} of 12)")
