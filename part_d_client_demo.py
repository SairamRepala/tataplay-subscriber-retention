"""Part D, task 1 -- demonstrate that call_llm behaves as specified.

Run:  python part_d_client_demo.py
"""
import mock_llm
from llm_client import BASE_DELAY, LLMError, build_headers, call_llm, reset_stats, stats


def title(t):
    """Print a banner so the log reads like a report."""
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


BODY = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 50}

title("(a) 401 without Authorization header, 404 for a wrong URL")
mock_llm.reset()
print("no Authorization header ->", mock_llm.post(mock_llm.URL, headers={}, json=BODY).status_code)
mock_llm.reset()
print("wrong URL               ->", mock_llm.post("https://example.com/wrong", headers=build_headers(), json=BODY).status_code)
mock_llm.reset()
try:                                                      # call_llm must raise for 400 and not retry
    call_llm([])
except LLMError as e:
    print("empty messages -> LLMError (no retry), post calls made:", mock_llm._state["calls"], "|", str(e)[:60])

title("(b) max_tokens=3 -> finish_reason 'length'")
mock_llm.reset(); reset_stats()
raw = mock_llm.post(mock_llm.URL, headers=build_headers(), json={**BODY, "messages": [
    {"role": "user", "content": "Tell me about yourself."}], "max_tokens": 3})
print("finish_reason:", raw.json()["choices"][0]["finish_reason"], "| text:", raw.json()["choices"][0]["message"]["content"])
mock_llm.reset()
call_llm([{"role": "user", "content": "Tell me about yourself."}], max_tokens=3)
print("call_llm noted truncation, stats['truncated'] =", stats["truncated"])

title("(c) the model has no memory unless you resend the history")
mock_llm.reset()
print("alone      :", call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
print("with memory:", call_llm([{"role": "user", "content": "My name is Asha."},
                                {"role": "assistant", "content": "Nice to meet you, Asha."},
                                {"role": "user", "content": "What is my name?"}]))

title("(d) 30 simple calls: 3 rate limits recovered by retry, 33 post calls in total")
mock_llm.reset(); reset_stats()
for i in range(30):
    call_llm([{"role": "user", "content": f"hello {i}"}])
print("rate limits recovered:", stats["rate_limited"], "| total calls to post:", mock_llm._state["calls"])
print("back-off waits used (BASE_DELAY * 2**n):", [BASE_DELAY * 2 ** n for n in range(3)])
