"""llm_client.py -- one reliable function for talking to a chat-completion API.

call_llm(messages) works against the offline mock_llm.py by default.
To use a real OpenRouter-style endpoint instead, set environment variables (nothing is ever hard-coded):
    LLM_MODE=live  LLM_API_KEY=<your key>  [LLM_URL=<endpoint, default OpenRouter>]
"""
import logging
import os
import time

import mock_llm

BASE_DELAY = 0.05            # seconds; retry number n waits BASE_DELAY * 2**n
MAX_RETRIES = 3              # retries on HTTP 429 only
MODEL = "openai/gpt-4o-mini"
log = logging.getLogger("llm_client")

# running counters, so the pipelines can report "rate limits recovered" per run
stats = {"rate_limited": 0, "truncated": 0}


class LLMError(RuntimeError):
    """Raised for non-retryable API failures (400, 401, 404) and for rate limits that never recover."""


def reset_stats():
    """Zero the counters in `stats` (call at the start of every independent run, together with mock_llm.reset())."""
    stats["rate_limited"] = 0
    stats["truncated"] = 0


def build_headers(api_key="mock-key"):
    """Return the two headers every request needs (Bearer token + JSON content type)."""
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_payload(messages, temperature, max_tokens):
    """Return the JSON body: model name, chat messages, temperature and the output-token cap."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _send(payload):
    """Send one request (mock by default, real endpoint when LLM_MODE=live) and return the response object."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests                                   # only needed in live mode
        key = os.environ.get("LLM_API_KEY", "")           # the key is read from the environment, never from code
        url = os.environ.get("LLM_URL", mock_llm.URL)
        return requests.post(url, headers=build_headers(key), json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=build_headers(), json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat API and return the reply text.

    * 200  -> return the text (and note it if finish_reason == "length", i.e. the answer was cut short)
    * 429  -> wait BASE_DELAY * 2**n and retry, at most MAX_RETRIES times
    * 400 / 401 / 404 (or any other status) -> raise LLMError immediately, no retry
    """
    payload = build_payload(messages, temperature, max_tokens)
    for n in range(MAX_RETRIES + 1):
        resp = _send(payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                stats["truncated"] += 1
                log.warning("reply truncated (finish_reason='length'); raise max_tokens for a full answer")
            return choice["message"]["content"]
        if resp.status_code == 429:
            stats["rate_limited"] += 1
            if n == MAX_RETRIES:
                raise LLMError("rate limit (429) did not clear after 3 retries")
            time.sleep(BASE_DELAY * 2 ** n)               # exponential back-off: 0.05, 0.10, 0.20 s
            continue
        raise LLMError(f"API error {resp.status_code}: {resp.text}")
    raise LLMError("unreachable")                          # pragma: no cover


def to_openai_messages(lc_messages):
    """Convert LangChain messages (.type system/human/ai, .content) into the dicts the API expects."""
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in lc_messages]


def llm_from_prompt(prompt_value):
    """Plain function used inside LangChain pipes: PromptValue -> API call -> reply text."""
    return call_llm(to_openai_messages(prompt_value.to_messages()))
