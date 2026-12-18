"""LLM-backed Classifier and Embedded agents (LangChain ``init_chat_model``).

These are the two functions that ``classifier.classify_utterances`` receives as
``classifier_fn`` and ``embedded_fn``::

    from llm_agents import build_agents
    classifier_fn, embedded_fn = build_agents()
    results = classify_utterances(utterances, classifier_fn=classifier_fn,
                                  embedded_fn=embedded_fn)

All settings live in ``config.py``. Only the secret API key comes from the
environment (the variable name depends on the provider, see ``config.py``) (a local ``.env`` file; see ``.env.example``). The real key lives only in
``.env``, which is git-ignored.

Design notes
------------
* The agents do **not** retry. HTTP 429 handling is done by the orchestrator
  (``classifier.call_with_backoff``), so the model client is created with
  ``max_retries=0``. provider rate-limit errors carry the HTTP code (``status_code`` or ``code`` == 429),
  which ``classifier.is_rate_limit_error`` recognises.
* Temperature is 0 so runs are as repeatable as the provider allows.
* The system prompts are read verbatim from ``prompts/``; they are the single source of
  truth for the agents' behaviour.
* The model's answer is parsed into JSON here. If it is not valid JSON this module
  raises ``AgentOutputError``; the orchestrator treats that as a bad answer (the rows
  are re-submitted one by one, or the utterance stays ``Incomplete``).
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable

import config

class AgentOutputError(ValueError):
    """The model answered, but not with the JSON the prompt asked for."""


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


def extract_json(text: str) -> Any:
    """Parse the JSON value in a model reply.

    Accepts a bare JSON document, one wrapped in a Markdown code fence, or JSON
    surrounded by a little stray text. Raises ``AgentOutputError`` otherwise.
    """
    if not isinstance(text, str) or not text.strip():
        raise AgentOutputError("empty model reply")
    cleaned = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost [...] or {...} block inside the reply.
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise AgentOutputError(f"model reply is not valid JSON: {text[:120]!r}")


def _reply_text(message: Any) -> str:
    """Plain text of a LangChain chat message (string or list of content parts)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
        )
    return str(content)


# --------------------------------------------------------------------------- #
# Request throttle
# --------------------------------------------------------------------------- #


class RequestThrottle:
    """Thread-safe pacing: at least ``min_interval`` seconds between request starts.

    One throttle is shared by both agents, so the *total* request rate stays under the
    provider's per-minute limit however many worker threads call in.
    """

    def __init__(
        self,
        min_interval: float,
        *,
        clock=time.monotonic,
        sleep_fn=time.sleep,
    ) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:  # reserve the next slot, then sleep outside the lock
            now = self._clock()
            start = max(now, self._next_allowed)
            self._next_allowed = start + self.min_interval
            delay = start - now
        if delay > 0:
            self._sleep(delay)


# --------------------------------------------------------------------------- #
# Model + agents
# --------------------------------------------------------------------------- #


def make_llm(model: str | None = None) -> Any:
    """Create the chat model with LangChain's ``init_chat_model``.

    Provider and model come from ``config.py``; the API key from ``.env``.
    """
    from langchain.chat_models import init_chat_model  # lazy: tests need no key or network

    api_key = config.get_api_key()
    if not api_key:
        raise RuntimeError(
            f"{config.ENV_API_KEY} is not set. Copy .env.example to .env and put your key there."
        )
    return init_chat_model(
        model or config.get_model(),
        model_provider=config.MODEL_PROVIDER,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.get_max_tokens(),
        max_retries=config.LLM_CLIENT_MAX_RETRIES,  # 429 backoff: classifier.call_with_backoff
        api_key=api_key,
    )


def build_agents(
    llm: Any = None,
    *,
    classifier_prompt: str | None = None,
    embedded_prompt: str | None = None,
    min_interval: float | None = None,
    throttle: RequestThrottle | None = None,
) -> tuple[Callable[[list[dict]], list[dict]], Callable[[dict], dict]]:
    """Return ``(classifier_fn, embedded_fn)``.

    ``llm`` is any object with ``invoke(messages)`` returning a message with ``.content``
    (built by ``make_llm`` by default). Passing a fake makes the agents testable offline.

    Requests are paced by a shared ``RequestThrottle``. With the real model the gap
    defaults to ``config.MIN_INTERVAL`` (5 s); with an injected ``llm`` it defaults to 0.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    real_api = llm is None
    model = llm if llm is not None else make_llm()
    if throttle is None:
        if min_interval is None:
            min_interval = config.get_min_interval() if real_api else 0.0
        throttle = RequestThrottle(min_interval)
    classifier_system = classifier_prompt or config.CLASSIFIER_PROMPT_FILE.read_text(encoding="utf-8")
    embedded_system = embedded_prompt or config.EMBEDDED_PROMPT_FILE.read_text(encoding="utf-8")

    def _ask(system_prompt: str, payload: Any) -> Any:
        throttle.wait()
        reply = model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return extract_json(_reply_text(reply))

    def classifier_fn(batch: list[dict]) -> list[dict]:
        """``batch``: ``[{"id", "sentence"}]`` -> ``[{"id", "classification", "explanation"}]``."""
        result = _ask(classifier_system, [{"id": b["id"], "sentence": b["sentence"]} for b in batch])
        if isinstance(result, dict):  # a single object instead of a one-item array
            result = [result]
        if not isinstance(result, list):
            raise AgentOutputError("classifier reply is not a JSON array")
        return result

    def embedded_fn(item: dict) -> dict:
        """``item``: ``{"id", "sentence", "classifier_classification"}`` -> one result object."""
        result = _ask(
            embedded_system,
            {
                "id": item["id"],
                "sentence": item["sentence"],
                "classifier_classification": item.get("classifier_classification", "Incomplete"),
            },
        )
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if not isinstance(result, dict):
            raise AgentOutputError("embedded reply is not a JSON object")
        return result

    return classifier_fn, embedded_fn
