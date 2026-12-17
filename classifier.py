"""Two-agent sentence classification pipeline (Classifier -> Embedded recovery).

Public entry point: ``classify_utterances``.

Design notes
------------
* Orchestration is a small LangGraph graph:

      classify -> recover_missing -> (router) -> embedded -> merge -> END
                                          \\------------------> merge

* **Routing is enforced in code**, not by a model: the router function
  ``needs_embedded`` and the ``embedded`` node only ever look at utterances whose
  Classifier label is ``Incomplete``.
* The final label comes from the deterministic function ``merge_label``.
* No module-level mutable state: every call builds its own graph and state, so the
  function is safe to call from several threads. Worker threads inside a call only
  return values; the results dictionaries are written under a lock.
* LangSmith tracing is not used and not required.

Agent function contracts
------------------------
``classifier_fn(batch)``
    ``batch``: ``list[{"id", "sentence"}]``.
    Returns ``list[{"id", "classification", "explanation"}]`` (it may be shorter than
    ``batch``; missing ids are re-submitted one by one).

``embedded_fn(item)``
    ``item``: ``{"id", "sentence", "classifier_classification": "Incomplete"}``.
    Returns ``{"id", "embedded_sentence", "classification", "found"}``. A list of such
    dicts is also accepted; the highest-complexity one then wins (rule 5).

Either function may raise an exception that carries ``status_code == 429`` (or
``RateLimitError``); the call is then retried with exponential backoff.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #

SIMPLE = "Simple"
COMPOUND = "Compound"
COMPLEX = "Complex"
COMPOUND_COMPLEX = "Compound-complex"
INCOMPLETE = "Incomplete"

LABELS = (SIMPLE, COMPOUND, COMPLEX, COMPOUND_COMPLEX, INCOMPLETE)
COMPLETE_LABELS = (SIMPLE, COMPOUND, COMPLEX, COMPOUND_COMPLEX)

# Higher number = more complex (used when several embedded clauses compete).
COMPLEXITY_RANK = {SIMPLE: 1, COMPOUND: 2, COMPLEX: 3, COMPOUND_COMPLEX: 4}

_LABEL_LOOKUP = {label.lower(): label for label in LABELS}

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #

DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_WORKERS = 4
DEFAULT_MAX_RETRIES_429 = 5  # retries after the first attempt
DEFAULT_BASE_DELAY = 1.0  # seconds: 1, 2, 4, 8, 16 ...
DEFAULT_MAX_MISSING_ATTEMPTS = 3  # single-utterance re-submits per missing id
DEFAULT_MAX_EMBEDDED_ATTEMPTS = 2  # tries per Incomplete utterance on bad output


class ClassificationError(RuntimeError):
    """Raised when the pipeline cannot honour the 1:1 coverage guarantee."""


class RateLimitError(Exception):
    """Raise this (or any exception with ``status_code == 429``) to trigger backoff."""

    status_code = 429


# --------------------------------------------------------------------------- #
# Small pure helpers
# --------------------------------------------------------------------------- #


def normalize_label(label: Any) -> str | None:
    """Return the canonical label, or ``None`` if it is not one of the five labels.

    Case-insensitive: ``Compound-Complex`` == ``compound-complex``.
    """
    if not isinstance(label, str):
        return None
    return _LABEL_LOOKUP.get(label.strip().lower())


def is_rate_limit_error(exc: BaseException) -> bool:
    """True for an HTTP 429 style error (``status_code`` on the error or its response)."""
    if isinstance(exc, RateLimitError):
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 429


def needs_embedded(classifier_label: str | None) -> bool:
    """Routing rule 2: the Embedded agent runs only for ``Incomplete``."""
    return classifier_label == INCOMPLETE


def call_with_backoff(
    fn: Callable[..., Any],
    *args: Any,
    max_retries: int = DEFAULT_MAX_RETRIES_429,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Call ``fn(*args)``; on HTTP 429 wait ``base_delay * 2**n`` seconds and retry."""
    attempt = 0
    while True:
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 - only 429 is retried, rest re-raised
            if not is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            sleep_fn(base_delay * (2**attempt))
            attempt += 1


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]


def _clean_classifier_rows(
    rows: Any, allowed_ids: set[str]
) -> dict[str, dict[str, Any]]:
    """Keep only well-formed rows for ids we asked about (first row per id wins)."""
    clean: dict[str, dict[str, Any]] = {}
    if not isinstance(rows, list):
        return clean
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_id = row.get("id")
        label = normalize_label(row.get("classification"))
        if row_id in allowed_ids and row_id not in clean and label is not None:
            clean[row_id] = {
                "classification": label,
                "explanation": row.get("explanation", ""),
            }
    return clean


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _valid_embedded_candidate(
    candidate: Any, sentence: str, require_verbatim: bool
) -> tuple[str, str] | None:
    """Return ``(embedded_sentence, label)`` for a usable found-clause, else ``None``."""
    if not isinstance(candidate, dict) or candidate.get("found") is not True:
        return None
    label = normalize_label(candidate.get("classification"))
    embedded = candidate.get("embedded_sentence")
    if label not in COMPLETE_LABELS:
        return None
    if not isinstance(embedded, str) or not embedded.strip():
        return None
    if require_verbatim and _normalize_ws(embedded) not in _normalize_ws(sentence):
        return None
    return embedded, label


def merge_label(
    classifier_label: str,
    embedded_result: Any,
    sentence: str = "",
    *,
    require_verbatim: bool = True,
) -> str:
    """Deterministic merge implementing routing rules 3-6.

    * Classifier label is not ``Incomplete``  -> keep it (Embedded is never consulted).
    * Embedded found a recoverable clause     -> its type is final (rule 3);
      with several candidates the highest complexity wins (rule 5).
    * Embedded found nothing / invalid result -> stays ``Incomplete`` (rule 4).
    """
    if classifier_label != INCOMPLETE:
        return classifier_label

    candidates = embedded_result if isinstance(embedded_result, list) else [embedded_result]
    best_label: str | None = None
    for candidate in candidates:  # earliest wins on ties because we use strict ">"
        valid = _valid_embedded_candidate(candidate, sentence, require_verbatim)
        if valid is None:
            continue
        label = valid[1]
        if best_label is None or COMPLEXITY_RANK[label] > COMPLEXITY_RANK[best_label]:
            best_label = label
    return best_label if best_label is not None else INCOMPLETE


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #


class PipelineState(TypedDict, total=False):
    utterances: list[dict]
    classifier_labels: dict[str, str]  # id -> Classifier label
    embedded_results: dict[str, Any]  # id -> raw Embedded result (Incomplete rows only)
    results: list[dict]


# --------------------------------------------------------------------------- #
# Public function
# --------------------------------------------------------------------------- #


def classify_utterances(
    utterances: list[dict],  # {"id", "sentence"}
    *,
    classifier_fn,
    embedded_fn,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = DEFAULT_MAX_WORKERS,
    max_retries: int = DEFAULT_MAX_RETRIES_429,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_missing_attempts: int = DEFAULT_MAX_MISSING_ATTEMPTS,
    max_embedded_attempts: int = DEFAULT_MAX_EMBEDDED_ATTEMPTS,
    require_verbatim: bool = True,
) -> list[dict]:
    """
    Returns list of {
      "id", "sentence", "final_classification",
      "classifier_classification", "embedded_used": bool,
      "agent_path": list[str],  # e.g. ["classifier"] or ["classifier", "embedded"]
    }

    The result has exactly one row per input utterance, in input order. If that cannot
    be guaranteed a ``ClassificationError`` is raised (nothing is dropped silently).
    """
    utterances = list(utterances)
    _validate_input(utterances)

    sentence_by_id = {u["id"]: u["sentence"] for u in utterances}
    lock = threading.Lock()  # protects the shared dicts below within this call

    def call(fn: Callable[..., Any], *args: Any) -> Any:
        return call_with_backoff(
            fn, *args, max_retries=max_retries, base_delay=base_delay, sleep_fn=sleep_fn
        )

    # ---- node: classify (Loop 2 over batches; Loop 3 = 429 backoff) ------------ #
    def classify_node(state: PipelineState) -> PipelineState:
        labels: dict[str, str] = {}

        def run_batch(batch: list[dict]) -> dict[str, dict[str, Any]]:
            try:
                rows = call(classifier_fn, [dict(item) for item in batch])
            except Exception:  # noqa: BLE001 - whole batch becomes "missing"
                return {}
            return _clean_classifier_rows(rows, {item["id"] for item in batch})

        batches = _chunks(state["utterances"], batch_size)
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            for clean in pool.map(run_batch, batches):
                with lock:
                    for row_id, row in clean.items():
                        labels[row_id] = row["classification"]
        return {"classifier_labels": labels}

    # ---- node: recover_missing (Loop 4: one by one, bounded attempts) --------- #
    def recover_missing_node(state: PipelineState) -> PipelineState:
        labels = dict(state["classifier_labels"])
        missing = [u for u in state["utterances"] if u["id"] not in labels]
        last_error: dict[str, BaseException | None] = {}

        for _ in range(max(1, max_missing_attempts)):
            if not missing:
                break

            def run_single(item: dict) -> tuple[str, dict[str, Any], BaseException | None]:
                try:
                    rows = call(classifier_fn, [dict(item)])
                except Exception as exc:  # noqa: BLE001
                    return item["id"], {}, exc
                return item["id"], _clean_classifier_rows(rows, {item["id"]}), None

            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                for item_id, clean, error in pool.map(run_single, missing):
                    last_error[item_id] = error
                    if item_id in clean:
                        with lock:
                            labels[item_id] = clean[item_id]["classification"]
            missing = [u for u in state["utterances"] if u["id"] not in labels]

        if missing:
            ids = [u["id"] for u in missing]
            cause = next((last_error.get(i) for i in ids if last_error.get(i)), None)
            raise ClassificationError(
                f"Classifier gave no valid label for ids {ids} after "
                f"{max_missing_attempts} single-utterance attempts"
            ) from cause
        return {"classifier_labels": labels}

    # ---- router: code decides, never the model --------------------------------- #
    def route_after_classifier(state: PipelineState) -> str:
        labels = state["classifier_labels"]
        return "embedded" if any(needs_embedded(v) for v in labels.values()) else "merge"

    # ---- node: embedded (Loop 5: Incomplete rows only, once each) -------------- #
    def embedded_node(state: PipelineState) -> PipelineState:
        labels = state["classifier_labels"]
        targets = [u for u in state["utterances"] if needs_embedded(labels[u["id"]])]
        results: dict[str, Any] = {}

        def run_one(item: dict) -> tuple[str, Any]:
            payload = {
                "id": item["id"],
                "sentence": item["sentence"],
                "classifier_classification": INCOMPLETE,
            }
            for _ in range(max(1, max_embedded_attempts)):
                try:
                    result = call(embedded_fn, dict(payload))
                except Exception:  # noqa: BLE001 - treat as a bad answer, try again
                    continue
                candidates = result if isinstance(result, list) else [result]
                well_formed = all(
                    isinstance(c, dict)
                    and isinstance(c.get("found"), bool)
                    and normalize_label(c.get("classification")) is not None
                    for c in candidates
                ) and bool(candidates)
                if well_formed:
                    return item["id"], result
            return item["id"], None  # unusable -> stays Incomplete in the merge

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            for item_id, result in pool.map(run_one, targets):
                with lock:
                    results[item_id] = result
        return {"embedded_results": results}

    # ---- node: merge + 1:1 coverage check -------------------------------------- #
    def merge_node(state: PipelineState) -> PipelineState:
        labels = state["classifier_labels"]
        embedded_results = state.get("embedded_results", {})
        rows: list[dict] = []
        for u in state["utterances"]:
            uid = u["id"]
            classifier_label = labels[uid]
            used = uid in embedded_results
            final = merge_label(
                classifier_label,
                embedded_results.get(uid),
                sentence_by_id[uid],
                require_verbatim=require_verbatim,
            )
            rows.append(
                {
                    "id": uid,
                    "sentence": u["sentence"],
                    "final_classification": final,
                    "classifier_classification": classifier_label,
                    "embedded_used": used,
                    "agent_path": ["classifier", "embedded"] if used else ["classifier"],
                }
            )
        _check_coverage(state["utterances"], rows)
        return {"results": rows}

    graph = StateGraph(PipelineState)
    graph.add_node("classify", classify_node)
    graph.add_node("recover_missing", recover_missing_node)
    graph.add_node("embedded", embedded_node)
    graph.add_node("merge", merge_node)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "recover_missing")
    graph.add_conditional_edges(
        "recover_missing",
        route_after_classifier,
        {"embedded": "embedded", "merge": "merge"},
    )
    graph.add_edge("embedded", "merge")
    graph.add_edge("merge", END)

    final_state = graph.compile().invoke({"utterances": utterances})
    return final_state["results"]


# --------------------------------------------------------------------------- #
# Input / output guards
# --------------------------------------------------------------------------- #


def _validate_input(utterances: list[dict]) -> None:
    seen: set[str] = set()
    for item in utterances:
        if not isinstance(item, dict) or "id" not in item or "sentence" not in item:
            raise ValueError(f"Each utterance needs 'id' and 'sentence': {item!r}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate utterance id: {item['id']!r}")
        seen.add(item["id"])


def _check_coverage(utterances: list[dict], rows: list[dict]) -> None:
    """Every input id appears exactly once, in input order."""
    expected = [u["id"] for u in utterances]
    actual = [r["id"] for r in rows]
    if expected != actual:
        raise ClassificationError(
            f"Output ids do not match input ids 1:1 (expected {len(expected)}, got {len(actual)})"
        )
