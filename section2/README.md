# Section 2 - Orchestrator

Implementation: [`classifier.py`](../classifier.py). Tests: [`tests/test_classifier.py`](../tests/test_classifier.py).

## 1. Framework / orchestrator choice

**LangGraph** (`langgraph==1.2.18`), used inside one public function, `classify_utterances(utterances, *, classifier_fn, embedded_fn)`. The signature is the one the assessment prescribes; extra settings (batch size, retries, sleep function, ...) are keyword-only with defaults.

Why LangGraph:

- The pipeline is naturally a small graph: `classify -> recover_missing -> router -> (embedded) -> merge`. Nodes are plain Python functions and the edges are explicit, so the control flow can be read straight off the graph definition.
- It has **conditional edges**. The routing decision is therefore an ordinary Python function that returns the next node's name, which is exactly what "routing enforced in code" needs.
- Per-call state is a typed dictionary passed between nodes. Nothing is shared between calls.

What the framework does **not** do for us (deliberately written by hand, so it is visible and testable):

- HTTP 429 handling: `call_with_backoff` (exponential backoff `base_delay * 2**attempt`, bounded retries).
- Batching, thread pool, and re-submitting missing ids.
- The deterministic merge (`merge_label`) and the 1:1 coverage check.

All settings (labels, complexity ranking, batch size, workers, retry and backoff limits, prompt paths, model, token limit, request pacing, pass threshold) live in [`config.py`](../config.py); the other modules import them from there.

Beyond the LangChain model wrapper used in `llm_agents.py`, no LangChain chains, agents, or LangSmith tracing are used or required. The LLM calls live behind the two injected functions, so the orchestrator does not depend on any model provider and the tests need no API key.

## 2. How routing is enforced

Routing is code, never a model decision:

1. **The Classifier runs on every utterance.** `classify_node` splits the input into batches (`_chunks`) and calls `classifier_fn` once per batch in a thread pool.
2. **Missing or invalid rows are repaired.** `recover_missing_node` finds ids that got no valid label (absent, duplicate, unknown id, or a label outside the five allowed) and re-submits them **one at a time**, up to `max_missing_attempts`. If an id still has no label, `ClassificationError` is raised; nothing is dropped silently.
3. **The router is a function, not a prompt.** `route_after_classifier` goes to the `embedded` node only if at least one label equals `Incomplete` (`needs_embedded`); otherwise it goes straight to `merge`.
4. **The Embedded agent only sees `Incomplete` rows.** `embedded_node` builds its target list with `needs_embedded(label)`, so `embedded_fn` is physically never called for any other label. It is called once per such utterance (with bounded retries on unusable output) and its call payload always carries `classifier_classification: "Incomplete"`.
5. **The final label comes from `merge_label`** (pure, deterministic):
   - Classifier label is not `Incomplete` -> kept as is.
   - Embedded found a valid, verbatim, complete clause -> its type is final; `Incomplete` is discarded.
   - Several candidates -> the highest complexity wins (`Compound-complex > Complex > Compound > Simple`); the earliest wins ties.
   - Nothing found, or the answer is invalid -> stays `Incomplete`.
6. **`merge_node` checks 1:1 coverage**: output ids equal input ids, in input order, each exactly once. It also records `embedded_used` and `agent_path` per row, which is the evidence that routing held (`["classifier"]` vs `["classifier", "embedded"]`).

The tests assert this directly: no Incomplete rows means `embedded_fn` has zero calls; with Incompletes it is called exactly once per Incomplete id and for no others.

### Loops (what repeats)

| Loop | Repeats over | Ends when |
|---|---|---|
| Batches | each batch of utterances | all batches done |
| 429 retry | the same call, with growing waits | success or max retries |
| Missing ids | each id with no label, one by one | all labeled or attempts used up (then error) |
| Embedded | each `Incomplete` row, once | all Incomplete rows handled |

### Thread safety

No module-level mutable state; each call builds its own graph and state. Worker threads only return values, and the shared dictionaries are written under a `threading.Lock`. A test runs 16 calls concurrently and checks that results do not mix.

## 3. How to add a third specialist agent

Example: a **Verifier** agent that double-checks only `Compound-complex` labels (the label models over-assign most). Steps:

1. **Contract.** Define `verifier_fn(item) -> {"id", "classification", "confirmed": bool}` and add it as a keyword argument: `classify_utterances(..., verifier_fn=None)`. A default of `None` keeps existing callers working.
2. **Prompt.** Add `prompts/verifier_system.md` (what it checks, strict JSON output, no-correction rule, same label spellings).
3. **State.** Add a key to `PipelineState`, e.g. `verifier_results: dict[str, Any]`.
4. **Node.** Write `verifier_node` next to `embedded_node`. Copy its pattern: pick target rows with a code predicate (`needs_verifier(label)`), call through `call_with_backoff`, bounded retries, results written under the lock.
5. **Routing.** Extend the router so that after the Embedded step (or after `recover_missing` when there are no Incompletes) it goes to `verifier` when any row qualifies, otherwise `merge`. In the graph: `add_node("verifier", ...)`, one more entry in the `add_conditional_edges` mapping, and `add_edge("verifier", "merge")`.
6. **Merge.** Add one rule to `merge_label` (or a second pure function applied after it), for example "keep `Compound-complex` unless the verifier returns a different valid label". Keep it deterministic and documented.
7. **Evidence.** Append `"verifier"` to `agent_path` for rows it handled and add a `verifier_used` flag if useful.
8. **Tests.** Mirror the existing ones: never called when no row qualifies, called exactly once per qualifying row, 429 retry, invalid output falls back to the earlier label, 1:1 coverage still holds.

The orchestration pattern stays the same for any further specialist: **code predicate selects rows -> node calls the agent with backoff -> pure merge rule applies the result -> coverage check at the end.**

## How to run

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
