"""Tests for classifier.classify_utterances (Task 2.2).

No real LLM or network is used: the Classifier and Embedded agents are fakes.

Required cases (assessment Task 2.2):
  1. Batch with no Incompletes: Embedded is never called.
  2. Multiple Incompletes, with and without embedded recovery.
  3. Rate-limit (HTTP 429) retry, mocked.
  4. Missing Classifier rows are recovered.
  5. 1:1 id coverage.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import classifier as c


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


def make_utterances(sentences: list[str]) -> list[dict]:
    return [{"id": f"u{i:03d}", "sentence": s} for i, s in enumerate(sentences)]


class FakeClassifier:
    """Returns the label given in ``labels`` (keyed by sentence). Records every call."""

    def __init__(self, labels: dict[str, str], *, drop_ids=(), fail_first=0, fail_error=None):
        self.labels = labels
        self.drop_ids = set(drop_ids)  # ids silently skipped in *batched* calls
        self.fail_first = fail_first
        self.fail_error = fail_error or c.RateLimitError()
        self.calls: list[list[str]] = []
        self._lock = threading.Lock()

    def __call__(self, batch):
        with self._lock:
            self.calls.append([item["id"] for item in batch])
            if self.fail_first > 0:
                self.fail_first -= 1
                raise self.fail_error
        rows = [
            {"id": item["id"], "classification": self.labels[item["sentence"]], "explanation": "fake"}
            for item in batch
        ]
        if len(batch) > 1:  # only batched calls lose rows; single re-submits work
            rows = [r for r in rows if r["id"] not in self.drop_ids]
        return rows


class FakeEmbedded:
    """Returns ``results[sentence]`` (a dict) or a 'nothing found' answer. Records calls."""

    NOT_FOUND = {"embedded_sentence": None, "classification": "Incomplete", "found": False}

    def __init__(self, results: dict[str, dict] | None = None):
        self.results = results or {}
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, item):
        with self._lock:
            self.calls.append(dict(item))
        payload = self.results.get(item["sentence"], self.NOT_FOUND)
        if isinstance(payload, list):
            return [{"id": item["id"], **p} for p in payload]
        return {"id": item["id"], **payload}


def run(utterances, classifier_fn, embedded_fn, **kwargs):
    kwargs.setdefault("sleep_fn", lambda _seconds: None)  # never really sleep in tests
    return c.classify_utterances(
        utterances, classifier_fn=classifier_fn, embedded_fn=embedded_fn, **kwargs
    )


# --------------------------------------------------------------------------- #
# 1. Batch with no Incompletes: Embedded is never called
# --------------------------------------------------------------------------- #


def test_no_incompletes_never_calls_embedded():
    sentences = ["Birds sing.", "We left, but it rained.", "She left because she was tired."]
    labels = dict(zip(sentences, ["Simple", "Compound", "Complex"]))
    embedded = FakeEmbedded()

    out = run(make_utterances(sentences), FakeClassifier(labels), embedded)

    assert embedded.calls == []
    assert [r["final_classification"] for r in out] == ["Simple", "Compound", "Complex"]
    assert all(r["embedded_used"] is False for r in out)
    assert all(r["agent_path"] == ["classifier"] for r in out)
    assert all(r["final_classification"] == r["classifier_classification"] for r in out)


def test_embedded_is_called_only_for_incomplete_rows():
    sentences = ["Birds sing.", "frag one", "She left because she was tired.", "frag two"]
    labels = {
        "Birds sing.": "Simple",
        "frag one": "Incomplete",
        "She left because she was tired.": "Complex",
        "frag two": "Incomplete",
    }
    embedded = FakeEmbedded()
    utterances = make_utterances(sentences)

    run(utterances, FakeClassifier(labels), embedded)

    called_ids = sorted(call["id"] for call in embedded.calls)
    assert called_ids == [utterances[1]["id"], utterances[3]["id"]]
    assert all(call["classifier_classification"] == "Incomplete" for call in embedded.calls)


# --------------------------------------------------------------------------- #
# 2. Multiple Incompletes, with and without embedded recovery
# --------------------------------------------------------------------------- #


def test_multiple_incompletes_with_and_without_recovery():
    sentences = [
        "when it got dark we went inside and then",  # recoverable
        "Because the dog, and then my",  # nothing to recover
        "the cat sat on the mat and then the",  # recoverable
        "Pens and um",  # nothing to recover
        "Birds sing.",  # not Incomplete
    ]
    labels = {s: "Incomplete" for s in sentences}
    labels["Birds sing."] = "Simple"
    embedded = FakeEmbedded(
        {
            "when it got dark we went inside and then": {
                "embedded_sentence": "when it got dark we went inside",
                "classification": "Complex",
                "found": True,
            },
            "the cat sat on the mat and then the": {
                "embedded_sentence": "the cat sat on the mat",
                "classification": "Simple",
                "found": True,
            },
        }
    )

    out = run(make_utterances(sentences), FakeClassifier(labels), embedded)

    assert [r["final_classification"] for r in out] == [
        "Complex",  # recovered -> embedded type replaces Incomplete
        "Incomplete",  # nothing found -> stays Incomplete
        "Simple",  # recovered
        "Incomplete",
        "Simple",
    ]
    assert [r["classifier_classification"] for r in out] == [
        "Incomplete", "Incomplete", "Incomplete", "Incomplete", "Simple",
    ]
    assert [r["embedded_used"] for r in out] == [True, True, True, True, False]
    assert out[0]["agent_path"] == ["classifier", "embedded"]
    assert out[4]["agent_path"] == ["classifier"]
    assert len(embedded.calls) == 4  # exactly one call per Incomplete row


def test_embedded_runs_once_per_incomplete_utterance():
    sentences = ["frag a", "frag b"]
    labels = {s: "Incomplete" for s in sentences}
    embedded = FakeEmbedded()
    run(make_utterances(sentences), FakeClassifier(labels), embedded)
    assert sorted(call["id"] for call in embedded.calls) == ["u000", "u001"]


def test_embedded_not_found_and_garbage_results_keep_incomplete():
    sentences = ["frag a", "frag b", "frag c", "frag d"]
    labels = {s: "Incomplete" for s in sentences}
    embedded = FakeEmbedded(
        {
            # found=True but Incomplete label -> invalid
            "frag a": {"embedded_sentence": "frag a", "classification": "Incomplete", "found": True},
            # found=True but empty sentence -> invalid
            "frag b": {"embedded_sentence": "", "classification": "Simple", "found": True},
            # not a verbatim piece of the input -> invalid
            "frag c": {"embedded_sentence": "something invented", "classification": "Simple", "found": True},
            # honest "nothing found"
            "frag d": {"embedded_sentence": None, "classification": "Incomplete", "found": False},
        }
    )
    out = run(make_utterances(sentences), FakeClassifier(labels), embedded)
    assert [r["final_classification"] for r in out] == ["Incomplete"] * 4


def test_embedded_exception_falls_back_to_incomplete():
    calls = []

    def broken_embedded(item):
        calls.append(item["id"])
        raise ValueError("bad json")

    out = run(
        make_utterances(["frag a"]),
        FakeClassifier({"frag a": "Incomplete"}),
        broken_embedded,
        max_embedded_attempts=2,
    )
    assert out[0]["final_classification"] == "Incomplete"
    assert out[0]["embedded_used"] is True
    assert len(calls) == 2  # bounded retries, then give up


def test_multiple_embedded_candidates_highest_complexity_wins():
    sentence = "the bird flew, um the, when the rain stopped the kids ran outside and the"
    embedded = FakeEmbedded(
        {
            sentence: [
                {"embedded_sentence": "the bird flew", "classification": "Simple", "found": True},
                {
                    "embedded_sentence": "when the rain stopped the kids ran outside",
                    "classification": "Complex",
                    "found": True,
                },
            ]
        }
    )
    out = run(make_utterances([sentence]), FakeClassifier({sentence: "Incomplete"}), embedded)
    assert out[0]["final_classification"] == "Complex"


# --------------------------------------------------------------------------- #
# merge_label (deterministic merge, rules 3-6)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("label", ["Simple", "Compound", "Complex", "Compound-complex"])
def test_merge_keeps_non_incomplete_classifier_label(label):
    emb = {"found": True, "embedded_sentence": "x", "classification": "Compound-complex"}
    assert c.merge_label(label, emb, "x") == label


def test_merge_rule3_found_clause_replaces_incomplete():
    emb = {"found": True, "embedded_sentence": "a b", "classification": "compound-COMPLEX"}
    assert c.merge_label("Incomplete", emb, "a b c") == "Compound-complex"


def test_merge_rule4_nothing_found_stays_incomplete():
    emb = {"found": False, "embedded_sentence": None, "classification": "Incomplete"}
    assert c.merge_label("Incomplete", emb, "a b c") == "Incomplete"
    assert c.merge_label("Incomplete", None, "a b c") == "Incomplete"


def test_merge_rule5_highest_complexity_wins_and_earliest_on_tie():
    cands = [
        {"found": True, "embedded_sentence": "a", "classification": "Simple"},
        {"found": True, "embedded_sentence": "b", "classification": "Compound-complex"},
        {"found": True, "embedded_sentence": "c", "classification": "Complex"},
        {"found": True, "embedded_sentence": "d", "classification": "Compound-complex"},
    ]
    assert c.merge_label("Incomplete", cands, "a b c d") == "Compound-complex"


def test_merge_is_deterministic():
    emb = {"found": True, "embedded_sentence": "a", "classification": "Complex"}
    assert {c.merge_label("Incomplete", emb, "a") for _ in range(20)} == {"Complex"}


def test_normalize_label_is_case_insensitive():
    for raw in ("Compound-complex", "Compound-Complex", "compound-complex", " COMPOUND-COMPLEX "):
        assert c.normalize_label(raw) == "Compound-complex"
    assert c.normalize_label("Fragment") is None
    assert c.normalize_label(None) is None


# --------------------------------------------------------------------------- #
# 3. Rate-limit retry (HTTP 429, mocked)
# --------------------------------------------------------------------------- #


def test_429_is_retried_with_exponential_backoff():
    sentences = ["Birds sing.", "We left, but it rained."]
    labels = {"Birds sing.": "Simple", "We left, but it rained.": "Compound"}
    fake = FakeClassifier(labels, fail_first=3)  # three 429s, then success
    sleeps: list[float] = []

    out = run(make_utterances(sentences), fake, FakeEmbedded(), sleep_fn=sleeps.append, base_delay=1.0)

    assert sleeps == [1.0, 2.0, 4.0]  # exponential: 1, 2, 4
    assert len(fake.calls) == 4  # 3 failures + 1 success
    assert [r["final_classification"] for r in out] == ["Simple", "Compound"]


def test_429_detected_from_status_code_attribute_and_response():
    class ApiError(Exception):
        def __init__(self, status_code=None, response=None):
            self.status_code = status_code
            self.response = response

    class Resp:
        status_code = 429

    assert c.is_rate_limit_error(ApiError(status_code=429))
    assert c.is_rate_limit_error(ApiError(response=Resp()))
    assert c.is_rate_limit_error(c.RateLimitError())
    assert not c.is_rate_limit_error(ApiError(status_code=500))
    assert not c.is_rate_limit_error(ValueError("nope"))


def test_non_429_errors_are_not_retried_by_backoff():
    sleeps: list[float] = []
    attempts = []

    def boom():
        attempts.append(1)
        raise ValueError("not a rate limit")

    with pytest.raises(ValueError):
        c.call_with_backoff(boom, sleep_fn=sleeps.append)
    assert attempts == [1] and sleeps == []


def test_429_retries_are_bounded():
    attempts = []

    def always_429():
        attempts.append(1)
        raise c.RateLimitError()

    with pytest.raises(c.RateLimitError):
        c.call_with_backoff(always_429, max_retries=3, base_delay=0.5, sleep_fn=lambda s: None)
    assert len(attempts) == 4  # first try + 3 retries


def test_embedded_429_is_retried_too():
    sentence = "frag a"
    state = {"n": 0}
    sleeps: list[float] = []

    def flaky_embedded(item):
        state["n"] += 1
        if state["n"] <= 2:
            raise c.RateLimitError()
        return {"id": item["id"], "embedded_sentence": "frag a", "classification": "Simple", "found": True}

    out = run(
        make_utterances([sentence]),
        FakeClassifier({sentence: "Incomplete"}),
        flaky_embedded,
        sleep_fn=sleeps.append,
    )
    assert out[0]["final_classification"] == "Simple"
    assert sleeps == [1.0, 2.0]


# --------------------------------------------------------------------------- #
# 4. Missing Classifier rows are recovered
# --------------------------------------------------------------------------- #


def test_missing_rows_are_resubmitted_individually():
    sentences = ["Birds sing.", "We left, but it rained.", "She left because she was tired."]
    labels = dict(zip(sentences, ["Simple", "Compound", "Complex"]))
    utterances = make_utterances(sentences)
    dropped = {utterances[1]["id"], utterances[2]["id"]}
    fake = FakeClassifier(labels, drop_ids=dropped)

    out = run(utterances, fake, FakeEmbedded())

    assert fake.calls[0] == [u["id"] for u in utterances]  # first: one batch of all three
    single_calls = [call for call in fake.calls[1:]]
    assert sorted(single_calls) == sorted([[i] for i in dropped])  # one id per call
    assert [r["final_classification"] for r in out] == ["Simple", "Compound", "Complex"]


def test_invalid_label_and_unknown_or_duplicate_ids_count_as_missing():
    utterances = make_utterances(["one", "two", "three"])
    seen = []

    def sloppy_classifier(batch):
        seen.append([b["id"] for b in batch])
        if len(batch) > 1:
            return [
                {"id": "u000", "classification": "Simple"},
                {"id": "u000", "classification": "Complex"},  # duplicate id: ignored
                {"id": "u001", "classification": "Fragment"},  # invented label: missing
                {"id": "zzz", "classification": "Simple"},  # unknown id: ignored
            ]
        return [{"id": batch[0]["id"], "classification": "compound"}]

    out = run(utterances, sloppy_classifier, FakeEmbedded())

    assert [r["id"] for r in out] == ["u000", "u001", "u002"]
    assert out[0]["final_classification"] == "Simple"  # first row for the id wins
    assert out[1]["final_classification"] == "Compound"  # recovered individually
    assert out[2]["final_classification"] == "Compound"
    assert ["u001"] in seen and ["u002"] in seen


def test_whole_batch_failure_is_recovered_one_by_one():
    utterances = make_utterances(["one", "two"])
    state = {"first": True}

    def classifier_fn(batch):
        if len(batch) > 1 and state["first"]:
            state["first"] = False
            raise ValueError("truncated json")
        return [{"id": b["id"], "classification": "Simple"} for b in batch]

    out = run(utterances, classifier_fn, FakeEmbedded())
    assert [r["final_classification"] for r in out] == ["Simple", "Simple"]


def test_unrecoverable_missing_id_raises_instead_of_dropping_silently():
    utterances = make_utterances(["one", "two"])

    def stubborn(batch):
        return [{"id": b["id"], "classification": "Simple"} for b in batch if b["id"] != "u001"]

    with pytest.raises(c.ClassificationError) as info:
        run(utterances, stubborn, FakeEmbedded(), max_missing_attempts=3)
    assert "u001" in str(info.value)


# --------------------------------------------------------------------------- #
# 5. 1:1 id coverage
# --------------------------------------------------------------------------- #


def test_output_is_one_to_one_with_input_ids_and_order():
    sentences = [f"sentence {i}" for i in range(25)]  # several batches
    labels = {s: ("Incomplete" if i % 4 == 0 else "Simple") for i, s in enumerate(sentences)}
    utterances = make_utterances(sentences)

    out = run(utterances, FakeClassifier(labels), FakeEmbedded(), batch_size=7)

    assert [r["id"] for r in out] == [u["id"] for u in utterances]
    assert len({r["id"] for r in out}) == len(utterances)  # no duplicates
    assert [r["sentence"] for r in out] == sentences  # text unchanged
    for r in out:
        assert set(r) == {
            "id", "sentence", "final_classification",
            "classifier_classification", "embedded_used", "agent_path",
        }


def test_coverage_holds_with_missing_rows_and_incompletes_together():
    sentences = [f"sentence {i}" for i in range(12)]
    labels = {s: ("Incomplete" if i % 3 == 0 else "Complex") for i, s in enumerate(sentences)}
    utterances = make_utterances(sentences)
    fake = FakeClassifier(labels, drop_ids={"u002", "u003", "u010"})

    out = run(utterances, fake, FakeEmbedded(), batch_size=5)

    assert [r["id"] for r in out] == [u["id"] for u in utterances]


def test_empty_input_returns_empty_list():
    out = run([], FakeClassifier({}), FakeEmbedded())
    assert out == []


def test_duplicate_input_ids_are_rejected():
    dup = [{"id": "a", "sentence": "x"}, {"id": "a", "sentence": "y"}]
    with pytest.raises(ValueError):
        run(dup, FakeClassifier({"x": "Simple", "y": "Simple"}), FakeEmbedded())


def test_sentences_are_never_modified_before_reaching_the_agents():
    original = "um  the dog the dog was   big ,, and"
    seen = []

    def classifier_fn(batch):
        seen.extend(b["sentence"] for b in batch)
        return [{"id": b["id"], "classification": "Simple"} for b in batch]

    run([{"id": "x", "sentence": original}], classifier_fn, FakeEmbedded())
    assert seen == [original]


def test_coverage_check_detects_mismatch():
    with pytest.raises(c.ClassificationError):
        c._check_coverage([{"id": "a"}, {"id": "b"}], [{"id": "a"}])


# --------------------------------------------------------------------------- #
# Thread safety
# --------------------------------------------------------------------------- #


def test_concurrent_calls_do_not_interfere():
    def job(seed: int):
        sentences = [f"s{seed}-{i}" for i in range(20)]
        labels = {s: ("Incomplete" if i % 2 else "Complex") for i, s in enumerate(sentences)}
        embedded = FakeEmbedded(
            {s: {"embedded_sentence": s, "classification": "Simple", "found": True}
             for s in sentences}
        )
        utterances = [{"id": f"{seed}-{i}", "sentence": s} for i, s in enumerate(sentences)]
        out = run(utterances, FakeClassifier(labels), embedded, batch_size=3)
        return utterances, out

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(job, range(16)))

    for utterances, out in results:
        assert [r["id"] for r in out] == [u["id"] for u in utterances]
        for i, r in enumerate(out):
            assert r["final_classification"] == ("Simple" if i % 2 else "Complex")
            assert r["embedded_used"] == bool(i % 2)
