"""Offline tests for llm_agents (no network, no API key)."""

from __future__ import annotations

import json

import pytest

import classifier as c
import llm_agents as agents


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Stands in for the chat model: records the messages and returns a canned reply."""

    def __init__(self, reply):
        self.reply = reply
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        return FakeMessage(self.reply)


def test_extract_json_accepts_plain_fenced_and_surrounded_text():
    assert agents.extract_json('[{"id": "a"}]') == [{"id": "a"}]
    assert agents.extract_json('```json\n{"found": false}\n```') == {"found": False}
    assert agents.extract_json('Sure! Here it is: [{"id": "a"}] Hope that helps.') == [{"id": "a"}]


@pytest.mark.parametrize("bad", ["", "   ", "no json here", "{broken", None])
def test_extract_json_rejects_non_json(bad):
    with pytest.raises(agents.AgentOutputError):
        agents.extract_json(bad)


def test_classifier_fn_sends_prompt_and_ids_and_parses_reply():
    reply = '[{"id": "u1", "classification": "Simple", "explanation": "x"}]'
    llm = FakeLLM(reply)
    classifier_fn, _ = agents.build_agents(llm, classifier_prompt="SYS-C", embedded_prompt="SYS-E")

    out = classifier_fn([{"id": "u1", "sentence": "Birds sing.", "extra": "dropped"}])

    assert out == [{"id": "u1", "classification": "Simple", "explanation": "x"}]
    system, human = llm.seen[0]
    assert system.content == "SYS-C"
    assert json.loads(human.content) == [{"id": "u1", "sentence": "Birds sing."}]


def test_embedded_fn_sends_one_object_and_parses_reply():
    reply = '{"id": "u1", "embedded_sentence": "a b", "classification": "Simple", "found": true}'
    llm = FakeLLM(reply)
    _, embedded_fn = agents.build_agents(llm, classifier_prompt="SYS-C", embedded_prompt="SYS-E")

    out = embedded_fn({"id": "u1", "sentence": "a b and", "classifier_classification": "Incomplete"})

    assert out["found"] is True and out["embedded_sentence"] == "a b"
    system, human = llm.seen[0]
    assert system.content == "SYS-E"
    assert json.loads(human.content) == {
        "id": "u1", "sentence": "a b and", "classifier_classification": "Incomplete",
    }


def test_bad_model_reply_raises_agent_output_error():
    classifier_fn, embedded_fn = agents.build_agents(FakeLLM("I cannot help"), classifier_prompt="s", embedded_prompt="s")
    with pytest.raises(agents.AgentOutputError):
        classifier_fn([{"id": "u1", "sentence": "x"}])
    with pytest.raises(agents.AgentOutputError):
        embedded_fn({"id": "u1", "sentence": "x"})


def test_agents_plug_into_the_orchestrator_end_to_end():
    """Fake model replies -> real llm_agents -> real classify_utterances."""

    class RoutingLLM:
        def invoke(self, messages):
            payload = json.loads(messages[1].content)
            if isinstance(payload, list):  # classifier call
                rows = [
                    {"id": p["id"], "classification": "Incomplete" if "then" in p["sentence"] else "Simple",
                     "explanation": "fake"}
                    for p in payload
                ]
                return FakeMessage(json.dumps(rows))
            return FakeMessage(  # embedded call
                json.dumps({"id": payload["id"], "embedded_sentence": "we went inside",
                            "classification": "Simple", "found": True})
            )

    classifier_fn, embedded_fn = agents.build_agents(RoutingLLM(), classifier_prompt="s", embedded_prompt="s")
    utterances = [
        {"id": "a", "sentence": "Birds sing."},
        {"id": "b", "sentence": "we went inside and then"},
    ]
    out = c.classify_utterances(utterances, classifier_fn=classifier_fn, embedded_fn=embedded_fn)

    assert [r["final_classification"] for r in out] == ["Simple", "Simple"]
    assert [r["embedded_used"] for r in out] == [False, True]


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(agents.config, "get_api_key", lambda: None)  # ignore a real .env
    with pytest.raises(RuntimeError, match=agents.config.ENV_API_KEY):
        agents.make_llm()


# --------------------------------------------------------------------------- #
# Request throttle (rate limiting)
# --------------------------------------------------------------------------- #


def test_throttle_spaces_requests_by_min_interval():
    now = {"t": 100.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(round(seconds, 6))
        now["t"] += seconds

    throttle = agents.RequestThrottle(6.0, clock=lambda: now["t"], sleep_fn=fake_sleep)
    for _ in range(4):
        throttle.wait()

    assert sleeps == [6.0, 6.0, 6.0]  # first request goes at once, the rest wait 6 s each (interval passed explicitly)


def test_throttle_disabled_with_zero_interval():
    sleeps = []
    throttle = agents.RequestThrottle(0, sleep_fn=sleeps.append)
    for _ in range(5):
        throttle.wait()
    assert sleeps == []


def test_throttle_is_shared_by_both_agents_and_threads():
    now = {"t": 0.0}
    sleeps = []
    lock = __import__("threading").Lock()

    def fake_sleep(seconds):
        with lock:
            sleeps.append(seconds)

    throttle = agents.RequestThrottle(6.0, clock=lambda: now["t"], sleep_fn=fake_sleep)
    llm = FakeLLM('[{"id": "u1", "classification": "Simple", "explanation": "x"}]')
    classifier_fn, _ = agents.build_agents(llm, classifier_prompt="s", embedded_prompt="s", throttle=throttle)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: classifier_fn([{"id": "u1", "sentence": "x"}]), range(5)))

    # The clock never advances, so request k must wait k * 6 s: slots are 0, 6, 12, 18, 24.
    assert sorted(sleeps) == [6.0, 12.0, 18.0, 24.0]


def test_injected_fake_llm_defaults_to_no_throttle(monkeypatch):
    called = []
    monkeypatch.setattr(agents.time, "sleep", lambda s: called.append(s))
    llm = FakeLLM('[{"id": "u1", "classification": "Simple", "explanation": "x"}]')
    classifier_fn, _ = agents.build_agents(llm, classifier_prompt="s", embedded_prompt="s")
    classifier_fn([{"id": "u1", "sentence": "x"}])
    classifier_fn([{"id": "u1", "sentence": "x"}])
    assert called == []
