"""Tests for run_all.py. No model, no network: fake agents and temporary files."""

import json

import pytest

import config
import run_all


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point run_all at a temporary folder so no real predictions file is touched."""
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(run_all, "RESULTS_FILE", tmp_path / "eval_results.json")
    monkeypatch.setattr(config, "get_api_key", lambda: None)
    return tmp_path


def gold_labels(key):
    data = json.loads(config.FIXTURE_FILES[key].read_text(encoding="utf-8"))
    return {g["sentence"]: g["classification"] for g in data["ground_truth"]}


def fake_agents(key):
    """Classifier that always returns the gold label; Embedded that never finds anything."""
    labels = gold_labels(key)

    def classifier_fn(batch):
        return [{"id": b["id"], "classification": labels[b["sentence"]], "explanation": "fake"} for b in batch]

    def embedded_fn(item):
        return {"id": item["id"], "embedded_sentence": None, "classification": "Incomplete", "found": False}

    return classifier_fn, embedded_fn


def test_generate_predictions_writes_one_row_per_utterance(tmp_path):
    out = tmp_path / "pred.json"
    rows = run_all.generate_predictions(
        config.FIXTURE_FILES["a"], out, classifier_fn=fake_agents("a")[0], embedded_fn=fake_agents("a")[1]
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == rows and len(rows) == 15
    assert {"id", "final_classification", "embedded_used"} <= set(rows[0])


def test_main_generates_and_scores_pack_a(sandbox, capsys):
    code = run_all.main(["--pack", "a", "--skip-tests"], agents=fake_agents("a"))
    out = capsys.readouterr().out
    assert code == 0
    assert (sandbox / "predictions_eval_pack_a.json").exists()
    assert not (sandbox / "predictions_eval_pack_b.json").exists()  # only the chosen pack
    assert "eval_pack_a" in out and "PASS" in out
    assert json.loads((sandbox / "eval_results.json").read_text(encoding="utf-8"))["results"][0]["total"] == 15


def test_use_existing_scores_saved_file_without_calling_the_model(sandbox):
    rows = [{"id": g["id"], "final_classification": g["classification"]}
            for g in json.loads(config.FIXTURE_FILES["a"].read_text(encoding="utf-8"))["ground_truth"]]
    (sandbox / "predictions_eval_pack_a.json").write_text(json.dumps(rows), encoding="utf-8")

    def boom(*_a, **_k):
        raise AssertionError("the model must not be called")

    assert run_all.main(["--pack", "a", "--skip-tests", "--use-existing"], agents=(boom, boom)) == 0


def test_no_key_and_no_file_is_a_clear_error(sandbox, capsys):
    assert run_all.main(["--pack", "a", "--skip-tests"]) == 2
    assert "not found" in capsys.readouterr().err


def test_failing_pack_gives_nonzero_exit(sandbox):
    def always_simple(batch):
        return [{"id": b["id"], "classification": "Simple", "explanation": "x"} for b in batch]

    def no_embed(item):
        return {"id": item["id"], "embedded_sentence": None, "classification": "Incomplete", "found": False}

    assert run_all.main(["--pack", "a", "--skip-tests"], agents=(always_simple, no_embed)) == 1


def test_pipeline_failure_is_reported_not_crashed(sandbox, capsys):
    def broken(batch):
        raise ValueError("model exploded")

    assert run_all.main(["--pack", "a", "--skip-tests"], agents=(broken, broken)) == 3
    assert "could not be completed" in capsys.readouterr().err
