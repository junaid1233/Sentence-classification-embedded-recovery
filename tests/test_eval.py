"""Tests for eval.py (Task 3.1). Everything is offline and uses temporary files."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import eval as ev

ROOT = Path(__file__).resolve().parent.parent


def write_pack(path, labels, pack_id="p"):
    rows = [{"id": f"{pack_id}_{i}", "sentence": f"s{i}", "classification": lab} for i, lab in enumerate(labels)]
    path.write_text(json.dumps({"pack_id": pack_id, "ground_truth": rows}), encoding="utf-8")
    return [r["id"] for r in rows]


def write_preds(path, ids, labels, **extra):
    rows = [{"id": i, "final_classification": lab, **extra} for i, lab in zip(ids, labels)]
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_accuracy_is_correct_over_total(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple", "Compound", "Complex", "Incomplete", "Simple"])
    write_preds(tmp_path / "pred.json", ids, ["Simple", "Compound", "Complex", "Incomplete", "Complex"])
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert (r["correct"], r["total"]) == (4, 5)
    assert r["accuracy"] == pytest.approx(0.8)
    assert r["passed"] is True  # exactly 80% passes
    assert r["errors"] == [{"id": ids[4], "gold": "Simple", "predicted": "Complex"}]


def test_labels_are_case_insensitive(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Compound-complex"])
    write_preds(tmp_path / "pred.json", ids, ["compound-COMPLEX"])
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert r["correct"] == 1


def test_missing_prediction_counts_as_wrong(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple", "Simple"])
    write_preds(tmp_path / "pred.json", ids[:1], ["Simple"])
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert r["correct"] == 1 and r["accuracy"] == 0.5
    assert r["missing_ids"] == [ids[1]]


def test_invalid_label_and_unknown_ids(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple", "Complex"])
    rows = [
        {"id": ids[0], "final_classification": "Banana"},
        {"id": ids[1], "final_classification": "Complex"},
        {"id": "not_in_pack", "final_classification": "Simple"},
    ]
    (tmp_path / "pred.json").write_text(json.dumps(rows), encoding="utf-8")
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert r["correct"] == 1
    assert r["errors"][0]["predicted"] == ev.INVALID
    assert r["unknown_ids"] == ["not_in_pack"]


def test_confusion_matrix_rows_gold_columns_predicted(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Incomplete", "Incomplete", "Simple"])
    write_preds(tmp_path / "pred.json", ids, ["Simple", "Incomplete", "Simple"])
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert r["confusion"]["Incomplete|Simple"] == 1
    assert r["confusion"]["Incomplete|Incomplete"] == 1
    text = ev.format_confusion(r)
    assert "rows = gold, columns = predicted" in text
    incomplete_row = next(line for line in text.splitlines() if line.startswith("Incomplete"))
    # columns follow config.LABELS: Simple, Compound, Complex, Compound-complex, Incomplete
    assert incomplete_row.split()[1:] == ["1", "0", "0", "0", "1"]


def test_embedded_column_when_flag_present(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Complex", "Simple"])
    rows = [
        {"id": ids[0], "final_classification": "Complex", "embedded_used": True},
        {"id": ids[1], "final_classification": "Complex", "embedded_used": False},
    ]
    (tmp_path / "pred.json").write_text(json.dumps(rows), encoding="utf-8")
    [r] = ev.run([(str(tmp_path / "pred.json"), str(tmp_path / "pack.json"))])
    assert r["embedded"] == {"used": 1, "correct": 1}
    assert "Embedded (ok/used)" in ev.format_table([r])


def test_cli_exit_codes(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple"] * 5)
    write_preds(tmp_path / "good.json", ids, ["Simple"] * 5)
    write_preds(tmp_path / "bad.json", ids, ["Complex"] * 5)
    pack = str(tmp_path / "pack.json")
    assert ev.main(["--predictions", str(tmp_path / "good.json"), "--pack", pack]) == 0
    assert ev.main(["--predictions", str(tmp_path / "bad.json"), "--pack", pack]) == 1
    assert ev.main(["--predictions", str(tmp_path / "nope.json"), "--pack", pack]) == 2


def test_any_failing_pack_fails_the_run(tmp_path):
    ids_a = write_pack(tmp_path / "a.json", ["Simple"] * 5, "a")
    ids_b = write_pack(tmp_path / "b.json", ["Simple"] * 5, "b")
    write_preds(tmp_path / "pa.json", ids_a, ["Simple"] * 5)
    write_preds(tmp_path / "pb.json", ids_b, ["Complex"] * 5)
    code = ev.main(["--predictions", str(tmp_path / "pa.json"), str(tmp_path / "pb.json"),
                    "--pack", str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    assert code == 1


def test_mismatched_argument_counts_is_a_usage_error(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple"])
    write_preds(tmp_path / "p.json", ids, ["Simple"])
    assert ev.main(["--predictions", str(tmp_path / "p.json"), str(tmp_path / "p.json"),
                    "--pack", str(tmp_path / "pack.json")]) == 2


def test_output_file_is_written(tmp_path):
    ids = write_pack(tmp_path / "pack.json", ["Simple"])
    write_preds(tmp_path / "p.json", ids, ["Simple"])
    out = tmp_path / "res.json"
    ev.main(["--predictions", str(tmp_path / "p.json"), "--pack", str(tmp_path / "pack.json"), "--output", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["results"][0]["accuracy"] == 1.0


@pytest.mark.parametrize("name,count", [("a", 15), ("b", 59), ("c", 51)])
def test_real_fixtures_are_consistent(name, count):
    data = json.loads((ROOT / "fixtures" / f"eval_pack_{name}.json").read_text(encoding="utf-8"))
    assert data["pack_id"] == f"eval_pack_{name}"
    assert len(data["utterances"]) == len(data["ground_truth"]) == data["sentence_count"] == count
    assert [u["id"] for u in data["utterances"]] == [g["id"] for g in data["ground_truth"]]
    assert [u["sentence"] for u in data["utterances"]] == [g["sentence"] for g in data["ground_truth"]]
    assert all(ev.normalize_label(g["classification"]) for g in data["ground_truth"])


def test_gold_predictions_score_100_percent_via_cli(tmp_path):
    pack = ROOT / "fixtures" / "eval_pack_a.json"
    gold = json.loads(pack.read_text(encoding="utf-8"))["ground_truth"]
    (tmp_path / "pred.json").write_text(
        json.dumps([{"id": g["id"], "final_classification": g["classification"]} for g in gold]), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--predictions", str(tmp_path / "pred.json"), "--pack", str(pack)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "100.0%" in proc.stdout and "PASS" in proc.stdout
