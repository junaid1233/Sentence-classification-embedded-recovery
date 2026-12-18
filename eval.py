"""Evaluation harness (Task 3.1).

Usage::

    python eval.py --predictions predictions_eval_pack_a.json --pack fixtures/eval_pack_a.json

``--predictions`` and ``--pack`` may each be given several times (matched in order) to
score more than one pack in a single call.

* The pack file holds ``ground_truth``: ``[{id, sentence, classification}]``.
* The predictions file is a JSON list ``[{id, final_classification}]``. Extra keys (such as
  ``embedded_used``) are allowed; if ``embedded_used`` is present, the report also shows how
  many utterances went through the Embedded agent and how accurate those were.
* Accuracy per pack = correct final labels / total utterances in the pack. Labels are
  compared case-insensitively (``Compound-Complex`` == ``compound-complex``).
* A gold id with no prediction counts as wrong. A prediction whose id is not in the pack is
  reported and ignored. A label that is not one of the five labels counts as wrong.
* Exit code: 0 if every pack reaches ``config.PASS_THRESHOLD``, 1 if any pack is below it,
  2 if an input file cannot be read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import config

INVALID = "(invalid)"
MISSING = "(missing)"


class EvalInputError(Exception):
    """Raised when a pack or predictions file cannot be used."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

_LABEL_LOOKUP = {label.lower(): label for label in config.LABELS}


def normalize_label(value: Any) -> str | None:
    """Canonical label for ``value`` (case-insensitive), or ``None`` if not a label."""
    if not isinstance(value, str):
        return None
    return _LABEL_LOOKUP.get(value.strip().lower())


def _read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvalInputError(f"file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise EvalInputError(f"{path} is not valid JSON: {exc}") from None


def load_pack(path: str | Path) -> dict:
    """Return ``{"pack_id", "gold": {id: label}, "order": [ids]}`` from a pack file."""
    data = _read_json(path)
    rows = data.get("ground_truth") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise EvalInputError(f"{path} has no 'ground_truth' list")
    gold: dict[str, str] = {}
    for row in rows:
        label = normalize_label(row.get("classification")) if isinstance(row, dict) else None
        if label is None or "id" not in row:
            raise EvalInputError(f"{path}: bad ground_truth row: {row!r}")
        if row["id"] in gold:
            raise EvalInputError(f"{path}: duplicate ground_truth id {row['id']!r}")
        gold[row["id"]] = label
    return {"pack_id": data.get("pack_id") or Path(path).stem, "gold": gold, "order": list(gold)}


def load_predictions(path: str | Path) -> dict[str, dict]:
    """Return ``{id: row}`` from a predictions file (a JSON list of objects)."""
    data = _read_json(path)
    if isinstance(data, dict) and isinstance(data.get("predictions"), list):
        data = data["predictions"]
    if not isinstance(data, list):
        raise EvalInputError(f"{path} must be a JSON list of {{id, final_classification}}")
    rows: dict[str, dict] = {}
    for row in data:
        if not isinstance(row, dict) or "id" not in row:
            raise EvalInputError(f"{path}: bad prediction row: {row!r}")
        rows[row["id"]] = row  # a repeated id: the last one wins
    return rows


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def score_pack(pack: dict, predictions: dict[str, dict], threshold: float | None = None) -> dict:
    """Score one pack. Pure function: no printing, no files."""
    threshold = config.PASS_THRESHOLD if threshold is None else threshold
    gold = pack["gold"]
    confusion: Counter = Counter()
    errors: list[dict] = []
    correct = 0
    embedded_total = embedded_correct = 0
    has_embedded_flag = any("embedded_used" in row for row in predictions.values())

    for item_id in pack["order"]:
        expected = gold[item_id]
        row = predictions.get(item_id)
        if row is None:
            predicted = MISSING
        else:
            predicted = normalize_label(row.get("final_classification")) or INVALID
        confusion[(expected, predicted)] += 1
        ok = predicted == expected
        correct += ok
        if row is not None and row.get("embedded_used") is True:
            embedded_total += 1
            embedded_correct += ok
        if not ok:
            errors.append({"id": item_id, "gold": expected, "predicted": predicted})

    total = len(pack["order"])
    accuracy = correct / total if total else 0.0
    result = {
        "pack_id": pack["pack_id"],
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "passed": accuracy >= threshold,
        "threshold": threshold,
        "missing_ids": [e["id"] for e in errors if e["predicted"] == MISSING],
        "unknown_ids": sorted(set(predictions) - set(gold)),
        "errors": errors,
        "confusion": {f"{g}|{p}": n for (g, p), n in sorted(confusion.items())},
    }
    if has_embedded_flag:
        result["embedded"] = {"used": embedded_total, "correct": embedded_correct}
    return result


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def format_table(results: list[dict]) -> str:
    show_embedded = any("embedded" in r for r in results)
    header = ["Pack", "Correct", "Total", "Accuracy", "Result"]
    if show_embedded:
        header.append("Embedded (ok/used)")
    rows = [header]
    for r in results:
        row = [
            r["pack_id"],
            str(r["correct"]),
            str(r["total"]),
            f"{r['accuracy'] * 100:.1f}%",
            "PASS" if r["passed"] else "FAIL",
        ]
        if show_embedded:
            emb = r.get("embedded")
            row.append(f"{emb['correct']}/{emb['used']}" if emb else "-")
        rows.append(row)
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def format_confusion(result: dict) -> str:
    """Rows = gold label, columns = predicted label."""
    counts = {tuple(key.split("|", 1)): n for key, n in result["confusion"].items()}
    cols = list(config.LABELS)
    extra = sorted({p for (_, p) in counts if p not in cols})
    cols += extra
    label_w = max(len(c) for c in ["gold \\ predicted"] + cols)
    widths = [max(len(c), 3) for c in cols]
    out = [f"Confusion matrix: {result['pack_id']} (rows = gold, columns = predicted)"]
    out.append("gold \\ predicted".ljust(label_w) + "  " + "  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for gold in config.LABELS:
        cells = [str(counts.get((gold, c), 0)).rjust(w) for c, w in zip(cols, widths)]
        out.append(gold.ljust(label_w) + "  " + "  ".join(cells))
    return "\n".join(out)


def format_errors(result: dict, limit: int = 20) -> str:
    if not result["errors"]:
        return ""
    lines = [f"Wrong in {result['pack_id']} ({len(result['errors'])}):"]
    for e in result["errors"][:limit]:
        lines.append(f"  {e['id']}: gold={e['gold']}  predicted={e['predicted']}")
    if len(result["errors"]) > limit:
        lines.append(f"  ... and {len(result['errors']) - limit} more")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def run(pairs: list[tuple[str, str]], threshold: float | None = None) -> list[dict]:
    results = []
    for predictions_path, pack_path in pairs:
        results.append(score_pack(load_pack(pack_path), load_predictions(predictions_path), threshold))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score classification predictions against a pack.")
    parser.add_argument("--predictions", nargs="+", required=True, help="predictions JSON file(s)")
    parser.add_argument("--pack", nargs="+", required=True, help="fixtures/eval_pack_*.json file(s)")
    parser.add_argument("--threshold", type=float, default=None, help=f"pass mark (default {config.PASS_THRESHOLD})")
    parser.add_argument("--no-confusion", action="store_true", help="do not print confusion matrices")
    parser.add_argument("--output", help="also save the full results as JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if len(args.predictions) != len(args.pack):
        print("error: give the same number of --predictions and --pack files", file=sys.stderr)
        return 2
    try:
        results = run(list(zip(args.predictions, args.pack)), args.threshold)
    except EvalInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_table(results))
    for r in results:
        if r["missing_ids"]:
            print(f"\nWARNING {r['pack_id']}: no prediction for {len(r['missing_ids'])} id(s): {', '.join(r['missing_ids'][:5])}"
                  + (" ..." if len(r["missing_ids"]) > 5 else ""))
        if r["unknown_ids"]:
            print(f"\nWARNING {r['pack_id']}: ignored {len(r['unknown_ids'])} prediction id(s) not in the pack")
        errs = format_errors(r)
        if errs:
            print("\n" + errs)
        if not args.no_confusion:
            print("\n" + format_confusion(r))

    if args.output:
        Path(args.output).write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")

    failed = [r["pack_id"] for r in results if not r["passed"]]
    limit = (config.PASS_THRESHOLD if args.threshold is None else args.threshold) * 100
    if failed:
        print(f"\nFAIL: below {limit:.0f}%: {', '.join(failed)}")
        return 1
    print(f"\nPASS: every pack is at or above {limit:.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
