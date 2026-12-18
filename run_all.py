"""One entry point: run the tests, produce predictions, then score them.

    python run_all.py                 # tests, then (if a key is set) all three packs, then eval
    python run_all.py --pack a        # only Pack A (fewest requests: start here)
    python run_all.py --use-existing  # do not call the model; score the saved predictions files
    python run_all.py --skip-tests    # skip pytest

Steps
-----
1. ``pytest`` (offline, no API calls).
2. For each selected pack: if the provider's API key is set (``.env``) and ``--use-existing``
   is not given, run the pipeline on the pack's ``utterances`` and write
   ``predictions_eval_pack_<x>.json``. Otherwise the existing predictions file is used.
3. ``eval.py`` scores every selected pack and prints the table; the full results are saved
   to ``eval_results.json``.

Exit code: 0 all good; 1 tests failed or a pack is below the pass mark; 2 missing input
(no key and no predictions file, bad arguments); 3 the pipeline could not finish a pack.

``generate_predictions`` can also be used on its own.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import config
import eval as evaluator

ROOT = Path(__file__).resolve().parent
RESULTS_FILE = ROOT / "eval_results.json"


def predictions_path(pack_key: str) -> Path:
    return ROOT / f"predictions_eval_pack_{pack_key}.json"


def generate_predictions(
    pack_path: str | Path,
    out_path: str | Path,
    *,
    classifier_fn: Callable | None = None,
    embedded_fn: Callable | None = None,
) -> list[dict]:
    """Run the pipeline on one pack's ``utterances`` and save the prediction rows.

    When no agent functions are given, the real LLM agents from ``llm_agents`` are built
    (this needs the API key). Each row is
    ``{id, sentence, final_classification, classifier_classification, embedded_used, agent_path}``.
    """
    from classifier import classify_utterances  # imported here: heavy, and not needed to score

    pack = json.loads(Path(pack_path).read_text(encoding="utf-8"))
    if classifier_fn is None or embedded_fn is None:
        from llm_agents import build_agents

        classifier_fn, embedded_fn = build_agents()
    rows = classify_utterances(pack["utterances"], classifier_fn=classifier_fn, embedded_fn=embedded_fn)
    Path(out_path).write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def run_tests() -> int:
    print("== Tests ==", flush=True)
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run tests, generate predictions, and evaluate.")
    parser.add_argument("--pack", choices=["a", "b", "c", "all"], default="all", help="which pack(s) to run")
    parser.add_argument("--skip-tests", action="store_true", help="do not run pytest")
    parser.add_argument(
        "--use-existing",
        action="store_true",
        help="never call the model; score the existing predictions files",
    )
    return parser


def main(argv: list[str] | None = None, *, agents: tuple[Callable, Callable] | None = None) -> int:
    """``agents`` lets tests inject fake ``(classifier_fn, embedded_fn)``."""
    args = build_parser().parse_args(argv)
    keys = ["a", "b", "c"] if args.pack == "all" else [args.pack]

    if not args.skip_tests and run_tests() != 0:
        print("\nTests failed; stopping.", file=sys.stderr)
        return 1

    generate = not args.use_existing and (agents is not None or config.get_api_key() is not None)
    if generate:
        print(f"\n== Predictions (model: {config.MODEL_PROVIDER}/{config.MODEL}) ==", flush=True)
    else:
        print("\n== Predictions: using existing files (no API key set, or --use-existing) ==")

    for key in keys:
        out = predictions_path(key)
        if generate:
            print(f"Running pack {key.upper()} ...", flush=True)
            started = time.time()
            try:
                rows = generate_predictions(
                    config.FIXTURE_FILES[key],
                    out,
                    classifier_fn=agents[0] if agents else None,
                    embedded_fn=agents[1] if agents else None,
                )
            except Exception as exc:  # the pipeline raises when it cannot keep 1:1 coverage
                print(f"error: pack {key.upper()} could not be completed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 3
            print(f"  wrote {out.name}: {len(rows)} rows in {time.time() - started:.0f}s")
        elif not out.exists():
            print(
                f"error: {out.name} not found and no API key is set ({config.ENV_API_KEY} in .env).",
                file=sys.stderr,
            )
            return 2

    print("\n== Evaluation ==", flush=True)
    eval_args: list[str] = ["--predictions"]
    eval_args += [str(predictions_path(k)) for k in keys]
    eval_args += ["--pack"] + [str(config.FIXTURE_FILES[k]) for k in keys]
    eval_args += ["--output", str(RESULTS_FILE)]
    return evaluator.main(eval_args)


if __name__ == "__main__":
    sys.exit(main())
