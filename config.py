"""Single place for every setting used by the project.

Other modules import from here instead of defining their own constants:

* ``classifier.py``  - labels, routing and retry defaults
* ``llm_agents.py``  - prompt files, model, token limit, request pacing
* ``eval.py`` / ``run_all.py`` (later) - fixture paths and the pass threshold

The only value read from the environment is the secret API key (the provider's key, for
example ``GOOGLE_API_KEY``, in a local ``.env`` file; see ``.env.example``). Everything else is defined in this file.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env if present; real environment variables still win

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CLASSIFIER_PROMPT_FILE = PROMPTS_DIR / "classifier_system.md"
EMBEDDED_PROMPT_FILE = PROMPTS_DIR / "embedded_system.md"
FIXTURES_DIR = PROJECT_ROOT / "fixtures"
FIXTURE_FILES = {
    "a": FIXTURES_DIR / "eval_pack_a.json",
    "b": FIXTURES_DIR / "eval_pack_b.json",
    "c": FIXTURES_DIR / "eval_pack_c.json",
}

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

# Higher number = more complex (the highest wins when several embedded clauses compete).
COMPLEXITY_RANK = {SIMPLE: 1, COMPOUND: 2, COMPLEX: 3, COMPOUND_COMPLEX: 4}

# --------------------------------------------------------------------------- #
# Pipeline (orchestrator) defaults
# --------------------------------------------------------------------------- #

BATCH_SIZE = 10  # utterances per Classifier call
MAX_WORKERS = 2  # worker threads; modest because provider rate limits are the bottleneck
MAX_RETRIES_429 = 5  # retries after the first attempt when the API answers HTTP 429
BASE_DELAY = 1.0  # seconds; waits are 1, 2, 4, 8, 16 ...
MAX_MISSING_ATTEMPTS = 3  # single-utterance re-submits for ids the Classifier skipped
MAX_EMBEDDED_ATTEMPTS = 2  # tries per Incomplete utterance when the answer is unusable
REQUIRE_VERBATIM = True  # an embedded clause must be an exact piece of the input text

# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

PASS_THRESHOLD = 0.80  # every pack must reach this accuracy

# --------------------------------------------------------------------------- #
# LLM provider (LangChain init_chat_model)
# --------------------------------------------------------------------------- #
# Only the secret key comes from the environment (.env). Every other setting is here.
# To switch provider, change MODEL_PROVIDER and MODEL below (and install that provider's
# langchain package). Keep MIN_INTERVAL within the provider's rate limits.

MODEL_PROVIDER = "google_genai"  # passed to init_chat_model(model_provider=...)
MODEL = "gemini-3.5-flash-lite"

# Name of the environment variable holding the API key, per provider.
API_KEY_ENV_BY_PROVIDER = {
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}
ENV_API_KEY = API_KEY_ENV_BY_PROVIDER[MODEL_PROVIDER]
MAX_TOKENS = 10_000  # generated tokens per call (includes a reasoning model's thinking)
# Pause between requests. 5 s = at most 12 requests per minute, which stays under a
# 15-requests-per-minute limit; tune it to your provider's per-minute and per-day limits.
MIN_INTERVAL = 5.0
LLM_TEMPERATURE = 0
LLM_CLIENT_MAX_RETRIES = 0  # 429 backoff is done by the orchestrator, not the client


def get_api_key() -> str | None:
    """The API key, read from the environment / .env when called."""
    return os.getenv(ENV_API_KEY) or None


def get_model() -> str:
    return MODEL


def get_max_tokens() -> int:
    return MAX_TOKENS


def get_min_interval() -> float:
    return MIN_INTERVAL
