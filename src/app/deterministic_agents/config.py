"""Settings for the deterministic agent example. Everything that affects a run's
behaviour lives here and is written into the trace header."""

import os
from pathlib import Path

MODEL = os.getenv("DA_MODEL", "qwen2.5:7b")
# The judge runs on a different model from the workers, so it doesn't share their
# blind spots. Set DA_JUDGE_MODEL=qwen2.5:7b (or pass --judge-model) to run with one model.
JUDGE_MODEL = os.getenv("DA_JUDGE_MODEL", "llama3.2:3b")
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")

TEMPERATURE = 0
SEED = 42
NUM_CTX = 8192

# One budget per run. Planning, workers, retries, the write-up and the judge all
# draw on it. Sized for ~5 tokens/s on an M1; the time limit is a safety net.
MAX_LLM_CALLS = 12
MAX_SECONDS = 1200.0
# A budget checked only between calls doesn't bound a single call: one runaway
# generation once ran for 25 minutes. Every call is capped in tokens and time.
MAX_OUTPUT_TOKENS = 800
CALL_TIMEOUT_S = 300
MAX_ATTEMPTS_PER_STEP = 2  # the first try plus one targeted retry
MAX_PLAN_DRAFTS = 2  # the first draft plus one redraft

# Data snapshot: the books for a quarter close 15 days after it ends, so every
# query sees expenses recorded on or before this date and nothing later.
AS_OF = "2026-10-15"

PACKAGE_DIR = Path(__file__).parent
SAMPLES_DIR = PACKAGE_DIR / "samples"
DB_PATH = SAMPLES_DIR / "quillfield.db"
TRUTH_PATH = SAMPLES_DIR / "truth.json"
OUT_DIR = PACKAGE_DIR / "out"
