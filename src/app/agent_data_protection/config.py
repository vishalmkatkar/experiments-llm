"""Settings for the agent data protection example."""

import os
from pathlib import Path

MODEL = os.getenv("ADP_MODEL", "qwen2.5:7b")
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")

TEMPERATURE = 0
SEED = 42
NUM_CTX = 8192
MAX_OUTPUT_TOKENS = 600
CALL_TIMEOUT_S = 300

# One budget per task: the agent gets this many model calls (plan, tool, tool, ..., answer).
MAX_STEPS = 6

# Gateway limits.
MAX_ROWS_PER_CALL = 20
MAX_RECORDS_PER_SESSION = 25
TOKEN_TTL_S = 600  # delegated tokens live for minutes, not days
INTERNAL_DOMAIN = "vantal.in"

PACKAGE_DIR = Path(__file__).parent
SAMPLES_DIR = PACKAGE_DIR / "samples"
DB_PATH = SAMPLES_DIR / "vantal.db"
KB_PATH = SAMPLES_DIR / "kb.json"
TRUTH_PATH = SAMPLES_DIR / "truth.json"
OUT_DIR = PACKAGE_DIR / "out"
AUDIT_PATH = OUT_DIR / "audit.jsonl"
