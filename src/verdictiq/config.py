"""Settings loaded from environment (.env is read if present). Never print the API key."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "runs"

load_dotenv(REPO_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    llm_mode: str  # "subapi" | "mock"
    cost_in_per_mtok: float
    cost_out_per_mtok: float
    timeout_s: float = 150.0
    max_429_retries: int = 2


def get_settings(llm_mode: str | None = None) -> Settings:
    return Settings(
        base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8787/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "local-dev"),
        model=os.getenv("OPENAI_MODEL", "claude"),
        llm_mode=(llm_mode or os.getenv("VERDICTIQ_LLM", "subapi")).lower(),
        cost_in_per_mtok=float(os.getenv("VERDICTIQ_COST_INPUT_PER_MTOK", "3.0")),
        cost_out_per_mtok=float(os.getenv("VERDICTIQ_COST_OUTPUT_PER_MTOK", "15.0")),
    )
