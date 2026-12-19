"""Environment-driven configuration: Gemini 3.5 Flash-Lite primary + Groq GPT-OSS 120B fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

SOLUTION_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_DIR = SOLUTION_DIR / "index_store"
DEFAULT_MODULES_DIR = Path("data/modules")

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-120b"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Default USD per 1M tokens: (input_cost, output_cost)
DEFAULT_GEMINI_PRICING: Tuple[float, float] = (0.10, 0.40)
DEFAULT_GROQ_PRICING: Tuple[float, float] = (0.0, 0.0)  # Free host fallback


class ConfigurationError(RuntimeError):
    """Raised when required configuration or API keys are missing/invalid."""


def _load_dotenv_files() -> None:
    """Load .env from repo root first, then solution/.env, without overriding set env vars."""
    for env_path in (Path.cwd() / ".env", SOLUTION_DIR / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)


def _parse_num(name: str, default: float, as_int: bool = False) -> float | int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default) if as_int else float(default)
    try:
        return int(raw) if as_int else float(raw)
    except ValueError as exc:
        kind = "an integer" if as_int else "a float"
        raise ConfigurationError(f"Environment variable {name} must be {kind}, got {raw!r}") from exc


def _parse_opt_float(name: str) -> Optional[float]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for indexing, retrieval, LLM calls, and evaluation."""

    index_dir: Path = DEFAULT_INDEX_DIR
    modules_dir: Path = DEFAULT_MODULES_DIR
    gemini_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    gemini_model: str = GEMINI_MODEL
    groq_model: str = GROQ_FALLBACK_MODEL
    use_mock_llm: bool = False
    timeout_seconds: float = 12.0
    ticket_budget_seconds: float = 14.5
    top_k: int = 5
    candidate_name: str = "Candidate"
    gemini_input_cost_per_1m: Optional[float] = None
    gemini_output_cost_per_1m: Optional[float] = None
    groq_input_cost_per_1m: Optional[float] = None
    groq_output_cost_per_1m: Optional[float] = None

    def get_pricing(self, provider: str) -> Tuple[float, float]:
        """Return (input_cost_per_1m, output_cost_per_1m) in USD for 'gemini' or 'groq'."""
        if provider == "gemini":
            return (
                self.gemini_input_cost_per_1m if self.gemini_input_cost_per_1m is not None else DEFAULT_GEMINI_PRICING[0],
                self.gemini_output_cost_per_1m if self.gemini_output_cost_per_1m is not None else DEFAULT_GEMINI_PRICING[1],
            )
        if provider == "groq":
            return (
                self.groq_input_cost_per_1m if self.groq_input_cost_per_1m is not None else DEFAULT_GROQ_PRICING[0],
                self.groq_output_cost_per_1m if self.groq_output_cost_per_1m is not None else DEFAULT_GROQ_PRICING[1],
            )
        return (0.0, 0.0)

    def validate_for_llm(self) -> None:
        """Fail fast with an actionable message if neither provider key is configured."""
        if self.use_mock_llm:
            return
        if not self.gemini_api_key and not self.groq_api_key:
            raise ConfigurationError(
                "Missing LLM API key. Set GEMINI_API_KEY (primary: gemini-3.5-flash-lite) "
                "and/or GROQ_API_KEY (fallback: openai/gpt-oss-120b) in .env or solution/.env. "
                "See solution/.env.example."
            )


def load_settings(
    index_dir: Optional[Path] = None,
    modules_dir: Optional[Path] = None,
    candidate_name: Optional[str] = None,
    load_env: bool = True,
) -> Settings:
    """Build Settings from environment variables with optional CLI overrides."""
    if load_env:
        _load_dotenv_files()

    gemini_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
        or None
    )
    groq_key = os.environ.get("GROQ_API_KEY", "").strip() or None
    use_mock = os.environ.get("USE_MOCK_LLM", "").strip().lower() in ("1", "true", "yes")

    env_index_dir = os.environ.get("KB_INDEX_DIR", "").strip()
    resolved_index_dir = (
        Path(index_dir)
        if index_dir is not None
        else (Path(env_index_dir) if env_index_dir else DEFAULT_INDEX_DIR)
    )
    resolved_modules_dir = Path(modules_dir) if modules_dir is not None else DEFAULT_MODULES_DIR
    clamped_top_k = max(3, min(5, int(_parse_num("KB_TOP_K", 5, as_int=True))))
    resolved_candidate = (
        candidate_name
        if candidate_name is not None
        else (os.environ.get("CANDIDATE_NAME", "").strip() or "Candidate")
    )

    return Settings(
        index_dir=resolved_index_dir,
        modules_dir=resolved_modules_dir,
        gemini_api_key=gemini_key,
        groq_api_key=groq_key,
        gemini_model=GEMINI_MODEL,
        groq_model=GROQ_FALLBACK_MODEL,
        use_mock_llm=use_mock,
        timeout_seconds=float(_parse_num("LLM_TIMEOUT_SECONDS", 12.0)),
        ticket_budget_seconds=float(_parse_num("TICKET_BUDGET_SECONDS", 14.5)),
        top_k=clamped_top_k,
        candidate_name=resolved_candidate,
        gemini_input_cost_per_1m=_parse_opt_float("GEMINI_INPUT_COST_PER_1M"),
        gemini_output_cost_per_1m=_parse_opt_float("GEMINI_OUTPUT_COST_PER_1M"),
        groq_input_cost_per_1m=_parse_opt_float("GROQ_INPUT_COST_PER_1M"),
        groq_output_cost_per_1m=_parse_opt_float("GROQ_OUTPUT_COST_PER_1M"),
    )
