"""Production settings loaded from environment variables with sensible defaults."""
import os
from pathlib import Path


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes", "on")


BASE_DIR = Path(__file__).resolve().parent.parent


def _env_path(name: str, default_rel: str) -> str:
    """Resolve a filesystem path against the repo root, not the process cwd,
    so the server behaves identically no matter where it is launched from."""
    raw = os.environ.get(name, "")
    p = Path(raw) if raw else BASE_DIR / default_rel
    if not p.is_absolute():
        p = BASE_DIR / p
    return str(p)


class Settings:
    """Production configuration loaded from environment variables."""

    # Server
    HOST: str = _env_str("PARETO_HOST", "0.0.0.0")
    PORT: int = _env_int("PARETO_PORT", 8000)
    WORKERS: int = _env_int("PARETO_WORKERS", 1)
    RELOAD: bool = _env_bool("PARETO_RELOAD", False)

    # Ollama
    OLLAMA_HOST: str = _env_str("PARETO_OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_TIMEOUT: int = _env_int("PARETO_OLLAMA_TIMEOUT", 90)
    OLLAMA_NUM_CTX: int = _env_int("PARETO_OLLAMA_NUM_CTX", 4096)
    OLLAMA_MAX_NEW_TOKENS: int = _env_int("PARETO_OLLAMA_MAX_NEW_TOKENS", 256)

    # Security
    API_KEY: str | None = _env_str("PARETO_API_KEY", "")
    API_KEY_NAME: str = _env_str("PARETO_API_KEY_NAME", "X-API-Key")
    RATE_LIMIT: str = _env_str("PARETO_RATE_LIMIT", "100/minute")

    # Routing defaults
    DEFAULT_MIN_ACCURACY: float = _env_float("PARETO_DEFAULT_MIN_ACCURACY", 0.90)
    DEFAULT_MAX_LATENCY_S: float = _env_float("PARETO_DEFAULT_MAX_LATENCY_S", 30.0)
    DEFAULT_MAX_COST: float = _env_float("PARETO_DEFAULT_MAX_COST", float("inf"))

    # Speculative execution
    ENABLE_SPECULATIVE: bool = _env_bool("PARETO_ENABLE_SPECULATIVE", False)
    SPECULATIVE_CONFIDENCE_THRESHOLD: float = _env_float(
        "PARETO_SPECULATIVE_CONFIDENCE_THRESHOLD", 0.85
    )

    # Audit / observability
    AUDIT_LOG_PATH: str | None = _env_path("PARETO_AUDIT_LOG_PATH", "") if os.environ.get("PARETO_AUDIT_LOG_PATH") else ""
    METRICS_PORT: int = _env_int("PARETO_METRICS_PORT", 9090)
    ENABLE_METRICS: bool = _env_bool("PARETO_ENABLE_METRICS", True)

    # Tools
    WEB_SEARCH_ENABLED: bool = _env_bool("PARETO_WEB_SEARCH", True)
    DOCS_PATH: str = _env_path("PARETO_DOCS_PATH", "") if os.environ.get("PARETO_DOCS_PATH") else ""

    # Database / results (anchored to repo root — see _env_path)
    RESULTS_DB_PATH: str = _env_path("PARETO_RESULTS_DB_PATH", "results/results.sqlite")
    CACHE_DB_PATH: str = _env_path("PARETO_CACHE_DB_PATH", "results/cache.sqlite")

    # Hardware
    VRAM_TOTAL_MB: float | None = None  # auto-detected if not set
    VRAM_TOTAL_MB_RAW: str = _env_str("PARETO_VRAM_TOTAL_MB", "")
    if VRAM_TOTAL_MB_RAW:
        VRAM_TOTAL_MB = float(VRAM_TOTAL_MB_RAW)

    # Model warmup
    MAX_WARM_MODELS: int = _env_int("PARETO_MAX_WARM_MODELS", 3)
    WARMUP_EVERY_N: int = _env_int("PARETO_WARMUP_EVERY_N", 10)

    # Circuit breaker
    CIRCUIT_BREAKER_THRESHOLD: int = _env_int("PARETO_CIRCUIT_BREAKER_THRESHOLD", 3)
    CIRCUIT_BREAKER_COOLDOWN: float = _env_float("PARETO_CIRCUIT_BREAKER_COOLDOWN", 60.0)

    # Bandit
    BANDIT_ENABLED: bool = _env_bool("PARETO_BANDIT_ENABLED", True)
    BANDIT_EXPLORATION: float = _env_float("PARETO_BANDIT_EXPLORATION", 0.15)


settings = Settings()
