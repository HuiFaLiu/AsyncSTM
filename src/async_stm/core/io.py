"""Project-wide paths and text-log formatting."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOG_ROOT = PROJECT_ROOT / "logs"
RESULT_ROOT = PROJECT_ROOT / "results"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


class AsciiLogFormatter(logging.Formatter):
    """Format text logs with non-ASCII characters escaped."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        return message.encode("ascii", errors="backslashreplace").decode("ascii")


def ascii_file_handler(
    path: Path,
    *,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: Optional[str] = None,
) -> logging.FileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(AsciiLogFormatter(log_format, datefmt=date_format))
    return handler


def ascii_stream_handler(
    *,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: Optional[str] = None,
) -> logging.StreamHandler:
    handler = logging.StreamHandler()
    handler.setFormatter(AsciiLogFormatter(log_format, datefmt=date_format))
    return handler


def configure_text_logger(
    name: str,
    path: Path,
    *,
    level: int = logging.INFO,
    log_format: str = DEFAULT_LOG_FORMAT,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    logger.addHandler(ascii_file_handler(path, log_format=log_format))
    logger.addHandler(ascii_stream_handler(log_format=log_format))
    return logger


def evaluation_log_root(benchmark: str, backbone: str) -> Path:
    return LOG_ROOT / "evaluation" / benchmark / backbone


def evaluation_result_root(benchmark: str, backbone: str) -> Path:
    return RESULT_ROOT / "evaluation" / benchmark / backbone


def training_log_root(benchmark: str, backbone: str) -> Path:
    return LOG_ROOT / "training" / benchmark / backbone


def ablation_log_root(benchmark: str, experiment: str) -> Path:
    return LOG_ROOT / "ablations" / benchmark / experiment


def ablation_result_root(benchmark: str, experiment: str) -> Path:
    return RESULT_ROOT / "ablations" / benchmark / experiment


def get_git_commit(repository: Path = PROJECT_ROOT) -> str:
    """Return the current commit hash when the source is inside a Git checkout."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()
