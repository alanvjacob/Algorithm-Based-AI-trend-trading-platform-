"""
TrendSense AI — Structured Logging Utility
"""
import logging
import os
import sys
from datetime import datetime


def get_logger(name: str, log_dir: str = None) -> logging.Logger:
    """
    Create a structured logger that writes to console and file.

    Args:
        name: Logger name (usually module __name__).
        log_dir: Directory for log files. Defaults to project 'logs/' dir.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ── Formatter ─────────────────────────────────────────
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s │ %(name)-20s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console Handler ───────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # ── File Handler ──────────────────────────────────────
    if log_dir is None:
        log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")

    os.makedirs(log_dir, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"trendsense_{today}.log"), encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger
