"""
utils.py

Small, shared helpers used across the pipeline. Currently this is just
logger setup, but it's kept as a separate module (rather than repeating
logging.basicConfig in every file) so that:
  - All modules produce consistently formatted log output.
  - If we ever want to change the log format or add file logging, it's
    a one-line change here instead of an edit in every module.

Deliberately has no dependency on config.py, so it can be imported
first, before configuration is loaded.
"""

import logging

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def _configure_root_logger() -> None:
    """Set up the root logger exactly once, no matter how many modules call get_logger."""
    global _configured
    if _configured:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger for the given module name (pass __name__ from the caller).

    Example:
        from src.utils import get_logger
        logger = get_logger(__name__)
        logger.info("Something happened")
    """
    _configure_root_logger()
    return logging.getLogger(name)
