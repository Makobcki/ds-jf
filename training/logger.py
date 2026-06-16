"""Centralized logging configuration using the rich library."""

import logging

from rich.console import Console
from rich.logging import RichHandler

# Create a shared global Console instance for rich printing
console = Console()


def setup_logger(name: str = "ds-jf", level: str = "INFO") -> logging.Logger:
    """Configures and returns a logger that outputs using RichHandler.

    Args:
        name: Name of the logger.
        level: Logging level (e.g. INFO, DEBUG, WARNING, ERROR).

    Returns:
        logging.Logger configured with RichHandler.
    """
    logger = logging.getLogger(name)

    # If the logger already has handlers, do not add more to prevent duplicate logs
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Create RichHandler
    rich_handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        tracebacks_show_locals=True,
        markup=True,
        show_time=False,
        show_path=False,
    )

    # Standard formatter is bypassed by RichHandler but we set a simple one
    formatter = logging.Formatter("%(message)s")
    rich_handler.setFormatter(formatter)
    logger.addHandler(rich_handler)

    # Disable propagation to prevent duplication with root logger if configured
    logger.propagate = False

    return logger
