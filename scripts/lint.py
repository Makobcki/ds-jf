"""Script to execute project linting and formatting checks using Ruff."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.logger import console, setup_logger

logger = setup_logger("linter")


def main() -> None:
    """Runs Ruff check and format tools."""
    logger.info("Running Ruff checks...")
    result_check = subprocess.run(["ruff", "check", "."], capture_output=True, text=True)
    if result_check.returncode != 0:
        logger.error("Ruff Check Failed:")
        console.print(result_check.stdout, style="red")
        console.print(result_check.stderr, style="bold red")
        sys.exit(result_check.returncode)
    else:
        logger.info("Ruff Check: OK")

    logger.info("Running Ruff formatting checks...")
    result_format = subprocess.run(
        ["ruff", "format", "--check", "."], capture_output=True, text=True
    )
    if result_format.returncode != 0:
        logger.error("Ruff Format Failed:")
        console.print(result_format.stdout, style="red")
        console.print(result_format.stderr, style="bold red")
        sys.exit(result_format.returncode)
    else:
        logger.info("Ruff Format: OK")

    logger.info("All linting checks passed successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
