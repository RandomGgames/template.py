"""
{Script Name}

{Summary of what the script does}

{How to use the script}
"""

from datetime import datetime, timedelta
from pathlib import Path
import argparse
import logging
import sys

__version__ = "0.0.0"

logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    # logger.info("Input path: %s", args.input)
    # logger.info("Dry run: %s", args.dry_run)
    logger.debug("Inputs: %s", ", ".join(f"{name}={value!r}" for name, value in vars(args).items()))
    logger.info("Code goes here")


def setup_logging(
    log_folder: Path = Path("Logs"),
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    enable_file_logging: bool = True,
    max_log_files: int | None = 30,
    max_log_age: timedelta | None = None,
    date_format: str = "%Y-%m-%dT%H:%M:%S",
    console_message_format: str = "%(message)s",
    file_message_format: str = "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
) -> Path | None:
    """
    Configure console and optional file logging for this script.

    Existing handlers on the root logger are closed and replaced. When
    file logging is enabled, logs are written to ``log_folder`` and old logs
    for this script are pruned according to ``max_log_files`` and
    ``max_log_age``.

    To put logs in a script-specific folder under the user's AppData Temp
    directory, pass ``Path(f"~/AppData/Local/Temp/{Path(__file__).stem}")``.

    Args:
        log_folder: Directory for log files. Relative paths are resolved from
            the current working directory.
        console_level: Minimum severity level written to the console.
        file_level: Minimum severity level written to the log file.
        enable_file_logging: Whether to create a log file. Console logging
            remains enabled when this is ``False``.
        max_log_files: Maximum number of this script's log files to keep, or
            ``None`` to disable count-based pruning.
        max_log_age: Remove this script's logs older than this duration, or
            ``None`` to disable age-based pruning.
        date_format: Date format used in console and file log timestamps.
        console_message_format: Logging format string for console messages.
        file_message_format: Logging format string for file messages.

    Returns:
        The created log file path, or ``None`` when file logging is disabled.

    Raises:
        ValueError: If ``max_log_files`` is less than 1 or ``max_log_age`` is
            negative.
    """
    if max_log_files is not None and max_log_files < 1:
        raise ValueError("max_log_files must be at least 1 or None.")
    if max_log_age is not None and max_log_age < timedelta(0):
        raise ValueError("max_log_age must be non-negative or None.")

    root_logger = logging.getLogger()

    for handler in root_logger.handlers[:]:
        handler.close()
        root_logger.removeHandler(handler)

    root_logger.setLevel(logging.DEBUG)

    # Console Handler (always active)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter(console_message_format, datefmt=date_format))
    root_logger.addHandler(console_handler)

    log_path: Path | None = None

    # Optional File Handler
    if enable_file_logging:
        script_stem = Path(__file__).stem
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")

        log_dir = Path(log_folder).expanduser().resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{timestamp}_{script_stem}.log"

        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setLevel(file_level)
        file_handler.setFormatter(logging.Formatter(file_message_format, datefmt=date_format))
        root_logger.addHandler(file_handler)

        # Prune old logs specific to this script
        if max_log_files is not None or max_log_age is not None:
            script_logs = sorted(p for p in log_dir.glob("*.log") if p.stem.partition("_")[2] == script_stem)

            if max_log_age is not None:
                expiration_time = datetime.now().timestamp() - max_log_age.total_seconds()
                for old_log in script_logs[:]:
                    if old_log == log_path:
                        continue
                    try:
                        if old_log.stat().st_mtime < expiration_time:
                            old_log.unlink()
                            script_logs.remove(old_log)
                    except OSError:
                        root_logger.warning("Failed to remove old log file: %s", old_log)

            if max_log_files is not None:
                while len(script_logs) > max_log_files:
                    oldest = script_logs.pop(0)
                    try:
                        oldest.unlink()
                    except OSError:
                        root_logger.warning("Failed to remove old log file: %s", oldest)

    return log_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the script.")
    parser.add_argument("--verbose", action="store_true", help="Show debug messages in the console.")
    parser.add_argument("--version", action="version", version=__version__)
    # parser.add_argument("--input", type=Path, required=True, help="Path to the input file.")
    # parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes.")
    args = parser.parse_args()

    exit_code = 0
    try:
        setup_logging(max_log_files=10, console_level=logging.DEBUG if args.verbose else logging.INFO, console_message_format="%(asctime)s [%(levelname)s] %(message)s" if args.verbose else "%(message)s")
        main(args)

    except KeyboardInterrupt:
        print()
        logger.warning("Operation interrupted by user.")
        exit_code = 130

    except Exception as e:
        print()
        logger.exception("A fatal error has occurred: %s", e)
        exit_code = 1

    # input("Press Enter to exit...")
    sys.exit(exit_code)
