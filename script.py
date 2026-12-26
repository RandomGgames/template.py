"""
{Summary of what the script does}

{How to use the script}
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
import argparse
import logging
import sys

SCRIPT_NAME = "Template"
__version__ = "0.0.0"

logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.debug("Inputs: %s", ", ".join(f"{name}={value!r}" for name, value in vars(args).items()))

    # if "input" in args and args.input.is_file():
    #     raise ValueError(f"Input file not found: {args.input}")

    logger.info("Code goes here")


def setup_logging(
    log_mode: Literal["per_run", "per_day"] = "per_run",
    log_folder: Path = Path(r"C:\ProgramData\RandomGgames") / SCRIPT_NAME / "Logs",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    enable_file_logging: bool = True,
    max_log_files: int | None = None,
    max_log_age: timedelta | None = None,
    date_format: str = "%Y-%m-%dT%H:%M:%S",
    console_message_format: str = "%(message)s",
    file_message_format: str = "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
) -> Path | None:
    """
    Configure console and optional file logging for this script.

    Existing handlers on the root logger are closed and replaced.

    File logging supports two modes:

    - ``per_run``: Create a new timestamped log file for each execution.
    - ``per_day``: Append to a date-specific log file, automatically switching
      files when a log message is emitted on a new calendar day.

    When file logging is enabled, logs are written to ``log_folder``.
    Existing logs for this script are pruned according to ``max_log_files``
    and ``max_log_age`` measured from modification time. The active log file
    is never pruned. File logs include DEBUG and higher by default.

    Args:
        log_mode: File logging strategy. Either ``"per_run"`` or ``"per_day"``.
        log_folder: Directory for log files. Relative paths are resolved from
            the current working directory.
        console_level: Minimum severity level written to the console.
        file_level: Minimum severity level written to the log file. Defaults
            to ``DEBUG``.
        enable_file_logging: Whether to create a log file. Console logging
            remains enabled when this is ``False``.
        max_log_files: Maximum number of this script's log files to keep.
            ``None`` disables count-based pruning.
        max_log_age: Remove this script's logs older than this duration.
            ``None`` disables age-based pruning.
        date_format: Date format used in console and file log timestamps.
        console_message_format: Logging format string for console messages.
        file_message_format: Logging format string for file messages.

    Returns:
        The initial log file path, or ``None`` when file logging is disabled.
        In per-day mode, the active file path changes when the date changes.

    Raises:
        ValueError: If ``log_mode`` is invalid, ``max_log_files`` is less
            than 1, or ``max_log_age`` is negative.
    """
    if log_mode not in ("per_run", "per_day"):
        raise ValueError("log_mode must be 'per_run' or 'per_day'.")
    if max_log_files is not None and max_log_files < 1:
        raise ValueError("max_log_files must be at least 1 or None.")
    if max_log_age is not None and max_log_age < timedelta(0):
        raise ValueError("max_log_age must be non-negative or None.")

    root_logger = logging.getLogger()

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        handler.close()

    root_logger.setLevel(logging.DEBUG)

    # Console Handler (always active)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter(console_message_format, datefmt=date_format))
    root_logger.addHandler(console_handler)

    log_path: Path | None = None

    # Optional File Handler
    if enable_file_logging:
        script_stem = SCRIPT_NAME

        log_dir = Path(log_folder).expanduser().resolve()
        log_dir.mkdir(parents=True, exist_ok=True)

        def prune_logs(active_path: Path) -> None:
            """Remove old log files belonging to this script."""
            if max_log_files is None and max_log_age is None:
                return

            script_suffix = f"_{script_stem}"
            script_logs = sorted(
                path for path in log_dir.glob("*.log")
                if path.name == f"{script_stem}.log" or path.stem.endswith(script_suffix)
            )

            # Age-based pruning
            if max_log_age is not None:
                expiration_time = (datetime.now().timestamp() - max_log_age.total_seconds())

                for old_log in script_logs[:]:
                    if old_log == active_path:
                        continue

                    try:
                        if old_log.stat().st_mtime < expiration_time:
                            old_log.unlink()
                            script_logs.remove(old_log)
                    except OSError:
                        root_logger.warning("Failed to remove old log file: %s", old_log)

            # Count-based pruning
            if max_log_files is not None:
                try:
                    script_logs.sort(key=lambda path: path.stat().st_mtime)
                except OSError as error:
                    root_logger.warning("Failed to inspect logs for count-based pruning: %s", error)
                    return

                while len(script_logs) > max_log_files:
                    oldest = next((p for p in script_logs if p != active_path), None)

                    if oldest is None:
                        break

                    script_logs.remove(oldest)

                    try:
                        oldest.unlink()
                    except OSError:
                        root_logger.warning("Failed to remove old log file: %s", oldest)

        if log_mode == "per_run":
            # Microseconds prevent runs started in the same second
            # from overwriting each other's logs.
            timestamp = datetime.now().strftime("%Y%m%dT%H%M%S.%f")
            log_path = log_dir / f"{timestamp}_{script_stem}.log"
            file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")

        elif log_mode == "per_day":
            class DailyFileHandler(logging.FileHandler):
                """Switch log files when the local calendar date changes."""

                def __init__(self) -> None:
                    self.current_date = datetime.now().date()
                    initial_path = self.path_for_date(self.current_date)
                    super().__init__(initial_path, mode="a", encoding="utf-8")

                @staticmethod
                def path_for_date(log_date) -> Path:
                    return log_dir / f"{log_date.strftime('%Y%m%d')}_{script_stem}.log"

                def emit(self, record: logging.LogRecord) -> None:
                    record_date = datetime.fromtimestamp(record.created).date()

                    if record_date != self.current_date:
                        self.acquire()

                        try:
                            if record_date != self.current_date:
                                new_path = self.path_for_date(record_date)

                                if self.stream is not None:
                                    self.stream.close()
                                    self.stream = None

                                self.baseFilename = str(new_path)
                                self.mode = "a"
                                self.stream = self._open()
                                self.current_date = record_date

                                prune_logs(new_path)

                        finally:
                            self.release()

                    super().emit(record)

            file_handler = DailyFileHandler()
            log_path = Path(file_handler.baseFilename)

        file_handler.setLevel(file_level)
        file_handler.setFormatter(logging.Formatter(file_message_format, datefmt=date_format))
        root_logger.addHandler(file_handler)

        # Prune old logs after initializing the active file.
        prune_logs(log_path)

    return log_path


def define_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the script.")

    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes.")

    # parser.add_argument("input", type=Path, help="File to read.")
    # parser.add_argument("-o", "--output", type=Path, default=Path("output.txt"), help="File to write.")

    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("-v", "--verbose", action="store_true", help="Show debug messages in the console.")
    noise.add_argument("-q", "--quiet", action="store_true", help="Show only errors in the console.")

    parser.add_argument("--log-dir", type=Path, help="Override the default log folder.")

    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    """Parse arguments, set up logging, run main() and return the exit code."""
    args = define_args(argv)
    log_path = None
    try:
        log_path = setup_logging(
            log_mode="per_run",
            log_folder=Path(__file__).resolve().parent / "Logs" if args.log_dir is None else args.log_dir,
            max_log_files=10,
            console_level=logging.DEBUG if args.verbose else logging.ERROR if args.quiet else logging.INFO,
            console_message_format="%(asctime)s [%(levelname)s] %(message)s" if args.verbose else "%(message)s",
        )
        main(args)
        return 0

    except KeyboardInterrupt:
        print()
        logger.warning("Operation interrupted by user.")
        return 130

    except Exception as e:
        print()
        logger.exception("A fatal error has occurred: %s", e)
        if log_path:
            logger.error("Log file: %s", log_path)
        return 1


if __name__ == "__main__":
    exit_code = cli()
    # input("Press Enter to exit...")
    sys.exit(exit_code)
