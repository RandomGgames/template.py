"""
{Summary of what the script does}

{How to use the script}
"""

from datetime import date, datetime, timedelta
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

    # if hasattr(args, "input") and not args.input.is_file():
    #     raise FileNotFoundError(f"Input file not found: {args.input}")

    logger.debug("Code goes here")


def define_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the script.")

    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes.")

    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("-v", "--verbose", action="store_true", help="Show debug messages in the console.")
    noise.add_argument("-q", "--quiet", action="store_true", help="Show only errors in the console.")

    parser.add_argument("--log-dir", type=Path, help="Override the default log folder.")

    # parser.add_argument("input", type=Path, help="File to read.")
    # parser.add_argument("-o", "--output", type=Path, default=Path("output.txt"), help="File to write.")

    return parser.parse_args(argv)


def setup_logging(
    date_format: str = "%Y-%m-%dT%H:%M:%S",
    enable_console_logging: bool = True,
    console_level: int = logging.INFO,
    console_message_format: str = "%(message)s",
    enable_file_logging: bool = True,
    file_level: int = logging.DEBUG,
    file_message_format: str = "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
    log_mode: Literal["per_run", "per_day"] = "per_run",
    log_folder: str | Path = Path(r"C:\ProgramData\RandomGgames") / SCRIPT_NAME / "Logs",
    max_log_files: int | None = None,
    max_log_age: timedelta | None = None,
) -> Path | None:
    """
    Configure console and optional file logging for this script.

    Existing root logger handlers are closed and replaced.

    Console logging:
    - Can be independently enabled or disabled.
    - Writes to sys.stdout.

    File logging:
    - Can be independently enabled or disabled.
    - per_run: Creates a new timestamped log file for each execution.
    - per_day: Appends to a date-specific log file, automatically switching
      files when a log message is emitted on a new calendar day.

    Existing logs for this script are pruned according to max_log_files
    and max_log_age, measured from modification time. The active log file
    is never pruned.

    Args:
        date_format: Date format used in log timestamps.

        enable_console_logging: Whether console logging is enabled.
        console_level: Minimum severity level written to the console.
        console_message_format: Logging format string for console messages.

        enable_file_logging: Whether file logging is enabled.
        file_level: Minimum severity level written to the log file.
        file_message_format: Logging format string for file messages.
        log_mode: File logging strategy. Either "per_run" or "per_day".
        log_folder: Directory for log files. Relative paths are resolved
            from the current working directory.

        max_log_files: Maximum number of this script's log files to keep.
            None disables count-based pruning.
        max_log_age: Remove this script's logs older than this duration.
            None disables age-based pruning.

    Returns:
        The initial log file path, or None when file logging is disabled.
        In per_day mode, the active file path changes when the date changes.

    Raises:
        TypeError: If configuration types are invalid.
        ValueError: If configuration values are invalid.
        OSError: If the log directory or log file cannot be created.
    """

    if not isinstance(enable_console_logging, bool):
        raise TypeError("enable_console_logging must be a boolean.")
    if not isinstance(enable_file_logging, bool):
        raise TypeError("enable_file_logging must be a boolean.")
    if not isinstance(log_mode, str):
        raise TypeError("log_mode must be a string.")
    if log_mode not in ("per_run", "per_day"):
        raise ValueError("log_mode must be 'per_run' or 'per_day'.")
    if max_log_files is not None:
        if isinstance(max_log_files, bool) or not isinstance(max_log_files, int):
            raise TypeError("max_log_files must be an integer or None.")
        if max_log_files < 1:
            raise ValueError("max_log_files must be at least 1 or None.")
    if max_log_age is not None:
        if not isinstance(max_log_age, timedelta):
            raise TypeError("max_log_age must be a timedelta or None.")
        if max_log_age < timedelta(0):
            raise ValueError("max_log_age must be non-negative or None.")
    if isinstance(console_level, bool) or not isinstance(console_level, int):
        raise TypeError("console_level must be an integer.")
    if isinstance(file_level, bool) or not isinstance(file_level, int):
        raise TypeError("file_level must be an integer.")
    if enable_file_logging:
        if log_folder is None:
            raise ValueError("log_folder cannot be None when file logging is enabled.")
        if not isinstance(log_folder, (str, Path)):
            raise TypeError("log_folder must be a string or Path.")
    if not isinstance(date_format, str):
        raise TypeError("date_format must be a string.")
    if not isinstance(console_message_format, str):
        raise TypeError("console_message_format must be a string.")
    if not isinstance(file_message_format, str):
        raise TypeError("file_message_format must be a string.")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            root_logger.exception("Failed to close existing logging handler.")
    if enable_console_logging:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)
        console_handler.setFormatter(logging.Formatter(console_message_format, datefmt=date_format))
        root_logger.addHandler(console_handler)
    if not enable_file_logging:
        if not enable_console_logging:
            # Prevent silently accepting logging calls without handlers.
            root_logger.addHandler(logging.NullHandler())
        return None
    try:
        script_stem = SCRIPT_NAME
        log_dir = Path(log_folder).expanduser().resolve()
        log_dir.mkdir(parents=True, exist_ok=True)

        def prune_logs(active_path: Path) -> None:
            """Remove old log files belonging to this script."""
            if max_log_files is None and max_log_age is None:
                return
            script_suffix = f"_{script_stem}"
            script_logs = [
                path for path in log_dir.glob("*.log")
                if path.name == f"{script_stem}.log"
                or path.stem.endswith(script_suffix)
            ]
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
                    except FileNotFoundError:
                        script_logs.remove(old_log)
                    except OSError:
                        root_logger.exception("Failed to remove expired log: %s", old_log)
            # Count-based pruning
            if max_log_files is not None:
                log_times = []
                for path in script_logs:
                    try:
                        log_times.append((path, path.stat().st_mtime))
                    except FileNotFoundError:
                        continue
                    except OSError:
                        root_logger.exception("Failed to inspect log file: %s", path)
                log_times.sort(key=lambda item: item[1])
                while len(log_times) > max_log_files:
                    oldest = next((item for item in log_times if item[0] != active_path), None)
                    if oldest is None:
                        break
                    oldest_path = oldest[0]
                    try:
                        oldest_path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError:
                        root_logger.exception("Failed to remove old log: %s", oldest_path)
                        break
                    log_times.remove(oldest)
        if log_mode == "per_run":
            # Microseconds prevent runs started in the same second
            # from overwriting each other's logs.
            timestamp = datetime.now().strftime("%Y%m%dT%H%M%S.%f")
            log_path = log_dir / f"{timestamp}_{script_stem}.log"
            file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        else:  # per_day
            class DailyFileHandler(logging.FileHandler):
                """Switch log files when the local calendar date changes."""

                def __init__(self) -> None:
                    self.current_date = datetime.now().date()
                    initial_path = self.path_for_date(self.current_date)
                    super().__init__(initial_path, mode="a", encoding="utf-8")

                @staticmethod
                def path_for_date(log_date: date) -> Path:
                    return log_dir / (f"{log_date.strftime('%Y%m%d')}_{script_stem}.log")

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
        if log_path is not None:
            print(f"Log file path: \"{log_path.as_posix()}\"")
        file_handler.setLevel(file_level)
        file_handler.setFormatter(logging.Formatter(file_message_format, datefmt=date_format))
        root_logger.addHandler(file_handler)
        prune_logs(log_path)
        return log_path
    except Exception:
        root_logger.exception("Failed to initialize file logging.")
        raise


def cli(argv: list[str] | None = None) -> int:
    """Parse arguments, set up logging, run main() and return the exit code."""
    args = define_args(argv)
    log_path = None
    try:
        # log_path = setup_logging(
        #     enable_console_logging=True,
        #     console_level=logging.DEBUG if args.verbose else logging.ERROR if args.quiet else logging.INFO,
        #     console_message_format="%(asctime)s [%(levelname)s] %(message)s" if args.verbose else "%(message)s",
        #     enable_file_logging=True,
        #     file_level=logging.DEBUG,
        #     log_mode="per_run",
        #     log_folder=Path(r"C:\ProgramData\RandomGgames") / SCRIPT_NAME / "Logs" if args.log_dir is None else args.log_dir,
        #     max_log_files=128,
        #     max_log_age=timedelta(days=366),
        # )
        log_path = setup_logging(
            date_format="%Y-%m-%dT%H:%M:%S",
            enable_console_logging=True,
            console_level=logging.DEBUG,
            console_message_format="%(asctime)s [%(levelname)s] %(message)s",
            enable_file_logging=True,
            file_level=logging.DEBUG,
            log_mode="per_run",
            log_folder=Path(__file__).resolve().parent / "Logs" if args.log_dir is None else args.log_dir,
            max_log_files=5,
        )
        noisy_loggers = [
            "asyncio",
            "boto3",
            "botocore",
            "httpcore",
            "httpx",
            "matplotlib",
            "paramiko",
            "PIL",
            "requests",
            "selenium",
            "sqlalchemy",
            "urllib3",
        ]
        for name in noisy_loggers:
            logging.getLogger(name).setLevel(logging.WARNING)
        main(args)
        return 0

    except KeyboardInterrupt:
        print()
        logger.warning("Operation interrupted by user.")
        return 130

    except Exception:
        print()
        logger.exception("A fatal error has occurred.")
        if log_path:
            logger.error("Log file: %s", log_path)
        return 1


if __name__ == "__main__":
    exit_code = cli()
    # input("Press Enter to exit...")
    sys.exit(exit_code)
