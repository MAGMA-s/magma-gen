# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import logging
import logging.handlers
import os
import sys

class DefaultEntityFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "name"):
            record.name = "SYSTEM"
        return True


class ExactLoggerFilter(logging.Filter):
    """
    Keep only records emitted by the provided logger names.
    This is used to split the verbose debug stream into smaller focused files
    without changing the rest of the code flow.
    """

    def __init__(self, allowed_names: set[str]) -> None:
        super().__init__()
        self.allowed_names = allowed_names

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name in self.allowed_names


class PrefixLoggerFilter(logging.Filter):
    """
    Keep records whose logger name starts with one of the given prefixes.
    Useful for grouped domains like COACHING.*.
    """

    def __init__(self, prefixes: tuple[str, ...]) -> None:
        super().__init__()
        self.prefixes = prefixes

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith(self.prefixes)


class ConsoleWarningFilter(logging.Filter):
    """
    The terminal keeps a dedicated progress stream. This filter lets warnings
    and errors from the rest of the application through without duplicating the
    progress lines.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING and record.name != "PROGRESS"


def _reset_log_family(log_path: str, backup_count: int) -> None:
    """
    RotatingFileHandler silently forces append mode when maxBytes > 0, so we
    explicitly reset the base file and its rotated backups at the beginning of
    each generation to guarantee clean logs for the new run.
    """
    paths_to_remove = [log_path]
    paths_to_remove.extend(f"{log_path}.{idx}" for idx in range(1, backup_count + 1))

    for path in paths_to_remove:
        if os.path.exists(path):
            os.remove(path)

def setup_logging(
    log_file: str = "app.log",
    level: int = logging.DEBUG,
):
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(level)

    # Prevent duplicated logs if setup is called twice and make sure previous
    # file descriptors are closed so the new run really starts from clean logs.
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    log_dir = os.path.dirname(log_file) or "."
    progress_log_file = os.path.join(log_dir, "progress.log")
    coaching_log_file = os.path.join(log_dir, "coaching.log")
    _reset_log_family(log_file, backup_count=5)
    _reset_log_family(progress_log_file, backup_count=2)
    _reset_log_family(coaching_log_file, backup_count=2)

    # -------- File handler (everything) --------
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        mode="a",
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
    )
    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    file_handler.setLevel(logging.DEBUG)

    # -------- Focused files --------
    progress_file_handler = logging.handlers.RotatingFileHandler(
        progress_log_file,
        mode="a",
        maxBytes=5 * 1024 * 1024,
        backupCount=2,
    )
    progress_file_handler.setLevel(logging.INFO)
    progress_file_handler.setFormatter(file_formatter)
    progress_file_handler.addFilter(ExactLoggerFilter({"PROGRESS"}))

    coaching_file_handler = logging.handlers.RotatingFileHandler(
        coaching_log_file,
        mode="a",
        maxBytes=5 * 1024 * 1024,
        backupCount=2,
    )
    coaching_file_handler.setLevel(logging.INFO)
    coaching_file_handler.setFormatter(file_formatter)
    coaching_file_handler.addFilter(PrefixLoggerFilter(("COACHING",)))

    # -------- Console handlers --------
    progress_console_handler = logging.StreamHandler(sys.stdout)
    progress_console_handler.setLevel(logging.INFO)
    progress_console_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    )
    progress_console_handler.addFilter(ExactLoggerFilter({"PROGRESS"}))

    warning_console_handler = logging.StreamHandler(sys.stdout)
    warning_console_handler.setLevel(logging.WARNING)
    warning_console_handler.setFormatter(
        logging.Formatter("%(levelname)s | %(name)s | %(message)s")
    )
    warning_console_handler.addFilter(ConsoleWarningFilter())

    logger.addHandler(file_handler)
    logger.addHandler(progress_file_handler)
    logger.addHandler(coaching_file_handler)
    logger.addHandler(progress_console_handler)
    logger.addHandler(warning_console_handler)

    entity_filter = DefaultEntityFilter()

    file_handler.addFilter(entity_filter)
    progress_file_handler.addFilter(entity_filter)
    coaching_file_handler.addFilter(entity_filter)
    progress_console_handler.addFilter(entity_filter)
    warning_console_handler.addFilter(entity_filter)
