# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

import logging
import logging.handlers
import sys

class DefaultEntityFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "name"):
            record.name = "SYSTEM"
        return True

def setup_logging(
    log_file: str = "app.log",
    level: int = logging.DEBUG,
):
    logger = logging.getLogger()
    logger.setLevel(level)

    # Prevent duplicated logs if setup is called twice
    logger.handlers.clear()

    # -------- File handler (everything) --------
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        mode= "w+",
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
    )
    file_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    file_handler.setLevel(logging.DEBUG)

    # -------- Console handler (warnings) --------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_formatter = logging.Formatter(
        "%(levelname)s | %(name)s | %(message)s"
    )
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    entity_filter = DefaultEntityFilter()

    file_handler.addFilter(entity_filter)
    console_handler.addFilter(entity_filter)
