from contextlib import contextmanager
import os
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

LOG_ROOT = Path(__file__).resolve().parents[2] / "logs"


@contextmanager
def init_logger(name):
    log_dir = LOG_ROOT
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(f"{name}")
    logger.setLevel(logging.DEBUG)

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt=fmt)

    file_handler = TimedRotatingFileHandler(
        when="midnight", filename=log_dir / f"{name}.log"
    )
    file_handler.setFormatter(fmt=fmt)
    file_handler.setLevel(level=logging.DEBUG)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info("%s日志初始化", name)
    try:

        yield logger

    finally:

        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
