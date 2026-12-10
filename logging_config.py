import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
def setup_logging():

    # Create logs directory in project root
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)

    log_file = log_dir / "rag_pipeline.log"

    log_format = (
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    formatter = logging.Formatter(log_format)

    # File handler
    file_handler = RotatingFileHandler(
        "logs/rag_pipeline.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    # Suppress noisy third-party library logs

    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("pdfminer").setLevel(logging.WARNING)



    # Avoid duplicate handlers
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
