import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging():
    # Create logs directory
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_format = (
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )
    formatter = logging.Formatter(log_format)

    # Main RAG pipeline log
    file_handler = RotatingFileHandler(
        log_dir / "rag_pipeline.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # FastAPI log
    fastapi_file_handler = RotatingFileHandler(
        log_dir / "fastapi_log.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fastapi_file_handler.setLevel(logging.INFO)
    fastapi_file_handler.setFormatter(formatter)

    # Console output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Root logger: keep application INFO and above
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid adding duplicate handlers if setup_logging() is called again
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(fastapi_file_handler)
    root_logger.addHandler(console_handler)

    # Suppress verbose third-party library logs
    noisy_loggers = [
        "urllib3",
        "urllib3.connectionpool",
        "requests",
        "httpx",
        "httpcore",
        "huggingface_hub",
        "transformers",
        "sentence_transformers",
        "docling",
        "docling_core",
        "docling_ibm_models",
        "docling_parse",
        "PIL",
        "PIL.PngImagePlugin",
        "pdfminer",
        "opentelemetry",
        "phoenix",
        "openinference",
        "alembic.runtime.plugins"
    ]

    for logger_name in noisy_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    return root_logger