import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from app.config import BASE_DIR

LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"


def get_logger(name: str = "app") -> logging.Logger:
    """
    Returns a file-only UTF-8 logger that writes to logs/app.log
    and never emits output to the terminal.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def log_agent_step(
    logs: List[Dict[str, Any]],
    doc_id: str,
    agent_name: str,
    status: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Appends an agent trace entry to state logs AND immediately writes it
    to logs/app.log so step-by-step progress appears in real time.
    """
    entry: Dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agent_name": agent_name,
        "status": status,
        "message": message,
    }
    if data is not None:
        entry["data"] = data
    logs.append(entry)

    level = logging.INFO
    if status == "WARNING":
        level = logging.WARNING
    elif status == "ERROR":
        level = logging.ERROR

    get_logger("app.pipeline").log(
        level, "[Pipeline][%s][%s] %s | %s", doc_id, agent_name, status, message
    )
