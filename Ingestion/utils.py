import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import re
import hashlib

logger = logging.getLogger(__name__)

DIR_CONFIG = {
    "base": "output_data",
    "tables": "tables",
    "images": "images"
}

def setup_output_directories(document_id: str) -> dict[str, Path]:
    """
    Creates all necessary output directories based on DIR_CONFIG 
    and returns a dictionary of the resolved Path objects.
    """
    # Navigate from src up to LOGISTIC_AGENT root
    project_root = Path(__file__).resolve().parent.parent 
    run_dir = project_root / DIR_CONFIG["base"] / document_id
    
    # Map out the exact paths
    paths = {"run_dir": run_dir}
    
    for key, folder_name in DIR_CONFIG.items():
        if key != "base":
            paths[key] = run_dir / folder_name
            
    # Create them on the filesystem
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
        
    return paths

def sanitize_filename(value: str, default: str = "document") -> str:
    """Sanitizes an input string into an alphanumeric, snake_cased filename segment.
    
    Replaces non-alphanumeric character sequences with underscores and converts to lowercase.
    Falls back to `default` if the sanitized result is empty.
    """
    sanitized = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return sanitized or default


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def configure_logging(log_file: Path) -> None:

    """Configure shared handlers and format across all modules."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    handlers = [
        RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        ),
        logging.StreamHandler(sys.stderr),
    ]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(filename)s:%(lineno)d | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.captureWarnings(True)

def should_process_document(action, file_path):
    """
    Handles the document action returned from the database validation.

    Returns:
        True  -> Continue processing the document.
        False -> Skip the document.
    """
    
    if action == "SKIP":
        logger.info(
            f"Skipping {file_path.name}. "
            "Document already processed successfully."
        )
        return False

    action_messages = {
        "INSERT": f"New document detected: {file_path.name}",
        "UPDATE": f"Document content changed. Reprocessing: {file_path.name}",
        "RETRY": f"Retrying document: {file_path.name}",
    }

    message = action_messages.get(action)

    if message:
        logger.info(message)
        return True

    raise ValueError(f"Unknown document action: {action}")