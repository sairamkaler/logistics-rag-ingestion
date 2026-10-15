from pathlib import Path
import logging

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".md": "markdown"
}

def get_documents(directory_path: str) -> list[dict]:
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    documents = []
    for file_path in directory.iterdir():
        if not file_path.is_file():
            continue
        extension = file_path.suffix.lower()
        document_type = SUPPORTED_EXTENSIONS.get(extension)

        if document_type is None:
            logger.warning("Unsupported document skipped: %s (%s)",file_path.name,
                           extension or "NO_EXTENSION"
            )
            continue

        documents.append(
            {
                "file_name": file_path.name,
                "file_path": file_path,
                "extension": extension,
                "document_type": document_type
            }
        )
        logger.info("Document accepted: %s [%s]",file_path.name,document_type)
    return documents