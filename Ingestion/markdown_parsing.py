import logging
import re
import time
from pathlib import Path
from typing import Any, Callable

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import Config
from file_parsing import embed_and_store


logger = logging.getLogger(__name__)


# "Document ID: CON-06 | Version: 1 | Status: active"
_META_LINE = re.compile(
    r"^Document ID:\s*(?P<doc_code>[^|]+?)\s*\|\s*"
    r"Version:\s*(?P<version>[^|]+?)\s*\|\s*"
    r"Status:\s*(?P<status>.+?)\s*$",
    re.MULTILINE,
)

_HEADERS = [
    ("#", "title"),
    ("##", "section"),
    ("###", "subsection"),
]


def process_markdown(
    input_doc_path: Path,
    config: Config,
    embedding_model,
    store_embedding: Callable[..., Any],
) -> dict[str, Any]:
    """
    Chunk a markdown document by its headings, embed each chunk and store it.

    Each section becomes one chunk (sections longer than
    config.text.chunk_size are split further). The document title and
    section name are prepended to the embedded text so a chunk such as
    "Payment terms are net 45 days" still says which document it is from.
    """

    input_doc_path = Path(input_doc_path).expanduser().resolve()

    if input_doc_path.suffix.lower() != ".md":
        raise ValueError(f"Expected a .md file, got: {input_doc_path.name}")

    start = time.perf_counter()
    doc_filename = input_doc_path.stem

    raw_text = input_doc_path.read_text(encoding="utf-8")

    # --------------------------------------------------------
    # Pull "Document ID | Version | Status" out of the body and
    # keep it as metadata instead of embedding it.
    # --------------------------------------------------------

    doc_meta: dict[str, str] = {}

    match = _META_LINE.search(raw_text)

    if match:
        doc_meta = {
            "doc_code": match["doc_code"],
            "version": match["version"],
            "status": match["status"],
        }
        raw_text = _META_LINE.sub("", raw_text, count=1)

    # --------------------------------------------------------
    # Split by headings, then size-limit oversized sections
    # --------------------------------------------------------

    sections = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS,
        strip_headers=True,
    ).split_text(raw_text)

    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.text.chunk_size,
        chunk_overlap=config.text.chunk_overlap,
    )

    items: list[dict[str, Any]] = []
    chunk_counter = 0

    for section in sections:

        title = section.metadata.get("title", doc_filename)
        heading = " > ".join(
            section.metadata[key]
            for key in ("section", "subsection")
            if key in section.metadata
        )

        for piece in size_splitter.split_text(section.page_content):

            piece = piece.strip()

            if not piece:
                continue

            chunk_counter += 1

            context = f"{title} ({doc_meta['doc_code']})" if doc_meta else title

            if heading:
                context = f"{context} - {heading}"

            items.append(
                {
                    "embedding_text": f"{context}\n\n{piece}",
                    "metadata": {
                        "type": "text",
                        "chunk_id": chunk_counter,
                        "title": title,
                        "section": heading or None,
                        # Markdown has no pages; kept so every point
                        # shares the same payload schema as PDF chunks.
                        "page_number": None,
                        "source_document": str(input_doc_path),
                        "document_name": doc_filename,
                        **doc_meta,
                    },
                }
            )

    if not items:
        raise ValueError(f"No content extracted from {input_doc_path.name}")

    # --------------------------------------------------------
    # Embed + store (any failure propagates, like process_pdf)
    # --------------------------------------------------------

    for item in items:
        embed_and_store(
            processed_item=item,
            embedding_model=embedding_model,
            store_embedding=store_embedding,
        )

    stats = {
        "document_name": doc_filename,
        "source_document": str(input_doc_path),
        "text_chunks": len(items),
        "stored_embeddings": len(items),
        "total_seconds": round(time.perf_counter() - start, 2),
    }

    logger.info(
        "Completed markdown processing: %s | chunks=%s total=%.2fs",
        input_doc_path.name,
        stats["text_chunks"],
        stats["total_seconds"],
    )

    return stats
