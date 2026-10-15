import base64
import io
import logging
import time
from pathlib import Path
from typing import Any, Callable

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel, PictureItem, TableItem
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Config


logger = logging.getLogger(__name__)

# Longest image side sent to the vision model (Anthropic downsizes
# anything larger than ~1568px anyway).
MAX_IMAGE_SIDE = 1568


# ============================================================
# GLOBAL DOCLING CONVERTER
# ============================================================

# DocumentConverter is expensive to initialize.
# Build it once and reuse it for every PDF.
_converter: DocumentConverter | None = None


# ============================================================
# DOCLING CONVERTER
# ============================================================

def get_converter(config: Config) -> DocumentConverter:
    """
    Return the shared Docling DocumentConverter instance.

    The converter is initialized only once and reused for
    subsequent PDF files.
    """

    global _converter

    if _converter is None:

        logger.info(
            "Loading Docling models (mode=%s)",
            config.pdf.table_mode,
        )

        # ====================================================
        # DO NOT CHANGE THIS CONFIGURATION
        # ====================================================

        options = PdfPipelineOptions()

        options.do_ocr = config.pdf.do_ocr

        options.do_table_structure = (
            config.pdf.do_table_structure
        )

        options.table_structure_options.mode = (
            config.pdf.table_mode
        )

        options.table_structure_options.do_cell_matching = (
            config.pdf.do_cell_matching
        )

        options.images_scale = (
            config.pdf.table_zoom
        )

        options.generate_picture_images = (
            config.pdf.generate_picture_images
        )

        options.generate_page_images = (
            config.pdf.generate_page_images
        )

        _converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=options
                )
            }
        )

    return _converter


# ============================================================
# TEXT LABELS TO EMBED
# ============================================================

TEXT_LABELS = {
    DocItemLabel.TITLE,
    DocItemLabel.SECTION_HEADER,
    DocItemLabel.PARAGRAPH,
    DocItemLabel.TEXT,
    DocItemLabel.LIST_ITEM,
    DocItemLabel.FOOTNOTE,
    DocItemLabel.REFERENCE,
    DocItemLabel.CODE,
    DocItemLabel.FORMULA,
}


# ============================================================
# TEXT PROCESSING
# ============================================================

def process_text(
    document,
    doc_filename: str,
    input_doc_path: Path,
    chunk_size: int ,
    chunk_overlap: int
) -> list[dict[str, Any]]:
    """
    Extract normal textual content from a Docling document,
    split the content into chunks and attach metadata.

    Tables and pictures are intentionally excluded because
    they are handled separately through the multimodal
    processing pipeline.

    Returns
    -------
    list[dict]
        Example:

        [
            {
                "embedding_text": "...",
                "metadata": {...}
            }
        ]
    """
    logger.info("Processing text content for document: %s",doc_filename)
    # --------------------------------------------------------
    # Validate chunk configuration
    # --------------------------------------------------------
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    # --------------------------------------------------------
    # Configure text splitter
    # --------------------------------------------------------
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    text_chunks: list[dict[str, Any]] = []
    chunk_counter = 0
    # --------------------------------------------------------
    # Process each page independently
    # --------------------------------------------------------
    page_numbers = sorted(document.pages.keys())

    for page_number in page_numbers:
        page_text = document.export_to_text(
            page_no=page_number,
            labels=TEXT_LABELS,
            traverse_pictures=False,
        )

        if not page_text:
            continue

        page_text = page_text.strip()
        # ----------------------------------------------------
        # Split page text
        # ----------------------------------------------------
        chunks = text_splitter.split_text(page_text)
        # ----------------------------------------------------
        # Build embedding records
        # ----------------------------------------------------
        for chunk_index, chunk_text in enumerate(chunks,start=1):
            chunk_text = chunk_text.strip()

            if not chunk_text:
                continue

            chunk_counter += 1

            metadata = {
                "type": "text",
                "chunk_id": chunk_counter,
                "page_number": page_number,
                "page_chunk_id": chunk_index,
                "source_document": str(input_doc_path),
                "document_name": doc_filename,
            }

            text_chunks.append(
                {
                    "embedding_text": chunk_text,
                    "metadata": metadata,
                }
            )

    logger.info("Created %s text chunks from document %s",len(text_chunks),doc_filename)

    return text_chunks


# ============================================================
# IMAGE ENCODING
# ============================================================

def image_to_base64(image) -> str:
    """
    Convert a PIL image into a raw base64 PNG string.

    Anthropic's image block takes the bare base64 payload plus a
    separate media_type (not a "data:image/png;base64," URL).

    Images whose longest side exceeds MAX_IMAGE_SIDE are downscaled:
    the API resizes them anyway, and Docling renders at a high zoom
    (table_zoom) so the raw PNG can be needlessly large to upload.
    """

    if max(image.size) > MAX_IMAGE_SIDE:
        image = image.copy()
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))

    buffer = io.BytesIO()

    image.save(buffer,format="PNG")

    return base64.standard_b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ============================================================
# MULTIMODAL PROMPTS
# ============================================================

def get_visual_summary_prompt(
    content_type: str,
    caption: str | None,
) -> str:
    """
    Return the appropriate retrieval-oriented prompt for
    either a table or picture.
    """

    caption_text = (
        caption.strip()
        if caption
        else "No caption available."
    )

    # ========================================================
    # TABLE
    # ========================================================

    if content_type == "table":

        return f"""
You are analysing a table extracted from a PDF document.

You are provided with:

1. The actual table image
2. The caption associated with the table

Table caption:
{caption_text}

Analyse the IMAGE itself. Do not rely only on the caption.

Generate a retrieval-oriented textual representation of the table.

Your summary should:

- Explain what the table represents.
- Identify the important columns and row categories.
- Preserve important entity names.
- Preserve important numbers and values.
- Preserve percentages, dates, units and ranges.
- Describe meaningful relationships between rows and columns.
- Mention important comparisons and trends.
- Preserve terminology that may later appear in a user query.
- Include information that would help retrieve this table using
  semantic search.

Do NOT:
- invent information,
- guess unreadable values,
- reproduce meaningless formatting,
- simply repeat the caption.

This output will be converted into embeddings and used for
semantic retrieval in a RAG system.

Return ONLY the retrieval-oriented table summary.
""".strip()

    # ========================================================
    # PICTURE / FIGURE
    # ========================================================

    if content_type == "picture":

        return f"""
You are analysing a figure or picture extracted from a PDF document.

You are provided with:

1. The actual image
2. The caption associated with the image

Figure caption:
{caption_text}

Analyse the IMAGE itself. Do not rely only on the caption.

Generate a retrieval-oriented description of the image.

Describe:

- What the image represents.
- Important objects or components.
- People, systems, processes or entities shown.
- Relationships between components.
- Arrows, flows and connections if this is a diagram.
- Important labels.
- Important readable text.
- Important dates, numbers or values.
- Important visual structure.
- Important concepts represented by the image.

If the image is:
- a diagram, explain the flow and relationships,
- a chart, explain the important trends and axes,
- an architecture diagram, explain components and interactions,
- a screenshot, explain the interface and relevant visible information,
- a photograph, explain the important objects and context.

Preserve terminology that a user may later use when searching
for this content.

Do NOT:
- invent information,
- guess unreadable text,
- describe irrelevant visual decoration,
- simply repeat the caption.

This output will be converted into embeddings and used for
semantic retrieval in a RAG system.

Return ONLY the retrieval-oriented image summary.
""".strip()

    raise ValueError(
        f"Unsupported content type: {content_type}"
    )


# ============================================================
# COMMON MULTIMODAL LLM FUNCTION
# ============================================================

def generate_visual_summary(
    image,
    caption: str | None,
    content_type: str,
    llm_client,
    vision_model: str,
) -> str:
    """
    Generate a retrieval-oriented semantic summary.

    Used for:
        - Tables
        - Pictures
        - Figures

    Sends:
        - Actual image bytes
        - Caption
        - Retrieval-oriented prompt

    Returns:
        Text suitable for embedding.
    """

    # --------------------------------------------------------
    # Convert actual image bytes to data URL
    # --------------------------------------------------------

    image_b64 = image_to_base64(
        image
    )

    # --------------------------------------------------------
    # Generate content-specific prompt
    # --------------------------------------------------------

    prompt = get_visual_summary_prompt(
        content_type=content_type,
        caption=caption,
    )

    # --------------------------------------------------------
    # Call multimodal model
    # --------------------------------------------------------

    try:

        response = llm_client.messages.create(
            model=vision_model,
            max_tokens=2048,
            # Summarisation doesn't need deep reasoning; keep Haiku cheap/fast.
            output_config={"effort": "low"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        # Image first, then the instructions.
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
        )

        if response.stop_reason == "refusal":
            raise ValueError(
                "Vision model refused to summarise the image."
            )

        if response.stop_reason == "max_tokens":
            logger.warning(
                "%s summary was truncated at max_tokens",
                content_type,
            )

        # response.content is a list of blocks (text, thinking, ...);
        # join the text blocks rather than assuming content[0].
        summary = "".join(
            block.text
            for block in response.content
            if block.type == "text"
        ).strip()

        if not summary:
            raise ValueError(
                "Vision model returned an empty summary."
            )

        return summary

    except Exception:

        logger.exception(
            "Failed to generate %s summary",
            content_type,
        )

        raise


# ============================================================
# COMMON VISUAL PROCESSOR
# ============================================================

def process_visual_item(
    item,
    item_counter: int,
    document,
    output_dir: Path,
    doc_filename: str,
    input_doc_path: Path,
    content_type: str,
    llm_client,
    vision_model: str,
) -> dict[str, Any] | None:
    """
    Common processing logic for visual content.

    Supported:
        - Tables
        - Pictures

    Workflow:
        1. Extract caption.
        2. Extract page number.
        3. Extract actual PIL image.
        4. Save original image.
        5. Send image bytes + caption to multimodal LLM.
        6. Generate semantic summary.
        7. Construct embedding text.
        8. Construct metadata.
    """

    logger.info(
        "Processing %s %s",
        content_type,
        item_counter,
    )

    # --------------------------------------------------------
    # Caption
    # --------------------------------------------------------

    caption = item.caption_text(
        doc=document
    )

    if caption:
        caption = caption.strip()

    # --------------------------------------------------------
    # Page number
    # --------------------------------------------------------

    page_number = (
        item.prov[0].page_no
        if item.prov
        else None
    )

    # --------------------------------------------------------
    # Extract actual image from Docling
    # --------------------------------------------------------

    image = item.get_image(
        document
    )

    if image is None:

        logger.warning(
            "Could not generate image for %s %s; "
            "item will be skipped",
            content_type,
            item_counter,
        )

        return None

    # --------------------------------------------------------
    # Ensure output directory exists
    # --------------------------------------------------------

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save extracted image
    # --------------------------------------------------------

    image_path = (
        output_dir
        / f"{doc_filename}-{content_type}-{item_counter}.png"
    )

    image.save(
        image_path,
        format="PNG",
    )

    logger.info(
        "%s %s saved to %s",
        content_type.capitalize(),
        item_counter,
        image_path,
    )

    # --------------------------------------------------------
    # Image + caption -> multimodal model
    # --------------------------------------------------------

    summary = generate_visual_summary(
        image=image,
        caption=caption,
        content_type=content_type,
        llm_client=llm_client,
        vision_model=vision_model,
    )

    # --------------------------------------------------------
    # Construct embedding text
    # --------------------------------------------------------

    if content_type == "table":

        embedding_text = f"""
Table caption:
{caption or "No caption available"}

Table semantic summary:
{summary}
""".strip()

    else:

        embedding_text = f"""
Figure caption:
{caption or "No caption available"}

Figure semantic summary:
{summary}
""".strip()

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "type": content_type,
        f"{content_type}_id": item_counter,
        "page_number": page_number,
        "caption": caption,
        "image_path": str(
            image_path.resolve()
        ),
        "source_document": str(
            input_doc_path
        ),
        "document_name": doc_filename,
    }

    # --------------------------------------------------------
    # Common result structure
    # --------------------------------------------------------

    return {
        "embedding_text": embedding_text,
        "summary": summary,
        "metadata": metadata,
    }


# ============================================================
# TABLE PROCESSOR
# ============================================================

def process_table(
    table,
    table_counter: int,
    document,
    output_dir: Path,
    doc_filename: str,
    input_doc_path: Path,
    llm_client,
    vision_model: str,
) -> dict[str, Any] | None:
    """
    Process a Docling table using the common multimodal
    processing pipeline.
    """

    return process_visual_item(
        item=table,
        item_counter=table_counter,
        document=document,
        output_dir=output_dir,
        doc_filename=doc_filename,
        input_doc_path=input_doc_path,
        content_type="table",
        llm_client=llm_client,
        vision_model=vision_model,
    )


# ============================================================
# PICTURE PROCESSOR
# ============================================================

def process_picture(
    picture,
    picture_counter: int,
    document,
    output_dir: Path,
    doc_filename: str,
    input_doc_path: Path,
    llm_client,
    vision_model: str,
) -> dict[str, Any] | None:
    """
    Process a Docling picture using the common multimodal
    processing pipeline.
    """

    return process_visual_item(
        item=picture,
        item_counter=picture_counter,
        document=document,
        output_dir=output_dir,
        doc_filename=doc_filename,
        input_doc_path=input_doc_path,
        content_type="picture",
        llm_client=llm_client,
        vision_model=vision_model,
    )


# ============================================================
# EMBEDDING + STORAGE
# ============================================================

def embed_and_store(
    processed_item: dict[str, Any],
    embedding_model,
    store_embedding: Callable[..., Any],
) -> None:
    """
    Generate an embedding for a processed document item
    and store the embedding together with its text and metadata.

     for embedding:
        - Text chunks
        - Tables
        - Pictures
    """

    embedding_text = processed_item.get("embedding_text", "").strip()
    metadata = processed_item.get("metadata")
    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------
    if not embedding_text:
        raise ValueError("Processed item has empty embedding_text")

    if not isinstance(metadata, dict):
        raise ValueError("Processed item is missing valid metadata")

    # --------------------------------------------------------
    # Generate embedding
    # --------------------------------------------------------
    embedding = embedding_model.embed_query(embedding_text)
    # --------------------------------------------------------
    # Persist embedding
    # --------------------------------------------------------
    store_embedding(embedding=embedding,
        text=embedding_text,
        metadata=metadata,
    )


# ============================================================
# PDF PROCESSING ORCHESTRATOR
# ============================================================

def process_pdf(
    input_doc_path: Path,
    output_dir: Path,
    config: Config,
    llm_client,
    vision_model: str,
    embedding_model,
    store_embedding: Callable[..., Any],
) -> dict[str, Any]:
    """
    Process and ingest a complete PDF document.

    Pipeline
    --------
    1. Validate the input PDF.
    2. Get/reuse the shared Docling converter.
    3. Convert the PDF once.
    4. Extract and chunk normal text.
    5. Extract tables.
    6. Extract pictures.
    7. Generate semantic summaries for visual content.
    8. Generate embeddings for all processed content.
    9. Store embedding + text + metadata.
    10. Return processing statistics.

    Parameters
    ----------
    input_doc_path:
        Path to the source PDF.

    output_dir:
        Directory where extracted table/picture images are saved.

    config:
        Application configuration containing Docling settings.

    llm_client:
        Shared anthropic.Anthropic client created once in main.py.

    vision_model:
        Anthropic model ID used for table/picture summarisation
        (e.g. "claude-haiku-5-5").

    embedding_model:
        Model exposing embed_query(text).

    store_embedding:
        Callable that stores:
            embedding
            text
            metadata

    chunk_size:
        Maximum text chunk size.

    chunk_overlap:
        Text overlap between adjacent chunks.

    Returns
    -------
    dict
        Processing statistics.
    """

    # ========================================================
    # 1. NORMALIZE PATHS
    # ========================================================
    input_doc_path = (Path(input_doc_path).expanduser().resolve())
    output_dir = (Path(output_dir).expanduser().resolve())

    # ========================================================
    # 2. VALIDATE INPUT
    # ========================================================
    if not input_doc_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {input_doc_path}")

    if not input_doc_path.is_file():
        raise ValueError(f"Input path is not a file: {input_doc_path}")

    if input_doc_path.suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported file type: {input_doc_path.suffix}. Expected .pdf")

    output_dir.mkdir(parents=True,exist_ok=True)

    logger.info("Starting PDF processing: %s", input_doc_path)

    overall_start_time = time.perf_counter()

    # ========================================================
    # 3. GET SHARED DOCLING CONVERTER
    # ========================================================
    pdf_converter = get_converter(config)
    logger.info("Using shared Docling converter for PDF processing")
    # ========================================================
    # 4. CONVERT PDF TO DOCLING DOCUMENT
    # =======================================================
    conversion_start_time = time.perf_counter()

    try:
        conversion_result = pdf_converter.convert(input_doc_path)
    except Exception:
        logger.exception("Docling conversion failed for %s",input_doc_path)
        raise

    conversion_elapsed = (time.perf_counter()- conversion_start_time)
    document = conversion_result.document
    doc_filename = input_doc_path.stem
    logger.info("PDF converted successfully in %.2f seconds: %s",conversion_elapsed,input_doc_path.name,)

    # --------------------------------------------------------
    # Log Docling conversion warnings/errors if available
    # --------------------------------------------------------
    conversion_errors = getattr(conversion_result,"errors",None)

    if conversion_errors:
        logger.warning("Docling reported %s conversion issue(s) for %s",len(conversion_errors),
            input_doc_path.name,
        )
    # ========================================================
    # 5. COLLECT ALL CONTENT THAT NEEDS EMBEDDINGS
    # ========================================================
    processed_documents: list[dict[str, Any]] = []
    # ========================================================
    # 6. PROCESS TEXT
    # ========================================================
    chunk_size = config.text.chunk_size
    chunk_overlap = config.text.chunk_overlap
    
    text_results = process_text(
        document=document,
        doc_filename=doc_filename,
        input_doc_path=input_doc_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    processed_documents.extend(text_results)

    # ========================================================
    # 7. PROCESS TABLES + PICTURES
    # ========================================================

    table_counter = 0
    picture_counter = 0
    skipped_visuals = 0

    for element, _level in document.iterate_items():

        result: dict[str, Any] | None
        # ----------------------------------------------------
        # TABLE
        # ----------------------------------------------------
        if isinstance(element,TableItem):
            table_counter += 1

            result = process_table(
                table=element,
                table_counter=table_counter,
                document=document,
                output_dir=output_dir,
                doc_filename=doc_filename,
                input_doc_path=input_doc_path,
                llm_client=llm_client,
                vision_model=vision_model,
            )

        # ----------------------------------------------------
        # PICTURE
        # ----------------------------------------------------
        elif isinstance(element,PictureItem):
            picture_counter += 1

            result = process_picture(
                picture=element,
                picture_counter=picture_counter,
                document=document,
                output_dir=output_dir,
                doc_filename=doc_filename,
                input_doc_path=input_doc_path,
                llm_client=llm_client,
                vision_model=vision_model,
            )

        # ----------------------------------------------------
        # Other document element
        # ----------------------------------------------------
        else:
            continue

        # ----------------------------------------------------
        # Skip visuals for which Docling could not return image
        # ----------------------------------------------------
        if result is None:
            skipped_visuals += 1
            continue

        processed_documents.append(
            result
        )

    # ========================================================
    # 8. GENERATE + STORE EMBEDDINGS
    # ========================================================
    stored_embeddings = 0
    logger.info("Generating/storing embeddings for %s processed items", len(processed_documents))

    for processed_item in processed_documents:

        try:
            embed_and_store(
                processed_item=processed_item,
                embedding_model=embedding_model,
                store_embedding=store_embedding,
            )

            stored_embeddings += 1

        except Exception:

            metadata = processed_item.get(
                "metadata",
                {},
            )

            logger.exception(
                "Failed to embed/store item "
                "type=%s page=%s document=%s",
                metadata.get("type"),
                metadata.get("page_number"),
                doc_filename,
            )
            raise

    # ========================================================
    # 9. PROCESSING STATISTICS
    # ========================================================

    total_elapsed = time.perf_counter()- overall_start_time
    
    stats = {
        "document_name": doc_filename,
        "source_document": str(input_doc_path),
        "text_chunks": len(text_results),
        "tables_found": table_counter,
        "pictures_found": picture_counter,
        "visuals_skipped": skipped_visuals,
        "processed_items": len(processed_documents),
        "stored_embeddings": stored_embeddings,
        "conversion_seconds": round(conversion_elapsed,2),
        "total_seconds": round(total_elapsed,2),
    }

    # ========================================================
    # 10. FINAL LOGGING
    # ========================================================

    logger.info(
        "Completed PDF processing: %s | "
        "text=%s tables=%s pictures=%s "
        "stored=%s skipped_visuals=%s "
        "total=%.2fs",
        input_doc_path.name,
        stats["text_chunks"],
        stats["tables_found"],
        stats["pictures_found"],
        stats["stored_embeddings"],
        stats["visuals_skipped"],
        total_elapsed,
    )

    return stats