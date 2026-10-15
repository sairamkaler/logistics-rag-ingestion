from dataclasses import dataclass, field
from docling.datamodel.pipeline_options import TableFormerMode
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class PDFConfig:
    table_zoom: float = 3.0
    table_bbox_padding: float = 4.0
    image_bbox_padding: float = 6.0
    min_image_side: float = 24.0   
    table_mode: TableFormerMode = TableFormerMode.ACCURATE
    do_cell_matching: bool = True
    do_table_structure: bool = True
    do_ocr: bool = False
    include_caption: bool = True
    generate_picture_images = True
    # Needed so TableItem.get_image() can crop tables from page images.
    generate_page_images: bool = True

@dataclass
class QdrantConfig:
    url: str= os.getenv("QDRANT_URL")
    api_key: str | None = os.getenv("QDRANT_API_KEY")
    collection_name: str = os.getenv("QDRANT_COLLECTION_NAME")
    vector_size: int = int(os.getenv("QDRANT_VECTOR_SIZE", "1024"))
    timeout: int = 60
    prefer_grpc: bool = False
    # Sparse (BM25) vector stored next to the dense one.
    sparse_vector_name: str = "bm25"
    bm25_model: str = os.getenv("BM25_MODEL", "Qdrant/bm25")

@dataclass(frozen=True)
class TextConfig:
    max_tokens: int = 500
    # Local model, 1024 dims, 8192-token context. Must match
    # QDRANT_VECTOR_SIZE in .env. Override via EMBEDDING_MODEL.
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    chunk_size: int = 1200
    chunk_overlap: int = 200

@dataclass(frozen=True)
class DirectoryConfig:
    input_dir: str = os.getenv("INPUT_DIR", "data/documents")
    output_dir: str = os.getenv("OUTPUT_DIR", "output_data")
    log_dir: str = os.getenv("LOG_DIR", "logs")
    log_filename: str = os.getenv("ING_LOG_FILENAME", "ingestion.log")


@dataclass(frozen=True)
class Config:
    pdf: PDFConfig = field(default_factory=PDFConfig)
    text: TextConfig = field(default_factory=TextConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
