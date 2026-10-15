from pathlib import Path
import time
import os
import logging
import anthropic
from config import Config, DirectoryConfig
from embeddings import LocalEmbeddingModel
from file_parsing import process_pdf
from markdown_parsing import process_markdown
from document_loader import get_documents
from database import PostgresDB
from dotenv import load_dotenv
from utils import *
from qdrant_vector_store import QdrantVectorStore

load_dotenv()
#################################################################
#1. Configure Logging and PostgreSQL Database Connection and Qdrant connection
#################################################################
root_directory = Path(__file__).resolve().parent.parent
log_file = Path(root_directory) / DirectoryConfig().log_dir/ DirectoryConfig().log_filename
configure_logging(log_file)
logger = logging.getLogger(__name__)

db = PostgresDB(
    dbname=os.getenv("POSTGRES_DB"),
    user=os.getenv("POSTGRES_USER"),
    password=os.getenv("POSTGRES_PASSWORD"),
    host=os.getenv("POSTGRES_HOST"),
    port=int(os.getenv("POSTGRES_PORT"))
)

qdrant_store = QdrantVectorStore()
client = qdrant_store.get_client()


llm_client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY") or os.getenv("API_KEY"),
)
vision_model = os.getenv("ANTHROPIC_SUMMARY_MODEL", "claude-haiku-5-5")
config = Config()

# Local embedding model, loaded once. Its output size must match the
# Qdrant collection, so fail early instead of at the first upsert.
embedding_model = LocalEmbeddingModel(config.text.embedding_model)
if embedding_model.dimension != config.qdrant.vector_size:
    raise ValueError(
        f"{config.text.embedding_model} produces {embedding_model.dimension}-dim "
        f"vectors but QDRANT_VECTOR_SIZE is {config.qdrant.vector_size}"
    )
qdrant_store.stamp_embedding_model(config.text.embedding_model)
output_root = root_directory / DirectoryConfig().output_dir

#################################################################
#2. Loading documents from the specified directory
#################################################################
doc_path=Path(root_directory) / DirectoryConfig().input_dir
documents = get_documents(doc_path)
logging.info(f"Documents found: {len(documents)}")

#################################################################
#3. Processing each document
#################################################################
logging.info("Starting document processing...")
for doc in documents:
    file_path = doc["file_path"]
    document_id = sanitize_filename(file_path.stem)
    logging.info(f"Processing document: {file_path.name} with ID: {document_id}")
    logging.info(f"File path: {file_path}")

    # Compute the SHA256 hash of the source file
    digest = file_hash(file_path)
    logging.info(f"Computed SHA256 hash for {file_path.name}: {digest}")
    
    # Validate the action to be taken for the document based on its ID and hash
    action = db.get_document_action(document_id=document_id,file_hash=digest)
    logger.info(f"Document action for {document_id}: {action}")

    # Determine whether to process the document based on the action returned from the database
    if not should_process_document(action, file_path):
        continue


    extension = file_path.suffix.lower()
    record_args = dict(
        document_id=document_id,
        source_path=file_path,
        filename=file_path.name,
        file_hash=digest,
        extension=extension,
    )

    try:
        # Drop stale vectors from a previous run so a changed/failed document
        # doesn't leave orphaned chunks behind. Payload field is the file stem.
        if action in ("UPDATE", "RETRY"):
            qdrant_store.delete_document(file_path.stem)

        if extension == ".pdf":
            stats = process_pdf(
                input_doc_path=file_path,
                output_dir=output_root / document_id,
                config=config,
                llm_client=llm_client,
                vision_model=vision_model,
                embedding_model=embedding_model,
                store_embedding=qdrant_store.store_embedding,
            )

        elif extension == ".md":
            stats = process_markdown(
                input_doc_path=file_path,
                config=config,
                embedding_model=embedding_model,
                store_embedding=qdrant_store.store_embedding,
            )

        else:
            raise ValueError(f"Unsupported extension: {extension}")

    except Exception:
        # One bad document must not stop the batch. Mark it for retry;
        # the next run sees RETRY and re-processes it.
        logger.exception("Processing failed for %s", file_path.name)
        try:
            db.record_failure(**record_args)
        except Exception:
            logger.exception("Could not record failure for %s", file_path.name)
        continue

    db.record_success(**record_args)
    logger.info("Finished %s: %s", file_path.name, stats)

db.close()
