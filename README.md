# Logistics RAG ingestion pipeline

Turns logistics documents (contracts, SLAs, policies, incident and performance reports) into a hybrid-search
index in Qdrant. It is the ingestion side of the [logistics analytics agent](https://github.com/sairamkaler/logistics-analytics-agent),
whose RAG MCP server searches this collection.

```mermaid
flowchart LR
    D[data/documents<br/>.pdf, .md] --> H{SHA-256 vs<br/>Postgres history}
    H -->|SKIP| X([unchanged])
    H -->|INSERT / UPDATE / RETRY| P
    subgraph P[parse]
      PDF[Docling: text, tables, figures] --> V[Claude vision:<br/>table / figure summaries]
      MD[Markdown: heading-aware chunks]
    end
    P --> E[BGE-M3 dense<br/>+ BM25 sparse]
    E --> Q[(Qdrant)]
    P --> R[(Postgres<br/>SCD Type 2 history)]
```

## What it does

- **Multimodal PDF parsing.** Docling converts each PDF once (TableFormer in accurate mode). Body text is chunked;
  every table and figure is cropped to an image and summarised by a Claude vision model into retrieval-oriented
  text that keeps entity names and numbers. The image path and page number go into the payload for citations.
- **Heading-aware markdown chunking.** Markdown is split by `#`/`##`/`###`, oversized sections are split again, and
  the document title and section path are prepended to each chunk so it still says where it came from.
  The `Document ID | Version | Status` line becomes metadata instead of embedded text.
- **Hybrid vectors.** Each chunk gets a dense BGE-M3 vector (1024 dims, local) and a BM25 sparse vector
  (IDF computed by Qdrant). The embedding model name is stamped on the collection, and a model/collection
  dimension mismatch fails at start-up, not at the first upsert.
- **Incremental, idempotent runs.** A SHA-256 of each file is compared with its active row in
  `rag_document_history`: new files are inserted, changed files replace their old vectors, failed files are retried,
  unchanged files are skipped. Point IDs are UUIDv5 of document + chunk, so a re-run overwrites instead of duplicating.
- **Audit trail.** The history table is SCD Type 2: a content change expires the active row and inserts the next
  version, so the active row always describes what is in the vector store.
- **Failure isolation.** One bad document is logged and marked `RETRY_REQUIRED`; the batch continues.

Last full run: 30 PDFs → 193 indexed items (68 text chunks, 79 tables, 46 figures), about 26 s per document.

## Layout

```
Ingestion/
  main.py                  orchestration: discover, decide action, parse, embed, store, record
  file_parsing.py          PDF: Docling conversion, text chunks, table/figure crops + vision summaries
  markdown_parsing.py      Markdown: header-based chunking with contextual prefixes
  embeddings.py            BGE-M3 (sentence-transformers) and BM25 (fastembed)
  qdrant_vector_store.py   collection setup, deterministic point IDs, upsert, delete by document
  database.py              rag_document_history: action lookup and SCD Type 2 writes
  config.py                settings (dataclasses, read from .env)
scripts/
  generate_logistics_pdfs.py   builds 30 synthetic PDFs whose numbers come from the logistics Postgres DB
```

## Run

Python 3.11, a Postgres database, a Qdrant instance and an Anthropic API key.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`.env` (in the repository root):

```
POSTGRES_DB=logistics  POSTGRES_USER=postgres  POSTGRES_PASSWORD=...  POSTGRES_HOST=localhost  POSTGRES_PORT=5433
QDRANT_URL=...  QDRANT_API_KEY=...  QDRANT_COLLECTION_NAME=...  QDRANT_VECTOR_SIZE=1024
ANTHROPIC_API_KEY=...
# optional: EMBEDDING_MODEL=BAAI/bge-m3  BM25_MODEL=Qdrant/bm25  ANTHROPIC_SUMMARY_MODEL=claude-haiku-5-5
#           INPUT_DIR=data/documents  OUTPUT_DIR=output_data  LOG_DIR=logs
```

History table (once):

```sql
CREATE TABLE IF NOT EXISTS rag_document_history (
    record_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id VARCHAR(64) NOT NULL,
    source_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    hashcontent VARCHAR(64) NOT NULL CHECK (hashcontent ~ '^[0-9a-f]{64}$'),
    extension TEXT NOT NULL CHECK (extension IN ('.md', '.pdf')),
    version_number INTEGER NOT NULL CHECK (version_number > 0),
    status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'RETRY_REQUIRED')),
    actv_flg CHAR(1) NOT NULL CHECK (actv_flg IN ('Y', 'N')),
    effective_from TIMESTAMPTZ NOT NULL,
    expiry_date TIMESTAMPTZ,
    insert_timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    update_timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (document_id, version_number),
    CHECK ((actv_flg = 'Y' AND expiry_date IS NULL) OR (actv_flg = 'N' AND expiry_date IS NOT NULL)),
    CHECK (expiry_date IS NULL OR expiry_date >= effective_from)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_rag_document_active ON rag_document_history (document_id) WHERE actv_flg = 'Y';
```

Ingest everything in `data/documents` (run again any time; unchanged files are skipped):

```bash
cd Ingestion && python main.py          # log: logs/ingestion.log
```

Synthetic documents (optional; needs `pip install reportlab matplotlib asyncpg` and the logistics database):

```bash
LOGISTICS_DB_URL=postgresql://user:password@localhost:5434/logistics_db python scripts/generate_logistics_pdfs.py
```

All document content is synthetic. Carrier names are real companies; every contract term, rate, incident and
figure is invented for testing.
