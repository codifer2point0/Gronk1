import os
import json
import yaml
import csv
import pdfplumber
from docx import Document

from src.rag.index import vector_index
from src.rag.chunking import chunk_text
from src.utils.openai_client import embed_text


SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".log",
    ".json", ".yaml", ".yml",
    ".csv",
    ".pdf",
    ".docx",
}


def extract_text_from_file(path: str) -> str:
    """
    Convert a single file into text, based on its extension.
    """
    ext = os.path.splitext(path)[1].lower()

    # Treat extensionless files as plain text
    if ext == "":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    # Plain text formats
    if ext in {".txt", ".md", ".log"}:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    # JSON
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.dumps(json.load(f), indent=2)

    # YAML
    if ext in {".yaml", ".yml"}:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    # CSV
    if ext == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            return "\n".join([", ".join(row) for row in reader])

    # PDF
    if ext == ".pdf":
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    # DOCX
    if ext == ".docx":
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs])

    raise ValueError(f"Unhandled file type: {ext}")


async def ingest_document(path: str, metadata: dict | None = None):
    """
    Ingest a file OR a directory of files into the vector index.
    - If `path` is a directory: ingest all files inside (non-recursive).
    - If `path` is a file: ingest that file.
    """
    metadata = metadata or {}

    # Directory: loop over files
    if os.path.isdir(path):
        for filename in os.listdir(path):
            full_path = os.path.join(path, filename)

            # Skip nested directories
            if os.path.isdir(full_path):
                continue

            try:
                await ingest_document(full_path, metadata)
            except Exception as e:
                print(f"[WARN] Skipping {full_path}: {e}")

        return True

    # Single file
    if not os.path.exists(path):
        raise FileNotFoundError(f"Document not found: {path}")

    text = extract_text_from_file(path)
    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        embedding = await embed_text(chunk)
        vector_index.add(
            embedding,
            {
                "source_file": os.path.basename(path),
                "chunk_index": i,
                "text": chunk,
                **metadata,
            },
        )

    return True
