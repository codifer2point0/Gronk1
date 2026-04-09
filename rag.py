from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uuid
import os

from agent.app.app.rag.ingestion import ingest_document
from agent.app.app.rag.index import vector_index

router = APIRouter(prefix="/v1/rag", tags=["rag"])


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    metadata: Optional[dict] = None


@router.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    # Save raw file locally
    doc_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    doc_path = os.path.join("agent", "data", "documents", f"{doc_id}{ext}")

    os.makedirs(os.path.dirname(doc_path), exist_ok=True)

    with open(doc_path, "wb") as f:
        f.write(await file.read())

    # Ingest: text → chunks → embeddings → index
    try:
        ingest_document(doc_path, metadata={"filename": file.filename, "id": doc_id})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return {"status": "ok", "id": doc_id, "filename": file.filename}


@router.post("/search", response_model=List[SearchResult])
async def search_rag(body: SearchRequest):
    try:
        results = vector_index.search_query(body.query, top_k=body.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    return [
        SearchResult(
            id=r["id"],
            text=r["text"],
            score=r["score"],
            metadata=r.get("metadata"),
        )
        for r in results
    ]
