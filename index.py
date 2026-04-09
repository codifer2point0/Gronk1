import os
import json
import numpy as np
from typing import List, Dict, Any

from app.utils.openai_client import embed_text  # your embedding wrapper

INDEX_DIR = os.path.join("agent", "data", "index")
VECTORS_PATH = os.path.join(INDEX_DIR, "vectors.npy")
META_PATH = os.path.join(INDEX_DIR, "meta.json")


class VectorIndex:
    def __init__(self):
        os.makedirs(INDEX_DIR, exist_ok=True)
        self._load()

    def _load(self):
        if os.path.exists(VECTORS_PATH) and os.path.exists(META_PATH):
            self.vectors = np.load(VECTORS_PATH)
            with open(META_PATH, "r") as f:
                self.meta = json.load(f)
        else:
            self.vectors = np.empty((0, 1536), dtype=np.float32)  # adjust dim if needed
            self.meta = []

    def _save(self):
        np.save(VECTORS_PATH, self.vectors)
        with open(META_PATH, "w") as f:
            json.dump(self.meta, f)

    def add(self, embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
        new_vecs = np.array(embeddings, dtype=np.float32)
        if self.vectors.size == 0:
            self.vectors = new_vecs
        else:
            self.vectors = np.vstack([self.vectors, new_vecs])

        self.meta.extend(metadatas)
        self._save()

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        if self.vectors.size == 0:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        # cosine similarity
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q)
        sims = (self.vectors @ q) / (norms + 1e-10)

        top_idx = np.argsort(-sims)[:top_k]

        results = []
        for idx in top_idx:
            results.append(
                {
                    "id": self.meta[idx]["id"],
                    "text": self.meta[idx]["text"],
                    "metadata": self.meta[idx].get("metadata"),
                    "score": float(sims[idx]),
                }
            )
        return results

    def search_query(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        embedding = embed_text(query)
        return self.search(embedding, top_k=top_k)


# global instance
vector_index = VectorIndex()
