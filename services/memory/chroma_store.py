"""
services/memory/chroma_store.py

Vector memory store backed by ChromaDB.

Persistent, local, and intentionally simple. This is the episodic memory
layer for searchable long-term memories that do not belong in the
authoritative profile store.
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.settings import settings

logger = logging.getLogger(__name__)

CHROMA_PATH = Path("data/memory/chroma")
COLLECTION_NAME = "mehek_memories"


def _make_id(text: str) -> str:
    """Deterministic ID from text content (no random UUIDs)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


class ChromaStore:
    """
    Wrapper around ChromaDB for persistent vector memory.

    Gracefully degrades to a no-op if chromadb isn't installed so the rest
    of the pipeline can still run.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else settings.memory_dir
        self._client = None
        self._collection = None
        self._available = False
        self._setup()

    def _setup(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings

            self._path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self._path),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            self._available = True
            logger.info("ChromaDB ready. %d memories stored.", self.count())

        except ImportError:
            logger.warning(
                "chromadb not installed — vector memory disabled. "
                "Install with: pip install chromadb"
            )
        except Exception as exc:
            logger.error("ChromaDB setup failed: %s", exc)

    # ------------------------------------------------------------------ #
    # Write                                                              #
    # ------------------------------------------------------------------ #

    def add_memory(
        self,
        text: str,
        *,
        category: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Store a memory and return its deterministic ID.
        """
        if not self._available or not self._collection:
            return ""

        text = text.strip()
        if not text:
            return ""

        now = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        doc_id = _make_id(text)

        existing_meta: dict[str, Any] = {}
        try:
            existing = self._collection.get(ids=[doc_id], include=["metadatas"])
            existing_metas = existing.get("metadatas", []) or []
            if existing_metas and existing_metas[0]:
                existing_meta = dict(existing_metas[0])
        except Exception:
            existing_meta = {}

        meta: dict[str, Any] = dict(existing_meta)
        meta["timestamp"] = str(now)
        meta["first_seen"] = str(existing_meta.get("first_seen", now))
        meta["last_seen"] = str(now)
        meta["observed_at"] = now_iso
        meta["category"] = category

        if metadata:
            for k, v in metadata.items():
                if v is None:
                    continue
                meta[k] = v if isinstance(v, (str, int, float, bool)) else str(v)

        meta = {k: str(v) for k, v in meta.items()}

        try:
            self._collection.upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[meta],
            )
            return doc_id
        except Exception as exc:
            logger.error("ChromaDB add_memory failed: %s", exc)
            return ""

    def store(self, text: str, metadata: dict[str, Any] | None = None) -> bool:
        return bool(self.add_memory(text, metadata=metadata))

    # ------------------------------------------------------------------ #
    # Read                                                               #
    # ------------------------------------------------------------------ #

    def search(
        self,
        query: str,
        limit: int = 5,
        category: str | None = None,
        min_relevance: float = 0.3,
    ) -> list[dict[str, Any]]:
        """
        Semantic search over stored memories.
        Returns dicts with text, metadata, distance, relevance_score.
        """
        if not self._available or not self._collection:
            return []

        query = query.strip()
        if not query:
            return []

        count = self.count()
        if count == 0:
            return []

        n_results = min(limit * 4, count)

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("ChromaDB search failed: %s", exc)
            return []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        hits: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            meta = meta or {}
            if category and str(meta.get("category", "")).lower() != str(category).lower():
                continue

            similarity = max(0.0, 1.0 - float(dist))
            if similarity < min_relevance:
                continue

            hits.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "distance": float(dist),
                    "relevance_score": round(similarity, 4),
                }
            )

        hits.sort(key=lambda x: x["relevance_score"], reverse=True)
        return hits[:limit]

    def list_recent(
        self,
        limit: int = 10,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return the most recently seen memories.
        """
        if not self._available or not self._collection:
            return []

        try:
            data = self._collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            logger.error("Failed to list recent memories: %s", exc)
            return []

        documents = data.get("documents", []) or []
        metadatas = data.get("metadatas", []) or []

        items: list[dict[str, Any]] = []
        for doc, meta in zip(documents, metadatas):
            meta = meta or {}
            if category and str(meta.get("category", "")).lower() != str(category).lower():
                continue
            items.append({"text": doc, "metadata": meta})

        items.sort(
            key=lambda x: _safe_float(x["metadata"].get("last_seen", x["metadata"].get("timestamp", 0))),
            reverse=True,
        )
        return items[:limit]

    def count(self) -> int:
        if not self._available or not self._collection:
            return 0
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def clear(self) -> None:
        if not self._client:
            return

        try:
            self._client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        try:
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            self._available = True
        except Exception as exc:
            logger.error("Failed to recreate ChromaDB collection: %s", exc)

    def stats(self) -> dict[str, Any]:
        return {
            "available": self._available,
            "path": str(self._path),
            "collection_name": COLLECTION_NAME,
            "memory_count": self.count(),
        }

    @property
    def available(self) -> bool:
        return self._available
