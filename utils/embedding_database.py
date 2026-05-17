"""embedding_database.py — File-based embedding storage and nearest-neighbour lookup."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class EmbeddingDatabase:
    """File-based embedding database for development and small-scale deployments.

    Embeddings are stored as ``.npy`` files under a directory tree::

        embeddings_dir/
            face/
                person_A.npy
                person_B.npy
            gait/
                person_A.npy
                person_B.npy
            metadata.json

    Each ``.npy`` file contains a single 1-D float32 embedding vector.

    Example::

        db = EmbeddingDatabase()
        db.load_from_dir("/path/to/embeddings")
        face_embs = db.get_all_face_embeddings()
        results   = db.find_nearest_neighbors(query_emb, face_embs, top_k=5)
    """

    FACE_SUBDIR = "face"
    GAIT_SUBDIR = "gait"
    META_FILE   = "metadata.json"

    def __init__(self):
        # In-memory caches
        self._face_embeddings: Dict[str, np.ndarray] = {}  # person_id → (D,) float32
        self._gait_embeddings: Dict[str, np.ndarray] = {}
        self._metadata: Dict[str, dict] = {}              # person_id → arbitrary metadata
        self._embeddings_dir: Optional[Path] = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_from_dir(self, embeddings_dir: str) -> Dict[str, int]:
        """Load all embeddings from a directory tree.

        Args:
            embeddings_dir: Root directory containing ``face/`` and/or
                            ``gait/`` sub-directories.

        Returns:
            Dictionary with ``face_count`` and ``gait_count``.
        """
        self._embeddings_dir = Path(embeddings_dir)

        face_dir = self._embeddings_dir / self.FACE_SUBDIR
        gait_dir = self._embeddings_dir / self.GAIT_SUBDIR
        meta_path = self._embeddings_dir / self.META_FILE

        if face_dir.is_dir():
            self._face_embeddings = self._load_embeddings_from_dir(face_dir)

        if gait_dir.is_dir():
            self._gait_embeddings = self._load_embeddings_from_dir(gait_dir)

        if meta_path.is_file():
            with open(meta_path) as f:
                self._metadata = json.load(f)

        return {
            "face_count": len(self._face_embeddings),
            "gait_count": len(self._gait_embeddings),
        }

    @staticmethod
    def _load_embeddings_from_dir(directory: Path) -> Dict[str, np.ndarray]:
        """Load all .npy files in a directory as {stem: array} dict."""
        embeddings: Dict[str, np.ndarray] = {}
        for npy_file in sorted(directory.glob("*.npy")):
            try:
                arr = np.load(npy_file).astype(np.float32).ravel()
                embeddings[npy_file.stem] = arr
            except Exception as exc:
                print(f"Warning: could not load {npy_file}: {exc}")
        return embeddings

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save_embedding(
        self,
        person_id: str,
        embedding: np.ndarray,
        embedding_type: str = "face",
        metadata: Optional[dict] = None,
    ) -> None:
        """Persist a single embedding to disk and update the in-memory cache.

        Args:
            person_id:      Unique identifier for the person.
            embedding:      1-D float32 numpy array.
            embedding_type: ``"face"`` or ``"gait"``.
            metadata:       Optional extra metadata dict to associate with the person.
        """
        if self._embeddings_dir is None:
            raise RuntimeError(
                "No embeddings directory configured. Call load_from_dir() first "
                "or set _embeddings_dir explicitly."
            )

        if embedding_type not in ("face", "gait"):
            raise ValueError(f"embedding_type must be 'face' or 'gait', got '{embedding_type}'")

        emb = np.array(embedding, dtype=np.float32).ravel()

        # Normalise before saving
        norm = np.linalg.norm(emb)
        if norm > 1e-8:
            emb = emb / norm

        subdir = self._embeddings_dir / (
            self.FACE_SUBDIR if embedding_type == "face" else self.GAIT_SUBDIR
        )
        subdir.mkdir(parents=True, exist_ok=True)
        np.save(subdir / f"{person_id}.npy", emb)

        # Update in-memory cache
        if embedding_type == "face":
            self._face_embeddings[person_id] = emb
        else:
            self._gait_embeddings[person_id] = emb

        # Update metadata
        if metadata:
            self._metadata.setdefault(person_id, {}).update(metadata)
            with open(self._embeddings_dir / self.META_FILE, "w") as f:
                json.dump(self._metadata, f, indent=2)

    def delete_embedding(self, person_id: str, embedding_type: str = "face") -> bool:
        """Remove an embedding from disk and memory.

        Returns:
            True if the embedding existed and was deleted.
        """
        if self._embeddings_dir is None:
            return False

        subdir = self._embeddings_dir / (
            self.FACE_SUBDIR if embedding_type == "face" else self.GAIT_SUBDIR
        )
        npy_path = subdir / f"{person_id}.npy"

        existed = npy_path.exists()
        if existed:
            npy_path.unlink()

        if embedding_type == "face":
            self._face_embeddings.pop(person_id, None)
        else:
            self._gait_embeddings.pop(person_id, None)

        return existed

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_all_face_embeddings(self) -> Dict[str, np.ndarray]:
        """Return a shallow copy of the face embedding cache.

        Returns:
            Dict mapping person_id → (D,) float32 numpy embedding.
        """
        return dict(self._face_embeddings)

    def get_all_gait_embeddings(self) -> Dict[str, np.ndarray]:
        """Return a shallow copy of the gait embedding cache."""
        return dict(self._gait_embeddings)

    def get_face_embedding(self, person_id: str) -> Optional[np.ndarray]:
        """Return the face embedding for a specific person, or None."""
        return self._face_embeddings.get(person_id)

    def get_gait_embedding(self, person_id: str) -> Optional[np.ndarray]:
        """Return the gait embedding for a specific person, or None."""
        return self._gait_embeddings.get(person_id)

    def get_metadata(self, person_id: str) -> dict:
        """Return metadata for a person (empty dict if not found)."""
        return dict(self._metadata.get(person_id, {}))

    def person_ids(self, embedding_type: str = "face") -> List[str]:
        """Return sorted list of person IDs that have the requested embedding type."""
        if embedding_type == "face":
            return sorted(self._face_embeddings.keys())
        return sorted(self._gait_embeddings.keys())

    def __len__(self) -> int:
        return len(set(self._face_embeddings) | set(self._gait_embeddings))

    # ------------------------------------------------------------------
    # Similarity & nearest-neighbour search
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors.

        Args:
            a: 1-D numpy array.
            b: 1-D numpy array of the same length.

        Returns:
            Scalar float in [-1, 1].
        """
        a = a.ravel().astype(np.float32)
        b = b.ravel().astype(np.float32)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(a / norm_a, b / norm_b))

    @staticmethod
    def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
        """Compute L2 (Euclidean) distance between two vectors."""
        return float(np.linalg.norm(a.ravel() - b.ravel()))

    def find_nearest_neighbors(
        self,
        query: np.ndarray,
        embeddings: Dict[str, np.ndarray],
        top_k: int = 5,
        metric: str = "cosine",
    ) -> List[Dict]:
        """Find the top-k nearest neighbours of a query embedding.

        Args:
            query:      1-D float32 query embedding.
            embeddings: Dict of person_id → embedding to search.
            top_k:      Number of neighbours to return.
            metric:     ``"cosine"`` (higher = more similar) or
                        ``"euclidean"`` (lower = more similar).

        Returns:
            List of dicts, sorted by similarity (descending for cosine,
            ascending for euclidean), each containing:
            ``{"person_id": str, "score": float, "rank": int}``.
        """
        if not embeddings:
            return []

        query = query.ravel().astype(np.float32)

        # Build matrix for batch computation
        person_ids = list(embeddings.keys())
        matrix = np.stack([embeddings[pid].ravel() for pid in person_ids], axis=0)  # (N, D)

        if metric == "cosine":
            q_norm = np.linalg.norm(query) + 1e-8
            m_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8
            scores = (matrix / m_norms) @ (query / q_norm)  # (N,)
            # Higher is better → sort descending
            sorted_indices = np.argsort(-scores)
        elif metric == "euclidean":
            diffs  = matrix - query[np.newaxis, :]           # (N, D)
            scores = np.linalg.norm(diffs, axis=1)           # (N,) — lower is better
            sorted_indices = np.argsort(scores)
        else:
            raise ValueError(f"Unknown metric: '{metric}'. Use 'cosine' or 'euclidean'.")

        results = []
        for rank, idx in enumerate(sorted_indices[:top_k], start=1):
            results.append({
                "person_id": person_ids[idx],
                "score":     float(scores[idx]),
                "rank":      rank,
            })

        return results

    def search_face(
        self,
        query: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> List[Dict]:
        """Search the face embedding database and return top-k results above threshold.

        Args:
            query:     Query face embedding.
            top_k:     Maximum results to return.
            threshold: Minimum cosine similarity to include in results.

        Returns:
            List of neighbour dicts (see :meth:`find_nearest_neighbors`), filtered
            to only those with ``score >= threshold``.
        """
        results = self.find_nearest_neighbors(
            query, self._face_embeddings, top_k=top_k, metric="cosine"
        )
        return [r for r in results if r["score"] >= threshold]

    def search_gait(
        self,
        query: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> List[Dict]:
        """Search the gait embedding database and return top-k results above threshold."""
        results = self.find_nearest_neighbors(
            query, self._gait_embeddings, top_k=top_k, metric="cosine"
        )
        return [r for r in results if r["score"] >= threshold]

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def statistics(self) -> Dict:
        """Return a summary of the current database state."""
        face_dims = [e.shape[0] for e in self._face_embeddings.values()]
        gait_dims = [e.shape[0] for e in self._gait_embeddings.values()]
        return {
            "total_persons_face": len(self._face_embeddings),
            "total_persons_gait": len(self._gait_embeddings),
            "face_embedding_dim": int(face_dims[0]) if face_dims else None,
            "gait_embedding_dim": int(gait_dims[0]) if gait_dims else None,
            "persons_with_both":  len(
                set(self._face_embeddings) & set(self._gait_embeddings)
            ),
            "embeddings_dir": str(self._embeddings_dir) if self._embeddings_dir else None,
        }
