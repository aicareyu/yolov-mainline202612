"""Vector index for registered-part embeddings. Uses FAISS when installed, else NumPy."""

import os

import numpy as np

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


class VectorIndex:
    def __init__(self, dim):
        self.dim = int(dim)
        self.ids = []
        self.meta = []
        self.vectors = np.zeros((0, self.dim), dtype=np.float32)
        self._faiss = None
        if HAS_FAISS:
            self._faiss = faiss.IndexFlatIP(self.dim)

    def add(self, vec, part_id, ref_id, extra=None):
        v = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            v = v / n
        self.vectors = np.vstack([self.vectors, v]) if self.vectors.size else v
        self.ids.append(part_id)
        self.meta.append({"part_id": part_id, "ref_id": ref_id, **(extra or {})})
        if self._faiss is not None:
            self._faiss.add(v)

    def search(self, query, top_k=8, part_id=None):
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        n = float(np.linalg.norm(q))
        if n > 1e-8:
            q = q / n
        if self.vectors.size == 0:
            return []
        mask = np.ones(len(self.ids), dtype=bool)
        if part_id:
            mask = np.array([i == part_id for i in self.ids])
        if not mask.any():
            return []
        if self._faiss is not None and part_id is None:
            k = min(top_k, self.vectors.shape[0])
            scores, idxs = self._faiss.search(q, k)
            out = []
            for score, idx in zip(scores[0], idxs[0]):
                if idx < 0:
                    continue
                item = dict(self.meta[int(idx)])
                item["similarity"] = float(score)
                out.append(item)
            return out
        sims = (self.vectors[mask] @ q.reshape(-1))
        idxs = np.where(mask)[0]
        order = np.argsort(-sims)[:top_k]
        out = []
        for j in order:
            item = dict(self.meta[int(idxs[j])])
            item["similarity"] = float(sims[j])
            out.append(item)
        return out


def save_vectors(path, vectors):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.asarray(vectors, dtype=np.float32))


def load_vectors(path):
    if not os.path.isfile(path):
        return np.zeros((0, 0), dtype=np.float32)
    return np.load(path)
