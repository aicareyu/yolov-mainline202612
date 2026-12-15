"""Similarity aggregation for multiple reference embeddings."""

import numpy as np


def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def aggregate(scores, method="max", top_k=3):
    if not scores:
        return 0.0
    arr = np.asarray(scores, dtype=np.float32)
    method = (method or "max").lower()
    if method == "mean":
        return float(arr.mean())
    if method == "median":
        return float(np.median(arr))
    if method in ("topk", "top_k"):
        k = max(1, min(int(top_k), len(arr)))
        return float(np.sort(arr)[-k:].mean())
    return float(arr.max())


def pairwise_stats(vectors):
    if vectors is None or len(vectors) < 2:
        return {"min": None, "max": None, "mean": None, "median": None, "count": 0}
    mats = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mats, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    mats = mats / norms
    sim = mats @ mats.T
    n = sim.shape[0]
    vals = sim[np.triu_indices(n, k=1)]
    if vals.size == 0:
        return {"min": None, "max": None, "mean": None, "median": None, "count": 0}
    return {
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "count": int(vals.size),
    }
