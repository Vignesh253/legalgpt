"""Hybrid (dense + BM25) retrieval, reranking, and context assembly."""
import numpy as np

from src import config
from src.chunking import Chunk
from src.indexing import SearchIndex


def hybrid_retrieve(
    index: SearchIndex, query_en: str, top_k: int = config.TOP_K_RETRIEVE
) -> list[Chunk]:
    """Combine dense (FAISS) and sparse (BM25) retrieval via reciprocal
    rank fusion — dense catches semantic/cross-language matches, BM25
    catches exact section-number / keyword matches."""
    q_emb = index.embed_model.encode(
        "query: " + query_en, normalize_embeddings=True
    ).astype("float32").reshape(1, -1)

    _, idx = index.faiss_index.search(q_emb, top_k)
    dense_ids = [i for i in idx[0] if i >= 0]

    bm_scores = index.bm25.get_scores(query_en.lower().split())
    bm_ids = np.argsort(bm_scores)[::-1][:top_k]

    fused: dict[int, float] = {}
    for rank, doc_id in enumerate(dense_ids):
        fused[doc_id] = fused.get(doc_id, 0) + 1 / (60 + rank)
    for rank, doc_id in enumerate(bm_ids):
        fused[doc_id] = fused.get(doc_id, 0) + 1 / (60 + rank)

    top_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [index.chunks[i] for i in top_ids]


def rerank_chunks(
    index: SearchIndex, query_en: str, candidates: list[Chunk]
) -> list[tuple[Chunk, float]]:
    """Rerank the hybrid candidates with a cross-encoder for precision."""
    if not candidates:
        return []
    scores = index.rerank_model.predict([(query_en, c.text) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[: config.TOP_K_RERANK]


def build_context(ranked: list[tuple[Chunk, float]]) -> str:
    return "\n\n---\n\n".join(
        f"[{c.act_name} | p.{c.page_num} | {c.section_tag or c.section_type}]\n{c.text}"
        for c, _ in ranked
    )
