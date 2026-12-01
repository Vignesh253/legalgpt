"""Builds the embedding + FAISS + BM25 indexes over extracted chunks."""
from dataclasses import dataclass

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src import config
from src.chunking import Chunk


@dataclass
class SearchIndex:
    """Bundles everything needed to run retrieval: models + built indexes."""
    chunks: list[Chunk]
    embed_model: SentenceTransformer
    rerank_model: CrossEncoder
    faiss_index: "faiss.Index"
    bm25: BM25Okapi
    device: str


def load_models() -> tuple[SentenceTransformer, CrossEncoder, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"  🖥  Device: {device} ({device_name})")

    print("⏳ Loading embedding & reranker models…")
    embed_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=device)
    rerank_model = CrossEncoder(config.RERANKER_MODEL_NAME, device=device)
    return embed_model, rerank_model, device


def build_faiss_index(embeddings: np.ndarray, device: str) -> "faiss.Index":
    """Choose HNSW (small/medium corpora) or IVF (large corpora), and move
    to GPU only when faiss-gpu is actually installed."""
    dim = embeddings.shape[1]
    n_points = len(embeddings)

    max_nlist = max(1, n_points // 39)  # faiss guideline: >= 39 pts per cluster
    use_ivf = n_points > 10_000

    if use_ivf:
        nlist = min(256, max_nlist)
        quantizer = faiss.IndexFlatIP(dim)
        cpu_index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        cpu_index.train(embeddings)
        cpu_index.nprobe = min(64, nlist)
        print(f"  📊 IVF index: nlist={nlist}, nprobe={cpu_index.nprobe}")
    else:
        cpu_index = faiss.IndexHNSWFlat(dim, 64)
        cpu_index.hnsw.efSearch = 256
        cpu_index.hnsw.efConstruction = 128
        print(f"  📊 HNSW index: M=64, efSearch=256 ({n_points} chunks)")

    faiss_index = cpu_index
    if device == "cuda":
        try:
            res = faiss.StandardGpuResources()
            faiss_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            print("  ⚡ FAISS index moved to GPU")
        except AttributeError:
            print("  ℹ️  faiss-gpu not available — using CPU FAISS")

    faiss_index.add(embeddings)
    return faiss_index


def build_search_index(chunks: list[Chunk]) -> SearchIndex:
    if not chunks:
        raise ValueError("No chunks provided — cannot build an empty index.")

    embed_model, rerank_model, device = load_models()

    print("🔢 Building embeddings…")
    texts = ["passage: " + c.text for c in chunks]
    embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=256,
        convert_to_numpy=True,
    ).astype("float32")

    faiss_index = build_faiss_index(embeddings, device)
    bm25 = BM25Okapi([c.text.lower().split() for c in chunks])
    print("✅ Index ready!\n")

    return SearchIndex(
        chunks=chunks,
        embed_model=embed_model,
        rerank_model=rerank_model,
        faiss_index=faiss_index,
        bm25=bm25,
        device=device,
    )
