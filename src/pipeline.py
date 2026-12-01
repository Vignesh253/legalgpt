"""End-to-end orchestration: index construction + the per-query pipeline
shown in the architecture diagram (Phase 1 build, Phase 2 per-query flow).
"""
import concurrent.futures
import time

from src.chunking import smart_chunk
from src.indexing import SearchIndex, build_search_index
from src.language import detect_language, translate_to_english
from src.llm_agents import (
    correct_false_premise,
    generate_answer,
    guardrail_check,
    judge_answer,
    numerical_verify,
    planner_agent,
    self_reflect,
)
from src.pdf_ingestion import build_pdf_registry, extract_pdf
from src.retrieval import build_context, hybrid_retrieve, rerank_chunks


def build_index_from_pdfs() -> SearchIndex:
    """Phase 1: ingest configured PDFs, chunk them, and build the
    hybrid (dense + BM25) search index."""
    registry = build_pdf_registry()

    print("📄 Extracting PDFs…")
    all_chunks = []
    for path, (lang, act_name) in registry.items():
        doc_key = act_name.upper()
        pages = extract_pdf(doc_key, path, lang, act_name)
        for page in pages:
            all_chunks.extend(smart_chunk(page))

    print(f"\n📦 Total chunks: {len(all_chunks)}")
    return build_search_index(all_chunks)


def query_pipeline(index: SearchIndex, question: str) -> dict:
    """Phase 2: run a single question through language handling, planning,
    retrieval, reranking, generation, and the safety layer."""
    start = time.time()

    lang = detect_language(question)
    query_en = translate_to_english(question, lang)

    # Run planning and retrieval concurrently — independent of each other.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_plan = executor.submit(planner_agent, query_en)
        candidates = hybrid_retrieve(index, query_en)
        plan = future_plan.result()

    ranked = rerank_chunks(index, query_en, candidates)
    if not ranked:
        return {
            "answer": "Information not found in the loaded legal documents.",
            "faithful": True,
            "plan": plan,
            "sources": [],
        }

    context = build_context(ranked)

    if guardrail_check(question):
        answer, faithful = correct_false_premise(question, context), True
    else:
        answer = generate_answer(question, context)
        answer = self_reflect(answer, context, question)
        faithful = judge_answer(answer, context).get("faithful", True)

    num_check = numerical_verify(answer, ranked)
    elapsed = time.time() - start

    return {
        "answer": answer,
        "faithful": faithful,
        "numeric_risk": num_check["risk"],
        "suspicious_numbers": num_check["suspicious"],
        "plan": plan,
        "elapsed_sec": round(elapsed, 2),
        "sources": [
            {"act": c.act_name, "page": c.page_num, "section": c.section_tag or c.section_type}
            for c, _ in ranked[:3]
        ],
    }
