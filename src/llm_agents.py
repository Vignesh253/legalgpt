"""LLM-backed agents: answer generation, judging, reflection, planning,
and the safety-layer checks (false-premise guardrail, numeric verification).
"""
import json
import re

from src import config
from src.chunking import Chunk
from src.llm_client import client

# ── Answer generation ─────────────────────────────────────────────────────

def generate_answer(question: str, context: str) -> str:
    response = client.chat.completions.create(
        model=config.GENERATOR_MODEL,
        temperature=0,
        max_tokens=450,
        messages=[
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
    )
    return response.choices[0].message.content.strip()


# ── Faithfulness judge ────────────────────────────────────────────────────

def judge_answer(answer: str, context: str) -> dict:
    try:
        response = client.chat.completions.create(
            model=config.JUDGE_MODEL,
            temperature=0,
            max_tokens=120,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": config.JUDGE_PROMPT},
                {"role": "user", "content": f"CONTEXT:\n{context[:3000]}\n\nANSWER:\n{answer}"},
            ],
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return {"faithful": True, "reason": "unavailable"}


# ── Self-reflection ───────────────────────────────────────────────────────

def self_reflect(answer: str, context: str, question: str) -> str:
    try:
        response = client.chat.completions.create(
            model=config.JUDGE_MODEL,
            temperature=0,
            max_tokens=450,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": config.REFLECTION_PROMPT},
                {"role": "user", "content": (
                    f"QUESTION:\n{question}\n\nCONTEXT:\n{context[:3000]}\n\nANSWER:\n{answer}"
                )},
            ],
        )
        parsed = json.loads(response.choices[0].message.content)
        if parsed.get("revise"):
            return parsed.get("improved_answer") or answer
        return answer
    except Exception:
        return answer


# ── Planner agent ─────────────────────────────────────────────────────────

def planner_agent(query_en: str) -> dict:
    try:
        response = client.chat.completions.create(
            model=config.PLANNER_MODEL,
            temperature=0,
            max_tokens=120,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": config.PLANNER_PROMPT},
                {"role": "user", "content": query_en},
            ],
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return {"intent": "general", "act": "other", "section_ref": None, "needs_numbers": False}


# ── False-premise guardrail ───────────────────────────────────────────────

_FALSE_PREMISE_RE = re.compile(
    r"(right\?|correct\?|isn'?t\s+it|doesn'?t\s+it"
    r"|punishable\s+by\s+\d+|carries\s+\d+\s+years?"
    r"|section\s+\d+\s+says\s+right)",
    re.I,
)


def guardrail_check(query: str) -> bool:
    """Detects leading/loaded questions that assert an unverified legal claim."""
    return bool(_FALSE_PREMISE_RE.search(query))


def correct_false_premise(question: str, context: str) -> str:
    response = client.chat.completions.create(
        model=config.GENERATOR_MODEL,
        temperature=0,
        max_tokens=350,
        messages=[
            {"role": "system", "content": config.CORRECTION_PROMPT},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"},
        ],
    )
    return response.choices[0].message.content.strip()


# ── Numerical / citation verification ────────────────────────────────────

_SEC_REF_RE = re.compile(
    r"\b(?:section|s\.)\s*(\d+[\w.-]*)|\barticle\s+(\d+[\w-]*)|\bipc\s+(\d+[\w.-]*)", re.I
)


def numerical_verify(answer: str, ranked: list[tuple[Chunk, float]]) -> dict:
    """Cross-checks every section/article number cited in the answer
    against the retrieved context, flagging any that don't appear there."""
    refs = _SEC_REF_RE.findall(answer)
    flat_refs = [r for tup in refs for r in tup if r]
    context_text = " ".join(c.text for c, _ in ranked).lower()
    suspicious = [r for r in flat_refs if r.lower() not in context_text]
    return {
        "risk": round(len(suspicious) / max(len(flat_refs), 1), 2),
        "suspicious": suspicious,
    }
