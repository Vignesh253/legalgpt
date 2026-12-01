"""
Central configuration for LegalGPT.

All secrets and environment-specific paths are loaded from environment
variables (via a local .env file during development). Never hardcode
API keys here — see .env.example for the expected variables.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


# ── API credentials ──────────────────────────────────────────────────────
GROQ_API_KEY = _require_env("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# ── Model selection ──────────────────────────────────────────────────────
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "llama3-8b-8192")
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "llama3-8b-8192")
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "llama3-8b-8192")

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# ── Retrieval / chunking parameters ──────────────────────────────────────
CHUNK_SIZE = 300          # words per chunk
TOP_K_RETRIEVE = 20       # candidates pulled from hybrid retrieval
TOP_K_RERANK = 6          # final candidates kept after reranking

# ── Data source ───────────────────────────────────────────────────────────
# Comma-separated list of directories to search recursively for PDFs.
DATA_DIRS = [d.strip() for d in os.environ.get("DATA_DIRS", "./data").split(",") if d.strip()]

# doc filename -> (language code, display name)
# Extend this registry with your own documents.
PDF_REGISTRY_SPEC = {
    "motor v_hi.pdf": ("hi", "Motor_Vehicles_Act_Hindi"),
    "Tamil_constitution_text.pdf": ("ta", "Constitution_Tamil"),
    "Indian Penal Code Book (2).pdf": ("en", "IPC_English"),
}

# ── System prompt & safety prompts ───────────────────────────────────────
SYSTEM_PROMPT = """\
You are LegalGPT — an expert assistant for Indian law (IPC, CrPC, Constitution, Motor Vehicles Act, etc.)
Rules:
- Answer ONLY using the provided context from legal documents.
- Cite exact section/article numbers when available.
- If not in context, say: "This information is not available in the loaded legal documents."
- End every answer with: "⚠️ This is for informational purposes only and does not constitute legal advice."
- Keep answer under 220 words."""

JUDGE_PROMPT = (
    'Check if the answer is supported by the context. '
    'Return ONLY JSON: {"faithful": true/false, "reason": ""}'
)
REFLECTION_PROMPT = (
    'Check if the answer is grounded in the context. '
    'Return ONLY JSON: {"revise": true/false, "improved_answer": ""}'
)
PLANNER_PROMPT = (
    'Return ONLY JSON: {"intent": "punishment|definition|right|procedure|bail|general", '
    '"act": "IPC|CrPC|Constitution|MotorVehicles|other", '
    '"section_ref": "302 or null", "needs_numbers": true/false}'
)
CORRECTION_PROMPT = (
    "The user's question has a false legal assumption. Using ONLY the context: "
    "correct it, cite the exact section. End with: "
    "'⚠️ This is for informational purposes only.'"
)
