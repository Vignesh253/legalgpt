"""Section-aware chunking of extracted PDF pages."""
import hashlib
import re
from dataclasses import dataclass

from src import config


@dataclass
class Chunk:
    chunk_id: str
    text: str
    doc_key: str
    act_name: str
    page_num: int
    lang: str
    section_tag: str
    section_type: str
    has_numbers: bool


SECTION_TAG_RE = re.compile(r"\[s\s*[\w.]+\]", re.I)
CHAPTER_TAG_RE = re.compile(r"\bCHAPTER\s+[IVXLC\d]+\b", re.I)
ARTICLE_TAG_RE = re.compile(r"\bArticle\s+\d+[\w-]*\b", re.I)
COMMENT_TAG_RE = re.compile(r"\bCOMMENT[—\-\s]", re.I)
NUMBER_RE = re.compile(
    r"\b(?:section|s\.)\s*\d+[\w.-]*|\barticle\s+\d+[\w-]*"
    r"|\bIPC\b|\bCrPC\b|\b\d{3,}\b", re.I
)

SECTION_TYPE_MAP = {
    "punishment": ["punish", "imprison", "fine", "sentence", "death", "rigorous"],
    "definition": ["definition", "interpret", "means", "includes", "shall mean"],
    "right": ["right", "fundamental", "freedom", "liberty", "citizen"],
    "bail": ["bail", "bailable", "non-bailable", "remand", "custody"],
    "commentary": ["comment", "history", "background", "enacted", "legislature"],
}


def classify_section_type(text: str) -> str:
    lowered = text.lower()
    for section_type, keywords in SECTION_TYPE_MAP.items():
        if any(kw in lowered for kw in keywords):
            return section_type
    return "general"


def extract_nearest_section_tag(text: str) -> str:
    for pattern in (SECTION_TAG_RE, ARTICLE_TAG_RE, CHAPTER_TAG_RE):
        match = pattern.search(text)
        if match:
            return match.group()
    if COMMENT_TAG_RE.search(text):
        return "COMMENT"
    return ""


def smart_chunk(page: dict) -> list[Chunk]:
    """Split a page's text into chunks aligned to section/article boundaries
    where possible, falling back to fixed-size word windows within a section.
    """
    chunks: list[Chunk] = []
    chunk_idx = 0

    marked = SECTION_TAG_RE.sub(lambda m: f"\n<<<SEP>>>{m.group()}", page["text"])
    raw_blocks = [b.strip() for b in marked.split("<<<SEP>>>") if b.strip()]

    paragraphs = []
    for block in raw_blocks:
        paragraphs.extend([p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()])

    for para in paragraphs:
        words = para.split()
        if len(words) < 25:
            continue

        section_tag = extract_nearest_section_tag(para)
        section_type = classify_section_type(para)

        for start in range(0, len(words), config.CHUNK_SIZE):
            part = words[start: start + config.CHUNK_SIZE]
            if len(part) < 25:
                continue
            if start > 0:
                # carry a little trailing context from the previous window
                part = words[max(0, start - 30): start] + part

            text = " ".join(part)
            chunk_id = hashlib.md5(
                f"{page['doc_key']}_{page['page_num']}_{chunk_idx}".encode()
            ).hexdigest()[:14]
            chunk_idx += 1

            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=text,
                doc_key=page["doc_key"],
                act_name=page["act_name"],
                page_num=page["page_num"],
                lang=page["lang"],
                section_tag=section_tag,
                section_type=section_type,
                has_numbers=bool(NUMBER_RE.search(text)),
            ))
    return chunks
