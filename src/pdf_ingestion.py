"""PDF discovery and raw text extraction."""
import glob
import os
import re

import pdfplumber

from src import config


def find_pdf(filename: str, search_roots: list[str]) -> str | None:
    """Locate a PDF by filename across a list of candidate directories,
    tolerating subtle differences in spacing/underscores via glob."""
    for root in search_roots:
        exact = os.path.join(root, filename)
        if os.path.exists(exact):
            return exact
        pattern = os.path.join(root, "**", filename)
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


def build_pdf_registry(
    wanted: dict[str, tuple[str, str]] = None,
    search_roots: list[str] = None,
) -> dict[str, tuple[str, str]]:
    """Resolve the configured PDF filenames to actual paths on disk.

    Returns a dict of {resolved_path: (lang, act_name)}.
    """
    wanted = wanted or config.PDF_REGISTRY_SPEC
    search_roots = search_roots or config.DATA_DIRS

    registry = {}
    print("\n🔍 Locating PDF files…")
    for fname, meta in wanted.items():
        resolved = find_pdf(fname, search_roots)
        if resolved:
            registry[resolved] = meta
            print(f"  ✅ Found : {resolved}")
        else:
            print(f"  ❌ NOT FOUND: {fname}")

    if not registry:
        print(f"\n📂 All files under {search_roots}:")
        for root in search_roots:
            for f in glob.glob(os.path.join(root, "**", "*"), recursive=True):
                print(f"     {f}")
        raise FileNotFoundError(
            "No PDFs found. Check DATA_DIRS in your .env and the filenames "
            "in config.PDF_REGISTRY_SPEC."
        )
    return registry


def clean_text(raw: str) -> str:
    """Strip stray page numbers, excess blank lines, and control characters."""
    raw = re.sub(r"^\s*\d{1,4}\s*$", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\xad]", "", raw)
    return raw.strip()


def extract_pdf(doc_key: str, path: str, lang: str, act_name: str) -> list[dict]:
    """Extract per-page text from a single PDF, skipping near-empty pages."""
    pages = []
    if not os.path.exists(path):
        print(f"⚠️  File not found: {path}")
        return pages

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            raw = page.extract_text(x_tolerance=2, y_tolerance=3)
            if not raw or len(raw.strip()) < 40:
                continue
            pages.append({
                "doc_key": doc_key,
                "act_name": act_name,
                "lang": lang,
                "page_num": i + 1,
                "text": clean_text(raw),
            })
    print(f"  ✅ {act_name}: {len(pages)} pages")
    return pages
