"""PDF parser: docling layout + local SGLang VLM image descriptions -> markdown.

Each embedded picture is sent to a locally-served (SGLang) vision model; its
description is attached as an annotation and rendered inline by
export_to_markdown(). Run `python parser.py` to parse the first 3 pages of the
test PDF.
"""

from __future__ import annotations

import re
from pathlib import Path

from config import load_config

# ── Config (from config.yaml: parser section) ────────────────────────────────
_P = load_config().parser
VLM_URL = _P.vlm_url.rstrip("/") + "/chat/completions"
VLM_MODEL = _P.vlm_model
VLM_PROMPT = _P.prompt


def _picture_options():
    from docling.datamodel.pipeline_options import PictureDescriptionApiOptions

    return PictureDescriptionApiOptions(
        url=VLM_URL,
        params={
            "model": VLM_MODEL,
            "chat_template_kwargs": {"enable_thinking": False},  # SGLang: no thinking
        },
        prompt=VLM_PROMPT,
        picture_area_threshold=_P.picture_area_threshold,
        timeout=120,
    )


def build_converter(do_ocr: bool | None = None):
    """A docling converter that describes pictures via the VLM.

    do_ocr=None uses config (parser.do_ocr); pass True/False to override.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = _P.do_ocr if do_ocr is None else do_ocr  # OCR is slow; skip for born-digital PDFs
    opts.do_picture_description = True
    opts.enable_remote_services = True       # required for API picture description
    opts.generate_picture_images = True      # pictures must be rendered to be sent
    opts.images_scale = 2.0
    opts.picture_description_options = _picture_options()

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
    )


def parse_pdf(path: str | Path, page_range: tuple[int, int] | None = None, do_ocr: bool | None = None):
    """Parse `path` (optionally a 1-based page range) into a DoclingDocument."""
    converter = build_converter(do_ocr)
    if page_range is None:
        return converter.convert(str(path)).document
    return converter.convert(str(path), page_range=page_range).document


def to_markdown(doc, embed_images: bool = False) -> str:
    """Markdown with inline VLM picture descriptions and page-break markers.

    embed_images=False (default) uses PLACEHOLDER image mode — descriptions are
    included (include_annotations defaults True) but no base64, so the output is
    safe to chunk/embed. embed_images=True keeps base64 images for debugging.
    """
    from docling_core.types.doc import ImageRefMode

    mode = ImageRefMode.EMBEDDED if embed_images else ImageRefMode.PLACEHOLDER
    return doc.export_to_markdown(image_mode=mode, page_break_placeholder=_P.page_break)


def split_pages(md: str, page_break: str | None = None) -> list[str]:
    """Split markdown on the page-break marker into per-page segments (page = index+1)."""
    page_break = page_break or _P.page_break
    return [seg.strip() for seg in md.split(page_break)]


_REF_TITLES = {"references", "reference", "bibliography", "works cited",
               "reference list", "参考文献"}
_APPENDIX_RE = re.compile(r"^\s*#{0,6}\s*\**\s*(appendix|appendices|supplement|supplementary|附录)\b", re.I)


def _ref_title(line: str) -> bool:
    return line.strip().lstrip("#").strip().strip("*").strip().lower() in _REF_TITLES


def strip_references(md: str) -> str:
    """Remove the References/Bibliography *section* — but keep a trailing appendix.

    Many papers place experiment details / extra results in an Appendix that comes
    AFTER the references, so we drop only the citation block: from the references
    title up to the next Appendix/Supplement heading (or end of document if none).
    The references title is matched as a heading (`## References`), bold, or plain line.
    """
    lines = md.splitlines(keepends=True)
    offsets, off = [], 0
    for ln in lines:
        offsets.append(off)
        off += len(ln)

    ref_i = next((i for i, ln in enumerate(lines) if _ref_title(ln)), None)
    if ref_i is None:
        return md
    head = md[:offsets[ref_i]].rstrip()

    # Keep an appendix (and anything after it) if one follows the references.
    app_i = next((j for j in range(ref_i + 1, len(lines)) if _APPENDIX_RE.match(lines[j])), None)
    if app_i is None:
        return head
    return f"{head}\n\n{_P.page_break}\n\n{md[offsets[app_i]:].strip()}".strip()


def ensure_parsed(docs_dir, cache_dir, pages: int | None = None, reparse: bool = False,
                  do_ocr: bool | None = None, skip_references: bool | None = None) -> list[Path]:
    """Parse each *.pdf in docs_dir into cache_dir/<stem>.md (idempotent).

    skip_references=None uses config (parser.skip_references); pass True/False to override.
    """
    docs_dir, cache_dir = Path(docs_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    page_range = (1, pages) if pages else None
    drop_refs = _P.skip_references if skip_references is None else skip_references

    out: list[Path] = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        md_path = cache_dir / f"{pdf.stem}.md"
        if md_path.exists() and not reparse:
            out.append(md_path)
            continue
        print(f"Parsing {pdf.name} ...")
        doc = parse_pdf(pdf, page_range=page_range, do_ocr=do_ocr)
        md = to_markdown(doc)
        if drop_refs:
            md = strip_references(md)
        if not md.strip():
            print(f"  [WARN] {pdf.name} produced empty markdown — skipping")
            continue
        md_path.write_text(md, encoding="utf-8")
        total, described = _picture_stats(doc)
        print(f"  {pdf.name}: {len(split_pages(md))} pages, {described}/{total} images described")
        out.append(md_path)
    return out


def _picture_stats(doc) -> tuple[int, int]:
    """(total pictures, pictures with a non-empty VLM description)."""
    from docling_core.types.doc.document import PictureDescriptionData, PictureItem

    total = described = 0
    for item, _ in doc.iterate_items():
        if isinstance(item, PictureItem):
            total += 1
            if any(isinstance(a, PictureDescriptionData) and a.text.strip()
                   for a in item.meta):
                described += 1
    return total, described


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Parse PDFs to a markdown cache (text + VLM image descriptions)")
    ap.add_argument("--pages", type=int, default=None, help="Parse only the first N pages (default: all)")
    ap.add_argument("--reparse", action="store_true", help="Re-parse even if a cached .md exists")
    ocr = ap.add_mutually_exclusive_group()
    ocr.add_argument("--ocr", dest="do_ocr", action="store_true", default=None, help="Force OCR on")
    ocr.add_argument("--no-ocr", dest="do_ocr", action="store_false", help="Force OCR off")
    refs = ap.add_mutually_exclusive_group()
    refs.add_argument("--skip-references", dest="skip_references", action="store_true", default=None,
                      help="Drop the References/Bibliography section")
    refs.add_argument("--keep-references", dest="skip_references", action="store_false",
                      help="Keep reference pages")
    args = ap.parse_args()

    files = ensure_parsed(_P.docs_dir, _P.cache_dir, pages=args.pages,
                          reparse=args.reparse, do_ocr=args.do_ocr,
                          skip_references=args.skip_references)
    print(f"\nParsed/cached {len(files)} document(s) → {_P.cache_dir}")


if __name__ == "__main__":
    main()
