"""Turns a file into text sections, each tagged with where it came from."""
import base64
import os
from dataclasses import dataclass, field
from io import BytesIO
from typing import List, Optional, Tuple

import pandas as pd
import pypdfium2
import pytesseract
from PIL import Image
from pypdf import PdfReader

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}
TEXT_EXTS = {".txt", ".md"}
SHEET_EXTS = {".csv", ".xlsx"}
SUPPORTED_EXTS = IMAGE_EXTS | TEXT_EXTS | SHEET_EXTS | {".pdf"}

ROWS_PER_SECTION = 50
# ponytail: a page with fewer characters than this is treated as scanned and OCR'd
MIN_PAGE_CHARS = 20


@dataclass
class ParsedFile:
    kind: str                                   # pdf, text, sheet, image
    sections: List[Tuple[str, str]]             # (location, text), e.g. ("page 3", "...")
    image_url: Optional[str] = None             # base64 data URL, images only
    warnings: List[str] = field(default_factory=list)


def parse(path: str) -> ParsedFile:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _pdf(path)
    if ext in TEXT_EXTS:
        with open(path, encoding="utf-8", errors="replace") as f:
            return ParsedFile("text", [("text", f.read())])
    if ext in SHEET_EXTS:
        return _sheet(path, ext)
    if ext in IMAGE_EXTS:
        return _image(path)
    raise ValueError(f"Unsupported file type '{ext or 'none'}'. Supported: {', '.join(sorted(SUPPORTED_EXTS))}")


def _ocr(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError:
        return ""


def _pdf(path: str) -> ParsedFile:
    sections, warnings, rendered = [], [], None
    for i, page in enumerate(PdfReader(path).pages):
        text = (page.extract_text() or "").strip()
        if len(text) < MIN_PAGE_CHARS:  # likely a scanned page: render it and OCR
            rendered = rendered or pypdfium2.PdfDocument(path)
            text = _ocr(rendered[i].render(scale=2).to_pil())
            if not text:
                warnings.append(f"page {i + 1}: no text found (scanned page and OCR unavailable or empty)")
        if text:
            sections.append((f"page {i + 1}", text))
    return ParsedFile("pdf", sections, warnings=warnings)


def _sheet(path: str, ext: str) -> ParsedFile:
    sheets = {"csv": pd.read_csv(path)} if ext == ".csv" else pd.read_excel(path, sheet_name=None)
    sections = []
    for name, df in sheets.items():
        # Each section repeats the header so every chunk is readable on its own.
        for start in range(0, len(df), ROWS_PER_SECTION):
            part = df.iloc[start:start + ROWS_PER_SECTION]
            label = f"rows {start + 1}-{start + len(part)}" if ext == ".csv" else f"sheet '{name}' rows {start + 1}-{start + len(part)}"
            sections.append((label, part.to_string()))
    return ParsedFile("sheet", sections)


def _image(path: str) -> ParsedFile:
    image = Image.open(path)
    image.seek(0)                  # first frame of animated GIFs
    image = image.convert("RGB")   # JPEG only takes RGB/L; this covers P, LA, RGBA, 16-bit...
    image.thumbnail((1024, 1024))
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    text = _ocr(image)
    return ParsedFile("image", [("ocr", text)] if text else [], image_url=url)
