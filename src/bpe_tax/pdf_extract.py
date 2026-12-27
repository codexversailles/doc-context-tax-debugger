from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import io
from pathlib import Path
import time

import pdfplumber
import pymupdf
from pypdf import PdfReader

SUPPORTED_ENGINES = ("pymupdf", "pdfplumber", "pypdf")


@dataclass(frozen=True)
class PdfExtractionResult:
    source_name: str
    engine: str
    pages: tuple[str, ...]
    elapsed_ms: float

    @property
    def full_text(self) -> str:
        return "\n\n".join(self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


def _extract_pymupdf(source: Path | bytes) -> list[str]:
    if isinstance(source, bytes):
        doc = pymupdf.open(stream=source, filetype="pdf")
    else:
        doc = pymupdf.open(str(source))
    try:
        return [page.get_text("text") for page in doc]
    finally:
        doc.close()


def _format_plumber_table(rows: list[list[str | None]]) -> str:
    formatted: list[str] = []
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            formatted.append(" | ".join(cells))
    return "\n".join(formatted)


def _extract_pdfplumber(source: Path | bytes) -> list[str]:
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    pages: list[str] = []
    with pdfplumber.open(stream) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            table_bboxes = [t.bbox for t in tables]

            def _outside_tables(obj: dict) -> bool:
                x0 = obj.get("x0", 0.0)
                top = obj.get("top", 0.0)
                x1 = obj.get("x1", 0.0)
                bottom = obj.get("bottom", 0.0)
                for bx0, btop, bx1, bbottom in table_bboxes:
                    if x0 >= bx0 - 1 and x1 <= bx1 + 1 and top >= btop - 1 and bottom <= bbottom + 1:
                        return False
                return True

            filtered = page.filter(_outside_tables) if table_bboxes else page
            if not table_bboxes:
                pages.append(filtered.extract_text() or "")
                continue

            blocks: list[tuple[float, str]] = []
            for line_obj in filtered.extract_text_lines(return_chars=False):
                text = str(line_obj.get("text", "")).strip()
                if text:
                    blocks.append((float(line_obj.get("top", 0.0)), text))
            for tbl in tables:
                formatted = _format_plumber_table(tbl.extract())
                if formatted.strip():
                    blocks.append((float(tbl.bbox[1]), formatted))
            blocks.sort(key=lambda item: item[0])
            pages.append("\n".join(text for _, text in blocks))
    return pages


def _extract_pypdf(source: Path | bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(source) if isinstance(source, bytes) else str(source))
    return [(page.extract_text() or "") for page in reader.pages]


def extract_pdf(
    source: Path | str | bytes,
    engine: str = "pymupdf",
    source_name: str | None = None,
) -> PdfExtractionResult:
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(
            f"Unsupported engine '{engine}'. Choose from {SUPPORTED_ENGINES}."
        )
    resolved: Path | bytes = source if isinstance(source, bytes) else Path(source)
    name = (
        source_name
        if source_name is not None
        else (resolved.name if isinstance(resolved, Path) else "in_memory.pdf")
    )

    t0 = time.perf_counter()
    if engine == "pymupdf":
        pages = _extract_pymupdf(resolved)
    elif engine == "pdfplumber":
        pages = _extract_pdfplumber(resolved)
    else:
        pages = _extract_pypdf(resolved)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PdfExtractionResult(
        source_name=name,
        engine=engine,
        pages=tuple(pages),
        elapsed_ms=round(elapsed_ms, 2),
    )


def extract_all_engines(
    source: Path | str | bytes, source_name: str | None = None
) -> dict[str, PdfExtractionResult]:
    return {
        engine: extract_pdf(source, engine=engine, source_name=source_name)
        for engine in SUPPORTED_ENGINES
    }


def _extract_file_worker(args: tuple[str, str]) -> PdfExtractionResult:
    file_path, engine = args
    return extract_pdf(Path(file_path), engine=engine)


def batch_extract_folder(
    folder: Path | str,
    engine: str = "pymupdf",
    max_workers: int | None = None,
) -> list[PdfExtractionResult]:
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    if not pdf_files:
        return []
    jobs = [(str(path), engine) for path in pdf_files]
    if len(jobs) == 1 or max_workers == 1:
        return [_extract_file_worker(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_extract_file_worker, jobs))
