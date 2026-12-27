from __future__ import annotations

from pathlib import Path

import pymupdf

from bpe_tax.cleaners import SanitizerRules, sanitize_text
from bpe_tax.pdf_extract import (
    SUPPORTED_ENGINES,
    batch_extract_folder,
    extract_all_engines,
    extract_pdf,
)


def _create_sample_multipage_pdf(path: Path) -> Path:
    bodies = [
        "Quarterly infra-\nstructure margins expanded by 12 percent.",
        "Operating cash flows strengthened across enterprise regions.",
        "Capital allocation prioritized reliability and audit controls.",
    ]
    doc = pymupdf.open()
    for page_idx, body in enumerate(bodies, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 48), "ACME HOLDINGS 2025 QUARTERLY REPORT", fontsize=11)
        page.insert_text((72, 120), body, fontsize=11)
        if page_idx == 1:
            x0, y0, col_w, row_h = 72, 200, 150, 24
            rows = [
                ("Segment", "Revenue"),
                ("Cloud Ops", "$19.8M"),
                ("Data Platform", "$12.4M"),
            ]
            for r_idx, (c1, c2) in enumerate(rows):
                top = y0 + r_idx * row_h
                page.draw_rect(pymupdf.Rect(x0, top, x0 + col_w, top + row_h))
                page.draw_rect(
                    pymupdf.Rect(x0 + col_w, top, x0 + 2 * col_w, top + row_h)
                )
                page.insert_text((x0 + 6, top + 16), c1, fontsize=10)
                page.insert_text((x0 + col_w + 6, top + 16), c2, fontsize=10)
        page.insert_text((72, 800), f"Page {page_idx} of 3", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def test_all_three_pdf_engines_extract_and_cleaner_strips_repeated_chrome(
    tmp_path: Path,
) -> None:
    pdf_path = _create_sample_multipage_pdf(tmp_path / "quarterly.pdf")
    results = extract_all_engines(pdf_path)
    assert tuple(results.keys()) == SUPPORTED_ENGINES

    rules = SanitizerRules.from_json()
    for engine, res in results.items():
        assert res.page_count == 3
        assert "ACME HOLDINGS 2025 QUARTERLY REPORT" in res.full_text
        cleaned = sanitize_text(pages=list(res.pages), rules=rules).cleaned_text
        assert "ACME HOLDINGS 2025 QUARTERLY REPORT" not in cleaned
        assert "Page 1 of 3" not in cleaned
        assert "infrastructure" in cleaned
        if engine == "pdfplumber":
            assert "Cloud Ops | $19.8M" in cleaned


def test_batch_extract_folder_uses_process_pool_cleanly(tmp_path: Path) -> None:
    _create_sample_multipage_pdf(tmp_path / "a.pdf")
    _create_sample_multipage_pdf(tmp_path / "b.pdf")
    results = batch_extract_folder(tmp_path, engine="pymupdf", max_workers=2)
    assert [r.source_name for r in results] == ["a.pdf", "b.pdf"]
    assert all(r.page_count == 3 for r in results)
    single = extract_pdf(tmp_path / "a.pdf", engine="pypdf")
    assert single.page_count == 3
