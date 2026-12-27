from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
import urllib.request

from rich.console import Console
from rich.table import Table

from bpe_tax.bpe import ByteLevelBPE
from bpe_tax.cleaners import SanitizerRules, sanitize_text
from bpe_tax.pdf_extract import (
    SUPPORTED_ENGINES,
    batch_extract_folder,
    extract_pdf,
)
from bpe_tax.trace import (
    DEFAULT_TRAINING_CORPUS,
    compare_raw_vs_clean,
    run_multilingual_check,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "hf_slices"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _fetch_json(url: str, timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "doc-context-tax-debugger/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_enron_slice(
    cache_dir: Path = DEFAULT_CACHE_DIR, count: int = 40
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"enron_slice_{count}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = (
        f"{HF_ROWS_API}?dataset=corbt%2Fenron-emails"
        f"&config=default&split=train&offset=0&length={count}"
    )
    payload = _fetch_json(url)
    emails: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = item["row"]
        to_list = row.get("to") or []
        to_str = ", ".join(to_list) if isinstance(to_list, list) else str(to_list)
        raw_message = (
            f"Message-ID: {row.get('message_id', '')}\n"
            f"Mime-Version: 1.0\n"
            f"Content-Type: text/plain; charset=us-ascii\n"
            f"X-From: {row.get('from', '')}\n"
            f"X-To: {to_str}\n"
            f"X-FileName: {row.get('file_name', '')}\n"
            f"Subject: {row.get('subject', '')}\n\n"
            f"{row.get('body', '')}"
        )
        emails.append(
            {
                "id": row.get("message_id", f"enron_{item['row_idx']}"),
                "subject": row.get("subject", ""),
                "raw_message": raw_message,
                "raw_body": row.get("body", ""),
            }
        )
    cache_file.write_text(json.dumps(emails, indent=2), encoding="utf-8")
    return emails


def fetch_doclaynet_slice(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offsets: tuple[int, ...] = (0, 20, 40, 60, 80, 100),
    per_offset: int = 2,
) -> tuple[list[dict[str, Any]], Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = cache_dir / "doclaynet_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / f"doclaynet_slice_{len(offsets) * per_offset}.json"
    if meta_file.exists():
        records = json.loads(meta_file.read_text(encoding="utf-8"))
        if all(Path(r["pdf_path"]).exists() for r in records):
            return records, pdf_dir

    records: list[dict[str, Any]] = []
    idx = 0
    for offset in offsets:
        url = (
            f"{HF_ROWS_API}?dataset=docling-project%2FDocLayNet-v1.2"
            f"&config=default&split=test&offset={offset}&length={per_offset}"
        )
        payload = _fetch_json(url)
        for item in payload.get("rows", []):
            row = item["row"]
            meta = row.get("metadata", {})
            orig_name = str(meta.get("original_filename", f"doc_{idx}.pdf"))
            safe_name = "".join(
                ch if ch.isalnum() or ch in "._-" else "_" for ch in orig_name
            )
            pdf_path = pdf_dir / f"{idx:02d}_{safe_name}"
            if not pdf_path.suffix.lower() == ".pdf":
                pdf_path = pdf_path.with_suffix(".pdf")

            pdf_field = row.get("pdf")
            if isinstance(pdf_field, str) and pdf_field:
                pdf_bytes = base64.b64decode(pdf_field)
                pdf_path.write_bytes(pdf_bytes)

            cell_lines: list[str] = []
            for group in row.get("pdf_cells", []) or []:
                group_texts = [
                    str(cell.get("text", "")).strip()
                    for cell in group
                    if isinstance(cell, dict) and str(cell.get("text", "")).strip()
                ]
                if group_texts:
                    cell_lines.append(" ".join(group_texts))

            records.append(
                {
                    "index": idx,
                    "original_filename": orig_name,
                    "doc_category": str(meta.get("doc_category", "unknown")),
                    "page_no": int(meta.get("page_no", 1)),
                    "category_ids": row.get("category_id", []),
                    "pdf_cells_text": "\n".join(cell_lines),
                    "pdf_path": str(pdf_path),
                }
            )
            idx += 1

    meta_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records, pdf_dir


def train_or_load_bpe(
    training_texts: list[str],
    cache_path: Path = DEFAULT_CACHE_DIR / "bpe_vocab_1024.json",
    vocab_size: int = 1024,
    force_retrain: bool = False,
) -> ByteLevelBPE:
    if cache_path.exists() and not force_retrain:
        return ByteLevelBPE.load(cache_path)
    corpus = "\n\n".join([DEFAULT_TRAINING_CORPUS, *training_texts])
    bpe = ByteLevelBPE().train(corpus, vocab_size=vocab_size, min_freq=2)
    bpe.save(cache_path)
    return bpe


def benchmark_enron(
    bpe: ByteLevelBPE, emails: list[dict[str, Any]], rules: SanitizerRules
) -> dict[str, Any]:
    total_raw_tok = 0
    total_clean_tok = 0
    total_raw_bytes = 0
    total_clean_bytes = 0
    per_email: list[dict[str, Any]] = []

    for email in emails:
        raw = email["raw_message"]
        cleaned = sanitize_text(raw, rules=rules).cleaned_text
        rep = compare_raw_vs_clean(bpe, raw, cleaned)
        total_raw_tok += rep.raw_tokens
        total_clean_tok += rep.clean_tokens
        total_raw_bytes += rep.raw_utf8_bytes
        total_clean_bytes += rep.clean_utf8_bytes
        per_email.append(
            {
                "id": email["id"],
                "raw_tokens": rep.raw_tokens,
                "clean_tokens": rep.clean_tokens,
                "tokens_saved": rep.tokens_saved,
                "tokens_saved_pct": rep.tokens_saved_pct,
            }
        )

    n = len(emails) or 1
    saved = total_raw_tok - total_clean_tok
    return {
        "email_count": len(emails),
        "total_raw_tokens": total_raw_tok,
        "total_clean_tokens": total_clean_tok,
        "total_tokens_saved": saved,
        "avg_tokens_saved_per_email": round(saved / n, 2),
        "tokens_saved_pct": round(100.0 * saved / total_raw_tok, 2)
        if total_raw_tok
        else 0.0,
        "raw_bytes_per_token": round(total_raw_bytes / total_raw_tok, 3)
        if total_raw_tok
        else 0.0,
        "clean_bytes_per_token": round(total_clean_bytes / total_clean_tok, 3)
        if total_clean_tok
        else 0.0,
        "samples": per_email[:10],
    }


def benchmark_doclaynet_pdfs(
    bpe: ByteLevelBPE,
    doc_records: list[dict[str, Any]],
    pdf_dir: Path,
    rules: SanitizerRules,
) -> dict[str, Any]:
    engine_summary: dict[str, Any] = {}
    for engine in SUPPORTED_ENGINES:
        if engine == "pymupdf":
            extracted = batch_extract_folder(pdf_dir, engine="pymupdf", max_workers=2)
        else:
            extracted = [
                extract_pdf(Path(r["pdf_path"]), engine=engine)
                for r in doc_records
                if Path(r["pdf_path"]).exists()
            ]

        total_raw_tok = 0
        total_clean_tok = 0
        total_raw_bytes = 0
        total_clean_bytes = 0
        total_ms = 0.0
        per_file: list[dict[str, Any]] = []

        for res in extracted:
            raw_text = res.full_text
            cleaned_text = sanitize_text(pages=list(res.pages), rules=rules).cleaned_text
            rep = compare_raw_vs_clean(bpe, raw_text, cleaned_text)
            total_raw_tok += rep.raw_tokens
            total_clean_tok += rep.clean_tokens
            total_raw_bytes += rep.raw_utf8_bytes
            total_clean_bytes += rep.clean_utf8_bytes
            total_ms += res.elapsed_ms
            per_file.append(
                {
                    "file": res.source_name,
                    "elapsed_ms": res.elapsed_ms,
                    "raw_tokens": rep.raw_tokens,
                    "clean_tokens": rep.clean_tokens,
                    "tokens_saved": rep.tokens_saved,
                    "raw_bytes_per_token": rep.raw_bytes_per_token,
                    "clean_bytes_per_token": rep.clean_bytes_per_token,
                }
            )

        n_files = len(extracted) or 1
        saved = total_raw_tok - total_clean_tok
        engine_summary[engine] = {
            "file_count": len(extracted),
            "total_elapsed_ms": round(total_ms, 2),
            "avg_elapsed_ms": round(total_ms / n_files, 2),
            "total_raw_tokens": total_raw_tok,
            "total_clean_tokens": total_clean_tok,
            "total_tokens_saved": saved,
            "avg_tokens_saved_per_file": round(saved / n_files, 2),
            "tokens_saved_pct": round(100.0 * saved / total_raw_tok, 2)
            if total_raw_tok
            else 0.0,
            "raw_bytes_per_token": round(total_raw_bytes / total_raw_tok, 3)
            if total_raw_tok
            else 0.0,
            "clean_bytes_per_token": round(total_clean_bytes / total_clean_tok, 3)
            if total_clean_tok
            else 0.0,
            "files": per_file,
        }

    cells_raw_tok = 0
    cells_clean_tok = 0
    cells_raw_bytes = 0
    cells_clean_bytes = 0
    for rec in doc_records:
        raw_cells = rec["pdf_cells_text"]
        clean_cells = sanitize_text(raw_cells, rules=rules).cleaned_text
        rep = compare_raw_vs_clean(bpe, raw_cells, clean_cells)
        cells_raw_tok += rep.raw_tokens
        cells_clean_tok += rep.clean_tokens
        cells_raw_bytes += rep.raw_utf8_bytes
        cells_clean_bytes += rep.clean_utf8_bytes

    saved_cells = cells_raw_tok - cells_clean_tok
    engine_summary["doclaynet_pdf_cells_json"] = {
        "file_count": len(doc_records),
        "total_raw_tokens": cells_raw_tok,
        "total_clean_tokens": cells_clean_tok,
        "total_tokens_saved": saved_cells,
        "avg_tokens_saved_per_file": round(saved_cells / (len(doc_records) or 1), 2),
        "tokens_saved_pct": round(100.0 * saved_cells / cells_raw_tok, 2)
        if cells_raw_tok
        else 0.0,
        "raw_bytes_per_token": round(cells_raw_bytes / cells_raw_tok, 3)
        if cells_raw_tok
        else 0.0,
        "clean_bytes_per_token": round(cells_clean_bytes / cells_clean_tok, 3)
        if cells_clean_tok
        else 0.0,
    }
    return engine_summary


def run_benchmark(
    out_dir: Path = DEFAULT_RESULTS_DIR,
    enron_count: int = 40,
    vocab_size: int = 1024,
    force_retrain: bool = False,
) -> dict[str, Any]:
    rules = SanitizerRules.from_json()
    emails = fetch_enron_slice(count=enron_count)
    doc_records, pdf_dir = fetch_doclaynet_slice()

    training_texts = [
        sanitize_text(e["raw_message"], rules=rules).cleaned_text for e in emails[:25]
    ] + [
        sanitize_text(r["pdf_cells_text"], rules=rules).cleaned_text for r in doc_records
    ]
    bpe = train_or_load_bpe(
        training_texts,
        cache_path=DEFAULT_CACHE_DIR / f"bpe_vocab_{vocab_size}.json",
        vocab_size=vocab_size,
        force_retrain=force_retrain,
    )

    enron_stats = benchmark_enron(bpe, emails, rules)
    pdf_stats = benchmark_doclaynet_pdfs(bpe, doc_records, pdf_dir, rules)
    multilingual_clean = [asdict(r) for r in run_multilingual_check(bpe, "clean")]
    multilingual_noisy = [asdict(r) for r in run_multilingual_check(bpe, "noisy")]

    summary = {
        "vocab_size": bpe.vocab_size,
        "enron_emails": enron_stats,
        "doclaynet_pdfs": pdf_stats,
        "multilingual_clean": multilingual_clean,
        "multilingual_noisy": multilingual_noisy,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "benchmark_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    console = Console()

    enron = summary["enron_emails"]
    t_enron = Table(title=f"Enron Email Slice ({enron['email_count']} emails, BPE vocab={summary['vocab_size']})")
    t_enron.add_column("Raw Tokens", justify="right")
    t_enron.add_column("Cleaned Tokens", justify="right")
    t_enron.add_column("Tokens Saved / Email", justify="right", style="green")
    t_enron.add_column("Tax Eliminated", justify="right", style="green")
    t_enron.add_column("Raw Bytes/Tok", justify="right")
    t_enron.add_column("Clean Bytes/Tok", justify="right")
    t_enron.add_row(
        str(enron["total_raw_tokens"]),
        str(enron["total_clean_tokens"]),
        f"{enron['avg_tokens_saved_per_email']:.1f}",
        f"{enron['tokens_saved_pct']:.1f}%",
        f"{enron['raw_bytes_per_token']:.3f}",
        f"{enron['clean_bytes_per_token']:.3f}",
    )
    console.print(t_enron)

    t_pdf = Table(title="DocLayNet-v1.2 PDF Extractor Comparison (Raw vs. Sanitized)")
    t_pdf.add_column("Extractor", style="cyan")
    t_pdf.add_column("Files", justify="right")
    t_pdf.add_column("Avg ms", justify="right")
    t_pdf.add_column("Raw Tok", justify="right")
    t_pdf.add_column("Clean Tok", justify="right")
    t_pdf.add_column("Saved / File", justify="right", style="green")
    t_pdf.add_column("Saved %", justify="right", style="green")
    t_pdf.add_column("Raw B/Tok", justify="right")
    t_pdf.add_column("Clean B/Tok", justify="right")
    for name, stats in summary["doclaynet_pdfs"].items():
        t_pdf.add_row(
            name,
            str(stats["file_count"]),
            f"{stats.get('avg_elapsed_ms', 0.0):.1f}",
            str(stats["total_raw_tokens"]),
            str(stats["total_clean_tokens"]),
            f"{stats['avg_tokens_saved_per_file']:.1f}",
            f"{stats['tokens_saved_pct']:.1f}%",
            f"{stats['raw_bytes_per_token']:.3f}",
            f"{stats['clean_bytes_per_token']:.3f}",
        )
    console.print(t_pdf)

    t_multi = Table(title="Multilingual Fragmentation Check (English vs. Tagalog & Cebuano)")
    t_multi.add_column("Language", style="cyan")
    t_multi.add_column("Tokens", justify="right")
    t_multi.add_column("Fertility (tok/word)", justify="right")
    t_multi.add_column("UTF-8 Bytes/Tok", justify="right")
    t_multi.add_column("Single-Byte %", justify="right")
    t_multi.add_column("Tax vs EN", justify="right", style="yellow")
    for row in summary["multilingual_clean"]:
        t_multi.add_row(
            row["language"],
            str(row["tokens"]),
            f"{row['fertility']:.2f}",
            f"{row['bytes_per_token']:.3f}",
            f"{row['single_byte_pct']:.1f}%",
            f"{row['tax_vs_english']:.2f}x",
        )
    console.print(t_multi)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark raw vs. cleaned tokens on Enron emails and DocLayNet-v1.2 PDFs."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--enron-count", type=int, default=40)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    summary = run_benchmark(
        out_dir=args.out_dir,
        enron_count=args.enron_count,
        vocab_size=args.vocab_size,
        force_retrain=args.retrain,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
