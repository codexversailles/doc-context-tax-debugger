from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

from rich.console import Console

from bpe_tax.cleaners import SanitizerRules, sanitize_text
from bpe_tax.tokenizer_io import (
    DEFAULT_CONTRACTS_DIR,
    SPECIAL_TOKEN_NAMES,
    SharedTokenizer,
    build_special_tokens,
    train_bpe_indexed,
)
from bpe_tax.trace import DEFAULT_TRAINING_CORPUS, MULTILINGUAL_PARALLEL_SAMPLES

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "hf_slices"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"

STRUCTURED_DOMAIN_SEED = """
{"category":"invoice","iso_date":"2024-11-30","target_folder":"finance/invoices/2024","suggested_filename":"2024-11-30_vendor_invoice.pdf","confidence":0.95,"needs_review":false}
{"category":"budget","iso_date":null,"target_folder":"finance/budgets","suggested_filename":"undated_operating_budget.pdf","confidence":0.88,"needs_review":true}
{"tool":"search_files","args":{"query":"vendor invoice delayed during audit","top_k":5}}
{"tool":"propose_move","args":{"old_path":"inbox/scan_01.pdf","target_folder":"finance/invoices/2025","suggested_filename":"2025-03-14_northwind_invoice.pdf"}}
{"tool":"flag_dups","args":{"folder":"inbox","threshold":0.75}}
{"tool":"ask_user","args":{"reason":"ambiguous folder target","question":"Move old receipts to archive or finance?"}}
{"tool":"cannot_answer","args":{"reason":"out_of_scope_request"}}
advertisement budget email file_folder form handwritten invoice letter memo news_article presentation questionnaire resume scientific_publication scientific_report specification other
.pdf .png .jpg .jpeg .tiff .txt .eml .md .csv .json .docx .xlsx
USD EUR GBP PHP CAD AUD JPY CHF YYYY-MM-DD
"""


def _fetch_json(url: str, timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "doc-context-tax-debugger/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_enron_texts(cache_dir: Path, count: int = 240) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"enron_train_texts_{count}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    texts: list[str] = []
    batch_size = 80
    for offset in range(0, count, batch_size):
        length = min(batch_size, count - offset)
        url = (
            f"{HF_ROWS_API}?dataset=corbt%2Fenron-emails"
            f"&config=default&split=train&offset={offset}&length={length}"
        )
        payload = _fetch_json(url)
        for item in payload.get("rows", []):
            row = item["row"]
            subject = str(row.get("subject", "")).strip()
            body = str(row.get("body", "")).strip()
            combined = f"Subject: {subject}\n\n{body}" if subject else body
            if combined:
                texts.append(combined)
    cache_file.write_text(json.dumps(texts), encoding="utf-8")
    return texts


def fetch_doclaynet_cell_texts(cache_dir: Path, count: int = 40) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"doclaynet_train_cells_{count}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    texts: list[str] = []
    stride = 15
    fetched = 0
    offset = 0
    while fetched < count:
        length = min(5, count - fetched)
        url = (
            f"{HF_ROWS_API}?dataset=docling-project%2FDocLayNet-v1.2"
            f"&config=default&split=test&offset={offset}&length={length}"
        )
        payload = _fetch_json(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            cell_lines: list[str] = []
            for group in item["row"].get("pdf_cells", []) or []:
                group_texts = [
                    str(cell.get("text", "")).strip()
                    for cell in group
                    if isinstance(cell, dict) and str(cell.get("text", "")).strip()
                ]
                if group_texts:
                    cell_lines.append(" ".join(group_texts))
            if cell_lines:
                texts.append("\n".join(cell_lines))
            fetched += 1
            if fetched >= count:
                break
        offset += stride
    cache_file.write_text(json.dumps(texts), encoding="utf-8")
    return texts


def train_and_export_shared_tokenizer(
    *,
    vocab_size: int = 4096,
    enron_count: int = 240,
    doclaynet_count: int = 40,
    contracts_dir: Path = DEFAULT_CONTRACTS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    console = Console()
    rules = SanitizerRules.from_json()
    t0 = time.perf_counter()

    console.print(
        f"Loading training corpus ({enron_count} Enron emails + {doclaynet_count} DocLayNet text pages)..."
    )
    enron_raw = fetch_enron_texts(cache_dir, count=enron_count)
    doclaynet_raw = fetch_doclaynet_cell_texts(cache_dir, count=doclaynet_count)

    cleaned_docs = [
        sanitize_text(txt, rules=rules).cleaned_text for txt in enron_raw
    ] + [
        sanitize_text(txt, rules=rules).cleaned_text for txt in doclaynet_raw
    ]
    multilingual_texts = [
        row["clean"]
        for row in MULTILINGUAL_PARALLEL_SAMPLES
    ] * 4
    corpus = "\n\n".join(
        [
            DEFAULT_TRAINING_CORPUS,
            STRUCTURED_DOMAIN_SEED * 6,
            *multilingual_texts,
            *(t for t in cleaned_docs if t.strip()),
        ]
    )

    target_merges = vocab_size - 256 - len(SPECIAL_TOKEN_NAMES)
    console.print(
        f"Training byte-level BPE on {len(corpus):,} chars ({len(cleaned_docs)} cleaned docs) -> {target_merges} merges..."
    )
    t_train = time.perf_counter()
    bpe = train_bpe_indexed(corpus, num_merges=target_merges, min_freq=2)
    train_s = time.perf_counter() - t_train

    specials = build_special_tokens(total_vocab_size=vocab_size)
    shared = SharedTokenizer(bpe=bpe, special_tokens=specials)
    vocab_path, merges_path = shared.export_contract(contracts_dir)

    reloaded = SharedTokenizer.from_contract(contracts_dir)
    sample = "Invoice #4092 dated 2025-03-14 — €1,250.00 | Kinukumpirma sa ulat pinansyal."
    u16_bytes = reloaded.encode_uint16(sample, add_bos=True, add_eos=True)
    assert reloaded.decode_uint16(u16_bytes, skip_special_tokens=True) == sample

    total_s = time.perf_counter() - t0
    stats = {
        "vocab_size": reloaded.vocab_size,
        "base_bytes": 256,
        "merges_learned": len(reloaded.bpe.merges),
        "special_tokens": len(reloaded.special_tokens),
        "corpus_chars": len(corpus),
        "cleaned_docs": len(cleaned_docs),
        "train_seconds": round(train_s, 2),
        "total_seconds": round(total_s, 2),
        "vocab_json_kb": round(vocab_path.stat().st_size / 1024.0, 1),
        "merges_txt_kb": round(merges_path.stat().st_size / 1024.0, 1),
    }
    console.print(
        f"[green]Exported[/green] {vocab_path.name} ({stats['vocab_json_kb']} KB) + "
        f"{merges_path.name} ({stats['merges_txt_kb']} KB) | "
        f"vocab={stats['vocab_size']} ({stats['merges_learned']} merges + {stats['special_tokens']} specials) "
        f"in {stats['train_seconds']}s"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and export shared 4096-vocab BPE contracts (vocab.json + merges.txt)."
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--enron-count", type=int, default=240)
    parser.add_argument("--doclaynet-count", type=int, default=40)
    parser.add_argument("--contracts-dir", type=Path, default=DEFAULT_CONTRACTS_DIR)
    args = parser.parse_args()
    train_and_export_shared_tokenizer(
        vocab_size=args.vocab_size,
        enron_count=args.enron_count,
        doclaynet_count=args.doclaynet_count,
        contracts_dir=args.contracts_dir,
    )


if __name__ == "__main__":
    main()
