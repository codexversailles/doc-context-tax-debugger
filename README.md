# doc-context-tax-debugger

A from-scratch, pure-Python byte-level **Byte-Pair Encoding (BPE)** engine and document sanitization workbench that measures how messy real-world PDFs, OCR line wraps, ASCII tables, and email quote chains waste LLM context window tokens.

> **Sister Project:** Built as the applied document-extraction companion to [`bpe-fertility-debugger`](https://github.com/codexversailles/bpe-fertility-debugger) — where `bpe-fertility-debugger` explores *foundational BPE merge trees, LLM character-level failure probes, and multilingual fertility tax*, **`doc-context-tax-debugger`** applies pure-Python byte-level BPE to messy **Enron emails and DocLayNet-v1.2 PDFs** and exports Rust-compatible sanitizer contracts for Filewell's pre-index pipeline.

## Pipeline Overview

![Document sanitization and BPE measurement pipeline](docs/charts/pipeline_v2.svg)

## Purpose

Before a document ever reaches an LLM, raw extraction noise silently inflates token counts and degrades token density:

- **Legacy email headers & forwarded quote chains** (`Message-ID`, `X-*`, `-----Original Message-----`, `>>`) routinely account for **80–90%+** of raw tokens in corporate email archives.
- **PDF column line-wrap hyphens** (`finan-\ncial`, `infra-\nstructure`) shatter common words into subwords and single UTF-8 bytes.
- **Repeated page headers, footers, and page numbers** multiply across every page of a financial report or manual.
- **ASCII table borders, dot leaders, and wide column padding** burn dozens of tokens per row on punctuation and whitespace.

This repository trains a transparent byte-level BPE tokenizer from scratch (**pure Python + `regex`**, zero `tiktoken` or Hugging Face `tokenizers` inside the core engine), quantifies exact **tokens saved per file** and **UTF-8 bytes/token** across three PDF extractors (`PyMuPDF`, `pdfplumber`, `pypdf`), and packages the sanitizer rules + golden test vectors for direct handoff to **Filewell's Rust pre-index pipeline**.

## Live Benchmark Results

![Tokens before vs after sanitization](docs/charts/tokens_v2.svg)

Evaluated on real sample slices from [`corbt/enron-emails`](https://huggingface.co/datasets/corbt/enron-emails) (40 emails) and [`docling-project/DocLayNet-v1.2`](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2) (12 digital PDFs + `pdf_cells` JSON) using our pure-Python `ByteLevelBPE` (`vocab_size=1024`):

### 1. Enron Email Slice (`corbt/enron-emails`, 40 emails)

| Raw Tokens | Cleaned Tokens | Avg Tokens Saved / Email | Context Tax Eliminated | Raw UTF-8 Bytes/Tok | Clean UTF-8 Bytes/Tok |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 31,401 | 2,994 | **710.2** | **90.5%** | 1.984 | **2.434** |

### 2. DocLayNet-v1.2 Digital PDFs (`PyMuPDF` vs. `pdfplumber` vs. `pypdf`, 12 files)

| Extractor | Avg ms / File | Raw Tokens | Cleaned Tokens | Avg Tokens Saved / File | Saved % | Raw Bytes/Tok | Clean Bytes/Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyMuPDF** *(primary fast)* | **41.8** | 16,158 | 13,500 | 221.5 | 16.4% | 2.255 | 2.501 |
| **pdfplumber** *(table-aware)* | 265.8 | 15,645 | 12,974 | **222.6** | **17.1%** | 2.323 | **2.593** |
| **pypdf** *(pure Python)* | 70.0 | 15,930 | 13,304 | 218.8 | 16.5% | 2.285 | 2.540 |
| **DocLayNet `pdf_cells` JSON** | — | 15,173 | 12,620 | 212.8 | 16.8% | 2.442 | 2.723 |

### 3. Multilingual Fragmentation Check (English vs. Tagalog & Cebuano)

![Multilingual parallel sentence comparison](docs/charts/multilingual_v2.svg)

| Language | Tokens | Fertility (tok/word) | UTF-8 Bytes/Tok | Single-Byte Fallback % | Tax vs. English |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **English** | 48 | 2.67 | 3.125 | 20.8% | **1.00x** |
| **Tagalog** | 92 | 4.00 | 1.707 | 41.3% | **1.92x** |
| **Cebuano** | 90 | 4.09 | 1.633 | 46.7% | **1.88x** |

## Critical Gotcha: PyMuPDF Multithreading

> **PyMuPDF (`pymupdf` / `fitz`) does not support multithreading inside a single process.**  
> Sharing or opening PDF documents across Python threads (`ThreadPoolExecutor`) can corrupt MuPDF's underlying C state or crash the process. When batch-scanning a folder of PDFs, always isolate work in **separate worker processes** via `concurrent.futures.ProcessPoolExecutor` (implemented in `src/bpe_tax/pdf_extract.py:batch_extract_folder`).

## Shared Tokenizer & Rust Handoff Contracts

This repository exports both the deterministic text sanitizer contracts and the **shared 4,096-vocab byte-level BPE tokenizer** (`uint16`-safe, zero pretrained weights) consumed by downstream retrieval, classification, and tiny action-LM repos and a single Rust lookup-table tokenizer:

- [`contracts/vocab.json`](contracts/vocab.json) (`181 KB`) — exact `4,096`-token table (`0..255` raw UTF-8 bytes stored as lossless hex, `256..4087` learned BPE merges, `4088..4095` reserved special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|sep|>`, `<|doc|>`, `<|query|>`, `<|json|>`, `<|unk|>`), `id_dtype: "uint16"`, and pre-tokenization pattern.
- [`contracts/merges.txt`](contracts/merges.txt) (`52 KB`) — integer merge rank table (`left_id right_id new_id`, `3,832` merges trained on 240 sanitized Enron emails + 40 DocLayNet `pdf_cells` pages + structured file-routing primitives) so Rust loads the exact merge map without whitespace-escaping pitfalls.
- [`contracts/text_sanitizer_rules.json`](contracts/text_sanitizer_rules.json) — exact stage order, thresholds, and regex patterns using **Rust `regex`-crate-compatible linear-time syntax** (verified by `tests/test_cleaners_contracts.py` to contain zero PCRE lookarounds or backreferences).
- [`contracts/sanitizer_cases.json`](contracts/sanitizer_cases.json) — 10 golden input/output contract vectors covering line-wrap de-hyphenation (including compound-prefix preservation), Enron headers & quote chains, repeated multi-page headers/footers, ASCII/dot-leader table normalization, and combined messy documents for byte-for-byte parity testing.

## Project Layout

```text
doc-context-tax-debugger/
├── src/bpe_tax/
│   ├── bpe.py          # <250 lines, heavily commented pure-Python + regex byte-level BPE
│   ├── tokenizer_io.py # SharedTokenizer (uint16 encode/decode, vocab.json + merges.txt IO, indexed BPE trainer)
│   ├── cleaners.py     # Modular cleaners driven by contracts/text_sanitizer_rules.json
│   ├── pdf_extract.py  # PyMuPDF, pdfplumber, pypdf + ProcessPoolExecutor batch scanner
│   └── trace.py        # Context Tax metrics, token chips, Rich tables, EN/TL/CEB check
├── app/
│   └── streamlit_app.py # Visual side-by-side raw vs. cleaned token-boundary inspector
├── benchmarks/
│   ├── before_after_tokens.py
│   └── export_shared_vocab.py # Trains & exports 4096-vocab contracts/vocab.json + merges.txt
├── contracts/
│   ├── vocab.json
│   ├── merges.txt
│   ├── text_sanitizer_rules.json
│   └── sanitizer_cases.json
└── tests/
```

## Quick Start

```powershell
cd C:\Users\eijoj\.gemini\antigravity\scratch\doc-context-tax-debugger
.venv\Scripts\activate
```

### Run tests (100% offline)

```powershell
pytest -v
```

### Re-export the shared 4,096-vocab BPE contracts (`vocab.json` + `merges.txt`)

```powershell
python -m benchmarks.export_shared_vocab --vocab-size 4096
```

### Run the live Enron + DocLayNet-v1.2 benchmark

```powershell
python -m benchmarks.before_after_tokens
```

### Launch the Streamlit visual token-boundary inspector

```powershell
streamlit run app\streamlit_app.py
```
