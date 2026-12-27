# doc-context-tax-debugger

A from-scratch, pure-Python byte-level **Byte-Pair Encoding (BPE)** engine and document sanitization workbench that measures how messy real-world PDFs, OCR line wraps, ASCII tables, and email quote chains waste LLM context window tokens.

> **Sister Project:** Built as the applied document-extraction companion to [`bpe-fertility-debugger`](https://github.com/codexversailles/bpe-fertility-debugger) — where `bpe-fertility-debugger` explores *foundational BPE merge trees, LLM character-level failure probes, and multilingual fertility tax*, **`doc-context-tax-debugger`** applies pure-Python byte-level BPE to messy **Enron emails and DocLayNet-v1.2 PDFs** and exports Rust-compatible sanitizer contracts for Filewell's pre-index pipeline.

## Pipeline Overview

```text
+--------------------+    +----------------------+    +-----------------------+    +--------------+    +---------------+
|   1. Raw Sources   |    |  2. PDF Extractors   |    | 3. Filewell Sanitizers|    | 4. Pure BPE  |    |  5. Metrics   |
+--------------------+    +----------------------+    +-----------------------+    +--------------+    +---------------+
| Enron Emails (40)  |--->| PyMuPDF (ProcessPool)|--->| Headers & Footers     |--->| Byte-level   |--->| Tokens saved  |
| DocLayNet PDFs (12)|    | pdfplumber (tables)  |    | Email Quotes & MIME   |    | vocab=1,024  |    | Bytes / token |
| User Uploads       |    | pypdf (pure Python)  |    | De-hyphen + Tables    |    | Merge trace  |    | EN / TL / CEB |
+--------------------+    +----------------------+    +-----------------------+    +--------------+    +---------------+
                                                                 |
                                                                 v
                                    contracts/text_sanitizer_rules.json (Rust regex-safe)
                                    contracts/sanitizer_cases.json (10 golden vectors)
```

## Purpose

Before a document ever reaches an LLM, raw extraction noise silently inflates token counts and degrades token density:

- **Legacy email headers & forwarded quote chains** (`Message-ID`, `X-*`, `-----Original Message-----`, `>>`) routinely account for **80–90%+** of raw tokens in corporate email archives.
- **PDF column line-wrap hyphens** (`finan-\ncial`, `infra-\nstructure`) shatter common words into subwords and single UTF-8 bytes.
- **Repeated page headers, footers, and page numbers** multiply across every page of a financial report or manual.
- **ASCII table borders, dot leaders, and wide column padding** burn dozens of tokens per row on punctuation and whitespace.

This repository trains a transparent byte-level BPE tokenizer from scratch (**pure Python + `regex`**, zero `tiktoken` or Hugging Face `tokenizers` inside the core engine), quantifies exact **tokens saved per file** and **UTF-8 bytes/token** across three PDF extractors (`PyMuPDF`, `pdfplumber`, `pypdf`), and packages the sanitizer rules + golden test vectors for direct handoff to **Filewell's Rust pre-index pipeline**.

## Live Benchmark Results

```text
RAW vs. CLEANED TOKENS (Pure-Python BPE, vocab=1,024)
---------------------------------------------------------------------------
Enron (40 emails)     RAW   [##############################] 31,401
                      CLEAN [###                           ]  2,994  (-90.5%)

PyMuPDF (12 PDFs)     RAW   [###############               ] 16,158
                      CLEAN [#############                 ] 13,500  (-16.4%)

pdfplumber (12 PDFs)  RAW   [###############               ] 15,645
                      CLEAN [############                  ] 12,974  (-17.1%)

pypdf (12 PDFs)       RAW   [###############               ] 15,930
                      CLEAN [#############                 ] 13,304  (-16.5%)

pdf_cells JSON (12)   RAW   [##############                ] 15,173
                      CLEAN [############                  ] 12,620  (-16.8%)
```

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

```text
TOKENS (lower is better)                  UTF-8 BYTES / TOKEN (higher is better)
--------------------------------------    --------------------------------------
English  [##########         ] 48 (1.00x) English  [##################  ] 3.125
Tagalog  [###################] 92 (1.92x) Tagalog  [##########          ] 1.707
Cebuano  [################## ] 90 (1.88x) Cebuano  [#########           ] 1.633

Single-byte fallback %:  English 20.8%  |  Tagalog 41.3%  |  Cebuano 46.7%
```

| Language | Tokens | Fertility (tok/word) | UTF-8 Bytes/Tok | Single-Byte Fallback % | Tax vs. English |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **English** | 48 | 2.67 | 3.125 | 20.8% | **1.00x** |
| **Tagalog** | 92 | 4.00 | 1.707 | 41.3% | **1.92x** |
| **Cebuano** | 90 | 4.09 | 1.633 | 46.7% | **1.88x** |

## Critical Gotcha: PyMuPDF Multithreading

> **PyMuPDF (`pymupdf` / `fitz`) does not support multithreading inside a single process.**  
> Sharing or opening PDF documents across Python threads (`ThreadPoolExecutor`) can corrupt MuPDF's underlying C state or crash the process. When batch-scanning a folder of PDFs, always isolate work in **separate worker processes** via `concurrent.futures.ProcessPoolExecutor` (implemented in `src/bpe_tax/pdf_extract.py:batch_extract_folder`).

## Filewell Rust Handoff

- [`contracts/text_sanitizer_rules.json`](contracts/text_sanitizer_rules.json) defines the exact stage order, thresholds, and regex patterns using **Rust `regex`-crate-compatible linear-time syntax** (verified by `tests/test_cleaners_contracts.py` to contain zero PCRE lookarounds or backreferences).
- [`contracts/sanitizer_cases.json`](contracts/sanitizer_cases.json) provides 10 golden input/output contract vectors covering line-wrap de-hyphenation (including compound-prefix preservation), Enron headers & quote chains, repeated multi-page headers/footers, ASCII/dot-leader table normalization, and combined messy documents so Filewell's Rust pre-index pipeline can assert byte-for-byte parity.

## Project Layout

```text
doc-context-tax-debugger/
├── src/bpe_tax/
│   ├── bpe.py          # <250 lines, heavily commented pure-Python + regex byte-level BPE
│   ├── cleaners.py     # Modular cleaners driven by contracts/text_sanitizer_rules.json
│   ├── pdf_extract.py  # PyMuPDF, pdfplumber, pypdf + ProcessPoolExecutor batch scanner
│   └── trace.py        # Context Tax metrics, token chips, Rich tables, EN/TL/CEB check
├── app/
│   └── streamlit_app.py # Visual side-by-side raw vs. cleaned token-boundary inspector
├── benchmarks/
│   └── before_after_tokens.py
├── contracts/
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

### Run the live Enron + DocLayNet-v1.2 benchmark

```powershell
python -m benchmarks.before_after_tokens
```

### Launch the Streamlit visual token-boundary inspector

```powershell
streamlit run app\streamlit_app.py
```
