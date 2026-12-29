# doc-context-tax-debugger

I built a from-scratch, pure-Python byte-level **Byte-Pair Encoding (BPE)** engine and document sanitization workbench to measure how messy PDFs, OCR line wraps, ASCII tables, and email quote chains waste tokens before any model even reads a file.

> **Sister project:** I built this as the applied document-extraction companion to [`bpe-fertility-debugger`](https://github.com/codexversailles/bpe-fertility-debugger). Where `bpe-fertility-debugger` explores foundational BPE merge trees, character-level failure probes, and multilingual fertility tax, **`doc-context-tax-debugger`** applies pure-Python byte-level BPE to messy **Enron emails and DocLayNet-v1.2 PDFs** and exports Rust-compatible sanitizer contracts and my shared `4,096`-token vocabulary for my standalone Rust desktop app.

## Pipeline overview

![Document sanitization and BPE measurement pipeline](docs/charts/pipeline_v2.svg)

## Why I built this

I started writing these cleaners after realizing 90% of a typical corporate email chain is SMTP routing headers, six nested layers of `-----Original Message-----`, and a mandatory three-paragraph legal footer warning me not to print an email from 2001.

PDFs are barely better. Feeding raw PDF dumps straight into a tokenizer means burning budget on `finan-\ncial` split across columns, forty spaces of ASCII table padding, and the words "Page 4 of 19" repeated nineteen times:

- **Legacy email headers and forwarded quote chains** (`Message-ID`, `X-*`, `-----Original Message-----`, `>>`) routinely eat **80-90%+** of raw tokens in corporate email archives.
- **PDF column line-wrap hyphens** (`finan-\ncial`, `infra-\nstructure`) shatter ordinary words into subwords and stray UTF-8 bytes.
- **Repeated page headers, footers, and page numbers** multiply across every page of a financial report or manual.
- **ASCII table borders, dot leaders, and wide column padding** spend dozens of tokens per row on punctuation and air.

Instead of importing `tiktoken` or Hugging Face `tokenizers`, I wrote a transparent byte-level BPE tokenizer from scratch (**pure Python + `regex`**), measured exact **tokens saved per file** and **UTF-8 bytes/token** across three PDF extractors (`PyMuPDF`, `pdfplumber`, `pypdf`), and exported linear-time sanitizer rules plus golden test vectors for my standalone Rust desktop app's pre-index pipeline.

## Live benchmark results

![Tokens before vs after sanitization](docs/charts/tokens_v2.svg)

I evaluated the cleaners on real slices from [`corbt/enron-emails`](https://huggingface.co/datasets/corbt/enron-emails) (40 emails) and [`docling-project/DocLayNet-v1.2`](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2) (12 digital PDFs + `pdf_cells` JSON) using my pure-Python `ByteLevelBPE` (`vocab_size=1024`):

### 1. Enron email slice (`corbt/enron-emails`, 40 emails)

| Raw tokens | Cleaned tokens | Avg tokens saved / email | Context tax eliminated | Raw UTF-8 bytes/tok | Clean UTF-8 bytes/tok |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 31,401 | 2,994 | **710.2** | **90.5%** | 1.984 | **2.434** |

### 2. DocLayNet-v1.2 digital PDFs (`PyMuPDF` vs. `pdfplumber` vs. `pypdf`, 12 files)

| Extractor | Avg ms / file | Raw tokens | Cleaned tokens | Avg tokens saved / file | Saved % | Raw bytes/tok | Clean bytes/tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyMuPDF** *(primary fast)* | **41.8** | 16,158 | 13,500 | 221.5 | 16.4% | 2.255 | 2.501 |
| **pdfplumber** *(table-aware)* | 265.8 | 15,645 | 12,974 | **222.6** | **17.1%** | 2.323 | **2.593** |
| **pypdf** *(pure Python)* | 70.0 | 15,930 | 13,304 | 218.8 | 16.5% | 2.285 | 2.540 |
| **DocLayNet `pdf_cells` JSON** | - | 15,173 | 12,620 | 212.8 | 16.8% | 2.442 | 2.723 |

### 3. Multilingual fragmentation check (English vs. Tagalog and Cebuano)

![Multilingual parallel sentence comparison](docs/charts/multilingual_v2.svg)

| Language | Tokens | Fertility (tok/word) | UTF-8 bytes/tok | Single-byte fallback % | Tax vs. English |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **English** | 48 | 2.67 | 3.125 | 20.8% | **1.00x** |
| **Tagalog** | 92 | 4.00 | 1.707 | 41.3% | **1.92x** |
| **Cebuano** | 90 | 4.09 | 1.633 | 46.7% | **1.88x** |

## Where this fits in my 6-part stack

| Part | Project | Job in my standalone Rust desktop app | Status |
| :---: | :--- | :--- | :---: |
| **1** | [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) | Find exact and near-duplicate files without merging lookalike templates (`100%` benchmark) | Done |
| **2** | **[`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger)** *(this repo)* | Strip extraction noise (`90.5%` email cut) and export the shared `4,096`-token BPE vocabulary | **Done** |
| **3** | [`scratch-hybrid-file-search`](https://github.com/codexversailles/scratch-hybrid-file-search) | Fast offline search combining SQLite keywords and meaning vectors | Done |
| **4** | [`tiny-doc-router-scratch`](https://github.com/codexversailles/tiny-doc-router-scratch) | Sort, date, and safely rename files offline | Done |
| **5** | `mini-file-action-lm` *(Private)* | Tiny self-built command model turning plain requests into safe JSON plans | Done |
| **6** | `mcp-sandboxed-file-janitor` *(Private)* | Sandboxed runner with confirmation hashes, quarantine, and one-command undo | Done |

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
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

<details>
<summary><strong>Under the hood, PyMuPDF gotcha, and Rust handoff contracts</strong></summary>

### Critical gotcha: PyMuPDF multithreading
I learned the hard way that **PyMuPDF (`pymupdf` / `fitz`) does not support multithreading inside a single process**: sharing or opening PDF handles across Python threads (`ThreadPoolExecutor`) corrupts MuPDF's underlying C state and crashes the interpreter without so much as a polite traceback. When batch-scanning a folder of PDFs, isolate work in **separate worker processes** via `concurrent.futures.ProcessPoolExecutor` (implemented in `src/bpe_tax/pdf_extract.py:batch_extract_folder`).

### Shared tokenizer and Rust handoff contracts
This repository exports both the deterministic text sanitizer contracts and the **shared 4,096-vocab byte-level BPE tokenizer** (`uint16`-safe, zero pretrained weights) consumed by my downstream search, document router, and action-LM repos alongside a single Rust lookup-table tokenizer in my standalone Rust desktop app:

- [`contracts/vocab.json`](contracts/vocab.json) (`181 KB`): exact `4,096`-token table (`0..255` raw UTF-8 bytes stored as lossless hex, `256..4087` learned BPE merges, `4088..4095` reserved special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|sep|>`, `<|doc|>`, `<|query|>`, `<|json|>`, `<|unk|>`), `id_dtype: "uint16"`, and pre-tokenization pattern.
- [`contracts/merges.txt`](contracts/merges.txt) (`52 KB`): integer merge rank table (`left_id right_id new_id`, `3,832` merges trained on 240 sanitized Enron emails + 40 DocLayNet `pdf_cells` pages + structured file-routing primitives) so Rust loads the exact merge map without whitespace-escaping pitfalls.
- [`contracts/text_sanitizer_rules.json`](contracts/text_sanitizer_rules.json): exact stage order, thresholds, and regex patterns using **Rust `regex`-crate-compatible linear-time syntax** (verified by `tests/test_cleaners_contracts.py` to contain zero PCRE lookarounds or backreferences).
- [`contracts/sanitizer_cases.json`](contracts/sanitizer_cases.json): 10 golden input/output contract vectors covering line-wrap de-hyphenation (including compound-prefix preservation), Enron headers and quote chains, repeated multi-page headers/footers, ASCII/dot-leader table normalization, and combined messy documents for byte-for-byte parity testing.

### Project layout
```text
doc-context-tax-debugger/
├── src/bpe_tax/
│   ├── bpe.py          # <250 lines, pure-Python + regex byte-level BPE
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

</details>
