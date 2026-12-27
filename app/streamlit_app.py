from __future__ import annotations

import html
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

from bpe_tax.bpe import ByteLevelBPE
from bpe_tax.cleaners import SanitizerRules, sanitize_text
from bpe_tax.pdf_extract import extract_all_engines
from bpe_tax.trace import (
    DEFAULT_TRAINING_CORPUS,
    MULTILINGUAL_PARALLEL_SAMPLES,
    TokenChip,
    annotate_tokens,
    compare_raw_vs_clean,
    format_token_display,
    run_multilingual_check,
)

CASES_PATH = REPO_ROOT / "contracts" / "sanitizer_cases.json"
CACHED_BPE_PATH = REPO_ROOT / ".cache" / "hf_slices" / "bpe_vocab_1024.json"

CATEGORY_COLORS = {
    "merged_word": ("#dafbe1", "#116329", "#82e596"),
    "subword_fragment": ("#ddf4ff", "#0550ae", "#80ccff"),
    "whitespace_or_border": ("#fff8c5", "#7d4e00", "#eed888"),
    "raw_byte_fallback": ("#ffebe9", "#a40e26", "#ff8182"),
}


@st.cache_resource
def load_bpe_model(vocab_size: int) -> ByteLevelBPE:
    if vocab_size == 1024 and CACHED_BPE_PATH.exists():
        return ByteLevelBPE.load(CACHED_BPE_PATH)
    cases_data = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    extra = [c["expected_output"] for c in cases_data]
    corpus = "\n\n".join([DEFAULT_TRAINING_CORPUS, *extra])
    return ByteLevelBPE().train(corpus, vocab_size=vocab_size, min_freq=2)


def render_token_chips_html(chips: list[TokenChip], max_chips: int = 450) -> str:
    rendered: list[str] = []
    for chip in chips[:max_chips]:
        bg, fg, border = CATEGORY_COLORS[chip.category]
        label = html.escape(chip.display)
        title = html.escape(
            f"id={chip.token_id} | bytes={chip.byte_len} | {chip.category}"
        )
        rendered.append(
            f'<span title="{title}" style="display:inline-block;margin:2px;padding:2px 5px;'
            f'border-radius:4px;background:{bg};color:{fg};border:1px solid {border};'
            f'font-family:monospace;font-size:12px;">{label}</span>'
        )
    if len(chips) > max_chips:
        rendered.append(
            f'<span style="color:#59636e;font-size:12px;">... +{len(chips) - max_chips} more tokens</span>'
        )
    return '<div style="line-height:1.9;padding:8px;border:1px solid #d0d7de;border-radius:6px;background:#fafbfc;">' + "".join(rendered) + "</div>"


def main() -> None:
    st.set_page_config(
        page_title="Document Context Tax Debugger",
        layout="wide",
    )
    st.title("Document Context Tax Debugger")
    st.caption(
        "From-scratch pure-Python byte-level BPE & Filewell sanitizer workbench — "
        "quantifying PDF, OCR, email, and multilingual token fragmentation."
    )

    with st.sidebar:
        st.header("Tokenizer & Sanitizer Rules")
        vocab_size = st.slider("BPE Vocab Size", min_value=320, max_value=1024, value=1024, step=64)
        bpe = load_bpe_model(vocab_size)
        st.caption(f"Active vocab: {bpe.vocab_size} tokens ({bpe.vocab_size - 256} merges)")

        st.subheader("Modular Cleaners")
        en_hf = st.checkbox("Strip repeated headers & footers", value=True)
        en_email = st.checkbox("Strip email headers & quote chains", value=True)
        en_dehy = st.checkbox("De-hyphenate line wraps", value=True)
        en_tbl = st.checkbox("Normalize ASCII / padded tables", value=True)
        en_ws = st.checkbox("Collapse excess whitespace", value=True)

        rules = SanitizerRules.from_json().with_toggles(
            headers_footers=en_hf,
            email=en_email,
            dehyphenate=en_dehy,
            tables=en_tbl,
            collapse_whitespace=en_ws,
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Raw vs. Cleaned Tokens",
            "PDF Extractor Shootout",
            "BPE Merge Tracer",
            "Multilingual Tax (EN / TL / CEB)",
        ]
    )

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    case_map = {c["id"]: c for c in cases}

    with tab1:
        preset = st.selectbox(
            "Load Filewell golden contract case or edit custom text",
            options=["custom", *case_map.keys()],
            index=len(case_map),
        )
        pages_input: list[str] | None = None
        if preset == "custom":
            raw_text = st.text_area(
                "Input document text",
                value=case_map["email_enron_headers_and_forward"]["input"],
                height=200,
            )
        else:
            selected = case_map[preset]
            if "pages" in selected:
                pages_input = selected["pages"]
                raw_text = "\n\n--- PAGE BREAK ---\n\n".join(pages_input)
                st.code(raw_text, language="text")
            else:
                raw_text = st.text_area(
                    f"Input ({selected['description']})",
                    value=selected["input"],
                    height=200,
                )

        san = sanitize_text(
            text="" if pages_input is not None else raw_text,
            rules=rules,
            pages=pages_input,
        )
        report = compare_raw_vs_clean(bpe, san.raw_text, san.cleaned_text)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Tokens", report.raw_tokens)
        c2.metric(
            "Cleaned Tokens",
            report.clean_tokens,
            delta=f"-{report.tokens_saved} ({report.tokens_saved_pct:.1f}%)",
            delta_color="normal",
        )
        c3.metric(
            "UTF-8 Bytes / Token",
            f"{report.clean_bytes_per_token:.2f}",
            delta=f"{report.clean_bytes_per_token - report.raw_bytes_per_token:+.2f}",
        )
        c4.metric(
            "Single-Byte Fallback %",
            f"{report.clean_single_byte_pct:.1f}%",
            delta=f"{report.clean_single_byte_pct - report.raw_single_byte_pct:+.1f}%",
            delta_color="inverse",
        )

        st.markdown(
            "**Legend:** "
            "`Green` merged word (>=4B) · `Blue` subword · "
            "`Yellow` whitespace/table border · `Red` raw single-byte fallback"
        )
        left, right = st.columns(2)
        with left:
            st.subheader(f"Raw Tokens ({report.raw_tokens})")
            st.markdown(
                render_token_chips_html(annotate_tokens(bpe, san.raw_text)),
                unsafe_allow_html=True,
            )
        with right:
            st.subheader(f"Cleaned Tokens ({report.clean_tokens})")
            st.markdown(
                render_token_chips_html(annotate_tokens(bpe, san.cleaned_text)),
                unsafe_allow_html=True,
            )

    with tab2:
        st.info(
            "PyMuPDF concurrency note: PyMuPDF does not support multithreading inside one process; "
            "folder batch scans in `bpe_tax.pdf_extract.batch_extract_folder` isolate workers using `ProcessPoolExecutor`."
        )
        uploaded = st.file_uploader("Upload a digital PDF to benchmark PyMuPDF vs. pdfplumber vs. pypdf", type=["pdf"])
        sample_pdf_dir = REPO_ROOT / ".cache" / "hf_slices" / "doclaynet_pdfs"
        pdf_bytes: bytes | None = None
        pdf_name = "uploaded.pdf"
        if uploaded is not None:
            pdf_bytes = uploaded.read()
            pdf_name = uploaded.name
        elif sample_pdf_dir.exists():
            cached_pdfs = sorted(sample_pdf_dir.glob("*.pdf"))
            if cached_pdfs:
                chosen = st.selectbox("Or pick a cached DocLayNet-v1.2 digital PDF", options=cached_pdfs, format_func=lambda p: p.name)
                pdf_bytes = chosen.read_bytes()
                pdf_name = chosen.name

        if pdf_bytes is not None:
            results = extract_all_engines(pdf_bytes, source_name=pdf_name)
            rows = []
            for eng, res in results.items():
                san_res = sanitize_text(pages=list(res.pages), rules=rules)
                rep = compare_raw_vs_clean(bpe, res.full_text, san_res.cleaned_text)
                rows.append(
                    {
                        "Engine": eng,
                        "Elapsed (ms)": res.elapsed_ms,
                        "Raw Tokens": rep.raw_tokens,
                        "Cleaned Tokens": rep.clean_tokens,
                        "Tokens Saved": rep.tokens_saved,
                        "Saved %": rep.tokens_saved_pct,
                        "Raw Bytes/Tok": rep.raw_bytes_per_token,
                        "Clean Bytes/Tok": rep.clean_bytes_per_token,
                    }
                )
            st.dataframe(rows, use_container_width=True)
        else:
            st.write("Upload a PDF or run `python -m benchmarks.before_after_tokens` to cache DocLayNet-v1.2 samples.")

    with tab3:
        sample_span = st.text_input(
            "Trace exact byte-to-subword BPE merges for any phrase or noise artifact",
            value="finan-\ncial ............ $128,400",
        )
        traces = bpe.trace_merges(sample_span)
        for idx, tr in enumerate(traces):
            final_labels = [format_token_display(p) for p in tr.final_pieces]
            with st.expander(
                f"Chunk {idx + 1}: {repr(tr.chunk_text)} → {len(tr.final_ids)} tokens ({' | '.join(final_labels)})",
                expanded=(idx < 3),
            ):
                if not tr.steps:
                    st.write("No learned merges applied (raw UTF-8 bytes only).")
                else:
                    step_rows = [
                        {
                            "Step": s.step_index,
                            "Rank": s.merge_rank,
                            "Merged Pair": f"{s.pair[0]} + {s.pair[1]} → {s.new_id}",
                            "New Piece": format_token_display(s.merged_bytes),
                            "Tokens Remaining": len(s.tokens_after),
                        }
                        for s in tr.steps
                    ]
                    st.dataframe(step_rows, use_container_width=True)

    with tab4:
        variant = st.radio("Sample variant", options=["clean", "noisy"], horizontal=True)
        m_rows = run_multilingual_check(bpe, variant=variant)
        st.dataframe(
            [
                {
                    "Language": r.language,
                    "Tokens": r.tokens,
                    "Words": r.words,
                    "Fertility (tok/word)": r.fertility,
                    "UTF-8 Bytes/Token": r.bytes_per_token,
                    "Single-Byte %": r.single_byte_pct,
                    "Tax vs English": f"{r.tax_vs_english:.2f}x",
                }
                for r in m_rows
            ],
            use_container_width=True,
        )
        for sample in MULTILINGUAL_PARALLEL_SAMPLES:
            st.markdown(f"**{sample['language']} ({variant})**")
            st.markdown(
                render_token_chips_html(annotate_tokens(bpe, sample[variant])),
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
