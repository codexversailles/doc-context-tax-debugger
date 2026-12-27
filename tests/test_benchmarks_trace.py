from __future__ import annotations

import json
from pathlib import Path

from bpe_tax.bpe import ByteLevelBPE
from bpe_tax.cleaners import SanitizerRules, sanitize_text
from bpe_tax.trace import (
    DEFAULT_TRAINING_CORPUS,
    annotate_tokens,
    compare_raw_vs_clean,
    run_multilingual_check,
)

CASES_PATH = (
    Path(__file__).resolve().parents[1] / "contracts" / "sanitizer_cases.json"
)


def test_sanitizer_reduces_tokens_and_improves_bytes_per_token() -> None:
    bpe = ByteLevelBPE().train(DEFAULT_TRAINING_CORPUS * 4, vocab_size=420, min_freq=2)
    rules = SanitizerRules.from_json()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    combined = next(c for c in cases if c["id"] == "combined_messy_multipage_document")

    san = sanitize_text(pages=combined["pages"], rules=rules)
    report = compare_raw_vs_clean(bpe, san.raw_text, san.cleaned_text)

    assert report.tokens_saved > 0
    assert report.tokens_saved_pct > 20.0
    assert report.clean_bytes_per_token >= report.raw_bytes_per_token

    chips = annotate_tokens(bpe, san.raw_text)
    assert len(chips) == report.raw_tokens


def test_multilingual_check_quantifies_tagalog_and_cebuano_tax() -> None:
    bpe = ByteLevelBPE().train(DEFAULT_TRAINING_CORPUS * 4, vocab_size=420, min_freq=2)
    rows = run_multilingual_check(bpe, variant="clean")
    by_code = {r.code: r for r in rows}

    assert set(by_code) == {"en", "tl", "ceb"}
    assert by_code["en"].tax_vs_english == 1.0
    assert by_code["tl"].tax_vs_english > 1.0
    assert by_code["ceb"].tax_vs_english > 1.0
    assert by_code["en"].bytes_per_token > by_code["ceb"].bytes_per_token
