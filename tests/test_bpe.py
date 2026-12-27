from __future__ import annotations

from pathlib import Path

from bpe_tax.bpe import ByteLevelBPE

BPE_SOURCE_PATH = Path(__file__).resolve().parents[1] / "src" / "bpe_tax" / "bpe.py"


def test_bpe_source_stays_under_250_lines_and_has_no_external_tokenizers() -> None:
    content = BPE_SOURCE_PATH.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert len(lines) < 250
    assert "import tiktoken" not in content
    assert "from tokenizers" not in content
    assert "import tokenizers" not in content
    comment_lines = [ln for ln in lines if ln.strip().startswith("#")]
    assert len(comment_lines) >= 8


def test_bpe_train_encode_decode_lossless_multilingual_roundtrip() -> None:
    corpus = (
        "The quarterly financial report confirms operating margins improved. "
        "Revenue and cash flow increased across all regions. "
    ) * 6
    bpe = ByteLevelBPE().train(corpus, vocab_size=340, min_freq=2)
    assert bpe.vocab_size <= 340
    assert len(bpe.merges) > 20

    samples = [
        "The quarterly financial report confirms operating margins improved.",
        "Kinukumpirma ng ulat pinansyal na nagpabuti ang imprastraktura.",
        "Gikompirmar sa taho sa panalapi ang kasaligan sa sistema.",
        "Total: €1,250.00 — 日本語 🚀\n\tNext line",
    ]
    for sample in samples:
        ids = bpe.encode(sample)
        assert bpe.decode(ids) == sample


def test_bpe_trace_merges_and_json_roundtrip(tmp_path: Path) -> None:
    corpus = "financial infrastructure financial infrastructure report " * 8
    bpe = ByteLevelBPE().train(corpus, vocab_size=310, min_freq=2)

    traces = bpe.trace_merges("financial infrastructure")
    assert len(traces) >= 2
    rebuilt_ids: list[int] = []
    for tr in traces:
        assert len(tr.final_ids) <= len(tr.initial_ids)
        if tr.steps:
            assert tr.steps[-1].tokens_after == tr.final_ids
        rebuilt_ids.extend(tr.final_ids)
    assert rebuilt_ids == bpe.encode("financial infrastructure")

    saved = bpe.save(tmp_path / "vocab.json")
    loaded = ByteLevelBPE.load(saved)
    assert loaded.merges == bpe.merges
    assert loaded.encode("financial infrastructure") == rebuilt_ids
