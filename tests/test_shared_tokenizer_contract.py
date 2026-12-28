from __future__ import annotations

import json
from pathlib import Path

from bpe_tax.bpe import ByteLevelBPE
from bpe_tax.tokenizer_io import (
    DEFAULT_CONTRACTS_DIR,
    SPECIAL_TOKEN_NAMES,
    SharedTokenizer,
    build_special_tokens,
    train_bpe_indexed,
)


def test_indexed_trainer_matches_reference_byte_level_bpe_exact_merges() -> None:
    corpus = (
        "quarterly financial operating report margins cash flow invoice "
        "infrastructure balance sheet memorandum agreement "
    ) * 6
    ref = ByteLevelBPE().train(corpus, vocab_size=340, min_freq=2)
    fast = train_bpe_indexed(corpus, num_merges=340 - 256, min_freq=2)
    assert fast.merges == ref.merges
    probe = "quarterly financial report margins invoice"
    assert fast.encode(probe) == ref.encode(probe)


def test_shared_tokenizer_uint16_roundtrip_and_export_reload(tmp_path: Path) -> None:
    corpus = (
        '{"category":"invoice","iso_date":"2024-11-30"} '
        "quarterly financial report invoice budget memo "
    ) * 8
    bpe = train_bpe_indexed(corpus, num_merges=48, min_freq=2)
    specials = build_special_tokens(total_vocab_size=320)
    tok = SharedTokenizer(bpe=bpe, special_tokens=specials)

    vocab_path, merges_path = tok.export_contract(tmp_path)
    assert vocab_path.exists()
    assert merges_path.exists()

    reloaded = SharedTokenizer.from_contract(tmp_path)
    samples = [
        '{"category":"invoice","iso_date":"2024-11-30","needs_review":false}',
        "Kinukumpirma ng ulat pinansyal — €1,250.00 🚀\n\tTab",
        "",
    ]
    for sample in samples:
        ids = reloaded.encode(sample, add_bos=True, add_eos=True)
        assert ids[0] == reloaded.bos_id
        assert ids[-1] == reloaded.eos_id
        assert all(0 <= tid < reloaded.vocab_size <= 65535 for tid in ids)
        raw_u16 = reloaded.encode_uint16(sample, add_bos=True, add_eos=True)
        assert len(raw_u16) == 2 * len(ids)
        assert reloaded.decode_uint16(raw_u16, skip_special_tokens=True) == sample
        with_specials = reloaded.decode(ids, skip_special_tokens=False)
        assert with_specials == f"<|bos|>{sample}<|eos|>"


def test_exported_4096_contract_artifacts_are_valid_and_uint16_lossless() -> None:
    vocab_path = DEFAULT_CONTRACTS_DIR / "vocab.json"
    merges_path = DEFAULT_CONTRACTS_DIR / "merges.txt"
    assert vocab_path.exists(), "contracts/vocab.json must be exported"
    assert merges_path.exists(), "contracts/merges.txt must be exported"

    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert raw["vocab_size"] == 4096
    assert raw["id_dtype"] == "uint16"
    assert raw["base_byte_count"] == 256
    assert raw["merge_count"] == 4096 - 256 - len(SPECIAL_TOKEN_NAMES)
    assert len(raw["special_tokens"]) == len(SPECIAL_TOKEN_NAMES)

    tok = SharedTokenizer.from_contract(DEFAULT_CONTRACTS_DIR)
    assert tok.vocab_size == 4096
    samples = [
        '{"tool":"propose_move","args":{"old_path":"inbox/scan_01.pdf","target_folder":"finance/invoices/2025"}}',
        "Subject: Q4 Operating Budget Review\nPlease see the attached balance sheet for $421,000.00.",
        "Gikompirmar sa taho sa panalapi ang kasaligan sa sistema — 2026-12-28.",
    ]
    for sample in samples:
        buf = tok.encode_uint16(sample, add_bos=True, add_eos=True)
        assert tok.decode_uint16(buf, skip_special_tokens=True) == sample
