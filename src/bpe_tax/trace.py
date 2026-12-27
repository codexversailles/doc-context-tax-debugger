from __future__ import annotations

from dataclasses import dataclass
import re

from rich.console import Console
from rich.table import Table

from bpe_tax.bpe import ByteLevelBPE

_WHITESPACE_OR_BORDER = re.compile(r"^[\s+|─━═┌┐└┘├┤┬┴┼\-=.>]+$")

DEFAULT_TRAINING_CORPUS = """
Quarterly Financial Summary and Operating Review
Total revenue increased 12.4 percent year over year to 128.4 million dollars.
Operating income reached 34.2 million dollars with strong cash flow conversion.
Management expects capital expenditures to remain disciplined across all regions.
The board approved the infrastructure investment plan for cloud operations and data platforms.
Customer retention remained above 94 percent across enterprise contracts and annual subscriptions.
Please review the attached schedule and confirm the updated delivery dates before Friday.
Engineering completed the migration to distributed worker processes for batch document parsing.
Each invoice includes itemized line items, tax rates, payment terms, and settlement instructions.
Audit controls verified compliance with reporting standards, privacy policies, and retention rules.
Thank you for your prompt response regarding the quarterly forecast and pricing schedule.
The research paper evaluates layout recognition, table extraction, and text normalization benchmarks.
Results show that removing repeated page headers, footers, and quote chains saves context tokens.
"""

MULTILINGUAL_PARALLEL_SAMPLES: tuple[dict[str, str], ...] = (
    {
        "language": "English",
        "code": "en",
        "clean": (
            "The quarterly financial report confirms that community infrastructure "
            "investments improved reliability and reduced operating costs across all regions."
        ),
        "noisy": (
            "ANNUAL REPORT — PAGE 14\n"
            "The quarterly finan-\ncial report confirms that community infra-\n"
            "structure investments improved reliability ............ 98.4%\n"
            "> From: archive@example.com\n"
            "Page 14 of 40"
        ),
    },
    {
        "language": "Tagalog",
        "code": "tl",
        "clean": (
            "Kinukumpirma ng ulat pinansyal bawat quarter na ang mga pamumuhunan sa "
            "imprastraktura ng komunidad ay nagpabuti ng pagiging maaasahan at nagpababa ng gastos."
        ),
        "noisy": (
            "TAUNANG ULAT — PAHINA 14\n"
            "Kinukumpirma ng ulat pinan-\nsyal bawat quarter na ang mga pamumuhunan sa "
            "imprastrak-\ntura ng komunidad ay nagpabuti ............ 98.4%\n"
            "> From: archive@example.com\n"
            "Page 14 of 40"
        ),
    },
    {
        "language": "Cebuano",
        "code": "ceb",
        "clean": (
            "Gikompirmar sa quarterly nga taho sa panalapi nga ang mga pamuhunan sa "
            "imprastraktura sa komunidad nagpauswag sa kasaligan ug nagpakunhod sa gasto."
        ),
        "noisy": (
            "TUIGANG TAHO — PAHINA 14\n"
            "Gikompirmar sa quarterly nga taho sa pana-\nlapi nga ang mga pamuhunan sa "
            "imprastrak-\ntura sa komunidad nagpauswag ............ 98.4%\n"
            "> From: archive@example.com\n"
            "Page 14 of 40"
        ),
    },
)


@dataclass(frozen=True)
class TokenChip:
    token_id: int
    display: str
    utf8_bytes: bytes
    byte_len: int
    category: str


@dataclass(frozen=True)
class ContextTaxReport:
    raw_tokens: int
    clean_tokens: int
    tokens_saved: int
    tokens_saved_pct: float
    raw_utf8_bytes: int
    clean_utf8_bytes: int
    raw_bytes_per_token: float
    clean_bytes_per_token: float
    raw_single_byte_pct: float
    clean_single_byte_pct: float


@dataclass(frozen=True)
class MultilingualRow:
    language: str
    code: str
    tokens: int
    words: int
    fertility: float
    utf8_bytes: int
    bytes_per_token: float
    single_byte_pct: float
    tax_vs_english: float


def format_token_display(piece: bytes) -> str:
    try:
        decoded = piece.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"\\x{b:02x}" for b in piece)
    return (
        decoded.replace("\n", "↵")
        .replace("\r", "␍")
        .replace("\t", "⇥")
        .replace(" ", "·")
    )


def annotate_tokens(bpe: ByteLevelBPE, text: str) -> list[TokenChip]:
    chips: list[TokenChip] = []
    for tid in bpe.encode(text):
        piece = bpe.token_bytes(tid)
        decoded = piece.decode("utf-8", errors="replace")
        if tid < 256:
            category = (
                "whitespace_or_border"
                if _WHITESPACE_OR_BORDER.match(decoded)
                else "raw_byte_fallback"
            )
        elif _WHITESPACE_OR_BORDER.match(decoded):
            category = "whitespace_or_border"
        elif len(piece) >= 4:
            category = "merged_word"
        else:
            category = "subword_fragment"
        chips.append(
            TokenChip(
                token_id=tid,
                display=format_token_display(piece),
                utf8_bytes=piece,
                byte_len=len(piece),
                category=category,
            )
        )
    return chips


def _single_byte_ratio(token_ids: list[int]) -> float:
    if not token_ids:
        return 0.0
    return 100.0 * sum(1 for tid in token_ids if tid < 256) / len(token_ids)


def compare_raw_vs_clean(
    bpe: ByteLevelBPE, raw_text: str, clean_text: str
) -> ContextTaxReport:
    raw_ids = bpe.encode(raw_text)
    clean_ids = bpe.encode(clean_text)
    raw_bytes = len(raw_text.encode("utf-8"))
    clean_bytes = len(clean_text.encode("utf-8"))
    raw_n = len(raw_ids)
    clean_n = len(clean_ids)
    saved = raw_n - clean_n
    saved_pct = (100.0 * saved / raw_n) if raw_n else 0.0
    return ContextTaxReport(
        raw_tokens=raw_n,
        clean_tokens=clean_n,
        tokens_saved=saved,
        tokens_saved_pct=round(saved_pct, 2),
        raw_utf8_bytes=raw_bytes,
        clean_utf8_bytes=clean_bytes,
        raw_bytes_per_token=round(raw_bytes / raw_n, 3) if raw_n else 0.0,
        clean_bytes_per_token=round(clean_bytes / clean_n, 3) if clean_n else 0.0,
        raw_single_byte_pct=round(_single_byte_ratio(raw_ids), 2),
        clean_single_byte_pct=round(_single_byte_ratio(clean_ids), 2),
    )


def run_multilingual_check(
    bpe: ByteLevelBPE, variant: str = "clean"
) -> list[MultilingualRow]:
    raw_metrics: list[tuple[dict[str, str], list[int], int, int]] = []
    for sample in MULTILINGUAL_PARALLEL_SAMPLES:
        text = sample[variant]
        ids = bpe.encode(text)
        words = len(text.split())
        utf8_len = len(text.encode("utf-8"))
        raw_metrics.append((sample, ids, words, utf8_len))

    en_tokens = raw_metrics[0][1]
    en_count = len(en_tokens) or 1

    rows: list[MultilingualRow] = []
    for sample, ids, words, utf8_len in raw_metrics:
        n_tok = len(ids)
        rows.append(
            MultilingualRow(
                language=sample["language"],
                code=sample["code"],
                tokens=n_tok,
                words=words,
                fertility=round(n_tok / words, 2) if words else 0.0,
                utf8_bytes=utf8_len,
                bytes_per_token=round(utf8_len / n_tok, 3) if n_tok else 0.0,
                single_byte_pct=round(_single_byte_ratio(ids), 2),
                tax_vs_english=round(n_tok / en_count, 2),
            )
        )
    return rows


def render_rich_comparison(
    report: ContextTaxReport,
    title: str = "Document Context Tax Summary",
    console: Console | None = None,
) -> None:
    target = console or Console()
    table = Table(title=title)
    table.add_column("Metric", style="cyan")
    table.add_column("Raw", justify="right")
    table.add_column("Cleaned", justify="right")
    table.add_column("Delta", justify="right", style="green")
    table.add_row(
        "Tokens",
        str(report.raw_tokens),
        str(report.clean_tokens),
        f"-{report.tokens_saved} ({report.tokens_saved_pct:.1f}%)",
    )
    table.add_row(
        "UTF-8 Bytes",
        str(report.raw_utf8_bytes),
        str(report.clean_utf8_bytes),
        f"-{report.raw_utf8_bytes - report.clean_utf8_bytes}",
    )
    table.add_row(
        "UTF-8 Bytes / Token",
        f"{report.raw_bytes_per_token:.3f}",
        f"{report.clean_bytes_per_token:.3f}",
        f"{report.clean_bytes_per_token - report.raw_bytes_per_token:+.3f}",
    )
    table.add_row(
        "Single-Byte Fallback %",
        f"{report.raw_single_byte_pct:.1f}%",
        f"{report.clean_single_byte_pct:.1f}%",
        f"{report.clean_single_byte_pct - report.raw_single_byte_pct:+.1f}%",
    )
    target.print(table)
