from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re

DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "text_sanitizer_rules.json"
)


@dataclass(frozen=True)
class SanitizerRules:
    dehyphenate_enabled: bool
    dehyphenate_pattern: str
    preserve_prefixes: frozenset[str]
    email_enabled: bool
    drop_header_line_pattern: str
    truncate_thread_marker_patterns: tuple[str, ...]
    drop_quote_line_pattern: str
    headers_footers_enabled: bool
    top_lines_window: int
    bottom_lines_window: int
    min_page_occurrences: int
    min_page_ratio: float
    max_line_length: int
    digit_normalization_pattern: str
    standalone_page_number_pattern: str
    tables_enabled: bool
    drop_border_line_pattern: str
    dot_leader_pattern: str
    dot_leader_replacement: str
    column_gap_pattern: str
    column_gap_replacement: str
    pipe_border_pattern: str
    pipe_cell_separator_pattern: str
    collapse_whitespace_enabled: bool
    trailing_spaces_pattern: str
    excess_blank_lines_pattern: str
    excess_blank_lines_replacement: str

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_RULES_PATH) -> SanitizerRules:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        dehy = data["dehyphenate_line_wraps"]
        email = data["strip_email_noise"]
        hf = data["strip_repeated_headers_footers"]
        tbl = data["normalize_tables"]
        ws = data["collapse_whitespace"]
        return cls(
            dehyphenate_enabled=bool(dehy["enabled"]),
            dehyphenate_pattern=str(dehy["pattern"]),
            preserve_prefixes=frozenset(
                p.lower() for p in dehy["preserve_prefixes"]
            ),
            email_enabled=bool(email["enabled"]),
            drop_header_line_pattern=str(email["drop_header_line_pattern"]),
            truncate_thread_marker_patterns=tuple(
                str(p) for p in email["truncate_thread_marker_patterns"]
            ),
            drop_quote_line_pattern=str(email["drop_quote_line_pattern"]),
            headers_footers_enabled=bool(hf["enabled"]),
            top_lines_window=int(hf["top_lines_window"]),
            bottom_lines_window=int(hf["bottom_lines_window"]),
            min_page_occurrences=int(hf["min_page_occurrences"]),
            min_page_ratio=float(hf["min_page_ratio"]),
            max_line_length=int(hf["max_line_length"]),
            digit_normalization_pattern=str(hf["digit_normalization_pattern"]),
            standalone_page_number_pattern=str(
                hf["standalone_page_number_pattern"]
            ),
            tables_enabled=bool(tbl["enabled"]),
            drop_border_line_pattern=str(tbl["drop_border_line_pattern"]),
            dot_leader_pattern=str(tbl["dot_leader_pattern"]),
            dot_leader_replacement=str(tbl["dot_leader_replacement"]),
            column_gap_pattern=str(tbl["column_gap_pattern"]),
            column_gap_replacement=str(tbl["column_gap_replacement"]),
            pipe_border_pattern=str(tbl["pipe_border_pattern"]),
            pipe_cell_separator_pattern=str(tbl["pipe_cell_separator_pattern"]),
            collapse_whitespace_enabled=bool(ws["enabled"]),
            trailing_spaces_pattern=str(ws["trailing_spaces_pattern"]),
            excess_blank_lines_pattern=str(ws["excess_blank_lines_pattern"]),
            excess_blank_lines_replacement=str(
                ws["excess_blank_lines_replacement"]
            ),
        )

    def with_toggles(
        self,
        *,
        dehyphenate: bool | None = None,
        email: bool | None = None,
        headers_footers: bool | None = None,
        tables: bool | None = None,
        collapse_whitespace: bool | None = None,
    ) -> SanitizerRules:
        return replace(
            self,
            dehyphenate_enabled=(
                self.dehyphenate_enabled if dehyphenate is None else dehyphenate
            ),
            email_enabled=self.email_enabled if email is None else email,
            headers_footers_enabled=(
                self.headers_footers_enabled
                if headers_footers is None
                else headers_footers
            ),
            tables_enabled=self.tables_enabled if tables is None else tables,
            collapse_whitespace_enabled=(
                self.collapse_whitespace_enabled
                if collapse_whitespace is None
                else collapse_whitespace
            ),
        )


@dataclass(frozen=True)
class StageDelta:
    stage: str
    chars_before: int
    chars_after: int
    chars_removed: int


@dataclass(frozen=True)
class SanitizeReport:
    raw_text: str
    cleaned_text: str
    stages: tuple[StageDelta, ...]


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _header_footer_key(line: str, digit_re: re.Pattern[str]) -> str:
    collapsed = " ".join(line.strip().split())
    return digit_re.sub("#", collapsed).casefold()


def strip_repeated_headers_footers(
    pages: list[str], rules: SanitizerRules
) -> list[str]:
    if not rules.headers_footers_enabled or not pages:
        return pages

    digit_re = re.compile(rules.digit_normalization_pattern)
    page_num_re = re.compile(rules.standalone_page_number_pattern)
    normalized_pages = [_normalize_newlines(p) for p in pages]
    page_lines = [p.split("\n") for p in normalized_pages]

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        seen_top: set[str] = set()
        for ln in non_empty[: rules.top_lines_window]:
            if len(ln) <= rules.max_line_length:
                seen_top.add(_header_footer_key(ln, digit_re))
        top_counts.update(seen_top)

        seen_bottom: set[str] = set()
        for ln in non_empty[-rules.bottom_lines_window :]:
            if len(ln) <= rules.max_line_length:
                seen_bottom.add(_header_footer_key(ln, digit_re))
        bottom_counts.update(seen_bottom)

    num_pages = len(page_lines)
    min_hits = max(
        rules.min_page_occurrences,
        math.ceil(num_pages * rules.min_page_ratio),
    )
    repeated_top = (
        {k for k, cnt in top_counts.items() if cnt >= min_hits}
        if num_pages >= rules.min_page_occurrences
        else set()
    )
    repeated_bottom = (
        {k for k, cnt in bottom_counts.items() if cnt >= min_hits}
        if num_pages >= rules.min_page_occurrences
        else set()
    )

    cleaned_pages: list[str] = []
    for lines in page_lines:
        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        top_zone = set(non_empty_indices[: rules.top_lines_window])
        bottom_zone = set(non_empty_indices[-rules.bottom_lines_window :])
        kept: list[str] = []
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                kept.append(ln)
                continue
            key = _header_footer_key(stripped, digit_re)
            in_top = idx in top_zone
            in_bottom = idx in bottom_zone
            if in_top and key in repeated_top:
                continue
            if in_bottom and key in repeated_bottom:
                continue
            if (in_top or in_bottom) and page_num_re.match(stripped):
                continue
            kept.append(ln)
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def strip_email_noise(text: str, rules: SanitizerRules) -> str:
    if not rules.email_enabled:
        return text

    header_re = re.compile(rules.drop_header_line_pattern)
    quote_re = re.compile(rules.drop_quote_line_pattern)
    marker_res = [re.compile(p) for p in rules.truncate_thread_marker_patterns]

    kept: list[str] = []
    for line in _normalize_newlines(text).split("\n"):
        if any(m.match(line) for m in marker_res):
            break
        if header_re.match(line):
            continue
        if quote_re.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def dehyphenate_line_wraps(text: str, rules: SanitizerRules) -> str:
    if not rules.dehyphenate_enabled:
        return text

    pattern = re.compile(rules.dehyphenate_pattern)

    def _replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        suffix = match.group(2)
        if prefix.lower() in rules.preserve_prefixes:
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    return pattern.sub(_replace, _normalize_newlines(text))


def normalize_tables(text: str, rules: SanitizerRules) -> str:
    if not rules.tables_enabled:
        return text

    border_re = re.compile(rules.drop_border_line_pattern)
    dot_re = re.compile(rules.dot_leader_pattern)
    gap_re = re.compile(rules.column_gap_pattern)
    pipe_border_re = re.compile(rules.pipe_border_pattern)
    pipe_sep_re = re.compile(rules.pipe_cell_separator_pattern)

    cleaned_lines: list[str] = []
    for raw_line in _normalize_newlines(text).split("\n"):
        if border_re.match(raw_line):
            continue
        line = dot_re.sub(rules.dot_leader_replacement, raw_line)
        if "|" in line or "│" in line or "┃" in line:
            stripped = pipe_border_re.sub("", line).strip()
            if not stripped:
                continue
            line = pipe_sep_re.sub(" | ", stripped)
        elif gap_re.search(line.strip()):
            cells = [c.strip() for c in gap_re.split(line.strip()) if c.strip()]
            line = " | ".join(cells)
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def collapse_whitespace(text: str, rules: SanitizerRules) -> str:
    if not rules.collapse_whitespace_enabled:
        return text

    trailing_re = re.compile(rules.trailing_spaces_pattern, re.MULTILINE)
    blank_re = re.compile(rules.excess_blank_lines_pattern)
    normalized = trailing_re.sub("", _normalize_newlines(text))
    normalized = blank_re.sub(rules.excess_blank_lines_replacement, normalized)
    return normalized.strip()


def sanitize_text(
    text: str = "",
    rules: SanitizerRules | None = None,
    pages: list[str] | None = None,
) -> SanitizeReport:
    active_rules = rules or SanitizerRules.from_json()
    stages: list[StageDelta] = []

    if pages is not None:
        raw_joined = "\n\n".join(_normalize_newlines(p) for p in pages)
        cleaned_pages = strip_repeated_headers_footers(pages, active_rules)
        current = "\n\n".join(p.strip() for p in cleaned_pages if p.strip())
        stages.append(
            StageDelta(
                stage="strip_repeated_headers_footers",
                chars_before=len(raw_joined),
                chars_after=len(current),
                chars_removed=max(0, len(raw_joined) - len(current)),
            )
        )
        raw_text = raw_joined
    elif "\f" in text:
        split_pages = text.split("\f")
        raw_text = _normalize_newlines(text)
        cleaned_pages = strip_repeated_headers_footers(split_pages, active_rules)
        current = "\n\n".join(p.strip() for p in cleaned_pages if p.strip())
        stages.append(
            StageDelta(
                stage="strip_repeated_headers_footers",
                chars_before=len(raw_text),
                chars_after=len(current),
                chars_removed=max(0, len(raw_text) - len(current)),
            )
        )
    else:
        raw_text = _normalize_newlines(text)
        cleaned_single = strip_repeated_headers_footers([raw_text], active_rules)[0]
        stages.append(
            StageDelta(
                stage="strip_repeated_headers_footers",
                chars_before=len(raw_text),
                chars_after=len(cleaned_single),
                chars_removed=max(0, len(raw_text) - len(cleaned_single)),
            )
        )
        current = cleaned_single

    for stage_name, fn in (
        ("strip_email_noise", strip_email_noise),
        ("dehyphenate_line_wraps", dehyphenate_line_wraps),
        ("normalize_tables", normalize_tables),
        ("collapse_whitespace", collapse_whitespace),
    ):
        before = len(current)
        current = fn(current, active_rules)
        after = len(current)
        stages.append(
            StageDelta(
                stage=stage_name,
                chars_before=before,
                chars_after=after,
                chars_removed=max(0, before - after),
            )
        )

    return SanitizeReport(
        raw_text=raw_text,
        cleaned_text=current,
        stages=tuple(stages),
    )
