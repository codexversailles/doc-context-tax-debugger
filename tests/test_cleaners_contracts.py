from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from bpe_tax.cleaners import SanitizerRules, sanitize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = REPO_ROOT / "contracts" / "text_sanitizer_rules.json"
CASES_PATH = REPO_ROOT / "contracts" / "sanitizer_cases.json"


def _collect_regex_strings(node: object) -> list[str]:
    patterns: list[str] = []
    if isinstance(node, dict):
        for key, val in node.items():
            if "pattern" in key:
                if isinstance(val, str):
                    patterns.append(val)
                elif isinstance(val, list):
                    patterns.extend(str(item) for item in val)
            else:
                patterns.extend(_collect_regex_strings(val))
    elif isinstance(node, list):
        for item in node:
            patterns.extend(_collect_regex_strings(item))
    return patterns


def test_filewell_rules_use_rust_regex_compatible_patterns() -> None:
    data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    patterns = _collect_regex_strings(data)
    assert len(patterns) >= 10
    forbidden_rust_syntax = re.compile(r"\(\?[=!]|(?<!\\)\(\?<[=!]|\\[1-9]")
    for pat in patterns:
        re.compile(pat)
        assert forbidden_rust_syntax.search(pat) is None, f"Non-Rust regex syntax in: {pat}"


@pytest.mark.parametrize(
    "case",
    json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"],
    ids=lambda c: c["id"],
)
def test_golden_sanitizer_contract_cases(case: dict) -> None:
    rules = SanitizerRules.from_json(RULES_PATH)
    if "pages" in case:
        report = sanitize_text(pages=case["pages"], rules=rules)
    else:
        report = sanitize_text(text=case["input"], rules=rules)
    assert report.cleaned_text == case["expected_output"]
