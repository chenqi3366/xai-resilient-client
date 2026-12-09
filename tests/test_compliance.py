"""Guard rails for the repo itself: stdlib-only, zero privacy leaks, no pip deps."""
from __future__ import annotations

import ast
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "xai_resilient"
sys.path.insert(0, str(ROOT / "src"))

#: Absolute paths from the machine this repo was written on. Never allowed.
LOCAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z]:\\\\?WorkBuddy"),
    re.compile(r"/home/[A-Za-z0-9._-]+"),
    re.compile(r"/Users/[A-Za-z0-9._-]+"),
]

#: Mainland broker names that must never appear in a public repo. Written as
#: unicode escapes so this scanner file does not trip its own check.
BROKER_NAMES = [
    "\u534e\u6cf0\u8bc1\u5238",
    "\u4e2d\u4fe1\u8bc1\u5238",
    "\u56fd\u6cf0\u541b\u5b89",
    "\u62db\u5546\u8bc1\u5238",
    "\u6d77\u901a\u8bc1\u5238",
    "\u5e7f\u53d1\u8bc1\u5238",
    "\u4e1c\u65b9\u8d22\u5bcc\u8bc1\u5238",
    "\u4e2d\u91d1\u516c\u53f8",
]
BROKER_PATTERN = re.compile("|".join(BROKER_NAMES))

#: A-share code shapes (600xxx / 601xxx / 000xxx / 300xxx / 688xxx ...).
ASHARE_PATTERN = re.compile(r"(?<![\d_])(?:60[0135]|68[08]|00[0123]|30[01]|83[0-9]|87[0-9]|43[0-9])\d{3}(?![\d_])")

PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")

SECRET_PATTERN = re.compile(r"(?:xai|sk|ghp|github_pat)_[A-Za-z0-9]{20,}")

#: Synthetic values used deliberately in tests; the scanner still checks them,
#: so anything listed here must be obviously fake.
ALLOWED_LITERALS = {"21616"}  # a PID echoed in a failure message, not a ticker


def _source_files() -> list[Path]:
    return sorted(list(SRC.glob("*.py")) + list((ROOT / "tests").glob("*.py")))


def test_every_module_is_pure_stdlib():
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    offenders: list[str] = []
    for path in SRC.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in stdlib and root != "xai_resilient":
                        offenders.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue  # relative import inside the package
                root = (node.module or "").split(".")[0]
                if root not in stdlib and root != "xai_resilient":
                    offenders.append(f"{path.name}: from {node.module}")
    assert not offenders, offenders


def test_no_third_party_runtime_requirements():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "dependencies = [" not in text, "runtime dependencies must stay empty"
    assert 'dev = ["pytest>=8.0"]' in text


def test_no_local_paths_in_sources_or_tests():
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        for pattern in LOCAL_PATH_PATTERNS:
            assert not pattern.search(text), f"{path.name} leaks a local path: {pattern.pattern}"


def test_no_broker_names_or_live_tickers():
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        assert not BROKER_PATTERN.search(text), f"{path.name} mentions a broker"
        for match in ASHARE_PATTERN.finditer(text):
            assert match.group(0) in ALLOWED_LITERALS, f"{path.name} looks like a live A-share code: {match.group(0)}"


def test_no_phone_numbers_or_live_secrets():
    for path in _source_files():
        text = path.read_text(encoding="utf-8")
        assert not PHONE_PATTERN.search(text), f"{path.name} contains a phone-number-shaped value"
        for match in SECRET_PATTERN.finditer(text):
            value = match.group(0)
            # Test fixtures use repeated characters; real keys never do.
            tail = value.split("_", 1)[1] if "_" in value else value
            assert len(set(tail)) <= 2, f"{path.name} may contain a real key: {value[:12]}..."


def test_readme_documents_the_stdlib_contract():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "stdlib" in readme.lower()
    assert "doctor" in readme
