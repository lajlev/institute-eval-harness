# harness/_hash.py -- canonicalization and hashing utilities, Apache-2.0
from __future__ import annotations

import hashlib
import json
import unicodedata


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def hash_text(text: str) -> str:
    """SHA-256 over UTF-8 bytes of NFC-normalized text. No stripping."""
    return "sha256:" + hashlib.sha256(_nfc(text).encode("utf-8")).hexdigest()


def hash_combined_prompts(prompts: list[dict]) -> str:
    """Combined hash of all prompt texts, joined by null bytes, in order."""
    combined = "\x00".join(_nfc(p["text"]) for p in prompts)
    return "sha256:" + hashlib.sha256(combined.encode("utf-8")).hexdigest()


def hash_dataset(samples: tuple[dict, ...] | list[dict]) -> str:
    """SHA-256 of canonical JSON of dataset samples.

    Rules:
    - All string values in samples are NFC-normalized before hashing.
    - Floats are forbidden; raise HarnessValidationError if encountered.
    - Sample order is significant.
    - Keys are sorted; no whitespace in separators.
    """
    from harness.exceptions import HarnessValidationError

    normalized = _normalize_samples(samples)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_samples(samples) -> list:
    from harness.exceptions import HarnessValidationError

    result = []
    for sample in samples:
        result.append(_normalize_value(sample))
    return result


def _normalize_value(v):
    from harness.exceptions import HarnessValidationError

    if isinstance(v, float):
        raise HarnessValidationError(
            f"Dataset samples must not contain float values (found {v!r}). "
            "Use string or integer representations."
        )
    if isinstance(v, str):
        return unicodedata.normalize("NFC", v)
    if isinstance(v, dict):
        return {k: _normalize_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_normalize_value(item) for item in v]
    return v


def hash_file_bytes(path: str) -> str:
    """SHA-256 of the raw bytes of a file."""
    with open(path, "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()


def hash_source_bytes(source: bytes) -> str:
    """SHA-256 of source bytes (used for eval.codeHash)."""
    return "sha256:" + hashlib.sha256(source).hexdigest()
