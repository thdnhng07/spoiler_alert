"""P8: audit seeds derived from public labels.

A seed is the first 32 bits of SHA-256 of a fixed text label. Anyone can recompute it, and nobody
can have picked it after looking at the data. The labels themselves are fixed in
audit/preregistration.md.
"""
from __future__ import annotations

import hashlib

PREFIX = "spoiler-shield/audit/"


def derive_seed(label: str) -> int:
    """Seed in [0, 2**32) from a text label, e.g. derive_seed('spoiler-shield/audit/prevalence')."""
    if not label:
        raise ValueError("label must be non-empty")
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def audit_seed(name: str) -> int:
    """Seed for one audit step, e.g. audit_seed('prevalence') uses the label PREFIX + name."""
    return derive_seed(PREFIX + name)
