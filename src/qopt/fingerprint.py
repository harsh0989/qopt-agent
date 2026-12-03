"""Order-independent, streaming fingerprints of query results, used to check that a candidate
returns the same thing as the original."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

MASK = (1 << 64) - 1


class ResultTooLarge(Exception):
    pass


def canon(v: Any) -> Any:
    """Canonical JSON-able form. Floats are rounded to 9 significant digits so that the same
    $sum computed in a different scan order (float addition is not associative) still matches."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return float(f"{v:.9g}")
    if isinstance(v, dict):
        return {k: canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, datetime):
        return {"$date": v.isoformat()}
    if isinstance(v, (bytes, bytearray)):
        return {"$bin": bytes(v).hex()}
    return {"$t": type(v).__name__, "v": str(v)}


def _doc_hash(doc: dict) -> int:
    raw = json.dumps(canon(doc), sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big")


def _get_path(doc: Any, path: str) -> Any:
    cur = doc
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


@dataclass
class Fingerprint:
    mode: str
    count: int
    digest: int = 0
    sort_values: list = field(default_factory=list)


def describe_diff(a: Fingerprint, b: Fingerprint) -> str:
    if a.count != b.count:
        return f"row count {a.count} vs {b.count}"
    if a.mode == "sortkeys":
        return "same row count but the sorted key sequence differs"
    return "same row count but document contents differ"


class FingerprintBuilder:
    """mode='multiset': sum of per-document hashes, so row order does not matter.
    mode='sortkeys': used for sort+limit queries, where rows tied on the sort key may legitimately
    come back in a different order or be cut off differently; compares the ordered sort-key values."""

    def __init__(self, mode: str, sort: list[tuple[str, int]], max_docs: int):
        self.mode, self.sort, self.max_docs = mode, sort, max_docs
        self.count = 0
        self.acc = 0
        self.seq: list = []

    def add(self, doc: dict) -> None:
        self.count += 1
        if self.count > self.max_docs:
            raise ResultTooLarge(f"result set larger than {self.max_docs} documents")
        if self.mode == "sortkeys":
            self.seq.append(canon([_get_path(doc, f) for f, _ in self.sort]))
        else:
            self.acc = (self.acc + _doc_hash(doc)) & MASK

    def build(self) -> Fingerprint:
        return Fingerprint(self.mode, self.count, self.acc, self.seq)
