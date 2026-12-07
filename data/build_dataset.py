"""Curated dataset pipeline for tiny-llm-history.

Streams clean narrative prose (TinyStories) and educational/factual text
(FineWeb-Edu, plus optional Turkish Wikipedia for tr/bilingual modes), applies
transparent cleaning, quality filtering, exact + near-duplicate deduplication,
and performs a leak-free document-level train/val split.

Usage:
    uv run python data/build_dataset.py --lang en --preset small
    uv run python data/build_dataset.py --lang en --preset tiny   # quick smoke test
    uv run python data/build_dataset.py --lang bilingual --preset small
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Presets (target total cleaned UTF-8 megabytes before train/val split)
# At ~4.0-4.2 UTF-8 bytes/token (vocab=8192):
#   tiny  (~12 MB)  -> ~3M tokens   (fast smoke test)
#   small (~180 MB) -> ~45M tokens  (M4 16GB default; covers 25M-40M train + ~2M val)
#   large (~900 MB) -> ~220M tokens (cloud GPU burst)
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict[str, float]] = {
    "tiny": {"target_mb": 12.0, "val_max_mb": 1.0, "val_ratio": 0.08},
    "small": {"target_mb": 180.0, "val_max_mb": 8.0, "val_ratio": 0.045},
    "large": {"target_mb": 900.0, "val_max_mb": 16.0, "val_ratio": 0.02},
}

DEFAULT_NARRATIVE_SHARE = 0.60  # 60% narrative prose, 40% educational/factual

# Regexes for text normalization & boilerplate detection
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿĀ-ž]+")


@dataclass
class SourceSpec:
    name: str
    domain: str  # "narrative" or "educational"
    lang: str  # "en" or "tr"
    hf_path: str
    hf_name: str | None
    split: str
    text_field: str
    share: float
    min_edu_score: int | None = None


def get_source_specs(lang: str, narrative_share: float = DEFAULT_NARRATIVE_SHARE) -> list[SourceSpec]:
    """Return streaming HF dataset specs for the requested language mode."""
    edu_share = 1.0 - narrative_share
    if lang == "en":
        return [
            SourceSpec(
                name="tinystories_en",
                domain="narrative",
                lang="en",
                hf_path="roneneldan/TinyStories",
                hf_name=None,
                split="train",
                text_field="text",
                share=narrative_share,
            ),
            SourceSpec(
                name="fineweb_edu_en",
                domain="educational",
                lang="en",
                hf_path="HuggingFaceFW/fineweb-edu",
                hf_name="sample-10BT",
                split="train",
                text_field="text",
                share=edu_share,
                min_edu_score=3,
            ),
        ]
    if lang == "tr":
        return [
            SourceSpec(
                name="wikipedia_tr",
                domain="educational",
                lang="tr",
                hf_path="wikimedia/wikipedia",
                hf_name="20231101.tr",
                split="train",
                text_field="text",
                share=1.0,
            ),
        ]
    if lang == "bilingual":
        # 75% English (60/40 narrative/edu) + 25% Turkish Wikipedia
        return [
            SourceSpec(
                name="tinystories_en",
                domain="narrative",
                lang="en",
                hf_path="roneneldan/TinyStories",
                hf_name=None,
                split="train",
                text_field="text",
                share=0.75 * narrative_share,
            ),
            SourceSpec(
                name="fineweb_edu_en",
                domain="educational",
                lang="en",
                hf_path="HuggingFaceFW/fineweb-edu",
                hf_name="sample-10BT",
                split="train",
                text_field="text",
                share=0.75 * edu_share,
                min_edu_score=3,
            ),
            SourceSpec(
                name="wikipedia_tr",
                domain="educational",
                lang="tr",
                hf_path="wikimedia/wikipedia",
                hf_name="20231101.tr",
                split="train",
                text_field="text",
                share=0.25,
            ),
        ]
    raise ValueError(f"Unsupported lang={lang!r}; expected one of: en, tr, bilingual")


# ---------------------------------------------------------------------------
# Cleaning & Quality Filters
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize Unicode, line endings, and excess whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    # Strip trailing whitespace per line and collapse runs of blank lines
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def quality_check(
    text: str,
    min_chars: int = 150,
    max_chars: int = 12_000,
    min_alpha_ratio: float = 0.65,
) -> str | None:
    """Return rejection reason string, or None if document passes."""
    n = len(text)
    if n < min_chars:
        return "too_short"
    if n > max_chars:
        return "too_long"
    if "\ufffd" in text:
        return "replacement_char"

    alpha = sum(ch.isalpha() for ch in text)
    if alpha / n < min_alpha_ratio:
        return "low_alpha_ratio"

    # Reject link farms / heavily URL-polluted pages
    if len(_URL_RE.findall(text)) > 3:
        return "too_many_urls"

    # Reject degenerate repetitive lines (e.g. scraped navigation/tables)
    non_empty_lines = [ln for ln in text.split("\n") if ln]
    if len(non_empty_lines) >= 8 and len(set(non_empty_lines)) / len(non_empty_lines) < 0.6:
        return "repetitive_lines"

    return None


# ---------------------------------------------------------------------------
# Exact + Near-Duplicate Deduplication (SHA-256 + 64-bit Banded SimHash)
# ---------------------------------------------------------------------------
def _exact_hash(text: str) -> bytes:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def _simhash64(text: str) -> int:
    """Compute a 64-bit SimHash over word 3-grams (deterministic, numpy-vectorized)."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < 3:
        shingles = words or [text.lower()]
    else:
        shingles = [f"{words[i]} {words[i + 1]} {words[i + 2]}" for i in range(len(words) - 2)]

    raw = b"".join(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest() for sh in shingles)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8).reshape(-1, 8), axis=1)
    majority = (bits.sum(axis=0) * 2 > len(shingles)).astype(np.uint8)
    return int.from_bytes(np.packbits(majority).tobytes(), "big")


class Deduplicator:
    """Exact SHA-256 + 4-band 64-bit SimHash near-duplicate filter (Hamming <= 3)."""

    def __init__(self, max_hamming: int = 3) -> None:
        self.max_hamming = max_hamming
        self._exact_seen: set[bytes] = set()
        # 4 bands of 16 bits each -> pigeonhole guarantee for Hamming distance <= 3
        self._bands: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]

    def check_and_add(self, text: str) -> str | None:
        """Return 'exact_dup' or 'near_dup' if duplicate, else record and return None."""
        eh = _exact_hash(text)
        if eh in self._exact_seen:
            return "exact_dup"

        fp = _simhash64(text)
        keys = [(fp >> (16 * b)) & 0xFFFF for b in range(4)]
        for b, key in enumerate(keys):
            for existing in self._bands[b].get(key, ()):
                if (fp ^ existing).bit_count() <= self.max_hamming:
                    return "near_dup"

        self._exact_seen.add(eh)
        for b, key in enumerate(keys):
            self._bands[b][key].append(fp)
        return None


# ---------------------------------------------------------------------------
# Streaming Collection & Pipeline Execution
# ---------------------------------------------------------------------------
@dataclass
class FilterStats:
    raw_seen: int = 0
    dropped_edu_score: int = 0
    dropped_too_short: int = 0
    dropped_too_long: int = 0
    dropped_replacement_char: int = 0
    dropped_low_alpha_ratio: int = 0
    dropped_too_many_urls: int = 0
    dropped_repetitive_lines: int = 0
    dropped_exact_dup: int = 0
    dropped_near_dup: int = 0
    kept_docs: int = 0
    kept_bytes: int = 0


def stream_source(spec: SourceSpec) -> Iterator[dict]:
    kwargs = {"split": spec.split, "streaming": True}
    if spec.hf_name is not None:
        return iter(load_dataset(spec.hf_path, name=spec.hf_name, **kwargs))
    return iter(load_dataset(spec.hf_path, **kwargs))


def collect_source(
    spec: SourceSpec,
    target_bytes: int,
    dedup: Deduplicator,
    min_chars: int,
    max_chars: int,
) -> tuple[list[dict], FilterStats]:
    stats = FilterStats()
    docs: list[dict] = []

    pbar = tqdm(
        total=target_bytes,
        unit="B",
        unit_scale=True,
        desc=f"Curating {spec.name}",
    )

    for row in stream_source(spec):
        stats.raw_seen += 1

        if spec.min_edu_score is not None:
            score = row.get("int_score")
            if score is not None and int(score) < spec.min_edu_score:
                stats.dropped_edu_score += 1
                continue

        raw_text = row.get(spec.text_field)
        if not isinstance(raw_text, str):
            stats.dropped_too_short += 1
            continue

        cleaned = clean_text(raw_text)
        reason = quality_check(cleaned, min_chars=min_chars, max_chars=max_chars)
        if reason is not None:
            setattr(stats, f"dropped_{reason}", getattr(stats, f"dropped_{reason}") + 1)
            continue

        dup_reason = dedup.check_and_add(cleaned)
        if dup_reason is not None:
            setattr(stats, f"dropped_{dup_reason}", getattr(stats, f"dropped_{dup_reason}") + 1)
            continue

        n_bytes = len(cleaned.encode("utf-8"))
        docs.append(
            {
                "text": cleaned,
                "source": spec.name,
                "domain": spec.domain,
                "lang": spec.lang,
                "utf8_bytes": n_bytes,
            }
        )
        stats.kept_docs += 1
        stats.kept_bytes += n_bytes
        pbar.update(min(n_bytes, max(0, target_bytes - pbar.n)))

        if stats.kept_bytes >= target_bytes:
            break

    pbar.close()
    return docs, stats


def split_train_val(
    docs_by_source: dict[str, list[dict]],
    val_ratio: float,
    val_max_bytes: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Stratified document-level train/val split with zero document overlap."""
    rng = random.Random(seed)
    train_docs: list[dict] = []
    val_docs: list[dict] = []

    total_bytes = sum(sum(d["utf8_bytes"] for d in docs) for docs in docs_by_source.values())
    effective_val_ratio = min(val_ratio, val_max_bytes / max(total_bytes, 1))

    for source_name in sorted(docs_by_source):
        docs = list(docs_by_source[source_name])
        rng.shuffle(docs)
        src_bytes = sum(d["utf8_bytes"] for d in docs)
        target_val_bytes = int(src_bytes * effective_val_ratio)

        acc_val_bytes = 0
        split_idx = 0
        for idx, doc in enumerate(docs):
            if acc_val_bytes >= target_val_bytes and idx > 0:
                split_idx = idx
                break
            acc_val_bytes += doc["utf8_bytes"]
            split_idx = idx + 1

        val_docs.extend(docs[:split_idx])
        train_docs.extend(docs[split_idx:])

    rng.shuffle(train_docs)
    rng.shuffle(val_docs)
    return train_docs, val_docs


def write_jsonl(path: Path, docs: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def summarize_split(docs: list[dict]) -> dict:
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"docs": 0, "utf8_bytes": 0})
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"docs": 0, "utf8_bytes": 0})
    total_bytes = 0
    for d in docs:
        b = d["utf8_bytes"]
        total_bytes += b
        by_domain[d["domain"]]["docs"] += 1
        by_domain[d["domain"]]["utf8_bytes"] += b
        by_source[d["source"]]["docs"] += 1
        by_source[d["source"]]["utf8_bytes"] += b
    return {
        "docs": len(docs),
        "utf8_bytes": total_bytes,
        "utf8_mb": round(total_bytes / (1024 * 1024), 2),
        "by_domain": dict(by_domain),
        "by_source": dict(by_source),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated dataset for tiny-llm-history")
    parser.add_argument("--lang", choices=["en", "tr", "bilingual"], default="en")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="small")
    parser.add_argument("--target-mb", type=float, default=None, help="Override total target MB")
    parser.add_argument("--narrative-share", type=float, default=DEFAULT_NARRATIVE_SHARE)
    parser.add_argument("--min-chars", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    preset_cfg = PRESETS[args.preset]
    target_mb = args.target_mb if args.target_mb is not None else preset_cfg["target_mb"]
    target_bytes = int(target_mb * 1024 * 1024)
    val_max_bytes = int(preset_cfg["val_max_mb"] * 1024 * 1024)

    out_dir = args.out_dir or Path("data/processed") / f"{args.lang}_{args.preset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = get_source_specs(args.lang, narrative_share=args.narrative_share)
    dedup = Deduplicator(max_hamming=3)

    docs_by_source: dict[str, list[dict]] = {}
    filter_stats: dict[str, dict] = {}

    for spec in specs:
        src_target = int(target_bytes * spec.share)
        docs, stats = collect_source(
            spec=spec,
            target_bytes=src_target,
            dedup=dedup,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
        )
        docs_by_source[spec.name] = docs
        filter_stats[spec.name] = asdict(stats)

    train_docs, val_docs = split_train_val(
        docs_by_source=docs_by_source,
        val_ratio=preset_cfg["val_ratio"],
        val_max_bytes=val_max_bytes,
        seed=args.seed,
    )

    write_jsonl(out_dir / "train.jsonl", train_docs)
    write_jsonl(out_dir / "val.jsonl", val_docs)

    summary = {
        "config": {
            "lang": args.lang,
            "preset": args.preset,
            "target_mb": target_mb,
            "narrative_share": args.narrative_share,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "seed": args.seed,
        },
        "filter_stats": filter_stats,
        "splits": {
            "train": summarize_split(train_docs),
            "val": summarize_split(val_docs),
        },
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Curated Dataset Summary ===")
    print(f"Output directory : {out_dir}")
    for src, st in filter_stats.items():
        dropped = st["raw_seen"] - st["kept_docs"]
        keep_pct = 100.0 * st["kept_docs"] / max(st["raw_seen"], 1)
        print(
            f"  [{src}] seen={st['raw_seen']:,} kept={st['kept_docs']:,} ({keep_pct:.1f}%) "
            f"dropped={dropped:,} (exact_dup={st['dropped_exact_dup']:,}, "
            f"near_dup={st['dropped_near_dup']:,}) size={st['kept_bytes'] / (1024*1024):.1f} MB"
        )
    print(
        f"  Train split      : {summary['splits']['train']['docs']:,} docs "
        f"({summary['splits']['train']['utf8_mb']:.2f} MB)"
    )
    print(
        f"  Val split        : {summary['splits']['val']['docs']:,} docs "
        f"({summary['splits']['val']['utf8_mb']:.2f} MB)"
    )
    print(f"Stats written to : {stats_path}")


if __name__ == "__main__":
    main()
    # Avoid hanging on huggingface/fsspec streaming background threads during teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
