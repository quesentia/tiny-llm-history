"""Train a custom byte-level BPE tokenizer, analyze EN/TR fertility, and pack binary shards.

Trains strictly on the curated training split (zero validation leakage), reserves
all Act II special tokens up front at fixed IDs 0..9, verifies exact byte-length
accounting for val_bpb, runs a parallel English vs. Turkish fertility comparison,
and packs uint16 numpy binary shards (`train.bin`, `val.bin`, plus per-domain
validation shards).

Usage:
    uv run python data/train_tokenizer.py --data-dir data/processed/en_small
    uv run python data/train_tokenizer.py --data-dir data/processed/en_tiny --vocab-size 8192
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from tqdm import tqdm

SPECIAL_TOKENS: list[str] = [
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|think|>",
    "<|/think|>",
    "<|tool|>",
    "<|/tool|>",
    "<|obs|>",
    "<|/obs|>",
]

# Parallel English & Turkish passages for controlled tokenizer fertility analysis
PARALLEL_EN_TR: list[tuple[str, str]] = [
    (
        "The solar system consists of the Sun and the celestial objects bound to it by gravity, "
        "including eight planets, their moons, and millions of smaller asteroids and comets.",
        "Güneş sistemi, Güneş ve ona kütleçekimi ile bağlı olan sekiz gezegen, onların uyduları "
        "ve milyonlarca küçük asteroit ile kuyruklu yıldız dahil gök cisimlerinden oluşur.",
    ),
    (
        "Once upon a time, a curious little fox walked through the quiet pine forest looking for "
        "sweet berries before the autumn sun disappeared behind the tall mountains.",
        "Bir zamanlar meraklı küçük bir tilki, sonbahar güneşi yüksek dağların arkasında kaybolmadan "
        "önce tatlı böğürtlenler aramak için sessiz çam ormanında yürüyordu.",
    ),
    (
        "Large language models predict the next token in a sequence by processing contextual "
        "representations through stacked attention and feed-forward neural network layers.",
        "Büyük dil modelleri, bağlamsal temsilleri art arda dizilmiş dikkat ve ileri beslemeli "
        "yapay sinir ağı katmanlarından geçirerek bir dizideki sonraki jetonu tahmin eder.",
    ),
    (
        "Water boils at one hundred degrees Celsius at standard atmospheric pressure, turning from "
        "a liquid state into invisible water vapor that rises into the surrounding air.",
        "Su, standart atmosfer basıncında yüz santigrat derecede kaynar ve sıvı halden çevredeki "
        "havaya yükselen görünmez su buharına dönüşür.",
    ),
    (
        "Because Turkish is an agglutinative language, a single long word can express an entire "
        "phrase by attaching multiple suffixes to a root stem.",
        "Türkçe sondan eklemeli bir dil olduğundan, tek bir uzun sözcük bir köke birden fazla "
        "ek getirilerek bütün bir ifadeyi anlatabilir.",
    ),
]


def iter_jsonl_texts(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def iter_jsonl_docs(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def train_byte_bpe(train_jsonl: Path, vocab_size: int = 8192, min_frequency: int = 2) -> Tokenizer:
    """Train a lossless GPT-2/Llama-style byte-level BPE tokenizer on train.jsonl only."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(iter_jsonl_texts(train_jsonl), trainer=trainer)
    return tokenizer


def compute_token_byte_lengths(tokenizer: Tokenizer) -> list[int]:
    """Return exact UTF-8 byte length for each token ID (0 for special tokens).

    In byte-level BPE, every character in a non-special token string corresponds
    bijectively to exactly one raw UTF-8 byte (even when a multi-byte character
    like 'ş' is split across two tokens).
    """
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(SPECIAL_TOKENS)
    lengths: list[int] = [0] * vocab_size
    for tid in range(vocab_size):
        tok = tokenizer.id_to_token(tid)
        if tok is None or tok in special_set:
            lengths[tid] = 0
        else:
            lengths[tid] = len(tok)
    return lengths


def verify_tokenizer(tokenizer: Tokenizer, token_byte_lengths: list[int]) -> None:
    """Verify special token IDs, lossless round-trip, and exact UTF-8 byte accounting."""
    for expected_id, tok in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(tok)
        assert actual_id == expected_id, f"Expected {tok} at ID {expected_id}, got {actual_id}"

    test_strings = [
        "Hello, world! 2 + 2 = 4.\nNew line\tand tabs.",
        "Türkçe karakterler: çÇ ğĞ ıİ öÖ şŞ üÜ — İstanbul, güneş, öğretmen.",
        "DeepSeek-V4.1-Flash uses CED + CSA2 + Engram conditional memory (2026).",
    ]
    for text in test_strings:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        assert decoded == text, f"Round-trip mismatch:\n  orig: {text!r}\n  dec : {decoded!r}"
        counted_bytes = sum(token_byte_lengths[i] for i in ids)
        actual_bytes = len(text.encode("utf-8"))
        assert counted_bytes == actual_bytes, (
            f"Byte length mismatch for {text!r}: counted={counted_bytes}, actual={actual_bytes}"
        )

    # Verify Act II special tokens encode as single atomic IDs
    agent_sample = "<|user|>What is 7*8?<|assistant|><|think|>Multiply.<|/think|><|tool|>calc(7*8)<|/tool|><|obs|>56<|/obs|>56<|eos|>"
    ids = tokenizer.encode(agent_sample, add_special_tokens=False).ids
    for tok in ["<|user|>", "<|assistant|>", "<|think|>", "<|/think|>", "<|tool|>", "<|/tool|>", "<|obs|>", "<|/obs|>", "<|eos|>"]:
        assert tokenizer.token_to_id(tok) in ids, f"Special token {tok} was split!"


def measure_fertility(tokenizer: Tokenizer, texts: list[str]) -> dict:
    """Compute fertility (tokens/word) and compression (UTF-8 bytes/token)."""
    total_words = 0
    total_bytes = 0
    total_tokens = 0
    for text in texts:
        words = text.split()
        total_words += len(words)
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(tokenizer.encode(text, add_special_tokens=False).ids)
    return {
        "words": total_words,
        "utf8_bytes": total_bytes,
        "tokens": total_tokens,
        "fertility_tok_per_word": round(total_tokens / max(total_words, 1), 4),
        "bytes_per_token": round(total_bytes / max(total_tokens, 1), 4),
    }


def pack_split(
    tokenizer: Tokenizer,
    jsonl_path: Path,
    out_bin: Path,
    eos_id: int,
    token_byte_lengths: list[int],
    write_domain_shards: bool = False,
) -> dict:
    """Encode documents into a contiguous uint16 .bin shard (+ optional per-domain shards)."""
    all_ids: list[int] = []
    domain_ids: dict[str, list[int]] = defaultdict(list)
    domain_bytes: dict[str, int] = defaultdict(int)
    domain_docs: dict[str, int] = defaultdict(int)
    total_bytes = 0
    total_docs = 0

    # Batch-encode in chunks of 1024 docs using Rust rayon parallelism in `tokenizers`
    batch_texts: list[str] = []
    batch_domains: list[str] = []

    def flush_batch() -> None:
        nonlocal total_bytes, total_docs
        if not batch_texts:
            return
        encodings = tokenizer.encode_batch(batch_texts, add_special_tokens=False)
        for text, dom, enc in zip(batch_texts, batch_domains, encodings):
            ids = enc.ids
            n_bytes = len(text.encode("utf-8"))
            all_ids.extend(ids)
            all_ids.append(eos_id)
            total_bytes += n_bytes
            total_docs += 1
            if write_domain_shards:
                domain_ids[dom].extend(ids)
                domain_ids[dom].append(eos_id)
                domain_bytes[dom] += n_bytes
                domain_docs[dom] += 1
        batch_texts.clear()
        batch_domains.clear()

    for doc in tqdm(iter_jsonl_docs(jsonl_path), desc=f"Packing {out_bin.name}", unit="doc"):
        batch_texts.append(doc["text"])
        batch_domains.append(doc.get("domain", "unknown"))
        if len(batch_texts) >= 1024:
            flush_batch()
    flush_batch()

    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(out_bin)

    # Verify byte accounting across the entire shard
    lut = np.array(token_byte_lengths, dtype=np.int64)
    counted_bytes = int(lut[arr].sum())
    assert counted_bytes == total_bytes, (
        f"Shard byte mismatch for {out_bin}: counted={counted_bytes}, actual={total_bytes}"
    )

    info: dict = {
        "file": out_bin.name,
        "dtype": "uint16",
        "num_docs": total_docs,
        "num_tokens": int(arr.size),
        "num_utf8_bytes": total_bytes,
        "bytes_per_token": round(total_bytes / max(arr.size, 1), 4),
    }

    if write_domain_shards and len(domain_ids) > 1:
        info["domains"] = {}
        for dom, d_ids in sorted(domain_ids.items()):
            d_arr = np.array(d_ids, dtype=np.uint16)
            d_path = out_bin.with_name(f"{out_bin.stem}_{dom}.bin")
            d_arr.tofile(d_path)
            info["domains"][dom] = {
                "file": d_path.name,
                "num_docs": domain_docs[dom],
                "num_tokens": int(d_arr.size),
                "num_utf8_bytes": domain_bytes[dom],
                "bytes_per_token": round(domain_bytes[dom] / max(d_arr.size, 1), 4),
            }

    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom BPE tokenizer & pack binary shards")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train.jsonl & val.jsonl")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    train_jsonl = args.data_dir / "train.jsonl"
    val_jsonl = args.data_dir / "val.jsonl"
    if not train_jsonl.exists() or not val_jsonl.exists():
        raise FileNotFoundError(f"Expected train.jsonl and val.jsonl in {args.data_dir}")
    if args.vocab_size > 65535:
        raise ValueError("vocab_size must be <= 65535 to pack into uint16 shards")

    print(f"Training byte-level BPE tokenizer (vocab_size={args.vocab_size}) on {train_jsonl}...")
    tokenizer = train_byte_bpe(train_jsonl, vocab_size=args.vocab_size, min_frequency=args.min_frequency)
    token_byte_lengths = compute_token_byte_lengths(tokenizer)
    verify_tokenizer(tokenizer, token_byte_lengths)

    tok_path = args.data_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))
    print(f"Saved verified tokenizer to {tok_path}")

    eos_id = tokenizer.token_to_id("<|eos|>")
    bos_id = tokenizer.token_to_id("<|bos|>")

    train_info = pack_split(
        tokenizer, train_jsonl, args.data_dir / "train.bin", eos_id, token_byte_lengths, write_domain_shards=False
    )
    val_info = pack_split(
        tokenizer, val_jsonl, args.data_dir / "val.bin", eos_id, token_byte_lengths, write_domain_shards=True
    )

    # Parallel EN vs. TR fertility comparison
    en_stats = measure_fertility(tokenizer, [en for en, _ in PARALLEL_EN_TR])
    tr_stats = measure_fertility(tokenizer, [tr for _, tr in PARALLEL_EN_TR])

    fertility_report = {
        "parallel_en": en_stats,
        "parallel_tr": tr_stats,
        "tr_to_en_fertility_ratio": round(
            tr_stats["fertility_tok_per_word"] / max(en_stats["fertility_tok_per_word"], 1e-9), 3
        ),
        "tr_to_en_token_overhead": round(tr_stats["tokens"] / max(en_stats["tokens"], 1), 3),
    }

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "special_tokens": {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS},
        "token_byte_lengths": token_byte_lengths,
        "splits": {
            "train": train_info,
            "val": val_info,
        },
        "fertility_analysis": fertility_report,
    }
    meta_path = args.data_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Tokenizer & Shard Summary ===")
    print(f"Vocab size        : {meta['vocab_size']:,} (special tokens: 0..{len(SPECIAL_TOKENS) - 1})")
    print(
        f"Train shard       : {train_info['num_tokens']:,} tokens "
        f"({train_info['num_docs']:,} docs, {train_info['bytes_per_token']:.3f} bytes/tok)"
    )
    print(
        f"Val shard         : {val_info['num_tokens']:,} tokens "
        f"({val_info['num_docs']:,} docs, {val_info['bytes_per_token']:.3f} bytes/tok)"
    )
    for dom, d_info in val_info.get("domains", {}).items():
        print(
            f"  Val [{dom:<11}]: {d_info['num_tokens']:,} tokens "
            f"({d_info['num_docs']:,} docs, {d_info['bytes_per_token']:.3f} bytes/tok)"
        )

    print("\n=== Parallel EN vs. TR Fertility Analysis ===")
    print(
        f"  English : {en_stats['tokens']:>4} tok | {en_stats['words']:>3} words | "
        f"{en_stats['fertility_tok_per_word']:.3f} tok/word | {en_stats['bytes_per_token']:.3f} bytes/tok"
    )
    print(
        f"  Turkish : {tr_stats['tokens']:>4} tok | {tr_stats['words']:>3} words | "
        f"{tr_stats['fertility_tok_per_word']:.3f} tok/word | {tr_stats['bytes_per_token']:.3f} bytes/tok"
    )
    print(
        f"  Overhead: Turkish uses {fertility_report['tr_to_en_token_overhead']:.2f}x total tokens "
        f"({fertility_report['tr_to_en_fertility_ratio']:.2f}x tok/word) -> motivates val_bpb!"
    )
    print(f"Metadata written to: {meta_path}")


if __name__ == "__main__":
    main()
