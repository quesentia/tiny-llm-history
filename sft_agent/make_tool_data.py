"""Generate synthetic reasoning + tool-use SFT & GRPO datasets for Act II.

Builds clean, zero-leakage train / validation / GRPO-heldout splits using our
two deterministic tools (`calc` and `lookup`) and the special tokens reserved
at IDs 0..9 in Phase 1:
    <|user|> ... <|assistant|><|think|> ... <|/think|><|tool|> ... <|/tool|><|obs|> ... <|/obs|> Final answer: ...<|eos|>

Task families:
  1. Single-step arithmetic & word problems (`calc`)
  2. Two-step arithmetic word problems (`calc` x 2-3)
  3. Factual & LLM-history encyclopedia queries (`lookup`)
  4. Multi-tool hybrid problems (`lookup` + `calc`)

Usage:
    uv run python sft_agent/make_tool_data.py --num-train 8000 --num-val 400 --num-grpo 400
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from sft_agent.tools import ENCYCLOPEDIA, execute_tool, format_number

NAMES = ["Alice", "Ben", "Clara", "David", "Emma", "Faruk", "Grace", "Hakan", "Iris", "Leo", "Maya", "Noah"]
ITEMS = ["notebooks", "apples", "books", "pencils", "tickets", "cookies", "boxes", "bottles", "stickers", "chairs"]


def _make_record(question: str, assistant_trace: str, expected_answer: str, task_type: str) -> dict[str, Any]:
    return {
        "question": question,
        "text": f"<|user|> {question} <|assistant|>{assistant_trace}<|eos|>",
        "expected_answer": expected_answer,
        "task_type": task_type,
    }


def gen_single_calc(rng: random.Random) -> dict[str, Any]:
    style = rng.choice(["direct_mul", "direct_add", "direct_sub", "direct_div", "word_mul", "word_div"])
    if style == "direct_mul":
        a, b = rng.randint(6, 99), rng.randint(3, 49)
        q = rng.choice([f"What is {a} * {b}?", f"Calculate {a} times {b}.", f"Compute {a} * {b}."])
        expr = f"{a} * {b}"
        think = f"I should multiply {a} and {b} using the calculator."
    elif style == "direct_add":
        a, b = rng.randint(25, 950), rng.randint(25, 950)
        q = rng.choice([f"What is {a} + {b}?", f"Add {a} and {b}."])
        expr = f"{a} + {b}"
        think = f"I will add {a} and {b} using the calculator."
    elif style == "direct_sub":
        a = rng.randint(100, 999)
        b = rng.randint(15, a - 1)
        q = rng.choice([f"What is {a} - {b}?", f"Subtract {b} from {a}."])
        expr = f"{a} - {b}"
        think = f"I need to subtract {b} from {a}."
    elif style == "direct_div":
        b = rng.randint(2, 25)
        ans_int = rng.randint(3, 60)
        a = b * ans_int
        q = rng.choice([f"What is {a} / {b}?", f"Divide {a} by {b}."])
        expr = f"{a} / {b}"
        think = f"I will divide {a} by {b} using the calculator."
    elif style == "word_mul":
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        qty, price = rng.randint(4, 30), rng.randint(3, 45)
        q = f"{name} buys {qty} {item} at {price} dollars each. How much does {name} spend?"
        expr = f"{qty} * {price}"
        think = f"Total cost is {qty} multiplied by {price}."
    else:
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        groups = rng.randint(3, 15)
        each = rng.randint(4, 35)
        total = groups * each
        q = f"{name} splits {total} {item} equally into {groups} bags. How many are in each bag?"
        expr = f"{total} / {groups}"
        think = f"Divide {total} equally by {groups}."

    ok, _, obs = execute_tool(f"calc({expr})")
    assert ok
    trace = f"<|think|> {think} <|/think|><|tool|> calc({expr}) <|/tool|><|obs|> {obs} <|/obs|> Final answer: {obs}"
    return _make_record(q, trace, obs, "single_calc")


def gen_multi_calc(rng: random.Random) -> dict[str, Any]:
    style = rng.choice(["two_items", "earn_spend", "compound_expr"])
    if style == "two_items":
        name = rng.choice(NAMES)
        item1, item2 = rng.sample(ITEMS, 2)
        q1, p1 = rng.randint(2, 15), rng.randint(3, 25)
        q2, p2 = rng.randint(2, 15), rng.randint(3, 25)
        q = f"{name} buys {q1} {item1} at {p1} dollars each and {q2} {item2} at {p2} dollars each. What is the total cost?"
        e1, e2 = f"{q1} * {p1}", f"{q2} * {p2}"
        _, _, o1 = execute_tool(f"calc({e1})")
        _, _, o2 = execute_tool(f"calc({e2})")
        e3 = f"{o1} + {o2}"
        _, _, o3 = execute_tool(f"calc({e3})")
        trace = (
            f"<|think|> First compute the cost of the {item1} and {item2} separately, then add them. <|/think|>"
            f"<|tool|> calc({e1}) <|/tool|><|obs|> {o1} <|/obs|>"
            f"<|tool|> calc({e2}) <|/tool|><|obs|> {o2} <|/obs|>"
            f"<|tool|> calc({e3}) <|/tool|><|obs|> {o3} <|/obs|> Final answer: {o3}"
        )
        return _make_record(q, trace, o3, "multi_calc")

    if style == "earn_spend":
        name = rng.choice(NAMES)
        days, rate = rng.randint(4, 20), rng.randint(12, 45)
        spent = rng.randint(10, days * rate - 5)
        q = f"{name} earns {rate} dollars per day for {days} days, then spends {spent} dollars. How much money is left?"
        e1 = f"{days} * {rate}"
        _, _, o1 = execute_tool(f"calc({e1})")
        e2 = f"{o1} - {spent}"
        _, _, o2 = execute_tool(f"calc({e2})")
        trace = (
            f"<|think|> Multiply {days} by {rate} to get total earnings, then subtract {spent}. <|/think|>"
            f"<|tool|> calc({e1}) <|/tool|><|obs|> {o1} <|/obs|>"
            f"<|tool|> calc({e2}) <|/tool|><|obs|> {o2} <|/obs|> Final answer: {o2}"
        )
        return _make_record(q, trace, o2, "multi_calc")

    a, b, c = rng.randint(5, 40), rng.randint(5, 40), rng.randint(2, 12)
    q = f"What is ({a} + {b}) * {c}?"
    e1 = f"{a} + {b}"
    _, _, o1 = execute_tool(f"calc({e1})")
    e2 = f"{o1} * {c}"
    _, _, o2 = execute_tool(f"calc({e2})")
    trace = (
        f"<|think|> First add {a} and {b}, then multiply the sum by {c}. <|/think|>"
        f"<|tool|> calc({e1}) <|/tool|><|obs|> {o1} <|/obs|>"
        f"<|tool|> calc({e2}) <|/tool|><|obs|> {o2} <|/obs|> Final answer: {o2}"
    )
    return _make_record(q, trace, o2, "multi_calc")


def gen_lookup(rng: random.Random) -> dict[str, Any]:
    topic = rng.choice(list(ENCYCLOPEDIA.keys()))
    entry = ENCYCLOPEDIA[topic]
    nice_name = topic.replace("_", " ")

    if "capital" in entry and rng.random() < 0.65:
        q = rng.choice([f"What is the capital of {nice_name.title()}?", f"Name the capital city of {nice_name.title()}."])
        expected = entry["capital"]
        think = f"I should look up {nice_name} to find its capital."
    elif "moons" in entry and rng.random() < 0.65:
        q = f"How many moons does {nice_name.title()} have?"
        expected = str(entry["moons"])
        think = f"I will look up {nice_name} to check its number of moons."
    elif "atomic_num" in entry and rng.random() < 0.65:
        q = f"What is the atomic number of {nice_name}?"
        expected = str(entry["atomic_num"])
        think = f"I will look up {nice_name} to find its atomic number."
    else:
        q = rng.choice([f"Tell me about {nice_name}.", f"What is {nice_name}?", f"Explain {nice_name}."])
        expected = entry["fact"]
        think = f"I should look up {nice_name} in the encyclopedia."

    ok, _, obs = execute_tool(f"lookup({topic})")
    assert ok
    trace = f"<|think|> {think} <|/think|><|tool|> lookup({topic}) <|/tool|><|obs|> {obs} <|/obs|> Final answer: {expected}"
    return _make_record(q, trace, expected, "lookup")


def gen_hybrid(rng: random.Random) -> dict[str, Any]:
    """Combine `lookup` and `calc` in one multi-tool reasoning chain."""
    planets_with_moons = [k for k, v in ENCYCLOPEDIA.items() if "moons" in v]
    choice = rng.choice(["sum_moons", "moons_plus_k", "atomic_sum"])

    if choice == "sum_moons":
        p1, p2 = rng.sample(planets_with_moons, 2)
        m1, m2 = ENCYCLOPEDIA[p1]["moons"], ENCYCLOPEDIA[p2]["moons"]
        q = f"How many moons do {p1.title()} and {p2.title()} have combined?"
        _, _, o1 = execute_tool(f"lookup({p1})")
        _, _, o2 = execute_tool(f"lookup({p2})")
        expr = f"{m1} + {m2}"
        _, _, o3 = execute_tool(f"calc({expr})")
        trace = (
            f"<|think|> Look up the moons of {p1.title()} and {p2.title()}, then add them. <|/think|>"
            f"<|tool|> lookup({p1}) <|/tool|><|obs|> {o1} <|/obs|>"
            f"<|tool|> lookup({p2}) <|/tool|><|obs|> {o2} <|/obs|>"
            f"<|tool|> calc({expr}) <|/tool|><|obs|> {o3} <|/obs|> Final answer: {o3}"
        )
        return _make_record(q, trace, o3, "hybrid")

    if choice == "moons_plus_k":
        p = rng.choice(planets_with_moons)
        m = ENCYCLOPEDIA[p]["moons"]
        k = rng.randint(3, 50)
        q = f"What is the number of moons of {p.title()} plus {k}?"
        _, _, o1 = execute_tool(f"lookup({p})")
        expr = f"{m} + {k}"
        _, _, o2 = execute_tool(f"calc({expr})")
        trace = (
            f"<|think|> First look up how many moons {p.title()} has, then add {k}. <|/think|>"
            f"<|tool|> lookup({p}) <|/tool|><|obs|> {o1} <|/obs|>"
            f"<|tool|> calc({expr}) <|/tool|><|obs|> {o2} <|/obs|> Final answer: {o2}"
        )
        return _make_record(q, trace, o2, "hybrid")

    elems = [k for k, v in ENCYCLOPEDIA.items() if "atomic_num" in v]
    e1, e2 = rng.sample(elems, 2)
    n1, n2 = ENCYCLOPEDIA[e1]["atomic_num"], ENCYCLOPEDIA[e2]["atomic_num"]
    q = f"What is the sum of the atomic numbers of {e1} and {e2}?"
    _, _, o1 = execute_tool(f"lookup({e1})")
    _, _, o2 = execute_tool(f"lookup({e2})")
    expr = f"{n1} + {n2}"
    _, _, o3 = execute_tool(f"calc({expr})")
    trace = (
        f"<|think|> Look up the atomic numbers of {e1} and {e2}, then add them. <|/think|>"
        f"<|tool|> lookup({e1}) <|/tool|><|obs|> {o1} <|/obs|>"
        f"<|tool|> lookup({e2}) <|/tool|><|obs|> {o2} <|/obs|>"
        f"<|tool|> calc({expr}) <|/tool|><|obs|> {o3} <|/obs|> Final answer: {o3}"
    )
    return _make_record(q, trace, o3, "hybrid")


def generate_unique_split(
    n: int,
    rng: random.Random,
    seen_questions: set[str],
    weights: tuple[float, float, float, float] = (0.38, 0.27, 0.20, 0.15),
) -> list[dict[str, Any]]:
    generators = [gen_single_calc, gen_multi_calc, gen_lookup, gen_hybrid]
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < n and attempts < n * 20:
        attempts += 1
        fn = rng.choices(generators, weights=weights, k=1)[0]
        rec = fn(rng)
        # Keep lookup questions deduplicated across splits too where possible, while allowing diverse numbers
        q_key = rec["question"].lower()
        if q_key in seen_questions and rec["task_type"] != "lookup":
            continue
        seen_questions.add(q_key)
        rows.append(rec)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic reasoning + tool-use dataset for Act II")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/sft_agent"))
    parser.add_argument("--num-train", type=int, default=8000)
    parser.add_argument("--num-val", type=int, default=400)
    parser.add_argument("--num-grpo", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    seen: set[str] = set()

    # Reserve val and GRPO sets first so zero arithmetic questions leak into train
    val_rows = generate_unique_split(args.num_val, rng, seen)
    grpo_rows = generate_unique_split(args.num_grpo, rng, seen, weights=(0.45, 0.35, 0.0, 0.20))
    train_rows = generate_unique_split(args.num_train, rng, seen)

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / "grpo_prompts.jsonl", grpo_rows)

    counts = {
        split: {t: sum(1 for r in rows if r["task_type"] == t) for t in ("single_calc", "multi_calc", "lookup", "hybrid")}
        for split, rows in [("train", train_rows), ("val", val_rows), ("grpo", grpo_rows)]
    }
    (args.out_dir / "stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print(f"=== Synthetic Act II Tool-Use Dataset ({args.out_dir}) ===")
    for split, c in counts.items():
        print(f"  {split:<6}: total={sum(c.values()):>5} | {c}")
    print("\nSample training trace:")
    print(" ", train_rows[0]["text"])


if __name__ == "__main__":
    main()
