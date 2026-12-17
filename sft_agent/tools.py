"""Deterministic tools and ReAct execution loop for Act II (Micro-Agent Demo).

Provides two safe, zero-side-effect tools:
  - calc(expr)    : safe AST arithmetic evaluator (+, -, *, /, //, %, **)
  - lookup(topic) : curated mini-encyclopedia (science, geography, LLM history)

Also provides the shared ReAct generation loop used by `agent_cli.py`,
`train_sft.py` evaluation, and `train_grpo.py` rollouts.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

from tokenizers import Tokenizer
import torch

from models.common import BaseLanguageModel

# ---------------------------------------------------------------------------
# Safe AST Calculator
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def tool_calc(expr: str) -> tuple[bool, str]:
    """Evaluate a basic arithmetic expression safely via AST."""
    cleaned = expr.strip().strip("'\"")
    if not cleaned or len(cleaned) > 80:
        return False, "error: invalid expression"
    try:
        tree = ast.parse(cleaned, mode="eval")
        res = _eval_ast(tree)
        if not (res == res and abs(res) < 1e15):
            return False, "error: out of range"
        return True, format_number(res)
    except Exception as exc:
        return False, f"error: {exc}"


# ---------------------------------------------------------------------------
# Curated Mini-Encyclopedia (Science, Geography, History & LLM Evolution)
# ---------------------------------------------------------------------------
ENCYCLOPEDIA: dict[str, dict[str, Any]] = {
    # Solar system & astronomy
    "mercury": {"fact": "Mercury is the closest planet to the Sun and has 0 moons.", "moons": 0, "order": 1},
    "venus": {"fact": "Venus is the second planet from the Sun and has 0 moons.", "moons": 0, "order": 2},
    "earth": {"fact": "Earth is the third planet from the Sun and has 1 moon.", "moons": 1, "order": 3},
    "mars": {"fact": "Mars is the fourth planet from the Sun, known as the Red Planet, and has 2 moons.", "moons": 2, "order": 4},
    "jupiter": {"fact": "Jupiter is the largest planet in the solar system and has 95 known moons.", "moons": 95, "order": 5},
    "saturn": {"fact": "Saturn is famous for its icy rings and has 146 known moons.", "moons": 146, "order": 6},
    "uranus": {"fact": "Uranus is an ice giant tilted on its side and has 28 known moons.", "moons": 28, "order": 7},
    "neptune": {"fact": "Neptune is the eighth and farthest planet from the Sun and has 16 known moons.", "moons": 16, "order": 8},
    "sun": {"fact": "The Sun is a G-type star at the center of the solar system with a surface temperature of 5500 degrees Celsius.", "temp_c": 5500},
    "moon": {"fact": "Earth's Moon orbits at an average distance of 384400 kilometers.", "distance_km": 384400},
    # Physics, chemistry & biology
    "water": {"fact": "Water boils at 100 degrees Celsius and freezes at 0 degrees Celsius at standard pressure.", "boil_c": 100, "freeze_c": 0},
    "light": {"fact": "Light travels in a vacuum at 300000 kilometers per second.", "speed_kms": 300000},
    "sound": {"fact": "Sound travels through dry air at about 343 meters per second.", "speed_ms": 343},
    "oxygen": {"fact": "Oxygen has atomic number 8 and makes up about 21 percent of Earth's atmosphere.", "atomic_num": 8},
    "carbon": {"fact": "Carbon has atomic number 6 and forms the backbone of organic molecules.", "atomic_num": 6},
    "gold": {"fact": "Gold has chemical symbol Au and atomic number 79.", "atomic_num": 79},
    "iron": {"fact": "Iron has chemical symbol Fe and atomic number 26.", "atomic_num": 26},
    "dna": {"fact": "DNA is a double-helix molecule that stores genetic instructions in living organisms."},
    "photosynthesis": {"fact": "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in plants."},
    "gravity": {"fact": "Earth's surface gravitational acceleration is approximately 9.8 meters per second squared."},
    # World geography & capitals
    "turkey": {"fact": "The capital of Turkey is Ankara, and its largest city is Istanbul.", "capital": "Ankara"},
    "france": {"fact": "The capital of France is Paris, located on the Seine River.", "capital": "Paris"},
    "japan": {"fact": "The capital of Japan is Tokyo, one of the most populous cities in the world.", "capital": "Tokyo"},
    "germany": {"fact": "The capital of Germany is Berlin.", "capital": "Berlin"},
    "italy": {"fact": "The capital of Italy is Rome, home to the ancient Colosseum.", "capital": "Rome"},
    "brazil": {"fact": "The capital of Brazil is Brasilia, and the Amazon rainforest covers much of the north.", "capital": "Brasilia"},
    "egypt": {"fact": "The capital of Egypt is Cairo, near the Great Pyramids of Giza.", "capital": "Cairo"},
    "canada": {"fact": "The capital of Canada is Ottawa.", "capital": "Ottawa"},
    "everest": {"fact": "Mount Everest is the highest mountain above sea level at 8849 meters.", "height_m": 8849},
    "nile": {"fact": "The Nile River flows northward through northeastern Africa for about 6650 kilometers.", "length_km": 6650},
    # LLM architecture history (fun live presentation showcase!)
    "gpt2": {"fact": "GPT-2 (2019) is a pre-norm autoregressive Transformer using learned positional embeddings, LayerNorm, full MHA, and GELU.", "year": 2019},
    "llama": {"fact": "Llama (2023-24) modernized dense Transformers with RoPE, RMSNorm, SwiGLU, and Grouped-Query Attention (GQA).", "year": 2023},
    "rope": {"fact": "RoPE (Rotary Position Embeddings) encodes relative token positions by rotating query and key vectors in 2D planes."},
    "gqa": {"fact": "Grouped-Query Attention (GQA) shares key and value heads across groups of query heads to shrink the KV cache."},
    "moe": {"fact": "Mixture-of-Experts (MoE) activates only a sparse subset of feed-forward experts per token, scaling parameters without scaling FLOPs."},
    "deepseek_v3": {"fact": "DeepSeek-V3 (2024) uses fine-grained MoE with shared experts and auxiliary-loss-free bias load balancing.", "year": 2024},
    "deepseek_r1": {"fact": "DeepSeek-R1 (2025) unlocked chain-of-thought reasoning using GRPO verifiable-reward RL without changing the DeepSeek-V3 architecture.", "year": 2025},
    "grpo": {"fact": "GRPO (Group Relative Policy Optimization) normalizes rewards across a group of sampled completions, removing the need for a separate critic network."},
    "deepseek_v4_flash": {"fact": "DeepSeek-V4.1-Flash (2026) introduces a Causal Encoder-Decoder (CED) split, CSA2 cross-layer KV reuse, SWA, and Engram conditional memory.", "year": 2026},
    "engram": {"fact": "Engram conditional memory uses O(1) hashed n-gram lookup tables gated by context to offload static factual recall from dense FFN FLOPs."},
    "looped_transformer": {"fact": "Looped Transformers reuse shared layers across multiple recurrent depth steps to scale latent test-time compute without adding parameters."},
}


def _normalize_topic(raw: str) -> str:
    t = raw.strip().strip("'\"").lower()
    t = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    aliases = {
        "gpt_2": "gpt2",
        "deepseek_v4": "deepseek_v4_flash",
        "deepseek_v4_1_flash": "deepseek_v4_flash",
        "deepseek_flash": "deepseek_v4_flash",
        "r1": "deepseek_r1",
        "v3": "deepseek_v3",
        "mount_everest": "everest",
        "nile_river": "nile",
        "looped_transformers": "looped_transformer",
    }
    return aliases.get(t, t)


def tool_lookup(topic: str) -> tuple[bool, str]:
    """Look up a topic in the curated mini-encyclopedia."""
    key = _normalize_topic(topic)
    if key in ENCYCLOPEDIA:
        return True, ENCYCLOPEDIA[key]["fact"]
    # Fallback substring match for close phrasing
    for k, entry in ENCYCLOPEDIA.items():
        if key and (key in k or k in key):
            return True, entry["fact"]
    return False, f"not found: {topic.strip()}"


_TOOL_CALL_RE = re.compile(r"^\s*(calc|lookup)\s*\((.*)\)\s*$", re.DOTALL | re.IGNORECASE)


def execute_tool(call_str: str) -> tuple[bool, str, str]:
    """Parse and run a tool call string like `calc(7 * 8)` or `lookup(mars)`.

    Returns:
        (ok, tool_name, observation_str)
    """
    m = _TOOL_CALL_RE.match(call_str.strip())
    if not m:
        return False, "invalid", f"error: unrecognized tool call '{call_str.strip()}'"
    tool_name = m.group(1).lower()
    arg = m.group(2).strip()
    if tool_name == "calc":
        ok, obs = tool_calc(arg)
        return ok, "calc", obs
    ok, obs = tool_lookup(arg)
    return ok, "lookup", obs


# ---------------------------------------------------------------------------
# ReAct Rollout & Parsing Utilities (shared by SFT eval, GRPO, and agent_cli)
# ---------------------------------------------------------------------------
def extract_final_answer(text: str) -> str | None:
    """Extract the final answer after 'Final answer:' (or last non-tag line)."""
    m = re.search(r"Final answer:\s*(.+?)(?:<\|eos\|>|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        ans = m.group(1).strip()
        # Strip trailing period for clean exact-match comparisons
        return ans.rstrip(".")
    return None


def score_agent_trace(
    trace_text: str,
    expected_answer: str,
    tool_results: list[tuple[bool, str, str]],
) -> dict[str, Any]:
    """Deterministic verifiable reward matching PROJECT_PLAN.md Section 5:
      format_ok (+0.2) + tool_valid (+0.3) + exact_answer (+1.0)
    """
    has_think = "<|think|>" in trace_text and "<|/think|>" in trace_text
    has_tool = "<|tool|>" in trace_text and "<|/tool|>" in trace_text
    has_final = "final answer:" in trace_text.lower()
    format_ok = has_think and has_tool and has_final

    tool_valid = len(tool_results) > 0 and all(ok for ok, _, _ in tool_results)

    pred = extract_final_answer(trace_text)
    exact_answer = False
    if pred is not None:
        p_norm = re.sub(r"\s+", " ", pred.strip().lower()).rstrip(".")
        e_norm = re.sub(r"\s+", " ", expected_answer.strip().lower()).rstrip(".")
        if p_norm == e_norm:
            exact_answer = True
        else:
            # Also accept numeric equivalence (e.g. "56.0" vs "56")
            try:
                if abs(float(p_norm) - float(e_norm)) < 1e-6:
                    exact_answer = True
            except ValueError:
                # For factual answers, accept if expected answer phrase is contained cleanly
                if len(e_norm) >= 4 and e_norm in p_norm:
                    exact_answer = True

    reward = (0.2 if format_ok else 0.0) + (0.3 if tool_valid else 0.0) + (1.0 if exact_answer else 0.0)
    return {
        "format_ok": format_ok,
        "tool_valid": tool_valid,
        "exact_answer": exact_answer,
        "predicted_answer": pred,
        "reward": round(reward, 4),
    }


@torch.no_grad()
def run_react_rollout(
    model: BaseLanguageModel,
    tokenizer: Tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    top_k: int | None = 40,
    max_tool_calls: int = 4,
) -> dict[str, Any]:
    """Run an interactive ReAct generation loop with real deterministic tool execution.

    Returns token IDs, an `assistant_mask` (1 for model-generated tokens, 0 for prompt
    and injected `<|obs|>...<|/obs|>` tool observations), tool call trace, and decoded text.
    """
    was_training = model.training
    model.eval()
    try:
        eos_id = tokenizer.token_to_id("<|eos|>")
        tool_start_id = tokenizer.token_to_id("<|tool|>")
        tool_end_id = tokenizer.token_to_id("<|/tool|>")

        prompt_str = f"<|user|> {question.strip()} <|assistant|>"
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids

        seq_ids: list[int] = list(prompt_ids)
        assistant_mask: list[int] = [0] * len(prompt_ids)
        tool_results: list[tuple[bool, str, str]] = []
        in_tool = False
        current_tool_tokens: list[int] = []

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, _, kv_cache = model(idx, use_cache=True)

        steps_used = 0
        while steps_used < max_new_tokens and len(seq_ids) < model.config.seq_len - 1:
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_tok = int(torch.argmax(next_logits, dim=-1).item())
            else:
                scaled = next_logits / temperature
                if top_k is not None and 0 < top_k < scaled.size(-1):
                    v, _ = torch.topk(scaled, top_k)
                    scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                probs = torch.softmax(scaled, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())

            seq_ids.append(next_tok)
            assistant_mask.append(1)
            steps_used += 1

            if next_tok == eos_id:
                break

            if next_tok == tool_start_id:
                in_tool = True
                current_tool_tokens = []
                next_input = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                logits, _, kv_cache = model(next_input, kv_cache=kv_cache, use_cache=True)
                continue

            if next_tok == tool_end_id and in_tool:
                in_tool = False
                if len(tool_results) < max_tool_calls:
                    call_str = tokenizer.decode(current_tool_tokens, skip_special_tokens=True).strip()
                    ok, tname, obs = execute_tool(call_str)
                    tool_results.append((ok, tname, obs))
                    obs_str = f"<|obs|> {obs} <|/obs|>"
                    obs_ids = tokenizer.encode(obs_str, add_special_tokens=False).ids
                    # Feed `<|/tool|>` + injected `<|obs|>...<|/obs|>` chunk into KV cache
                    chunk = [next_tok] + obs_ids
                    if len(seq_ids) + len(obs_ids) >= model.config.seq_len:
                        break
                    seq_ids.extend(obs_ids)
                    assistant_mask.extend([0] * len(obs_ids))
                    chunk_t = torch.tensor([chunk], dtype=torch.long, device=device)
                    logits, _, kv_cache = model(chunk_t, kv_cache=kv_cache, use_cache=True)
                    continue

            if in_tool:
                current_tool_tokens.append(next_tok)

            next_input = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            logits, _, kv_cache = model(next_input, kv_cache=kv_cache, use_cache=True)

        full_text = tokenizer.decode(seq_ids, skip_special_tokens=False)
        gen_only_text = tokenizer.decode(seq_ids[len(prompt_ids) :], skip_special_tokens=False)
        return {
            "seq_ids": seq_ids,
            "assistant_mask": assistant_mask,
            "prompt_len": len(prompt_ids),
            "tool_results": tool_results,
            "full_text": full_text,
            "assistant_text": gen_only_text,
        }
    finally:
        if was_training:
            model.train()
