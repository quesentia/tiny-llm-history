"""Interactive ReAct Micro-Agent CLI for Act II live presentation demo.

Loads a post-trained `MiniDeepSeekFlash` checkpoint (SFT or GRPO) with zero
architectural changes and runs a colorized `<|think|> -> <|tool|> -> <|obs|>`
loop using `calc(expr)` and `lookup(topic)`.

Usage:
    # Interactive REPL:
    uv run python sft_agent/agent_cli.py --ckpt runs/sft_agent_deepseek_flash/best.pt

    # Curated 4-question live presentation demo:
    uv run python sft_agent/agent_cli.py --ckpt runs/grpo_agent_deepseek_flash/best.pt --demo

    # Single prompt:
    uv run python sft_agent/agent_cli.py --ckpt runs/sft_agent_deepseek_flash/best.pt --prompt "What is (18 + 24) * 7?"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from tokenizers import Tokenizer
import torch

from models import build_model
from models.common import ModelConfig, get_device
from models.hub import ensure_checkpoint
from sft_agent.tools import run_react_rollout

DEMO_PROMPTS = [
    "What is (18 + 24) * 7?",
    "Alice buys 6 notebooks at 14 dollars each and 3 pens at 5 dollars each. What is the total cost?",
    "Explain deepseek r1.",
    "How many moons do Mars and Saturn have combined?",
]

# ANSI colors for crisp terminal presentation
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

_TAG_SPLIT_RE = re.compile(
    r"(<\|think\|>.*?<\|/think\|>|<\|tool\|>.*?<\|/tool\|>|<\|obs\|>.*?<\|/obs\|>)",
    re.DOTALL,
)


def render_trace(assistant_text: str) -> str:
    """Format raw ReAct special-token output cleanly for terminal demos."""
    cleaned = assistant_text.replace("<|eos|>", "").strip()
    parts = _TAG_SPLIT_RE.split(cleaned)
    lines: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if p.startswith("<|think|>"):
            body = p.removeprefix("<|think|>").removesuffix("<|/think|>").strip()
            lines.append(f"  {DIM}{CYAN}[Think]{RESET}  {DIM}{body}{RESET}")
        elif p.startswith("<|tool|>"):
            body = p.removeprefix("<|tool|>").removesuffix("<|/tool|>").strip()
            lines.append(f"  {YELLOW}[Tool]{RESET}   {body}")
        elif p.startswith("<|obs|>"):
            body = p.removeprefix("<|obs|>").removesuffix("<|/obs|>").strip()
            lines.append(f"  {GREEN}[Obs]{RESET}    {body}")
        else:
            lines.append(f"  {BOLD}[Answer]{RESET} {p}")
    return "\n".join(lines) if lines else f"  {cleaned}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Act II ReAct CLI on MiniDeepSeekFlash")
    parser.add_argument("--ckpt", type=Path, default=Path("runs/grpo_agent_deepseek_flash/best.pt"))
    parser.add_argument("--tok-path", type=Path, default=Path("data/processed/en_small/tokenizer.json"))
    parser.add_argument("--prompt", type=str, default=None, help="Run a single question and exit")
    parser.add_argument("--demo", action="store_true", help="Run 4 curated showcase questions")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    tokenizer = Tokenizer.from_file(str(args.tok_path))

    ckpt_path = ensure_checkpoint(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = build_model(ckpt["model_name"], cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    stage = ckpt.get("stage", "base")
    print(f"{BOLD}=== MiniDeepSeekFlash Micro-Agent ({stage} | {device}) ==={RESET}")
    print(f"{DIM}Checkpoint: {args.ckpt} | Tools: calc(expr), lookup(topic){RESET}\n")

    def answer_once(q: str) -> None:
        print(f"{BOLD}User:{RESET} {q}")
        roll = run_react_rollout(
            model,
            tokenizer,
            q,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(render_trace(roll["assistant_text"]))
        print()

    if args.prompt is not None:
        answer_once(args.prompt)
        return

    if args.demo:
        for q in DEMO_PROMPTS:
            answer_once(q)
        return

    print("Type a question (or 'quit' to exit). Try: 'What is 47 * 23?' or 'Explain deepseek r1.'\n")
    while True:
        try:
            q = input(f"{BOLD}You > {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        answer_once(q)


if __name__ == "__main__":
    main()
