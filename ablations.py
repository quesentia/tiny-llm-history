"""Turnkey Act I benchmark & Era 4 controlled ablations runner.

Runs the full scientifically matched experimental matrix (identical seed,
token stream, optimizer schedule, and token budget) on either Apple Silicon M4
or an NVIDIA cloud GPU (L4/A100), then runs eval/benchmark.py & eval/plot_results.py.

Experiments:
  [main]      1. gpt2            (Era 1 baseline)
              2. llama           (Era 2 modern dense)
              3. moe             (Era 3 DeepSeek-V3 style MoE)
              4. deepseek_flash  (Era 4 CED + CSA2 + SWA + MoE + Mini-Engram)
  [ablations] 5. deepseek_flash --no-engram      (Engram on vs. off)
              6. moe            --no-load-balance (Aux-loss-free balancing on vs. off)
  [eval]      7. eval/benchmark.py (KV scaling curve, prefill/decode, domain val_bpb, samples)
              8. eval/plot_results.py (Presentation-ready PNG charts in eval/figures/)

Usage:
    # Preview commands without running:
    uv run python ablations.py --preset small --total-tokens 16384000 --dry-run

    # Local MacBook M4 run (~16.4M tokens = 500 steps/model):
    uv run python ablations.py --preset small --total-tokens 16384000 --skip-existing

    # Cloud GPU (L4 / A100) full run:
    uv run python ablations.py --preset small --total-tokens 32768000 --batch-size 64 --grad-accum 1 --compile --skip-existing
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import sys
import time


@dataclass(frozen=True)
class RunSpec:
    group: str  # "main" or "ablations"
    model: str
    run_suffix: str
    extra_args: tuple[str, ...] = ()


EXPERIMENT_SPECS: list[RunSpec] = [
    # Act I Main 4-Era Showdown
    RunSpec("main", "gpt2", "gpt2"),
    RunSpec("main", "llama", "llama"),
    RunSpec("main", "moe", "moe"),
    RunSpec("main", "deepseek_flash", "deepseek_flash"),
    # Era 4 & MoE Controlled Ablations
    RunSpec("ablations", "deepseek_flash", "deepseek_flash_no_engram", ("--no-engram",)),
    RunSpec("ablations", "moe", "moe_no_lb", ("--no-load-balance",)),
]


def run_cmd(cmd: list[str], dry_run: bool) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"\n$ {printable}")
    if dry_run:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"  -> Completed in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Act I 4-era benchmark & Era 4 controlled ablations")
    parser.add_argument("--suite", choices=["all", "main", "ablations", "eval"], default="all")
    parser.add_argument("--preset", choices=["small", "large"], default="small")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--total-tokens", type=int, default=32_768_000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs that already have summary.json")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    data_dir = args.data_dir or Path("data/processed") / f"en_{args.preset}"
    py = sys.executable

    selected_groups = {"main", "ablations"} if args.suite == "all" else ({args.suite} if args.suite != "eval" else set())
    selected_specs = [s for s in EXPERIMENT_SPECS if s.group in selected_groups]

    print(f"=== tiny-llm-history Act I Sweep ({args.suite} | preset={args.preset}) ===")
    print(f"Data dir   : {data_dir}")
    print(f"Runs dir   : {args.runs_dir}")
    print(f"Budget     : {'max_steps=' + str(args.max_steps) if args.max_steps else f'{args.total_tokens / 1e6:.2f}M tokens'}")
    print(f"Batch cfg  : batch_size={args.batch_size}, grad_accum={args.grad_accum}, seed={args.seed}")

    for spec in selected_specs:
        run_name = f"{spec.run_suffix}_{args.preset}_s{args.seed}"
        summary_path = args.runs_dir / run_name / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"\n[SKIP] {run_name} already finished ({summary_path})")
            continue

        cmd = [
            py,
            "train.py",
            "--model", spec.model,
            "--preset", args.preset,
            "--data-dir", str(data_dir),
            "--runs-dir", str(args.runs_dir),
            "--run-name", run_name,
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--eval-every", str(args.eval_every),
            "--eval-batches", str(args.eval_batches),
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if args.max_steps is not None:
            cmd.extend(["--max-steps", str(args.max_steps)])
        else:
            cmd.extend(["--total-tokens", str(args.total_tokens)])
        if args.compile:
            cmd.append("--compile")
        cmd.extend(spec.extra_args)

        run_cmd(cmd, dry_run=args.dry_run)

    if args.suite in ("all", "eval"):
        bench_cmd = [
            py,
            "eval/benchmark.py",
            "--preset", args.preset,
            "--runs-dir", str(args.runs_dir),
            "--data-dir", str(data_dir),
            "--eval-batches", str(args.eval_batches),
            "--device", args.device,
        ]
        run_cmd(bench_cmd, dry_run=args.dry_run)

        plot_cmd = [
            py,
            "eval/plot_results.py",
            "--preset", args.preset,
            "--runs-dir", str(args.runs_dir),
            "--data-dir", str(data_dir),
        ]
        run_cmd(plot_cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
