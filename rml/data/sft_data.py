"""Phase 1 — generate supervised fine-tuning (SFT) data.

Each example is a ``{"prompt", "response"}`` pair where ``response`` is an ideal,
high-quality answer in the career/technical-advice domain. ~2000 examples.

Like ``generate_preferences.py`` this supports an offline ``--mock`` mode.

Usage::

    python -m data.sft_data --n 2000 --out data/sft.jsonl
    python -m data.sft_data --n 2000 --mock
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DOMAIN  # noqa: E402
from data.domain_topics import expand_prompts  # noqa: E402

GEN_MODEL = os.getenv("GEN_MODEL", "claude-sonnet-4-6")

IDEAL_SYSTEM = (
    f"You are an expert mentor in {DOMAIN}. Write the ideal answer to the user's "
    "question: structured, specific, and actionable, with concrete steps and "
    "examples. 150-300 words. No preamble, just the answer."
)


def _gen_api(prompt: str, client) -> str:
    msg = client.messages.create(
        model=GEN_MODEL,
        max_tokens=512,
        system=IDEAL_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def generate_api(prompts: list[str], out_path: Path) -> int:
    from anthropic import Anthropic

    client = Anthropic()
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for prompt in tqdm(prompts, desc="sft (API)"):
            try:
                response = _gen_api(prompt, client)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! error, retrying in 5s: {exc}", file=sys.stderr)
                time.sleep(5)
                continue
            if not response:
                continue
            f.write(json.dumps({"prompt": prompt, "response": response}) + "\n")
            written += 1
    return written


def _mock_response(prompt: str) -> str:
    return (
        f"Here's how I'd approach \"{prompt}\":\n\n"
        "**Start with the goal, not the tactics.** Define what success looks like in "
        "one sentence and a measurable outcome.\n\n"
        "**Then break it into a sequence:**\n"
        "1. Audit your current position honestly — skills, evidence, and gaps.\n"
        "2. Identify the single highest-leverage move and do it this week.\n"
        "3. Get feedback from someone one step ahead of where you want to be.\n"
        "4. Track progress with concrete artifacts (PRs, projects, numbers).\n\n"
        "**A common pitfall:** trying to do everything at once. Pick one thread, "
        "show momentum, and let early wins compound into the bigger goal."
    )


def generate_mock(prompts: list[str], out_path: Path) -> int:
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for prompt in tqdm(prompts, desc="sft (mock)"):
            f.write(json.dumps({"prompt": prompt,
                                "response": _mock_response(prompt)}) + "\n")
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SFT data.")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("data/sft.jsonl"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prompts = expand_prompts(args.n, seed=args.seed)

    if args.mock or not os.getenv("ANTHROPIC_API_KEY"):
        if not args.mock:
            print("ANTHROPIC_API_KEY not set — falling back to --mock mode.",
                  file=sys.stderr)
        n = generate_mock(prompts, args.out)
    else:
        n = generate_api(prompts, args.out)

    print(f"Wrote {n} SFT examples to {args.out}")


if __name__ == "__main__":
    main()
