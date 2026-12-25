"""Phase 1 — generate pairwise preference data for reward-model / DPO training.

For each domain prompt we produce TWO responses:

* ``chosen``  — detailed, structured, actionable
* ``rejected`` — vague, generic, unhelpful

Output is JSONL with ``{"prompt", "chosen", "rejected"}`` per line.

Two modes:

* **API mode** (default) — uses the Anthropic Python SDK. Needs ``ANTHROPIC_API_KEY``.
* **Mock mode** (``--mock``) — fully offline, deterministic synthetic data so the
  rest of the pipeline can be exercised without an API key or network.

Usage::

    python -m data.generate_preferences --n 800 --out data/preferences.jsonl
    python -m data.generate_preferences --n 800 --mock          # offline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from tqdm import tqdm

# Allow running both as a module (`python -m data.generate_preferences`) and as a
# script (`python data/generate_preferences.py`).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DOMAIN  # noqa: E402
from data.domain_topics import expand_prompts  # noqa: E402

CHOSEN_MODEL = os.getenv("GEN_MODEL", "claude-sonnet-4-6")

CHOSEN_SYSTEM = (
    f"You are an expert mentor in {DOMAIN}. Answer the user's question with a "
    "detailed, well-structured, highly actionable response. Use concrete steps, "
    "specific examples, numbers, and trade-offs. Aim for 150-300 words."
)
REJECTED_SYSTEM = (
    "You are a lazy, unhelpful assistant. Answer the user's question in a vague, "
    "generic way. Be short, non-committal, and avoid any concrete steps, numbers, "
    "or examples. Use platitudes like 'it depends' and 'just be yourself'. "
    "Keep it under 60 words."
)


# --------------------------------------------------------------------------- #
# API generation
# --------------------------------------------------------------------------- #
def _gen_api(prompt: str, system: str, client, max_tokens: int) -> str:
    msg = client.messages.create(
        model=CHOSEN_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if block.type == "text").strip()


def generate_api(prompts: list[str], out_path: Path) -> int:
    from anthropic import Anthropic

    client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for prompt in tqdm(prompts, desc="preferences (API)"):
            try:
                chosen = _gen_api(prompt, CHOSEN_SYSTEM, client, max_tokens=512)
                rejected = _gen_api(prompt, REJECTED_SYSTEM, client, max_tokens=128)
            except Exception as exc:  # noqa: BLE001 - keep going, log and retry once
                print(f"  ! error on prompt, retrying in 5s: {exc}", file=sys.stderr)
                time.sleep(5)
                continue
            if not chosen or not rejected or chosen == rejected:
                continue
            f.write(json.dumps({"prompt": prompt, "chosen": chosen,
                                "rejected": rejected}) + "\n")
            written += 1
    return written


# --------------------------------------------------------------------------- #
# Mock generation (offline, deterministic)
# --------------------------------------------------------------------------- #
def _mock_chosen(prompt: str) -> str:
    return (
        f"Great question. Here's a concrete plan for: \"{prompt}\"\n\n"
        "1. **Assess your baseline.** Write down where you stand today on the 2-3 "
        "skills or metrics that matter most for this goal, and what 'good' looks like.\n"
        "2. **Set a 30/60/90-day target.** Make each milestone measurable "
        "(e.g. 'ship 2 PRs that touch the data layer', 'pass 5 mock interviews').\n"
        "3. **Find the highest-leverage action.** Usually that's deliberate practice "
        "plus feedback from someone one level ahead of you.\n"
        "4. **Make your progress visible.** Keep a brag-doc of wins with numbers so "
        "you can point to impact later.\n\n"
        "Trade-off to watch: moving fast can mean shallow learning, so pair each "
        "milestone with a short retro on what you actually internalized."
    )


def _mock_rejected(prompt: str) -> str:
    return (
        "Honestly it depends on a lot of things. Everyone's different, so just do "
        "what feels right for you and stay positive. Things usually work out if you "
        "keep at it. Good luck!"
    )


def generate_mock(prompts: list[str], out_path: Path) -> int:
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for prompt in tqdm(prompts, desc="preferences (mock)"):
            f.write(json.dumps({
                "prompt": prompt,
                "chosen": _mock_chosen(prompt),
                "rejected": _mock_rejected(prompt),
            }) + "\n")
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate pairwise preference data.")
    ap.add_argument("--n", type=int, default=800, help="number of pairs (500-1000)")
    ap.add_argument("--out", type=Path, default=Path("data/preferences.jsonl"))
    ap.add_argument("--mock", action="store_true",
                    help="offline synthetic data, no API key needed")
    ap.add_argument("--seed", type=int, default=0)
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

    print(f"Wrote {n} preference pairs to {args.out}")


if __name__ == "__main__":
    main()
