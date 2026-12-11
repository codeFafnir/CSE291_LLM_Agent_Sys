"""Compare Continuum's 2s pin with the four-action policy on one shared gap list.

Four 30k-token sessions do not fit in an 89,152-token pool. Continuum can pin two.
The adaptive policy may quantize or move the rest instead of prefilling them.
"""

import json
import sys
from pathlib import Path

SWESMITH = Path(__file__).resolve().parents[1] / "swesmith"
VLLM_SCHED = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "vllm"
    / "vllm"
    / "v1"
    / "core"
    / "sched"
)
sys.path.insert(0, str(SWESMITH))
sys.path.insert(0, str(VLLM_SCHED))

from cache_policy import choose_action  # noqa: E402
from tool_gaps import sample_tool_gaps, write_tool_gaps  # noqa: E402

POOL = 89152
SESSIONS = 4
TOKENS = 30000
BLOCKS_PER_TOKEN = 1
SEED = 1
PREFILL_PER_TOKEN = 1.0 / 2800.0
COPY_S = 0.05
QUANT_OVERHEAD_S = 0.5
MIN_MOVE_S = 2.0
CONTINUUM_TTL_S = 2.0


def continuum_one(gap_s: float, pinned: bool, tokens: int) -> tuple[str, float]:
    if not pinned or gap_s > CONTINUUM_TTL_S:
        return "evict", tokens * PREFILL_PER_TOKEN
    return "keep", 0.0


def main() -> None:
    gaps = sample_tool_gaps(SESSIONS, SEED)
    out_dir = Path(__file__).resolve().parent
    gap_path = out_dir / "adaptive-gaps.json"
    write_tool_gaps(gap_path, gaps)
    samples = [(gap, False) for gap in gaps]
    prefill_s = TOKENS * PREFILL_PER_TOKEN
    mem = float(TOKENS * BLOCKS_PER_TOKEN)
    pins = POOL // TOKENS
    continuum_actions: list[str] = []
    continuum_prefill = 0.0
    adaptive_actions: list[str] = []
    adaptive_prefill = 0.0
    adaptive_copy = 0.0
    free = float(POOL)
    for index, gap_s in enumerate(gaps):
        action, cost = continuum_one(gap_s, index < pins, TOKENS)
        continuum_actions.append(action)
        continuum_prefill += cost
        choice = choose_action(
            samples,
            [],
            mem,
            free,
            mem,
            prefill_s,
            COPY_S,
            COPY_S,
            2.0,
            QUANT_OVERHEAD_S,
            MIN_MOVE_S,
        )
        adaptive_actions.append(choice.action)
        if choice.action == "keep" and gap_s <= choice.tau_s:
            free -= mem
        elif choice.action == "quant_keep" and gap_s <= choice.tau_s:
            free -= mem / 2.0
        elif choice.action == "move":
            adaptive_copy += COPY_S * 2.0
        else:
            adaptive_prefill += prefill_s
    report = {
        "pool_tokens": POOL,
        "sessions": SESSIONS,
        "tokens_each": TOKENS,
        "gaps": gaps,
        "continuum_pins": pins,
        "continuum_actions": continuum_actions,
        "continuum_prefill_s": continuum_prefill,
        "adaptive_actions": adaptive_actions,
        "adaptive_prefill_s": adaptive_prefill,
        "adaptive_copy_s": adaptive_copy,
        "adaptive_time_s": adaptive_prefill + adaptive_copy,
        "beats_continuum": adaptive_prefill + adaptive_copy < continuum_prefill,
        "connector_gate": (
            "OffloadingConnectorScheduler.request_finished returns False for an "
            "untracked request and does not store blocks. The scheduler logs "
            "fallback=evict and frees the GPU pin. Move is scored, not completed "
            "on the GPU, until that connector accepts the blocks."
        ),
    }
    dest = out_dir / "adaptive-compare.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("beats_continuum", "continuum_prefill_s", "adaptive_time_s", "adaptive_actions")}))


if __name__ == "__main__":
    main()
