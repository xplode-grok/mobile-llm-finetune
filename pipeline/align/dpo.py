"""DPO (arXiv 2305.18290) on preference pairs.

Pair contract: JSONL rows {"prompt": [messages], "chosen": [assistant message], "rejected": [assistant message]}.
Pairs can be mined from verifier failures: a sampled completion that fails a check is "rejected", the gold is "chosen".
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .base import AlignConfig, AlignResult


def mine_pairs(rows: Iterable[dict], samples: dict[str, list[str]], verifier, split: str = "train") -> list[dict]:
    """Build preference pairs: gold assistant answer vs sampled answers that fail the verifier."""
    import copy
    pairs = []
    for row in rows:
        gold = [m for m in row["messages"] if m.get("role") == "assistant"]
        if not gold:
            continue
        prompt = row["messages"][: next(i for i, m in enumerate(row["messages"]) if m.get("role") == "assistant")]
        for s in samples.get(row.get("id"), []):
            cand = copy.deepcopy(row)
            idx = next(i for i, m in enumerate(cand["messages"]) if m.get("role") == "assistant")
            cand["messages"][idx] = {"role": "assistant", "content": s}
            if verifier(cand, split):
                pairs.append({"prompt": prompt, "chosen": [gold[0]], "rejected": [cand["messages"][idx]]})
    return pairs


class DPOAligner:
    method = "dpo"

    def run(self, cfg: AlignConfig, resume_from: Path | None = None) -> AlignResult:
        # Planned: trl.DPOTrainer on the SFT adapter with pairs from mine_pairs or a curated file.
        raise NotImplementedError("DPO alignment is a candidate method (see docs/METHODS.md); trainer not wired yet")
