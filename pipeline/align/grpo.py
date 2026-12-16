"""GRPO (arXiv 2402.03300) with rewards computed by code verifiers, for parse and tool-call tasks.

Reward contract: a reward function maps (prompt messages, completion text, gold row) to a float in [0, 1].
`verifier_reward` builds one from a recipe verifier plugin so the same checks filter data and score RL samples.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .base import AlignConfig, AlignResult

RewardFn = Callable[[list[dict], str, dict], float]


def verifier_reward(verifier: Callable[[dict, str], list[str]], weights: dict[str, float] | None = None) -> RewardFn:
    """Reward = 1.0 if the completion passes every check, else partial credit by number of failures.

    `verifier(row, split)` returns failure reasons. The completion replaces the gold assistant turn of a
    copy of the row before verification, so verifiers written for dataset rows can be reused unchanged.
    """
    def reward(prompt: list[dict], completion: str, gold_row: dict) -> float:
        row = json.loads(json.dumps(gold_row))
        msgs = row.get("messages", [])
        idx = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=None)
        if idx is None:
            return 0.0
        from ..datagen.verify import parse_json
        obj, ok = parse_json(completion)
        if "<tool_call>" in completion:
            msgs[idx] = {"role": "assistant", "content": completion}
        else:
            msgs[idx] = {"role": "assistant", "content": completion if ok or obj is None else completion}
        errs = list(verifier(row, "train") or [])
        if not errs:
            return 1.0
        return max(0.0, 1.0 - 0.5 * len(errs))
    return reward


class GRPOAligner:
    method = "grpo"

    def __init__(self, reward_fns: list[RewardFn]):
        if not reward_fns:
            raise ValueError("GRPO needs at least one reward function")
        self.reward_fns = reward_fns

    def run(self, cfg: AlignConfig, resume_from: Path | None = None) -> AlignResult:
        # Planned for R2: trl.GRPOTrainer over the SFT adapter, group size cfg.num_generations,
        # rewards from self.reward_fns, checkpointing and the gaming guard shared with pipeline.sft.
        raise NotImplementedError("GRPO alignment is planned for R2 (see docs/ROADMAP.md)")
