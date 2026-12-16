from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class AlignConfig:
    method: str                      # grpo | dpo
    base_model: str
    adapter_dir: Path                # SFT adapter to continue from
    train_file: Path
    output_dir: Path
    tasks: list[str] = field(default_factory=list)
    beta: float = 0.04
    lr: float = 1e-5
    max_steps: int | None = None
    num_generations: int = 8
    seed: int = 3407
    extra: dict = field(default_factory=dict)


@dataclass
class AlignResult:
    adapter_dir: Path
    steps: int
    metrics: dict = field(default_factory=dict)


class Aligner(Protocol):
    def run(self, cfg: AlignConfig, resume_from: Path | None = None) -> AlignResult: ...
