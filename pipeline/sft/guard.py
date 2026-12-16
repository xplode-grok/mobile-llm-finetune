"""Gaming guard: pause training while the GPU host is used for something else (e.g. a game).

The guard runs a configurable command before training and every N optimizer steps. The command
receives the configured process names as extra arguments and in MLF_GUARD_PROCESSES.
Convention: exit code 0 = free, any other exit code = busy. A command that cannot be started or
times out is treated as busy (fail safe), so training never competes with an unknown state.
When busy, the trainer saves a checkpoint and exits with `busy_exit_code` (default 75) so a
scheduler can retry later with --resume.
"""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
from dataclasses import dataclass, field


@dataclass
class GuardResult:
    busy: bool
    returncode: int | None
    detail: str = ""


def resolve_command(cmd: list[str], bases: list[Path]) -> list[str]:
    """Resolve relative paths inside the guard command against the recipe dir, then the repo root."""
    out = []
    for tok in cmd:
        if "/" in tok and not Path(tok).is_absolute():
            for b in bases:
                if (Path(b) / tok).exists():
                    tok = str((Path(b) / tok).resolve())
                    break
        out.append(tok)
    return out


@dataclass
class GamingGuard:
    enabled: bool = False
    command: list[str] = field(default_factory=list)
    processes: list[str] = field(default_factory=list)
    check_every_steps: int = 25
    timeout_s: float = 30.0
    bases: list = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict | None, bases: list | None = None) -> "GamingGuard":
        cfg = cfg or {}
        cmd = cfg.get("command") or []
        if isinstance(cmd, str):
            cmd = shlex.split(cmd)
        return cls(enabled=bool(cfg.get("enabled", False)), command=resolve_command(list(cmd), list(bases or [])),
                   processes=list(cfg.get("processes") or []),
                   check_every_steps=int(cfg.get("check_every_steps", 25)),
                   timeout_s=float(cfg.get("timeout_s", 30)),
                   bases=list(bases or []))

    def check(self) -> GuardResult:
        if not self.enabled:
            return GuardResult(False, 0, "disabled")
        if not self.command:
            return GuardResult(True, None, "guard enabled but no command configured")
        env = {**os.environ, "MLF_GUARD_PROCESSES": ",".join(self.processes)}
        try:
            p = subprocess.run([*self.command, *self.processes], env=env, capture_output=True, text=True,
                               timeout=self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            return GuardResult(True, None, f"guard command failed to run: {e}")
        out = (p.stdout or "").strip()[-500:]
        return GuardResult(p.returncode != 0, p.returncode, out)

    def due(self, step: int) -> bool:
        return self.enabled and self.check_every_steps > 0 and step > 0 and step % self.check_every_steps == 0
