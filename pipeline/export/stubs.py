"""Export targets planned for R5. Interfaces only in R0."""
from __future__ import annotations

from pathlib import Path


class MLXExporter:
    """iOS: MLX 4-bit via mlx_lm.convert (needs mlx-lm >= 0.30.7 for qwen3_5)."""
    target = "mlx"

    def export(self, merged: Path, out_dir: Path, bits: int = 4, group_size: int = 64) -> Path:
        raise NotImplementedError("MLX export is planned for R5 (see docs/ROADMAP.md)")


class LiteRTExporter:
    """Android: LiteRT (.tflite / .litertlm) or ExecuTorch (.pte)."""
    target = "litert"

    def export(self, merged: Path, out_dir: Path, quant: str = "int4") -> Path:
        raise NotImplementedError("LiteRT/ExecuTorch export is planned for R5 (see docs/ROADMAP.md)")
