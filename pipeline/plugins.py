"""Load recipe plugins.

A plugin reference is `path/to/file.py:function`, resolved relative to the recipe directory
(or absolute). This lets a recipe plug its own generator, verifiers or scorer into the generic
pipeline without the pipeline importing recipe code by package name.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable


class PluginError(ValueError):
    pass


def resolve_ref(ref: str, base_dir: Path) -> tuple[Path, str]:
    if ":" not in ref:
        raise PluginError(f"plugin reference must look like 'file.py:function', got {ref!r}")
    file_part, func = ref.rsplit(":", 1)
    path = Path(file_part)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    if not path.is_file():
        raise PluginError(f"plugin file not found: {path}")
    if not func.isidentifier():
        raise PluginError(f"invalid plugin function name {func!r} in {ref!r}")
    return path, func


def load_plugin(ref: str, base_dir: Path) -> Callable[..., Any]:
    path, func = resolve_ref(ref, base_dir)
    # Make the recipe directory importable so plugin modules can use sibling packages
    # (e.g. `from eval import eval`) exactly as they would when run from the recipe dir.
    for p in (str(path.parent), str(Path(base_dir).resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)
    mod_name = "mlf_plugin_" + path.stem + "_" + str(abs(hash(str(path))))
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
    else:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise PluginError(f"cannot load plugin module {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    try:
        return getattr(mod, func)
    except AttributeError as e:
        raise PluginError(f"{path} has no attribute {func!r}") from e
