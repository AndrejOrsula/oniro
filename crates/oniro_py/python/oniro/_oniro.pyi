"""Typed signatures for the compiled ``oniro._oniro`` extension."""

import os
from typing import Any

__version__: str

class OniroError(RuntimeError):
    """Rust raises this exception with the core error's message."""

    #: The snake_case error category, e.g. ``"invalid_config"``.
    kind: str
    #: The snake_case trainer phase, e.g. ``"collect"``, or ``None`` when no phase applies.
    phase: str | None

def default_config_toml() -> str: ...
def algos() -> list[dict[str, Any]]: ...
def envs() -> list[dict[str, Any]]: ...
def schemas() -> dict[str, Any]: ...
def can_run(algo: str, env: str, pixel: bool) -> bool: ...
def train(
    config: str | dict[str, Any],
    *,
    resume_from: str | os.PathLike[str] | None = None,
) -> dict[str, Any]: ...
def evaluate(
    run_dir: str | os.PathLike[str], episodes: int = 10, *, seed: int | None = None
) -> dict[str, Any]: ...
