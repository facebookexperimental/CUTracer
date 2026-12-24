# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Instrumentation platforms: the ``--device`` of ``cutracer stress`` and
``cutracer reduce``. A platform decides how an instrumented target runs. This
build ships ``cuda`` (NVBit injects cutracer.so; ``cutracer.runner.CUDA_PLATFORM``);
another build can register more."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import click

# The switch, spelled once: renaming it changes this line only.
DEVICE_FLAG = "--device"
DEFAULT_DEVICE = "cuda"

# Oracle scripts run in the target's interpreter and cannot import CUTracer, so
# a run on another platform than the default one (whose mark is
# CUDA_INJECTION64_PATH) carries the platform's name, and a regex of the line
# with which its runtime aborts a run.
PLATFORM_ENV = "CUTRACER_PLATFORM"
FATAL_PATTERN_ENV = "CUTRACER_FATAL_PATTERN"

# A platform's resolved options: (name, value) pairs, hashable.
Settings = tuple[tuple[str, Any], ...]


def _ignore(*_args: Any, **_kwargs: Any) -> None:
    return None


def _no_settings(command: str, values: Mapping[str, Any]) -> Settings:
    return ()


def _no_modes() -> dict[str, Any]:
    return {}


def _no_args(
    settings: Mapping[str, Any], *, command: str, output_dir: str
) -> list[str]:
    return []


def _same_run(run: Any, *, scratch_dir: str) -> Any:
    return run


@dataclass(frozen=True)
class Platform:
    """One value of --device. Only `name`, `summary` and `build_env` are
    required; the other fields default to doing nothing."""

    # The --device value, and its line in the --device help.
    name: str
    summary: str
    # (config, *, reject_inherited_injection) -> (runtime library or None,
    # environment) of one run of an `InstrumentationConfig`.
    build_env: Callable[..., tuple[str | None, dict[str, str]]]
    # Removes what `build_env` created for a run, after the run.
    cleanup_env: Callable[[Mapping[str, str]], None] = _ignore
    # Variables that instrument a run; a plain run drops them.
    injection_env: tuple[str, ...] = ()
    # Regex of the line with which the runtime aborts a run (FATAL_PATTERN_ENV).
    fatal_pattern: str | None = None
    # command -> click options only this platform takes.
    options: Mapping[str, tuple[Callable[[Any], Any], ...]] = field(
        default_factory=dict
    )
    # (command, the values of the platform options) -> the settings every run of
    # the command uses (ValueError if they are not usable).
    settings: Callable[[str, Mapping[str, Any]], Settings] = _no_settings
    # Refuses a `cutracer.stress.stress.StressConfig` it cannot run (ValueError).
    validate_search: Callable[[Any], None] = _ignore
    # (search) -> why the platform cannot test the mode of a valid
    # `StressConfig`, or None. A multi-mode search skips that mode as a coverage
    # gap (or reports it not run, if the user named it) instead of failing.
    mode_gap: Callable[[Any], str | None] = _ignore
    # The stress modes by name, in the order a search runs them.
    stress_modes: Callable[[], dict[str, Any]] = _no_modes
    # `--mode-option` keys the platform adds (key -> parser of the value), each
    # a `StressConfig` field.
    mode_options: Mapping[str, Callable[[str], Any]] = field(default_factory=dict)
    # (run, *, scratch_dir) -> the `InstrumentationConfig` one stress run uses
    # (for example with a delay config written for that run, in scratch_dir).
    prepare_run: Callable[..., Any] = _same_run
    # (settings as a dict, *, command, output_dir) -> the options a printed
    # `cutracer trace` (command "trace") or `cutracer reduce` line needs.
    replay_args: Callable[..., list[str]] = _no_args
    # Whether `cutracer stress --confirm` runs its target and zero-delay checks.
    confirm_checks: bool = True


# The module that registers the internal build's platforms, imported by name:
# the open-source build and narrow internal targets do not have it.
_INTERNAL_PLATFORMS_MODULE = "cutracer.fb.platforms"


@functools.lru_cache(maxsize=None)
def _internal_platforms() -> tuple[Platform, ...]:
    """The platforms only the internal build ships."""
    try:
        internal = importlib.import_module(_INTERNAL_PLATFORMS_MODULE)
    except ModuleNotFoundError as error:
        # An unnamed error: a finder that hides the internal package.
        if error.name not in (None, "cutracer.fb", _INTERNAL_PLATFORMS_MODULE):
            raise
        return ()
    return tuple(internal.internal_platforms())


def platforms() -> dict[str, Platform]:
    """Every platform of this build by --device name, the default first."""
    # Imported here: cutracer.runner defines the default platform and imports
    # this module.
    from cutracer.runner import CUDA_PLATFORM

    found = {CUDA_PLATFORM.name: CUDA_PLATFORM}
    for platform in _internal_platforms():
        if platform.name in found:
            raise RuntimeError(f"two platforms are named {platform.name!r}")
        found[platform.name] = platform
    return found


def get_platform(name: str) -> Platform:
    """The platform that `--device name` selects (ValueError if none)."""
    known = platforms()
    if name not in known:
        raise ValueError(
            f"unknown {DEVICE_FLAG} {name!r}; this build has {', '.join(known)}"
        )
    return known[name]


def device_args(name: str) -> list[str]:
    """`name` as the --device option of a printed command; the default
    platform needs none."""
    return [] if name == DEFAULT_DEVICE else [DEVICE_FLAG, name]


def device_option(extra: Mapping[str, str] | None = None) -> Callable[[Any], Any]:
    """The --device option: one choice per registered platform, plus the
    `extra` choices (name -> help) that a command dispatches itself."""
    summaries = {name: platform.summary for name, platform in platforms().items()}
    summaries.update(extra or {})
    return click.option(
        DEVICE_FLAG,
        "device",
        type=click.Choice(list(summaries), case_sensitive=False),
        default=DEFAULT_DEVICE,
        show_default=True,
        help="Platform that runs the instrumented target. "
        + "; ".join(f"{name}: {summary}" for name, summary in summaries.items())
        + ".",
    )


def platform_options(command: str) -> Callable[[Any], Any]:
    """Decorator that adds every registered platform's own options of
    `command`; the command collects them as keyword arguments."""

    def decorate(func: Any) -> Any:
        # Decorators apply bottom-up: the last applied is listed first.
        for platform in reversed(list(platforms().values())):
            for option in reversed(platform.options.get(command, ())):
                func = option(func)
        return func

    return decorate
