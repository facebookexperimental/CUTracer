# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The instrumentation platforms behind --device (`cutracer.platforms`). A
fake platform stands in for one that another build registers; golden values
pin what the default platform (cuda) produced before platforms existed."""

import contextlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import replace
from typing import Any
from unittest import mock

import click
from click.testing import CliRunner
from cutracer import platforms as platforms_module, runner
from cutracer.platforms import get_platform, Platform, platforms
from cutracer.runner import InstrumentationConfig, run_instrumented_target
from cutracer.stress import stress as stress_module
from cutracer.stress.modes import LDS
from cutracer.stress.stress import (
    _replay_args,
    _run_plain,
    DelayTarget,
    reduce_args,
    run_stress,
    StressConfig,
    StressResult,
    SYMPTOM_HANG,
    TriggeringConfig,
)

FAKE_PLUGIN = click.option(
    "--fake-plugin", default=None, help="The fake platform's plugin."
)


def _fake_env(
    config: InstrumentationConfig, *, reject_inherited_injection: bool
) -> tuple[None, dict[str, str]]:
    env = dict(config.base_env or {})
    env["FAKE_INJECTION"] = dict(config.platform_options).get("plugin", "built-in")
    env["CUTRACER_INSTRUMENT"] = config.instrument or ""
    return None, env


def _fake_settings(command: str, values: dict[str, Any]) -> tuple[Any, ...]:
    plugin = values.get("fake_plugin")
    if plugin == "bad":
        raise ValueError("the fake plugin is bad")
    return (("plugin", plugin),) if plugin else ()


def _fake_replay_args(
    settings: dict[str, Any], *, command: str, output_dir: str
) -> list[str]:
    args = ["--fake-plugin", settings["plugin"]] if "plugin" in settings else []
    return args + (["-o", output_dir] if command == "trace" else [])


def _fake_platform(**fields: Any) -> Platform:
    defaults: dict[str, Any] = {
        "name": "fake",
        "summary": "a platform for tests",
        "build_env": _fake_env,
        "injection_env": ("FAKE_INJECTION",),
        "fatal_pattern": "fake-runtime: FATAL",
        "options": {"stress": (FAKE_PLUGIN,), "reduce": (FAKE_PLUGIN,)},
        "settings": _fake_settings,
        "stress_modes": lambda: {
            "slow": replace(
                LDS, name="slow", summary="a fake mode", delay_patterns="slow"
            )
        },
        "replay_args": _fake_replay_args,
    }
    defaults.update(fields)
    return Platform(**defaults)


@contextlib.contextmanager
def _registered(*extra: Platform) -> Iterator[None]:
    """Only the default platform and `extra` are registered."""
    with mock.patch.object(platforms_module, "_internal_platforms", return_value=extra):
        yield


@contextlib.contextmanager
def _commands(*extra: Platform) -> Iterator[tuple[Any, Any]]:
    """The stress and reduce commands as a build that registers only `extra`
    besides the default platform would define them (their --device choices
    and platform options are fixed when the module is imported)."""
    import cutracer.reduce.cli as reduce_cli
    import cutracer.stress.cli as stress_cli

    try:
        with _registered(*extra):
            yield (
                importlib.reload(stress_cli).stress_command,
                importlib.reload(reduce_cli).reduce_command,
            )
    finally:
        importlib.reload(stress_cli)
        importlib.reload(reduce_cli)


def _empty_result() -> StressResult:
    return StressResult(
        reproduced=False,
        completed_trials=1,
        reproductions=0,
        infra_errors=0,
        reproduction_rate=0.0,
        triggering=None,
    )


class RegistryTest(unittest.TestCase):
    def test_the_open_source_build_has_only_the_default_platform(self) -> None:
        platforms_module._internal_platforms.cache_clear()
        self.addCleanup(platforms_module._internal_platforms.cache_clear)
        internal = dict.fromkeys(("cutracer.fb", "cutracer.fb.platforms"))
        with mock.patch.dict(sys.modules, internal):
            self.assertEqual(list(platforms()), ["cuda"])
        self.assertIs(get_platform("cuda"), runner.CUDA_PLATFORM)

    def test_an_unknown_device_names_the_known_ones(self) -> None:
        with _registered(_fake_platform()):
            with self.assertRaisesRegex(ValueError, "'gpu'; this build has cuda, fake"):
                get_platform("gpu")


# The default platform's environment before platforms existed, for a config
# that targets one CTA of each cluster, replays a config and pins its kernel.
_BASE_ENV = {
    "PATH": "/usr/bin",
    "HOME": "/home/u",
    "CUTRACER_DELAY_WARPGROUP_ID": "5",
    "CUTRACER_EXACT_KERNEL_NAME": "x",
}
_GOLDEN_FIELDS = {
    "instrument": "random_delay",
    "analysis": "random_delay",
    "delay_ns": 1000000,
    "delay_mode": "cluster_fixed",
    "delay_cluster_cta_id": 1,
    "delay_warp_mask": "0x10",
    "delay_load_path": "/tmp/l.json",
    "exit_quarantine_ns": 5000,
    "exact_kernel_name": "k",
    "exact_kernel_checksum": "ab",
}
_GOLDEN_ENV = {
    "CUTRACER_ANALYSIS": "random_delay",
    "CUTRACER_CLUSTER_CTA_ID": "1",
    "CUTRACER_DELAY_LOAD_PATH": "/tmp/l.json",
    "CUTRACER_DELAY_MODE": "cluster_fixed",
    "CUTRACER_DELAY_NS": "1000000",
    "CUTRACER_DELAY_WARP_MASK": "0x10",
    "CUTRACER_EXACT_KERNEL_CHECKSUM": "ab",
    "CUTRACER_EXACT_KERNEL_NAME": "k",
    "CUTRACER_EXIT_QUARANTINE_NS": "5000",
    "CUTRACER_HANG_CHECK_HITS": "3",
    "CUTRACER_HANG_CHECK_INTERVAL_MS": "1000",
    "CUTRACER_HANG_MIN_STALL_S": "0",
    "CUTRACER_INSTRUMENT": "random_delay",
    "CUTRACER_KERNEL_TIMEOUT_S": "0",
    "CUTRACER_NONBLOCKING_LAUNCHES": "0",
    "CUTRACER_NO_DATA_TIMEOUT_S": "15",
    "CUTRACER_TRACE_SIZE_LIMIT_MB": "0",
    "HOME": "/home/u",
    "PATH": "/usr/bin",
}


class RunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        self.so = os.path.join(root, "cutracer.so")
        open(self.so, "w").close()

    def config(self, **fields: Any) -> InstrumentationConfig:
        return InstrumentationConfig(
            cutracer_so=self.so,
            base_env=_BASE_ENV,
            use_bundled_cuda_tools=False,
            **fields,
        )

    def test_the_default_platform_s_environment_is_unchanged(self) -> None:
        with _registered(_fake_platform()):
            path, env = runner._resolve_and_build_env(
                self.config(**_GOLDEN_FIELDS), reject_inherited_injection=False
            )
        self.assertEqual(path, os.path.realpath(self.so))
        self.assertEqual(
            env, {**_GOLDEN_ENV, "CUDA_INJECTION64_PATH": os.path.realpath(self.so)}
        )

    def test_another_platform_builds_and_cleans_up_each_run(self) -> None:
        cleanup = mock.MagicMock()
        fake = _fake_platform(cleanup_env=cleanup)
        runs: list[dict[str, str]] = []

        def run(command: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            runs.append(kwargs["env"])
            raise subprocess.TimeoutExpired(command, 1)

        config = self.config(
            instrument="random_delay",
            platform="fake",
            platform_options=(("plugin", "p.so"),),
        )
        with _registered(fake), self.assertRaises(subprocess.TimeoutExpired):
            run_instrumented_target(["./oracle.sh"], config, runner=run)
        (env,) = runs
        self.assertEqual(env["FAKE_INJECTION"], "p.so")
        # Oracles that cannot import CUTracer recognize the run by these.
        self.assertEqual(env["CUTRACER_PLATFORM"], "fake")
        self.assertEqual(env["CUTRACER_FATAL_PATTERN"], "fake-runtime: FATAL")
        self.assertNotIn("CUDA_INJECTION64_PATH", env)
        # The cleanup runs even when the run raises.
        cleanup.assert_called_once_with(env)

    def test_a_default_platform_run_drops_inherited_marks(self) -> None:
        marked = {
            **_BASE_ENV,
            "CUTRACER_PLATFORM": "fake",
            "CUTRACER_FATAL_PATTERN": "x",
        }
        _, env = runner._resolve_and_build_env(
            replace(self.config(), base_env=marked), reject_inherited_injection=False
        )
        self.assertNotIn("CUTRACER_PLATFORM", env)
        self.assertNotIn("CUTRACER_FATAL_PATTERN", env)


def _search(**fields: Any) -> StressConfig:
    return StressConfig(
        oracle_argv=["./oracle.sh", "a b"],
        delay_ladder_ns=[20000],
        output_dir="/tmp/out",
        **fields,
    )


# The `cutracer trace` options of an isolate attempt's printed `Replay:` line
# and the `cutracer reduce` options of its `Reduce:` line, before platforms
# existed.
_GOLDEN_SEARCH: dict[str, Any] = dict(
    strategy="isolate", kernel_timeout_s=60, hang_is_bug=True, kernel_filters="k"
)
_GOLDEN_ATTEMPT: dict[str, Any] = dict(
    delay_ns=1000000, warpgroup=None, target=DelayTarget(4, 1)
)
_GOLDEN_REPLAY = [
    "-i", "random_delay", "-a", "random_delay", "--delay-ns", "1000000", "-k", "k",
    "--delay-mode", "cluster_fixed", "--delay-cluster-cta-id", "1",
    "--delay-warp-mask", "0x10", "--delay-patterns", "SYNCS.PHASECHK",
    "--kernel-timeout-s", "60", "--no-data-timeout-s", "0",
]  # fmt: skip
_GOLDEN_REDUCE = [
    "-k", "k", "--delay-mode", "cluster_fixed", "--delay-cluster-cta-id", "1",
    "--delay-warp-mask", "0x10", "--delay-patterns", "SYNCS.PHASECHK",
    "--kernel-timeout-s", "60", "--timeout", "1800", "--hang-is-bug",
]  # fmt: skip


def _triggering(search: StressConfig, attempt: dict[str, Any]) -> TriggeringConfig:
    target = attempt["target"]
    return TriggeringConfig(
        config_path="/tmp/out/t.json",
        delay_ns=attempt["delay_ns"],
        warpgroup_id=attempt["warpgroup"],
        enable_prob=1.0,
        attempt_index=0,
        symptom=SYMPTOM_HANG if search.hang_is_bug else "failure",
        target=None if target is None else target.to_dict(),
        replay_args=_replay_args(search, **attempt),
    )


class StressTest(unittest.TestCase):
    def test_the_default_platform_s_printed_lines_are_unchanged(self) -> None:
        with _registered(_fake_platform()):
            search = _search(**_GOLDEN_SEARCH)
            self.assertEqual(_replay_args(search, **_GOLDEN_ATTEMPT), _GOLDEN_REPLAY)
            self.assertEqual(
                reduce_args(search, _triggering(search, _GOLDEN_ATTEMPT)),
                _GOLDEN_REDUCE,
            )

    def test_another_platform_s_printed_lines_restore_it(self) -> None:
        with _registered(_fake_platform()):
            search = _search(
                strategy="slow", platform="fake", platform_options=(("plugin", "p.so"),)
            )
            attempt = dict(delay_ns=20000, warpgroup=None, target=None)
            self.assertEqual(
                _replay_args(search, **attempt)[-6:],
                ["--device", "fake", "--fake-plugin", "p.so", "-o", "/tmp/out"],
            )
            self.assertEqual(
                reduce_args(search, _triggering(search, attempt))[-6:],
                ["--device", "fake", "--fake-plugin", "p.so", "--timeout", "1800"],
            )

    def test_every_run_of_a_search_runs_on_its_platform(self) -> None:
        fake = ("fake", (("plugin", "p.so"),))
        with (
            _registered(_fake_platform()),
            tempfile.TemporaryDirectory() as out,
            mock.patch.object(stress_module, "run_instrumented_target") as run,
        ):
            run.return_value = subprocess.CompletedProcess([], 1, "", "")
            search = replace(
                _search(strategy="slow", platform=fake[0], platform_options=fake[1]),
                output_dir=out,
                baseline_runs=1,
            )
            run_stress(search, cutracer_so=None)
        runs = [call.args[1] for call in run.call_args_list]
        # The control run (every point off) and the attempts.
        self.assertEqual({config.delay_enable_prob for config in runs}, {0.0, 1.0})
        for config in runs:
            self.assertEqual((config.platform, config.platform_options), fake)

    def test_a_plain_run_drops_the_injection_and_the_marks(self) -> None:
        envs: list[dict[str, str]] = []

        def run(command: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            envs.append(kwargs["env"])
            return subprocess.CompletedProcess(command, 1, "", "")

        inherited = {
            "PATH": "/usr/bin",
            "CUDA_INJECTION64_PATH": "/x/cutracer.so",
            "FAKE_INJECTION": "p.so",
            "CUTRACER_PLATFORM": "fake",
            "CUTRACER_FATAL_PATTERN": "x",
        }
        with _registered(_fake_platform()):
            search = _search(
                strategy="slow",
                platform="fake",
                plain_oracle_argv=["./plain.sh"],
                base_env=inherited,
            )
            _run_plain(search, runner=run)
        self.assertEqual(
            envs, [{"PATH": "/usr/bin", "CUTRACER_ORACLE_PROTOCOL": mock.ANY}]
        )

    def test_a_search_validates_against_its_platform(self) -> None:
        def refuse(search: StressConfig) -> None:
            if search.enable_prob < 0.5:
                raise ValueError("the fake platform needs enable_prob >= 0.5")

        with _registered(_fake_platform(validate_search=refuse)):
            _search(strategy="slow", platform="fake")
            with self.assertRaisesRegex(ValueError, "enable_prob >= 0.5"):
                _search(strategy="slow", platform="fake", enable_prob=0.1)
            # A mode of another platform is unknown here.
            with self.assertRaises(ValueError):
                _search(strategy="lds", platform="fake")
            with self.assertRaises(ValueError):
                _search(strategy="slow")


class StressCliTest(unittest.TestCase):
    def invoke(self, command: Any, argv: list[str]) -> Any:
        with (
            mock.patch(
                "cutracer.stress.cli.resolve_cutracer_so", return_value="/tmp/c.so"
            ),
            mock.patch(
                "cutracer.stress.cli.run_stress", return_value=_empty_result()
            ) as search,
            mock.patch("cutracer.stress.cli.save_report"),
        ):
            invoked = CliRunner().invoke(command, [*argv, "--", "./oracle.sh"])
        self.search = search
        return invoked

    def test_a_search_runs_on_the_platform_it_names(self) -> None:
        with _commands(_fake_platform()) as (stress, _reduce):
            fake = ["--device", "fake", "--strategy", "slow"]
            invoked = self.invoke(stress, [*fake, "--fake-plugin", "p.so"])
            self.assertEqual(invoked.exit_code, 0, invoked.output)
            config = self.search.call_args.args[0]
            self.assertEqual(
                (config.platform, config.platform_options, config.strategy),
                ("fake", (("plugin", "p.so"),), "slow"),
            )
            # The fake platform loads no cutracer.so.
            self.assertIsNone(self.search.call_args.kwargs["cutracer_so"])
            # Settings the platform cannot use are a usage error.
            bad = self.invoke(stress, [*fake, "--fake-plugin", "bad"])
            self.assertEqual(bad.exit_code, 2, bad.output)
            self.assertIn("the fake plugin is bad", bad.output)


class ReduceCliTest(unittest.TestCase):
    def test_a_reduction_replays_on_the_platform_it_names(self) -> None:
        with (
            _commands(_fake_platform()) as (_stress, reduce),
            tempfile.TemporaryDirectory() as root,
        ):
            path = os.path.join(root, "config.json")
            with open(path, "w") as out:
                json.dump({"version": "1.0", "delay_ns": 1, "kernels": {}}, out)
            with mock.patch("cutracer.reduce.cli._run_reduction") as reduction:
                reduction.side_effect = click.exceptions.Exit(0)
                for argv, platform in (
                    ([], ("cuda", ())),
                    (
                        ["--device", "fake", "--fake-plugin", "p.so"],
                        ("fake", (("plugin", "p.so"),)),
                    ),
                ):
                    with self.subTest(argv=argv):
                        invoked = CliRunner().invoke(
                            reduce, ["-c", path, "-t", "./oracle.sh", *argv]
                        )
                        self.assertEqual(invoked.exit_code, 0, invoked.output)
                        replay = reduction.call_args.args[0].replay
                        self.assertEqual(
                            (replay.platform, replay.platform_options), platform
                        )
