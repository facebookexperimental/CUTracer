# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tests for `cutracer oracle cmd`.

A fake command stands in for the workload: it plays CUTracer (writes the
delay dump and the kernel launch events) and the workload itself (prints
output, exits with a code, sleeps, or kills itself with a signal), so the
oracle's exit-code mapping, pattern matching, coverage and evidence
handling run without a GPU or cutracer.so. The oracle is a standalone
script shipped as a resource; the tests load it the way the CLI does.
"""

import contextlib
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from click.testing import CliRunner
from cutracer.oracle.cli import loaded_oracle, oracle_command, pytest_oracle

REPRODUCED, PASSED, INCOMPLETE = 0, 1, 2

_FAKE_CMD = textwrap.dedent(
    """
    import json, os, sys, time
    script = json.loads(os.environ["FAKE_SCRIPT"])
    if "signal" in script:
        os.kill(os.getpid(), script["signal"])
    dump = os.environ.get("CUTRACER_DELAY_DUMP_PATH")
    if dump and "config" in script:
        with open(dump, "w") as fh:
            json.dump(script["config"], fh)
    out = os.environ.get("CUTRACER_OUTPUT_DIR")
    if out and script.get("launch"):
        name = "cutracer_kernel_events_1_%d.ndjson" % os.getpid()
        with open(os.path.join(out, name), "w") as fh:
            fh.write(json.dumps({"type": "kernel_launch", "kernel_name": "my_kernel",
                                 "kernel_checksum": "beef"}) + "\\n")
    if script.get("sleep"):
        time.sleep(script["sleep"])
    # The capture's files, per numerics mode (a list: one entry per run).
    mode = os.environ.get("CUTRACER_NUMERICS_MODE", "")
    numerics = script.get("numerics", {}).get(mode) or {}
    if isinstance(numerics, list):
        counter = os.environ["FAKE_SEEN"] + "." + mode
        done = int(open(counter).read()) if os.path.exists(counter) else 0
        open(counter, "w").write(str(done + 1))
        numerics = numerics[done]
    for key, folder in (("out", "CUTRACER_NUMERICS_OUT"),
                        ("golden", "CUTRACER_NUMERICS_GOLDEN")):
        for name, value in numerics.get(key, {}).items():
            os.makedirs(os.environ[folder], exist_ok=True)
            with open(os.path.join(os.environ[folder], name), "w") as fh:
                json.dump(value, fh)
    shown = {k: v for k, v in os.environ.items()
             if k.startswith("CUTRACER_NUMERICS_")
             or k in ("PYTHONHASHSEED", "PYTHONPATH", "PYTEST_PLUGINS")}
    with open(os.environ["FAKE_SEEN"], "w") as fh:
        json.dump({"argv": sys.argv[1:], "dump": dump,
                   "load": os.environ.get("CUTRACER_DELAY_LOAD_PATH"),
                   "events": os.environ.get("CUTRACER_KERNEL_EVENTS"),
                   "env": shown}, fh)
    sys.stdout.write(script.get("output", ""))
    sys.stdout.flush()
    sys.exit(script.get("exit", 0))
    """
)


def _config(points: bool = True) -> dict[str, Any]:
    return {
        "version": "1.0",
        "delay_ns": 1000,
        "kernels": {
            "my_kernel_beef": {
                "kernel_name": "my_kernel",
                "kernel_checksum": "beef",
                "instrumentation_points": (
                    {"16": {"pc": 16, "sass": "SYNCS", "delay": 1000, "on": True}}
                    if points
                    else {}
                ),
            }
        },
    }


class _Fixture:
    def __init__(self, root: Path, oracle: Any) -> None:
        self.root = root
        self.oracle = oracle
        self.cmd = root / "fake_cmd.py"
        self.cmd.write_text(_FAKE_CMD)
        self.seen = root / "seen.json"
        self.out = root / "events"
        self.out.mkdir()

    def env(
        self, script: dict[str, Any], *, injected: bool = True, **extra: str
    ) -> dict[str, str]:
        env = {
            "FAKE_SCRIPT": json.dumps(script),
            "FAKE_SEEN": str(self.seen),
            "CUTRACER_OUTPUT_DIR": str(self.out),
            **extra,
        }
        if injected:
            env["CUDA_INJECTION64_PATH"] = "/fake/cutracer.so"
        return env

    def run(
        self,
        script: dict[str, Any],
        *,
        injected: bool = True,
        env: dict[str, str] | None = None,
        command: list[str] | None = None,
        **kw: Any,
    ) -> int:
        options: dict[str, Any] = {
            "command": (
                command if command is not None else [sys.executable, str(self.cmd)]
            ),
            "kernels": "my_kernel",
            "output_dir": self.root / "evidence",
            **kw,
        }
        with mock.patch.dict(
            os.environ, self.env(script, injected=injected, **(env or {})), clear=False
        ):
            if not injected:
                os.environ.pop("CUDA_INJECTION64_PATH", None)
            return self.oracle.run_cmd_oracle(self.oracle.CmdOptions(**options))

    def outcome(self) -> dict[str, Any]:
        (attempt,) = (self.root / "evidence").glob("attempt-*")
        return json.loads((attempt / "outcome.json").read_text())


class _OracleTestCase(unittest.TestCase):
    def setUp(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.oracle = stack.enter_context(pytest_oracle())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.fx = _Fixture(self.root, self.oracle)


def _summary(verdict: str = "same", **kw: Any) -> dict[str, Any]:
    """A capture result file (`numerics-main.json`)."""
    numerics: dict[str, Any] = {
        "verdict": verdict,
        "calls": 2,
        "golden_calls": 2,
        "environment": [],
        "structure": [],
        "first_structure_k": None,
        "first_large_k": None,
        "missing_calls": 0,
        "first_large": None,
        "changed": [],
        "changed_stable_leaves": 0,
        "stable_changed_head": [],
        "errors": [],
    }
    if verdict == "large":
        change = {"verdict": "large", "call": "c", "leaf": "a0", "rel_l2": 0.3}
        numerics.update(first_large_k=0, first_large=change, changed=[change])
    numerics.update(kw)
    return {"schema": 1, "proc": "main", "numerics": numerics}


class NumericsCmdTest(unittest.TestCase):
    def setUp(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.oracle = stack.enter_context(loaded_oracle())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.fx = _Fixture(self.root, self.oracle)
        self.command = [sys.executable, str(self.fx.cmd)]
        self.golden = self.root / "golden"

    def write_golden(self) -> None:
        self.golden.mkdir()
        (self.golden / "calls-main.json").write_text(json.dumps({"calls": []}))
        manifest = {
            "oracle": "cmd",
            "command": self.command,
            "cwd": os.getcwd(),
            "settings": {"PYTHONHASHSEED": "0"},
            "plain_runs": 2,
        }
        (self.golden / "manifest.json").write_text(json.dumps(manifest))

    def check(self, out: dict[str, Any], exit: int = 0, **kw: Any) -> int:
        numerics = self.oracle.NumericsOptions(mode="check", golden=self.golden)
        script = {"exit": exit, "numerics": {"check": {"out": out}}}
        return self.fx.run(script, injected=False, plain=True, numerics=numerics, **kw)

    def test_the_command_finds_the_capture_through_pythonpath(self) -> None:
        self.write_golden()
        code = self.check(
            {"numerics-main.json": _summary()},
            env={"PYTEST_PLUGINS": "other", "PYTHONPATH": "/old"},
        )
        self.assertEqual(code, PASSED)
        env = json.loads(self.fx.seen.read_text())["env"]
        lib = env["CUTRACER_NUMERICS_LIB"]
        self.assertTrue(Path(lib, "cutracer_numerics.py").is_file())
        self.assertEqual(env["PYTHONPATH"], f"{lib}{os.pathsep}/old")
        self.assertEqual(env["PYTEST_PLUGINS"], "other,cutracer_numerics")
        self.assertEqual(env["CUTRACER_NUMERICS_ROOT"], os.getcwd())
        self.assertEqual(env["PYTHONHASHSEED"], "0")

    def test_a_large_change_of_a_passing_command_reproduces(self) -> None:
        self.write_golden()
        sig = self.root / "sig"
        code = self.check({"numerics-main.json": _summary("large")}, signature_file=sig)
        self.assertEqual(code, REPRODUCED)
        self.assertEqual(
            sig.read_text().strip(), self.oracle.numerics_signature(self.command)
        )
        # A fail code is the same failure.
        self.assertEqual(self.check({}, exit=1, signature_file=sig), REPRODUCED)

    def test_a_command_that_never_imports_the_capture_measured_nothing(self) -> None:
        self.write_golden()
        self.assertEqual(self.check({}), INCOMPLETE)
        self.assertIn("never imported cutracer_numerics", self.fx.outcome()["reason"])

    def test_record_runs_the_command_and_writes_the_golden(self) -> None:
        numerics = self.oracle.NumericsOptions(
            mode="record", golden=self.golden, runs=2
        )
        recorded = {
            "out": {"numerics-main.json": _summary("recorded", errors=[])},
            "golden": {"calls-main.json": {"schema": 1, "calls": []}},
        }
        autotune = {"verdict": "autotune-recorded", "calls": 0, "errors": []}
        script = {
            "numerics": {
                "autotune": {
                    "out": {"numerics-main.json": {"schema": 1, "numerics": autotune}}
                },
                "record": recorded,
                "check": [{"out": {"numerics-main.json": _summary("same")}}],
            }
        }
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.fx.run(script, injected=False, numerics=numerics)
        self.assertEqual(code, 0)
        manifest = json.loads((self.golden / "manifest.json").read_text())
        self.assertEqual(
            (manifest["oracle"], manifest["command"]), ("cmd", self.command)
        )


class RunCmdOracleTest(_OracleTestCase):
    def test_fail_and_pass_codes_map_to_0_and_1(self) -> None:
        for exit_code, expected in ((1, REPRODUCED), (0, PASSED), (3, INCOMPLETE)):
            with self.subTest(exit=exit_code):
                script = {"exit": exit_code, "config": _config(), "launch": True}
                self.assertEqual(self.fx.run(script, output_dir=None), expected)
        custom = {"exit": 7, "config": _config(), "launch": True}
        self.assertEqual(
            self.fx.run(custom, fail_codes=frozenset({7}), output_dir=None),
            REPRODUCED,
        )

    def test_a_passing_covered_run_copies_the_dump(self) -> None:
        requested = self.root / "requested.json"
        code = self.fx.run(
            {"exit": 0, "config": _config(), "launch": True},
            command=[sys.executable, str(self.fx.cmd), "--foo", "bar"],
            env={"CUTRACER_DELAY_DUMP_PATH": str(requested)},
        )
        self.assertEqual(code, PASSED)
        self.assertEqual(json.loads(requested.read_text()), _config())
        seen = json.loads(self.fx.seen.read_text())
        # The child dumps into the attempt's evidence, with kernel events on,
        # and sees the command's own arguments.
        self.assertNotEqual(seen["dump"], str(requested))
        self.assertEqual(seen["events"], "nostack")
        self.assertEqual(seen["argv"], ["--foo", "bar"])
        outcome = self.fx.outcome()
        self.assertEqual((outcome["exit"], outcome["coverage"]), (PASSED, True))

    def test_a_killed_command_measured_nothing(self) -> None:
        script = {"signal": int(signal.SIGKILL)}
        self.assertEqual(self.fx.run(script, injected=False, plain=True), INCOMPLETE)
        self.assertIn(
            f"killed by signal {int(signal.SIGKILL)}", self.fx.outcome()["reason"]
        )
        injected = {"signal": int(signal.SIGKILL), "config": _config(), "launch": True}
        self.assertEqual(self.fx.run(injected, output_dir=None), INCOMPLETE)

    def test_a_command_past_its_timeout_is_incomplete(self) -> None:
        requested = self.root / "requested.json"
        script = {"exit": 0, "sleep": 30, "config": _config(), "launch": True}
        code = self.fx.run(
            script, timeout_s=3, env={"CUTRACER_DELAY_DUMP_PATH": str(requested)}
        )
        self.assertEqual(code, INCOMPLETE)
        self.assertIn("ran past", self.fx.outcome()["errors"][0])
        # The command ran far enough to dump its delay config; the caller gets it.
        self.assertEqual(json.loads(requested.read_text()), _config())

    def test_a_fail_pattern_must_match(self) -> None:
        matched = {
            "exit": 1,
            "output": "AssertionError: mismatch\n",
            "config": _config(),
            "launch": True,
        }
        self.assertEqual(
            self.fx.run(matched, fail_pattern="AssertionError", output_dir=None),
            REPRODUCED,
        )
        unmatched = {
            "exit": 1,
            "output": "all ok\n",
            "config": _config(),
            "launch": True,
        }
        self.assertEqual(
            self.fx.run(unmatched, fail_pattern="AssertionError", output_dir=None),
            INCOMPLETE,
        )
        # Without a pattern the exit code alone decides.
        self.assertEqual(self.fx.run(unmatched, output_dir=None), REPRODUCED)

    def test_a_reproduction_pins_its_matched_text(self) -> None:
        sig = self.root / "sig"
        script = {
            "exit": 1,
            "output": "AssertionError: x=1\n",
            "config": _config(),
            "launch": True,
        }
        self.assertEqual(
            self.fx.run(script, fail_pattern="AssertionError.*", signature_file=sig),
            REPRODUCED,
        )
        expected = hashlib.sha256(b"AssertionError: x=1").hexdigest()
        self.assertEqual(sig.read_text().strip(), expected)
        other = {
            "exit": 1,
            "output": "AssertionError: x=2\n",
            "config": _config(),
            "launch": True,
        }
        self.assertEqual(
            self.fx.run(
                other,
                fail_pattern="AssertionError.*",
                signature_file=sig,
                output_dir=None,
            ),
            INCOMPLETE,
        )

    def test_without_a_pattern_the_exit_code_is_the_signature(self) -> None:
        sig = self.root / "sig"
        script = {"exit": 1, "config": _config(), "launch": True}
        self.assertEqual(
            self.fx.run(script, fail_codes=frozenset({1, 2}), signature_file=sig),
            REPRODUCED,
        )
        self.assertEqual(sig.read_text().strip(), hashlib.sha256(b"exit:1").hexdigest())
        other = {"exit": 2, "config": _config(), "launch": True}
        self.assertEqual(
            self.fx.run(
                other, fail_codes=frozenset({1, 2}), signature_file=sig, output_dir=None
            ),
            INCOMPLETE,
        )

    def test_an_empty_signature_file_pins_the_next_reproduction(self) -> None:
        sig = self.root / "sig"
        sig.write_text("")
        script = {"exit": 1, "output": "boom\n", "config": _config(), "launch": True}
        self.assertEqual(
            self.fx.run(script, fail_pattern="boom", signature_file=sig), REPRODUCED
        )
        self.assertEqual(sig.read_text(), hashlib.sha256(b"boom").hexdigest() + "\n")
        self.assertEqual([p.name for p in self.root.glob(".sig*")], [])

    def test_the_exit_code_and_its_reason_go_to_stderr(self) -> None:
        script = {"exit": 0, "config": _config(), "launch": True}
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = self.fx.run(script, kernels="other_kernel")
        self.assertEqual(code, INCOMPLETE)
        self.assertIn(
            "cutracer oracle: exit 2: no launched kernel matching 'other_kernel' "
            "has delay points",
            stderr.getvalue(),
        )
        self.assertIn("evidence: ", stderr.getvalue())
        self.assertIn("other_kernel", self.fx.outcome()["reason"])

    def test_an_injected_run_must_instrument_a_launched_kernel(self) -> None:
        cases = {
            "no points": {
                "exit": 0,
                "config": _config(points=False),
                "launch": True,
            },
            "not launched": {"exit": 0, "config": _config()},
            "no dump": {"exit": 0, "launch": True},
        }
        for name, script in cases.items():
            with self.subTest(name=name):
                self.assertEqual(self.fx.run(script, output_dir=None), INCOMPLETE)

    def test_a_kernel_filter_must_match(self) -> None:
        script = {"exit": 0, "config": _config(), "launch": True}
        self.assertEqual(self.fx.run(script, kernels="other_kernel"), INCOMPLETE)

    def test_plain_and_injected_runs_check_the_injection(self) -> None:
        script = {"exit": 0}
        self.assertEqual(self.fx.run(script, injected=False, plain=True), PASSED)
        self.assertEqual(
            self.fx.run(script, injected=True, plain=True, output_dir=None),
            INCOMPLETE,
        )
        self.assertEqual(
            self.fx.run(script, injected=False, output_dir=None), INCOMPLETE
        )

    def test_a_replay_keeps_its_candidate_and_dumps_nothing(self) -> None:
        candidate = self.root / "candidate.json"
        candidate.write_text(json.dumps(_config()))
        code = self.fx.run(
            {"exit": 1, "launch": True},
            env={
                "CUTRACER_DELAY_LOAD_PATH": str(candidate),
                "CUTRACER_DELAY_DUMP_PATH": str(self.root / "x.json"),
            },
        )
        self.assertEqual(code, REPRODUCED)
        seen = json.loads(self.fx.seen.read_text())
        self.assertIsNone(seen["dump"])
        self.assertFalse((self.root / "x.json").exists())
        (attempt,) = (self.root / "evidence").glob("attempt-*")
        self.assertEqual(json.loads((attempt / "delay.json").read_text()), _config())

    def test_without_an_output_dir_nothing_is_kept(self) -> None:
        script = {"exit": 0, "config": _config(), "launch": True}
        scratch = self.root / "tmp"
        scratch.mkdir()
        with mock.patch.object(tempfile, "tempdir", str(scratch)):
            self.assertEqual(self.fx.run(script, output_dir=None), PASSED)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_bad_options_measure_nothing(self) -> None:
        script = {"exit": 1, "config": _config(), "launch": True}
        self.assertEqual(
            self.fx.run(
                script,
                fail_codes=frozenset({1}),
                pass_codes=frozenset({1}),
                output_dir=None,
            ),
            INCOMPLETE,
        )
        self.assertEqual(self.fx.run(script, command=[], output_dir=None), INCOMPLETE)
        self.assertEqual(
            self.fx.run(script, fail_codes=frozenset(), output_dir=None), INCOMPLETE
        )
        self.assertEqual(
            self.fx.run(script, fail_pattern="([", output_dir=None), INCOMPLETE
        )


class PlatformMarkOracleTest(_OracleTestCase):
    """A run on another platform, which the runner marks instead of injecting
    cutracer.so."""

    # How CUTracer's runner marks a run on a platform other than the default
    # one, whose mark is CUDA_INJECTION64_PATH.
    MARKED = {
        "CUTRACER_INSTRUMENT": "random_delay",
        "CUTRACER_PLATFORM": "other",
        "CUTRACER_FATAL_PATTERN": "other-runtime: FATAL",
    }

    def test_a_marked_run_counts_as_injected(self) -> None:
        script = {"exit": 0, "config": _config(), "launch": True}
        self.assertEqual(self.fx.run(script, injected=False, env=self.MARKED), PASSED)
        self.assertEqual(
            self.fx.run(script, injected=False, env=self.MARKED, plain=True),
            INCOMPLETE,
        )

    def test_the_mark_needs_an_instrumentation_mode(self) -> None:
        script = {"exit": 0, "config": _config(), "launch": True}
        mark = {"CUTRACER_PLATFORM": "other"}
        self.assertEqual(self.fx.run(script, injected=False, env=mark), INCOMPLETE)

    def test_a_run_its_runtime_aborted_measured_nothing(self) -> None:
        script = {
            "exit": 0,
            "config": _config(),
            "launch": True,
            "output": "other-runtime: FATAL: cannot read config.json\n",
        }
        self.assertEqual(
            self.fx.run(script, injected=False, env=self.MARKED), INCOMPLETE
        )
        self.assertEqual(
            self.fx.outcome()["reason"],
            "the other runtime aborted the run (other-runtime: FATAL)",
        )

    def test_without_a_pattern_the_output_is_only_output(self) -> None:
        script = {
            "exit": 0,
            "config": _config(),
            "launch": True,
            "output": "other-runtime: FATAL: cannot read config.json\n",
        }
        self.assertEqual(self.fx.run(script), PASSED)


class CoverageTest(_OracleTestCase):
    """Launch events match config entries by checksum."""

    def config(self) -> dict[str, Any]:
        config = _config()
        entry = config["kernels"].pop("my_kernel_beef")
        entry["kernel_name"] = "_Z9my_kernelv"
        config["kernels"]["_Z9my_kernelv_beef"] = entry
        return config

    def launch(self) -> dict[str, Any]:
        return {
            "type": "kernel_launch",
            "kernel_name": "my_kernel()",
            "mangled_name": "_Z9my_kernelv",
            "kernel_checksum": "beef",
        }

    def test_a_mangled_config_name_matches_a_demangled_launch(self) -> None:
        covered = self.oracle.covered
        self.assertTrue(covered(self.config(), [self.launch()], "my_kernel"))
        self.assertTrue(covered(self.config(), [self.launch()], None))
        self.assertFalse(covered(self.config(), [self.launch()], "other_kernel"))

    def test_a_launch_that_reports_its_delay_table_must_have_run_the_replay(
        self,
    ) -> None:
        covered = self.oracle.covered
        config = self.config()
        off = self.config()
        off["kernels"]["_Z9my_kernelv_beef"]["instrumentation_points"]["16"]["on"] = (
            False
        )

        def launch(**table: Any) -> dict[str, Any]:
            return {**self.launch(), "delay_table": table}

        applied = {"replay": True, "applied": True, "enabled": True}
        self.assertTrue(covered(config, [launch(**applied, bits_on=1)], None))
        self.assertFalse(covered(config, [launch(**applied, bits_on=0)], None))
        # A config with every point off is covered by a table with none on.
        self.assertTrue(covered(off, [launch(**applied, bits_on=0)], None))
        # A replay the runtime could not apply ran without its config.
        failed = {"replay": True, "applied": False, "enabled": False, "bits_on": 0}
        self.assertFalse(covered(config, [launch(**failed)], None))
        # Without a replay, the kernel's delays were set when it was built.
        built = {"replay": False, "applied": False, "enabled": True, "bits_on": 1}
        self.assertTrue(covered(config, [launch(**built)], None))

    def test_a_replay_the_run_asked_for_counts_only_if_it_was_applied(self) -> None:
        covered = self.oracle.covered
        config, off = self.config(), self.config()
        off["kernels"]["_Z9my_kernelv_beef"]["instrumentation_points"]["16"]["on"] = (
            False
        )
        # A wrapper dropped CUTRACER_DELAY_LOAD_PATH: the runtime got no replay
        # and the kernel ran its build's table, with every point off.
        table = {"replay": False, "applied": False, "enabled": True, "bits_on": 0}
        lost = {**self.launch(), "delay_table": table}
        self.assertFalse(covered(config, [lost], None, replay=True))
        self.assertFalse(covered(off, [lost], None, replay=True))
        # Without a replay, a point that is on still needs a bit on; a control
        # run (every point off) does not.
        self.assertFalse(covered(config, [lost], None))
        self.assertTrue(covered(off, [lost], None))
        # Entries and launches without a checksum match nothing.
        del config["kernels"]["_Z9my_kernelv_beef"]["kernel_checksum"]
        bare = {k: v for k, v in self.launch().items() if k != "kernel_checksum"}
        self.assertFalse(covered(config, [bare], None))

    def test_a_kernel_with_every_point_off_covers_only_a_control_run(self) -> None:
        # A reduce candidate keeps disabled points: the launch of a kernel whose
        # points are all off ran none of the candidate's delays.
        covered = self.oracle.covered
        config = self.config()
        quiet = self.config()["kernels"]["_Z9my_kernelv_beef"]
        quiet["instrumentation_points"]["16"]["on"] = False
        quiet.update(kernel_name="_Z5quietv", kernel_checksum="cafe")
        config["kernels"]["_Z5quietv_cafe"] = quiet
        table = {"replay": True, "applied": True, "enabled": True, "bits_on": 0}
        alone = {
            "type": "kernel_launch",
            "kernel_name": "quiet()",
            "mangled_name": "_Z5quietv",
            "kernel_checksum": "cafe",
            "delay_table": table,
        }
        self.assertFalse(covered(config, [alone], None))
        self.assertTrue(covered(config, [alone, self.launch()], None))
        # With every point off (a control run), any kernel it lists covers it.
        config["kernels"]["_Z9my_kernelv_beef"]["instrumentation_points"]["16"][
            "on"
        ] = False
        self.assertTrue(covered(config, [alone], None))

    def test_a_workgroup_target_counts_only_in_a_launch_whose_grid_has_it(
        self,
    ) -> None:
        # Target: the blocks with x id 7. Alpha has a point on but one block;
        # beta has eight blocks, and a reduce candidate may turn its points off.
        covered = self.oracle.covered

        def probe(beta_on: bool, beta_bits: int, workgroup: int = 7) -> bool:
            kernels: dict[str, Any] = {}
            launches: list[dict[str, Any]] = []
            for name, blocks, on, bits in (
                ("alpha", 1, True, 1),
                ("beta", 8, beta_on, beta_bits),
            ):
                identity = {"kernel_name": name, "kernel_checksum": name * 2}
                kernels[name] = {
                    **identity,
                    "table": {"workgroup_id": workgroup},
                    "instrumentation_points": {"0": {"pc": 0, "on": on}},
                }
                table = {"replay": True, "applied": True, "bits_on": bits}
                launch = {"type": "kernel_launch", "grid": [blocks, 1, 1]}
                launches.append({**identity, **launch, "delay_table": table})
            return covered({"kernels": kernels}, launches, None, replay=True)

        # Beta off; beta on but its table ran no point (a stale build); beta on.
        self.assertEqual(
            [probe(False, 0), probe(True, 0), probe(True, 1)], [False, False, True]
        )
        # Without a target (-1), alpha's launch covers the config, as before.
        self.assertTrue(probe(False, 0, workgroup=-1))

    def test_a_wave_target_counts_only_in_a_launch_whose_blocks_have_it(
        self,
    ) -> None:
        # Mask 0x4 targets wave 2 of 64 lanes, which a block of 128 threads lacks.
        covered = self.oracle.covered
        identity = {"kernel_name": "k", "kernel_checksum": "kk"}

        def launch(threads: int, bits: int = 1, y: int = 1) -> dict[str, Any]:
            table = {"replay": True, "applied": True, "bits_on": bits}
            block = {"block": [threads, y, 1], "wave_size": 64}
            return {**identity, "type": "kernel_launch", **block, "delay_table": table}

        def probe(
            mask: int, *launches: dict[str, Any], index: str = "xyz", on: bool = True
        ) -> bool:
            entry = {
                **identity,
                "table": {"wave_mask": mask, "wave_index": index},
                "instrumentation_points": {"0": {"pc": 0, "on": on}},
            }
            return covered({"kernels": {"k": entry}}, list(launches), None, replay=True)

        wide, narrow, square = launch(256), launch(128), launch(64, y=4)
        # In range, out of range, every wave (0), partly in range (waves 1 and 2).
        self.assertEqual(
            [probe(4, wide), probe(4, narrow), probe(0, narrow), probe(6, narrow)],
            [True, False, True, True],
        )
        # The threads of every dimension count, or x alone; waves past 31 never.
        self.assertEqual([probe(4, square), probe(4, square, index="x")], [True, False])
        self.assertFalse(probe(1 << 32, launch(64 * 40)))
        # No evidence across launches: the wide one ran no point.
        self.assertFalse(probe(4, launch(256, bits=0), narrow))
        # Without the launch's wave size, no wave counts.
        self.assertFalse(probe(4, {k: v for k, v in wide.items() if k != "wave_size"}))
        # Unchanged: a control run (every point off), a launch without a table.
        bare = {k: v for k, v in narrow.items() if k != "delay_table"}
        self.assertEqual([probe(4, narrow, on=False), probe(4, bare)], [True, True])


class ClassifyCmdTest(_OracleTestCase):
    def test_outcomes(self) -> None:
        classify = self.oracle.classify_cmd
        code, reason, sig = classify(1, "boom", frozenset({1}), frozenset({0}))
        self.assertEqual((code, reason), (REPRODUCED, "the command exited 1"))
        self.assertEqual(sig, hashlib.sha256(b"exit:1").hexdigest())
        code, reason, sig = classify(1, "boom", frozenset({1}), frozenset({0}), "bo+m")
        self.assertEqual(code, REPRODUCED)
        self.assertIn("matching 'bo+m'", reason)
        self.assertEqual(sig, hashlib.sha256(b"boom").hexdigest())
        self.assertEqual(classify(0, "", frozenset({1}), frozenset({0}))[0], PASSED)

    def test_anything_else_measured_nothing(self) -> None:
        classify = self.oracle.classify_cmd
        fail, passed = frozenset({1}), frozenset({0})
        cases = {
            "signal": (classify(-9, "", fail, passed), "killed by signal 9"),
            "no match": (
                classify(1, "all ok", fail, passed, "AssertionError"),
                "matched no 'AssertionError'",
            ),
            "other code": (classify(3, "", fail, passed), "neither a fail code"),
            "other signature": (
                classify(1, "boom", fail, passed, None, "pinned"),
                "not the pinned failure",
            ),
        }
        for name, ((code, reason, _), fragment) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(code, INCOMPLETE)
                self.assertIn(fragment, reason)


class MainCmdTest(_OracleTestCase):
    def test_the_command_after_dash_dash_runs(self) -> None:
        argv = [
            "--fail-codes",
            "3",
            "--pass-codes",
            "0",
            "--plain",
            "--",
            sys.executable,
            "-c",
            "import sys; sys.exit(3)",
        ]
        env = {k: v for k, v in os.environ.items() if k != "CUDA_INJECTION64_PATH"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.oracle.main_cmd(argv), REPRODUCED)

    def test_usage_errors_exit_2(self) -> None:
        cases = [
            [],
            ["--fail-codes", "1"],
            ["--fail-codes", "1", "--pass-codes", "1", "--", "true"],
            ["--fail-codes", "x", "--", "true"],
            ["--fail-codes", "", "--", "true"],
            ["--pass-codes", ",", "--", "true"],
            ["--fail-pattern", "([", "--", "true"],
            ["--timeout", "0", "--", "true"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        self.oracle.main_cmd(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_main_dispatches_cmd(self) -> None:
        with mock.patch.object(self.oracle, "main_cmd", return_value=PASSED) as main:
            self.assertEqual(self.oracle.main(["cmd", "--", "true"]), PASSED)
        main.assert_called_once_with(["--", "true"], prog=None)


class OracleCmdCliTest(unittest.TestCase):
    def test_arguments_pass_through_and_errors_are_incomplete(self) -> None:
        argv = [
            "cmd",
            "--fail-codes",
            "1,2",
            "--fail-pattern",
            "boom",
            "--timeout",
            "5",
            "-k",
            "my_kernel",
            "--",
            "python",
            "test.py",
            "--foo",
        ]
        fake = mock.Mock()
        fake.main_cmd.return_value = REPRODUCED

        @contextlib.contextmanager
        def loaded() -> Any:
            yield fake

        with mock.patch("cutracer.oracle.cli.pytest_oracle", loaded):
            invoked = CliRunner().invoke(oracle_command, argv)
        self.assertEqual(invoked.exit_code, REPRODUCED, invoked.output)
        fake.main_cmd.assert_called_once_with(
            [
                "--fail-codes",
                "1,2",
                "--fail-pattern",
                "boom",
                "--kernels",
                "my_kernel",
                "--timeout",
                "5",
                "--",
                "python",
                "test.py",
                "--foo",
            ],
            prog="cutracer oracle cmd",
        )
        self.assertEqual(Path(fake.NUMERICS_CAPTURE).name, "cutracer_numerics.py")
        fake.main_cmd.reset_mock()
        numerics = ["cmd", "--numerics", "check", "--golden", "g"]
        numerics += ["--numerics-wrap", "m:f", "--numerics-strict", "--", "true"]
        with mock.patch("cutracer.oracle.cli.pytest_oracle", loaded):
            invoked = CliRunner().invoke(oracle_command, numerics)
        self.assertEqual(invoked.exit_code, REPRODUCED, invoked.output)
        fake.main_cmd.assert_called_once_with(
            [
                "--numerics",
                "check",
                "--golden",
                "g",
                "--numerics-strict",
                "--numerics-wrap=m:f",
                "--",
                "true",
            ],
            prog="cutracer oracle cmd",
        )
        fake.main_cmd.side_effect = RuntimeError("x")
        with mock.patch("cutracer.oracle.cli.pytest_oracle", loaded):
            invoked = CliRunner().invoke(oracle_command, argv)
        self.assertEqual(invoked.exit_code, INCOMPLETE)

    def test_usage_errors_exit_2(self) -> None:
        for argv in (
            ["cmd"],
            ["cmd", "--timeout", "xyz", "--", "true"],
            ["cmd", "--fail-codes", "x", "--", "true"],
            ["cmd", "--fail-codes", "", "--", "true"],
        ):
            with self.subTest(argv=argv):
                invoked = CliRunner().invoke(oracle_command, argv)
                self.assertEqual(invoked.exit_code, 2)

    def test_the_exported_script_runs_cmd_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "bin" / "oracle.py"
            invoked = CliRunner().invoke(oracle_command, ["export", str(script)])
            self.assertEqual(invoked.exit_code, 0, invoked.output)
            env = {k: v for k, v in os.environ.items() if k != "CUDA_INJECTION64_PATH"}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "cmd",
                    "--fail-codes",
                    "3",
                    "--plain",
                    "--",
                    sys.executable,
                    "-c",
                    "import sys; sys.exit(3)",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(proc.returncode, REPRODUCED, proc.stderr)
