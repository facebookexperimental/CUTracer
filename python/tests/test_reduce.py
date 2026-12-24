# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Tests for CUTracer reduce module.

Tests cover:
- DelayPoint and DelayConfigMutator (config_mutator.py)
- Reduction algorithm (reduce.py)
- Report generation (report.py)
"""

import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from cutracer.reduce.config_mutator import DelayConfigMutator, DelayPoint
from cutracer.reduce.reduce import (
    ConfigDoesNotTriggerError,
    reduce_bisect,
    reduce_delay_points,
    ReduceConfig,
    ReduceResult,
    ReplayConfig,
    ReplayExecutionError,
    ReplayOutcome,
    ReplayResult,
    run_replay,
)
from cutracer.reduce.report import format_report_text, generate_report

# Sample delay config for testing (matches DELAY_CONFIG_SCHEMA)
SAMPLE_DELAY_CONFIG = {
    "version": "1.0",
    "delay_ns": 100,
    "kernels": {
        "kernel_0_a1b2c3d4e5f60001": {
            "kernel_name": "matmul_kernel",
            "kernel_checksum": "a1b2c3d4e5f60001",
            "timestamp": "2026-02-03T21:15:21.567",
            "instrumentation_points": {
                "0x100": {
                    "pc": 256,
                    "sass": "LDG.E.64 R8, [R2.64]",
                    "delay": 100,
                    "on": True,
                },
                "0x108": {
                    "pc": 264,
                    "sass": "STG.E.64 [R4.64], R8",
                    "delay": 100,
                    "on": True,
                },
                "0x110": {
                    "pc": 272,
                    "sass": "BAR.SYNC 0",
                    "delay": 100,
                    "on": False,
                },
            },
        },
        "kernel_1_a1b2c3d4e5f60002": {
            "kernel_name": "softmax_kernel",
            "kernel_checksum": "a1b2c3d4e5f60002",
            "timestamp": "2026-02-03T21:15:22.123",
            "instrumentation_points": {
                "0x200": {
                    "pc": 512,
                    "sass": "FADD R0, R1, R2",
                    "delay": 50,
                    "on": True,
                },
            },
        },
    },
}


class DelayConfigMutatorTest(unittest.TestCase):
    """Tests for DelayPoint and DelayConfigMutator classes."""

    def setUp(self):
        """Create a temporary config file for testing."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "test_config.json"
        with open(self.config_path, "w") as f:
            json.dump(SAMPLE_DELAY_CONFIG, f)

    def tearDown(self):
        """Remove the temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_delay_point_creation_and_repr(self):
        """Test creating DelayPoints and string representation."""
        point_on = DelayPoint(
            kernel_key="kernel_0",
            kernel_name="matmul_kernel",
            pc_offset="0x100",
            sass="LDG.E.64 R8, [R2.64]",
            delay_ns=100,
            enabled=True,
        )
        point_off = DelayPoint(
            kernel_key="k0",
            kernel_name="test",
            pc_offset="0x00",
            sass="STG [R1], R0",
            delay_ns=100,
            enabled=False,
        )

        self.assertEqual(point_on.kernel_key, "kernel_0")
        self.assertEqual(point_on.kernel_name, "matmul_kernel")
        self.assertTrue(point_on.enabled)
        self.assertFalse(point_off.enabled)
        self.assertIn("[ON]", repr(point_on))
        self.assertIn("[OFF]", repr(point_off))

    def test_load_config_and_enabled_points(self):
        """Test loading a delay config and getting enabled points."""
        mutator = DelayConfigMutator(str(self.config_path))

        # Should have 4 delay points total (3 from kernel_0, 1 from kernel_1)
        self.assertEqual(len(mutator), 4)
        self.assertEqual(len(mutator.delay_points), 4)

        # 3 points are enabled (2 from kernel_0 + 1 from kernel_1)
        enabled = mutator.enabled_points
        self.assertEqual(len(enabled), 3)
        for point in enabled:
            self.assertTrue(point.enabled)

        # Test repr
        self.assertIn("DelayConfigMutator", repr(mutator))
        self.assertIn("3/4", repr(mutator))

    def test_set_point_enabled_and_all_enabled(self):
        """Test enabling/disabling delay points individually and all at once."""
        mutator = DelayConfigMutator(str(self.config_path))
        point = mutator.enabled_points[0]
        self.assertTrue(point.enabled)

        # Disable single point
        mutator.set_point_enabled(point, False)
        self.assertFalse(point.enabled)
        self.assertFalse(
            mutator.config["kernels"][point.kernel_key]["instrumentation_points"][
                point.pc_offset
            ]["on"]
        )

        # Disable all
        mutator.set_all_enabled(False)
        self.assertEqual(len(mutator.enabled_points), 0)

        # Enable all
        mutator.set_all_enabled(True)
        self.assertEqual(len(mutator.enabled_points), len(mutator.delay_points))

    def test_save_config_and_clone(self):
        """Test saving config and cloning mutator."""
        mutator = DelayConfigMutator(str(self.config_path))

        # Modify and save to new file
        mutator.set_all_enabled(False)
        output_path = self.temp_dir / "output_config.json"
        saved_path = mutator.save(str(output_path))

        # Verify saved file
        self.assertEqual(saved_path, str(output_path))
        with open(saved_path) as f:
            saved_config = json.load(f)
        for kernel_config in saved_config["kernels"].values():
            for point in kernel_config["instrumentation_points"].values():
                self.assertFalse(point["on"])

        # Test save to temp file
        mutator2 = DelayConfigMutator(str(self.config_path))
        temp_saved = mutator2.save()
        self.assertTrue(os.path.exists(temp_saved))
        os.unlink(temp_saved)

        # Test clone isolation
        mutator3 = DelayConfigMutator(str(self.config_path))
        cloned = mutator3.clone()
        mutator3.set_all_enabled(False)
        self.assertEqual(len(cloned.enabled_points), 3)  # Clone unaffected

    def test_schema_accepts_the_seeds_cutracer_records(self):
        """CUTracer writes the run's seed, and a per-point cluster seed in the
        cluster delay modes."""
        config = copy.deepcopy(SAMPLE_DELAY_CONFIG)
        config["seed"] = 2**64 - 1
        point = config["kernels"]["kernel_0_a1b2c3d4e5f60001"]["instrumentation_points"]
        point["0x100"]["cluster_seed"] = 2**32 - 1
        path = self.temp_dir / "seeded_config.json"
        path.write_text(json.dumps(config))

        mutator = DelayConfigMutator(str(path), validate=True)

        self.assertEqual(len(mutator.delay_points), 4)
        for bad in ({"seed": -1}, {"seed": "1"}, {"seed": 2**64}):
            with self.subTest(bad=bad):
                path.write_text(json.dumps(dict(SAMPLE_DELAY_CONFIG, **bad)))
                with self.assertRaisesRegex(ValueError, "Invalid delay config"):
                    DelayConfigMutator(str(path), validate=True)
        overflow = copy.deepcopy(SAMPLE_DELAY_CONFIG)
        overflow_point = overflow["kernels"]["kernel_0_a1b2c3d4e5f60001"][
            "instrumentation_points"
        ]
        overflow_point["0x100"]["cluster_seed"] = 2**32
        path.write_text(json.dumps(overflow))
        with self.assertRaisesRegex(ValueError, "Invalid delay config"):
            DelayConfigMutator(str(path), validate=True)

    def test_schema_validation(self):
        """Test schema validation for config files."""
        # Valid config passes validation
        mutator = DelayConfigMutator(str(self.config_path), validate=True)
        self.assertEqual(len(mutator.delay_points), 4)

        # Invalid config fails validation
        invalid_config = {"delay_ns": 100, "kernels": {}}  # Missing 'version'
        invalid_path = self.temp_dir / "invalid_config.json"
        with open(invalid_path, "w") as f:
            json.dump(invalid_config, f)

        with self.assertRaises(ValueError) as context:
            DelayConfigMutator(str(invalid_path), validate=True)
        self.assertIn("Invalid delay config", str(context.exception))

        # Validation can be skipped
        simple_config = {
            "kernels": {
                "kernel_0": {
                    "kernel_name": "test",
                    "instrumentation_points": {
                        "0x100": {"sass": "NOP", "delay": 100, "on": True},
                    },
                }
            }
        }
        simple_path = self.temp_dir / "simple_config.json"
        with open(simple_path, "w") as f:
            json.dump(simple_config, f)

        mutator = DelayConfigMutator(str(simple_path), validate=False)
        self.assertEqual(len(mutator.delay_points), 1)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "replay.json"
        self.config_path.write_text(json.dumps(SAMPLE_DELAY_CONFIG))
        self.cutracer_so = self.temp_dir / "cutracer.so"
        self.cutracer_so.touch()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_replay_config_rejects_non_positive_timeout(self):
        for timeout in (0, -1):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "timeout must be positive"):
                    ReplayConfig(oracle_argv=["oracle"], timeout=timeout)

    def test_replay_config_rejects_empty_kernel_identity(self):
        for name, checksum in (("", "hash"), ("kernel", ""), (" ", "hash")):
            with self.subTest(name=name, checksum=checksum):
                with self.assertRaisesRegex(ValueError, "must be non-empty"):
                    ReplayConfig(
                        oracle_argv=["oracle"],
                        expected_kernel_name=name,
                        expected_kernel_checksum=checksum,
                    )

    def test_replay_uses_current_runtime_and_structured_argv(self):
        calls = []

        def runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, "oracle output", "")

        result = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["python", "oracle.py", "--case", "one two"],
                cutracer_so=str(self.cutracer_so),
                base_env={
                    "PATH": "/bin",
                    "CUDA_INJECTION64_PATH": "/feature-installed/cutracer.so",
                    "CUTRACER_EXACT_KERNEL_NAME": "inherited-kernel",
                    "CUTRACER_EXACT_KERNEL_CHECKSUM": "inherited-hash",
                },
            ),
            runner=runner,
        )

        self.assertEqual(result.outcome, ReplayOutcome.INTERESTING)
        argv, kwargs = calls[0]
        self.assertEqual(argv, ["python", "oracle.py", "--case", "one two"])
        self.assertFalse(kwargs["shell"])
        self.assertEqual(kwargs["env"]["CUDA_INJECTION64_PATH"], str(self.cutracer_so))
        self.assertEqual(kwargs["env"]["CUTRACER_DELAY_NS"], "100")
        self.assertNotIn("CUTRACER_EXACT_KERNEL_NAME", kwargs["env"])
        self.assertNotIn("CUTRACER_EXACT_KERNEL_CHECKSUM", kwargs["env"])
        self.assertEqual(
            kwargs["env"]["CUTRACER_DELAY_LOAD_PATH"], str(self.config_path)
        )

    def test_replay_classifies_oracle_and_infra_exit_codes(self):
        def result_for(returncode):
            def runner(argv, **kwargs):
                return subprocess.CompletedProcess(argv, returncode, "", "failure")

            return run_replay(
                str(self.config_path),
                ReplayConfig(
                    oracle_argv=["./oracle"],
                    cutracer_so=str(self.cutracer_so),
                ),
                runner=runner,
            )

        self.assertEqual(result_for(1).outcome, ReplayOutcome.NOT_INTERESTING)
        self.assertEqual(result_for(2).outcome, ReplayOutcome.INFRA_ERROR)

        def runner(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, "", "failure")

        empty_allowlist = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                not_interesting_exit_codes=(),
            ),
            runner=runner,
        )
        self.assertEqual(empty_allowlist.outcome, ReplayOutcome.INFRA_ERROR)

    def test_replay_classifies_missing_or_empty_kernel_events_as_infra(self):
        def runner_for(event_contents):
            def runner(argv, **kwargs):
                output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
                output_dir.mkdir(parents=True, exist_ok=True)
                if event_contents is not None:
                    (output_dir / "cutracer_kernel_events_test.ndjson").write_bytes(
                        event_contents
                    )
                return subprocess.CompletedProcess(argv, 0, "", "")

            return runner

        cases = (
            ("missing", None, "no kernel event files"),
            ("empty", b"", "no valid kernel launch events"),
        )
        for label, contents, diagnostic in cases:
            with self.subTest(label=label):
                result = run_replay(
                    str(self.config_path),
                    ReplayConfig(
                        oracle_argv=["./oracle"],
                        cutracer_so=str(self.cutracer_so),
                        output_dir=str(self.temp_dir / f"events-{label}"),
                        expected_kernel_name="matmul_kernel",
                        expected_kernel_checksum="a1b2c3d4e5f60001",
                    ),
                    runner=runner_for(contents),
                )

                self.assertEqual(result.outcome, ReplayOutcome.INFRA_ERROR)
                self.assertIn(diagnostic, result.error or "")

    def test_replay_accepts_renamed_kernel_with_matching_checksum(self):
        def runner(argv, **kwargs):
            output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
            output_dir.mkdir(parents=True, exist_ok=True)
            event = {
                "type": "kernel_launch",
                "kernel_name": "demangled_kernel_name",
                "kernel_checksum": "a1b2c3d4e5f60001",
            }
            (output_dir / "cutracer_kernel_events_test.ndjson").write_text(
                json.dumps(event) + "\n"
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        result = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                output_dir=str(self.temp_dir / "events-match"),
                expected_kernel_name="mangled_kernel_name",
                expected_kernel_checksum="a1b2c3d4e5f60001",
            ),
            runner=runner,
        )

        self.assertEqual(result.outcome, ReplayOutcome.INTERESTING)
        self.assertIsNone(result.error)

    def test_replay_classifies_observed_checksum_mismatch_as_stale(self):
        def runner(argv, **kwargs):
            output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
            output_dir.mkdir(parents=True, exist_ok=True)
            event = {
                "type": "kernel_launch",
                "kernel_name": "other_kernel",
                "kernel_checksum": "different",
            }
            (output_dir / "cutracer_kernel_events_test.ndjson").write_text(
                json.dumps(event) + "\n"
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        result = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                output_dir=str(self.temp_dir / "events-mismatch"),
                expected_kernel_name="matmul_kernel",
                expected_kernel_checksum="a1b2c3d4e5f60001",
            ),
            runner=runner,
        )

        self.assertEqual(result.outcome, ReplayOutcome.STALE_INPUT)
        self.assertIn("observed other_kernel:different", result.error or "")

    def test_replay_classifies_undecodable_kernel_events_as_infra(self):
        def runner(argv, **kwargs):
            output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
            output_dir.mkdir(parents=True, exist_ok=True)
            event = json.dumps(
                {
                    "type": "kernel_launch",
                    "kernel_name": "other_kernel",
                    "kernel_checksum": "different",
                }
            ).encode()
            (output_dir / "cutracer_kernel_events_test.ndjson").write_bytes(
                event + b"\n\xff\n"
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        result = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                output_dir=str(self.temp_dir / "events"),
                expected_kernel_name="matmul_kernel",
                expected_kernel_checksum="a1b2c3d4e5f60001",
            ),
            runner=runner,
        )

        self.assertEqual(result.outcome, ReplayOutcome.INFRA_ERROR)
        self.assertIn("could not parse replay kernel events", result.error or "")

    def test_replay_rejects_oversized_kernel_event_line_as_infra(self):
        def runner(argv, **kwargs):
            output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "cutracer_kernel_events_test.ndjson").write_bytes(
                b"{" + b"x" * (1024 * 1024) + b"}\n"
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        result = run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                output_dir=str(self.temp_dir / "events"),
                expected_kernel_name="matmul_kernel",
                expected_kernel_checksum="a1b2c3d4e5f60001",
            ),
            runner=runner,
        )

        self.assertEqual(result.outcome, ReplayOutcome.INFRA_ERROR)
        self.assertIn("kernel event line exceeds", result.error or "")

    def test_replay_passes_the_recorded_targeting(self):
        calls = []

        def runner(argv, **kwargs):
            calls.append(kwargs["env"])
            return subprocess.CompletedProcess(argv, 0, "", "")

        run_replay(
            str(self.config_path),
            ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
                delay_mode="cluster_fixed",
                delay_cluster_cta_id=1,
                delay_warp_mask="0x10",
                delay_patterns="SYNCS.PHASECHK",
                kernel_timeout_s=60,
            ),
            runner=runner,
        )

        env = calls[0]
        self.assertEqual(env["CUTRACER_DELAY_MODE"], "cluster_fixed")
        self.assertEqual(env["CUTRACER_CLUSTER_CTA_ID"], "1")
        self.assertEqual(env["CUTRACER_DELAY_WARP_MASK"], "0x10")
        self.assertEqual(env["CUTRACER_DELAY_PATTERNS"], "SYNCS.PHASECHK")
        self.assertEqual(env["CUTRACER_KERNEL_TIMEOUT_S"], "60")
        self.assertEqual(env["CUTRACER_NO_DATA_TIMEOUT_S"], "0")

    def test_replay_rejects_a_negative_kernel_timeout(self):
        with self.assertRaisesRegex(ValueError, "kernel timeout"):
            ReplayConfig(oracle_argv=["./oracle"], kernel_timeout_s=-1)

    def _hang_runner(
        self, *, returncode=-15, raise_timeout=False, line=None, stderr=""
    ):
        """A runner that records native evidence before exiting or timing out."""

        def runner(argv, **kwargs):
            log = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"]) / "cutracer_main_1.log"
            log.write_text(
                line
                or "Kernel timeout: running for 61 seconds (limit: 60 seconds); "
                "sending SIGTERM. kernel=k\n"
            )
            if raise_timeout:
                raise subprocess.TimeoutExpired(argv, 1, stderr=stderr)
            return subprocess.CompletedProcess(argv, returncode, "", stderr)

        return runner

    def _replay_config(self, **overrides):
        fields = {
            "oracle_argv": ["./oracle"],
            "cutracer_so": str(self.cutracer_so),
            "output_dir": str(self.temp_dir / "replay"),
        }
        fields.update(overrides)
        os.makedirs(fields["output_dir"], exist_ok=True)
        return ReplayConfig(**fields)

    def test_replay_late_write_is_interesting_with_the_exit_quarantine(self):
        def runner(argv, **kwargs):
            log = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"]) / "cutracer_main_1.log"
            log.write_text(
                "Exit quarantine: shared memory of CTA (0,0,0) changed after its last "
                "thread exited: offset 0x480 poison 0xc5c5c5c500000480 observed 0x1 "
                "(launch_id 0)\n"
            )
            return subprocess.CompletedProcess(argv, 1, "", "")

        late = run_replay(
            str(self.config_path),
            self._replay_config(exit_quarantine_ns=50000),
            runner=runner,
        )
        unwatched = run_replay(
            str(self.config_path),
            self._replay_config(output_dir=str(self.temp_dir / "plain")),
            runner=runner,
        )

        self.assertEqual(late.outcome, ReplayOutcome.INTERESTING)
        self.assertIn("late write: Exit quarantine", late.error)
        self.assertEqual(unwatched.outcome, ReplayOutcome.NOT_INTERESTING)

    def test_replay_fatal_precedes_late_write_and_success_or_timeout(self):
        fatal = "FATAL: exit quarantine: unsupported graph"
        late = "Exit quarantine: shared memory of CTA (0,0,0) changed after its last thread exited\n"
        for timed_out in (False, True):
            with self.subTest(timed_out=timed_out):
                result = run_replay(
                    str(self.config_path),
                    self._replay_config(
                        exit_quarantine_ns=50000,
                        output_dir=str(self.temp_dir / f"fatal-{timed_out}"),
                    ),
                    runner=self._hang_runner(
                        returncode=0,
                        raise_timeout=timed_out,
                        line=late,
                        stderr=fatal,
                    ),
                )
                self.assertEqual(result.outcome, ReplayOutcome.INFRA_ERROR)
                self.assertEqual(result.error, fatal)

    def test_replay_timeout_after_a_late_write_is_interesting(self):
        line = (
            "Exit quarantine: shared memory of CTA (0,0,0) changed after its last "
            "thread exited: offset 0x480 poison 0xc5c5c5c500000480 observed 0x1 "
            "(launch_id 0)\n"
        )
        for enabled, expected in (
            (50000, ReplayOutcome.INTERESTING),
            (0, ReplayOutcome.TIMED_OUT),
        ):
            with self.subTest(exit_quarantine_ns=enabled):
                result = run_replay(
                    str(self.config_path),
                    self._replay_config(
                        exit_quarantine_ns=enabled,
                        output_dir=str(self.temp_dir / f"timeout-{enabled}"),
                    ),
                    runner=self._hang_runner(raise_timeout=True, line=line),
                )
                self.assertEqual(result.outcome, expected)
                self.assertIsNone(result.returncode)

    def test_replay_late_write_timeout_keeps_identity_validation(self):
        expected_checksum = "a1b2c3d4e5f60001"
        for checksum, expected in (
            (expected_checksum, ReplayOutcome.INTERESTING),
            ("other", ReplayOutcome.STALE_INPUT),
            (None, ReplayOutcome.INFRA_ERROR),
        ):
            with self.subTest(checksum=checksum):

                def runner(argv, checksum=checksum, **kwargs):
                    out = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
                    (out / "cutracer_main_1.log").write_text(
                        "Exit quarantine: shared memory of CTA (0,0,0) changed after its last thread exited\n"
                    )
                    if checksum is not None:
                        (out / "cutracer_kernel_events_test.ndjson").write_text(
                            json.dumps(
                                {
                                    "type": "kernel_launch",
                                    "kernel_name": "matmul_kernel",
                                    "kernel_checksum": checksum,
                                }
                            )
                            + "\n"
                        )
                    raise subprocess.TimeoutExpired(argv, 1)

                result = run_replay(
                    str(self.config_path),
                    self._replay_config(
                        exit_quarantine_ns=50000,
                        expected_kernel_name="matmul_kernel",
                        expected_kernel_checksum=expected_checksum,
                    ),
                    runner=runner,
                )
                self.assertEqual(result.outcome, expected)

    def test_replay_hang_is_interesting_with_hang_is_bug(self):
        hang = run_replay(
            str(self.config_path),
            self._replay_config(hang_is_bug=True),
            runner=self._hang_runner(),
        )
        exit_code_rules = run_replay(
            str(self.config_path),
            self._replay_config(output_dir=str(self.temp_dir / "plain")),
            runner=self._hang_runner(),
        )

        self.assertEqual(hang.outcome, ReplayOutcome.INTERESTING)
        self.assertIn("Kernel timeout: running for 61 seconds", hang.error)
        self.assertEqual(exit_code_rules.outcome, ReplayOutcome.INFRA_ERROR)

    def test_replay_timeout_after_a_watchdog_hang_is_interesting(self):
        hang = run_replay(
            str(self.config_path),
            self._replay_config(hang_is_bug=True),
            runner=self._hang_runner(raise_timeout=True),
        )
        plain = run_replay(
            str(self.config_path),
            self._replay_config(output_dir=str(self.temp_dir / "plain")),
            runner=self._hang_runner(raise_timeout=True),
        )

        self.assertEqual(hang.outcome, ReplayOutcome.INTERESTING)
        self.assertEqual(plain.outcome, ReplayOutcome.TIMED_OUT)

    def test_replay_timeout_after_a_watchdog_hang_validates_kernel_identity(self):
        def runner_for(checksum):
            def runner(argv, **kwargs):
                output_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "cutracer_main_1.log").write_text(
                    "Kernel timeout: running for 61 seconds (limit: 60 "
                    "seconds); sending SIGTERM. kernel=k\n"
                )
                if checksum is not None:
                    event = {
                        "type": "kernel_launch",
                        "kernel_name": "observed_kernel",
                        "kernel_checksum": checksum,
                    }
                    (output_dir / "cutracer_kernel_events_test.ndjson").write_text(
                        json.dumps(event) + "\n"
                    )
                raise subprocess.TimeoutExpired(argv, 1)

            return runner

        config_fields = {
            "hang_is_bug": True,
            "expected_kernel_name": "matmul_kernel",
            "expected_kernel_checksum": "a1b2c3d4e5f60001",
        }
        mismatched = run_replay(
            str(self.config_path),
            self._replay_config(**config_fields),
            runner=runner_for("different"),
        )
        unverifiable = run_replay(
            str(self.config_path),
            self._replay_config(
                output_dir=str(self.temp_dir / "unverifiable"), **config_fields
            ),
            runner=runner_for(None),
        )
        matching = run_replay(
            str(self.config_path),
            self._replay_config(
                output_dir=str(self.temp_dir / "matching"), **config_fields
            ),
            runner=runner_for("a1b2c3d4e5f60001"),
        )

        self.assertEqual(mismatched.outcome, ReplayOutcome.STALE_INPUT)
        self.assertEqual(unverifiable.outcome, ReplayOutcome.INFRA_ERROR)
        self.assertEqual(matching.outcome, ReplayOutcome.INTERESTING)

    def test_replay_hang_uses_the_output_dir_from_base_env(self):
        for label, env_output_dir, cwd in (
            ("absolute", str(self.temp_dir / "from-base-env"), None),
            ("relative", "logs", str(self.temp_dir / "work")),
        ):
            with self.subTest(label=label):
                if cwd is not None:
                    os.makedirs(cwd)

                def runner(argv, **kwargs):
                    env_dir = Path(kwargs["env"]["CUTRACER_OUTPUT_DIR"])
                    if not env_dir.is_absolute():
                        env_dir = Path(kwargs["cwd"]) / env_dir
                    env_dir.mkdir(parents=True, exist_ok=True)
                    (env_dir / "cutracer_main_1.log").write_text(
                        "Kernel timeout: running for 61 seconds (limit: 60 "
                        "seconds); sending SIGTERM. kernel=k\n"
                    )
                    return subprocess.CompletedProcess(argv, -15, "", "")

                result = run_replay(
                    str(self.config_path),
                    ReplayConfig(
                        oracle_argv=["./oracle"],
                        cutracer_so=str(self.cutracer_so),
                        hang_is_bug=True,
                        cwd=cwd,
                        base_env={
                            "PATH": "/bin",
                            "CUTRACER_OUTPUT_DIR": env_output_dir,
                        },
                    ),
                    runner=runner,
                )
                self.assertEqual(result.outcome, ReplayOutcome.INTERESTING)

    def test_replay_ignores_watchdog_lines_of_earlier_replays(self):
        config = self._replay_config(hang_is_bug=True)
        run_replay(str(self.config_path), config, runner=self._hang_runner())

        def clean_runner(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, "", "")

        clean = run_replay(str(self.config_path), config, runner=clean_runner)
        self.assertEqual(clean.outcome, ReplayOutcome.NOT_INTERESTING)

    def test_reducer_aborts_on_replay_infra_error(self):
        def runner(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 2, "", "launch failed")

        config = ReduceConfig(
            config_path=str(self.config_path),
            validate_schema=False,
            replay=ReplayConfig(
                oracle_argv=["./oracle"],
                cutracer_so=str(self.cutracer_so),
            ),
            replay_runner=runner,
        )
        with self.assertRaises(ReplayExecutionError):
            reduce_delay_points(config)

    def test_injected_replay_evaluator_preserves_failure_outcomes(self):
        failures = (
            ReplayOutcome.INFRA_ERROR,
            ReplayOutcome.TIMED_OUT,
            ReplayOutcome.STALE_INPUT,
        )
        for outcome in failures:
            with self.subTest(outcome=outcome):
                evaluate = Mock(
                    return_value=ReplayResult(outcome, None, error="typed failure")
                )
                config = ReduceConfig(
                    config_path=str(self.config_path),
                    validate_schema=False,
                    replay=ReplayConfig(oracle_argv=["./oracle"]),
                    replay_evaluator=evaluate,
                )
                with self.assertRaises(ReplayExecutionError) as context:
                    reduce_delay_points(config)

                self.assertEqual(context.exception.outcome, outcome)
                evaluate.assert_called_once()

    def test_injected_replay_evaluator_preserves_oracle_outcomes(self):
        not_interesting = ReduceConfig(
            config_path=str(self.config_path),
            validate_schema=False,
            replay=ReplayConfig(oracle_argv=["./oracle"]),
            replay_evaluator=lambda _path, _replay: ReplayResult(
                ReplayOutcome.NOT_INTERESTING,
                1,
            ),
        )
        with self.assertRaises(ConfigDoesNotTriggerError):
            reduce_delay_points(not_interesting)

        interesting = ReduceConfig(
            config_path=str(self.config_path),
            validate_schema=False,
            replay=ReplayConfig(oracle_argv=["./oracle"]),
            replay_evaluator=lambda _path, _replay: ReplayResult(
                ReplayOutcome.INTERESTING,
                0,
            ),
        )
        result = reduce_delay_points(interesting)
        self.assertEqual(result.essential_points, [])

    def test_a_candidate_that_cannot_be_evaluated_keeps_its_points(self):
        # The race needs 0x108 and 0x200, and a replay with only 0x200 on
        # cannot be evaluated: it is no vote, so 0x108 stays, not as essential.
        def evaluate(path, _replay):
            with open(path) as fh:
                kernels = json.load(fh)["kernels"].values()
            on = {
                pc
                for kernel in kernels
                for pc, point in kernel["instrumentation_points"].items()
                if point["on"]
            }
            if on == {"0x200"}:
                return ReplayResult(ReplayOutcome.INFRA_ERROR, 2, error="exit 2")
            if {"0x108", "0x200"} <= on:
                return ReplayResult(ReplayOutcome.INTERESTING, 0)
            return ReplayResult(ReplayOutcome.NOT_INTERESTING, 1)

        for reduce in (reduce_delay_points, reduce_bisect):
            with self.subTest(reduce=reduce.__name__):
                minimal = str(self.temp_dir / f"{reduce.__name__}.json")
                result = reduce(
                    ReduceConfig(
                        config_path=str(self.config_path),
                        output_path=minimal,
                        validate_schema=False,
                        replay=ReplayConfig(oracle_argv=["./oracle"]),
                        replay_evaluator=evaluate,
                    )
                )
                self.assertEqual(
                    [p.pc_offset for p in result.essential_points], ["0x200"]
                )
                self.assertEqual(
                    [p.pc_offset for p in result.unevaluated_points], ["0x108"]
                )
                kept = DelayConfigMutator(minimal, validate=False).enabled_points
                self.assertEqual([p.pc_offset for p in kept], ["0x108", "0x200"])

    def test_replay_evaluator_and_runner_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            ReduceConfig(
                config_path=str(self.config_path),
                replay=ReplayConfig(oracle_argv=["./oracle"]),
                replay_runner=lambda *_args, **_kwargs: subprocess.CompletedProcess(
                    [], 0
                ),
                replay_evaluator=lambda _path, _replay: ReplayResult(
                    ReplayOutcome.INTERESTING,
                    0,
                ),
            )


class ReduceDelayPointsTest(unittest.TestCase):
    """Tests for reduce_delay_points function and ReduceResult."""

    def setUp(self):
        """Create temporary config for testing."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "test_config.json"

        config = {
            "kernels": {
                "kernel_0": {
                    "kernel_name": "test_kernel",
                    "instrumentation_points": {
                        "0x100": {"sass": "LDG R0, [R1]", "delay": 100, "on": True},
                        "0x108": {"sass": "STG [R2], R3", "delay": 100, "on": True},
                        "0x110": {"sass": "BAR.SYNC 0", "delay": 100, "on": True},
                    },
                }
            }
        }
        with open(self.config_path, "w") as f:
            json.dump(config, f)

    def tearDown(self):
        """Remove the temporary directory."""
        shutil.rmtree(self.temp_dir)

    def test_reduce_result_properties(self):
        """Test ReduceResult success property and summary."""
        point = DelayPoint("k0", "matmul", "0x100", "BAR.SYNC 0", 100, True)

        result_with_points = ReduceResult(
            total_points=10, essential_points=[point], iterations=10
        )
        self.assertTrue(result_with_points.success)
        summary = result_with_points.summary()
        self.assertIn("Reduction complete", summary)
        self.assertIn("Total points tested: 10", summary)
        self.assertIn("Essential points found: 1", summary)

        result_no_points = ReduceResult(
            total_points=5, essential_points=[], iterations=5
        )
        self.assertFalse(result_no_points.success)

    @patch("cutracer.reduce.reduce.run_test")
    def test_reduce_finds_essential_points(self, mock_run_test):
        """Test reduction finds essential points."""

        def test_behavior(script, config_path, verbose=False):
            with open(config_path) as f:
                cfg = json.load(f)
            points = cfg["kernels"]["kernel_0"]["instrumentation_points"]
            return points["0x108"]["on"]  # Race only when STG is enabled

        mock_run_test.side_effect = test_behavior

        reduce_config = ReduceConfig(
            config_path=str(self.config_path),
            test_script="./test.sh",
            validate_schema=False,
        )
        result = reduce_delay_points(reduce_config)

        self.assertTrue(result.success)
        self.assertEqual(len(result.essential_points), 1)
        self.assertEqual(result.essential_points[0].pc_offset, "0x108")

    @patch("cutracer.reduce.reduce.run_test")
    def test_reduce_edge_cases(self, mock_run_test):
        """Test reduction edge cases: no essential points, initial no race."""
        # Test: No essential points (race always occurs)
        mock_run_test.return_value = True
        reduce_config = ReduceConfig(
            config_path=str(self.config_path),
            test_script="./test.sh",
            validate_schema=False,
        )
        result = reduce_delay_points(reduce_config)
        self.assertFalse(result.success)
        self.assertEqual(len(result.essential_points), 0)

        # Test: Initial config doesn't trigger race
        mock_run_test.return_value = False
        with self.assertRaises(ConfigDoesNotTriggerError) as context:
            reduce_delay_points(reduce_config)
        self.assertIn(
            "Initial config does not trigger the race", str(context.exception)
        )

        # Test: Empty config (no enabled points)
        empty_config = {
            "kernels": {
                "kernel_0": {
                    "kernel_name": "test",
                    "instrumentation_points": {
                        "0x100": {"sass": "LDG R0, [R1]", "delay": 100, "on": False},
                    },
                }
            }
        }
        empty_config_path = self.temp_dir / "empty_config.json"
        with open(empty_config_path, "w") as f:
            json.dump(empty_config, f)

        empty_reduce_config = ReduceConfig(
            config_path=str(empty_config_path),
            test_script="./test.sh",
            validate_schema=False,
        )
        with self.assertRaises(ValueError) as context:
            reduce_delay_points(empty_reduce_config)
        self.assertIn("No enabled delay points", str(context.exception))

    @patch("cutracer.reduce.reduce.run_test")
    def test_reduce_with_callback_and_output(self, mock_run_test):
        """Test reduction with progress callback and output file."""
        mock_run_test.return_value = True
        callback_calls = []

        def progress_callback(iteration, total, point, is_essential):
            callback_calls.append((iteration, total, point.pc_offset, is_essential))

        output_path = str(self.temp_dir / "minimal.json")
        reduce_config = ReduceConfig(
            config_path=str(self.config_path),
            test_script="./test.sh",
            output_path=output_path,
            validate_schema=False,
        )
        result = reduce_delay_points(reduce_config, progress_callback=progress_callback)

        # Verify callbacks
        self.assertEqual(len(callback_calls), 3)
        for iteration, total, pc, _is_essential in callback_calls:
            self.assertGreater(iteration, 0)
            self.assertEqual(total, 3)
            self.assertTrue(pc.startswith("0x"))

        # Verify output saved
        self.assertEqual(result.minimal_config_path, output_path)
        self.assertTrue(os.path.exists(output_path))


class ReportTest(unittest.TestCase):
    """Tests for report generation."""

    def test_generate_and_format_report(self):
        """Test generating and formatting a report."""
        point = DelayPoint("k0", "matmul", "0x100", "BAR.SYNC 0", 100, True)
        result = ReduceResult(
            total_points=10,
            essential_points=[point],
            iterations=10,
            minimal_config_path="/tmp/minimal.json",
        )

        report = generate_report(
            result=result,
            config_path="/tmp/config.json",
            test_script="./test.sh",
            source_path="/tmp/source.py",
        )

        # Verify report structure
        self.assertIn("metadata", report)
        self.assertIn("summary", report)
        self.assertIn("essential_delay_points", report)
        self.assertEqual(report["summary"]["total_points"], 10)
        self.assertEqual(report["summary"]["essential_points"], 1)
        self.assertEqual(len(report["essential_delay_points"]), 1)
        self.assertEqual(report["essential_delay_points"][0]["sass"], "BAR.SYNC 0")

        # Verify text format
        text = format_report_text(report)
        self.assertIn("CUTRACER REDUCE REPORT", text)
        self.assertIn("SUMMARY", text)
        self.assertIn("ESSENTIAL DELAY POINTS", text)
        self.assertIn("BAR.SYNC 0", text)
        self.assertIn("Total points tested: 10", text)


if __name__ == "__main__":
    unittest.main()
