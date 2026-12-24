# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tests for cutracer.runner module."""

import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
from cutracer.runner import (
    _build_cutracer_env,
    _BundledCudaTools,
    _persist_extracted_cuda_tools,
    _persist_extracted_so,
    _print_config_summary,
    _resolve_and_build_env,
    _resolve_bundled_cuda_tools,
    InstrumentationConfig,
    parse_group_tags,
    resolve_cutracer_so,
    run_instrumented_target,
    run_process_group,
    with_run_delay_seed,
)


class ResolveCutracerSoExplicitPathTest(unittest.TestCase):
    """Tests for resolve_cutracer_so with explicit --cutracer-so path."""

    def test_explicit_path_valid_file(self) -> None:
        """Explicit path to an existing file returns resolved path."""
        with tempfile.NamedTemporaryFile(suffix=".so") as f:
            result = resolve_cutracer_so(explicit_path=f.name)
            self.assertEqual(result, str(Path(f.name).resolve()))

    def test_explicit_path_missing_file(self) -> None:
        """Explicit path to a missing file raises ClickException."""
        with self.assertRaises(click.ClickException) as ctx:
            resolve_cutracer_so(explicit_path="/nonexistent/cutracer.so")
        self.assertIn("not found", ctx.exception.message)


class ResolveCutracerSoCudaInjectionErrorTest(unittest.TestCase):
    """Tests for CUDA_INJECTION64_PATH error."""

    @patch.dict(os.environ, {"CUDA_INJECTION64_PATH": "/some/path.so"}, clear=False)
    def test_cuda_injection_path_raises_error(self) -> None:
        """When CUDA_INJECTION64_PATH is set, raises ClickException."""
        with self.assertRaises(click.ClickException) as ctx:
            resolve_cutracer_so()
        self.assertIn("CUDA_INJECTION64_PATH", ctx.exception.message)
        self.assertIn("is set in your environment", ctx.exception.message)


class ResolveCutracerSoCwdAutoDiscoveryTest(unittest.TestCase):
    """Tests for CWD auto-discovery of ./lib/cutracer.so."""

    def test_cwd_auto_discovery(self) -> None:
        """When ./lib/cutracer.so exists in CWD, it is discovered."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lib_dir = os.path.join(tmpdir, "lib")
            os.makedirs(lib_dir)
            so_file = os.path.join(lib_dir, "cutracer.so")
            Path(so_file).touch()

            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch.dict(os.environ, {}, clear=True):
                    with patch("cutracer.runner.resources") as mock_resources:
                        mock_resources.files.side_effect = ModuleNotFoundError(
                            "no resource"
                        )
                        result = resolve_cutracer_so()
                self.assertEqual(result, so_file)
            finally:
                os.chdir(original_cwd)


class ResolveCutracerSoAllFailTest(unittest.TestCase):
    """Tests for when all resolution methods fail."""

    @patch("cutracer.runner.resources")
    def test_all_paths_fail_raises_click_exception(
        self, mock_resources: MagicMock
    ) -> None:
        """When no resolution method works, raises ClickException with help."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")

        with tempfile.TemporaryDirectory() as tmpdir:
            # CWD has no lib/cutracer.so
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaises(click.ClickException) as ctx:
                        resolve_cutracer_so()
                    self.assertIn("Could not find cutracer.so", ctx.exception.message)
                    self.assertIn("--cutracer-so", ctx.exception.message)
                    self.assertNotIn("buck2", ctx.exception.message)
            finally:
                os.chdir(original_cwd)


class BuildCutracerEnvTest(unittest.TestCase):
    """Tests for _build_cutracer_env."""

    @patch("cutracer.runner.resources")
    def test_sets_cuda_injection_path(self, mock_resources: MagicMock) -> None:
        """CUDA_INJECTION64_PATH is set to the provided cutracer_so path."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
        )
        self.assertEqual(env["CUDA_INJECTION64_PATH"], "/path/to/cutracer.so")

    @patch("cutracer.runner.resources")
    def test_sets_instrument_env_var(self, mock_resources: MagicMock) -> None:
        """CUTRACER_INSTRUMENT is set when instrument is provided."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="tma_trace",
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
        )
        self.assertEqual(env["CUTRACER_INSTRUMENT"], "tma_trace")

    @patch("cutracer.runner.resources")
    def test_omits_none_values(self, mock_resources: MagicMock) -> None:
        """None-valued parameters are not set in the environment."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
        )
        self.assertNotIn("CUTRACER_INSTRUMENT", env)
        self.assertNotIn("CUTRACER_ANALYSIS", env)
        self.assertNotIn("KERNEL_FILTERS", env)

    @patch("cutracer.runner.resources")
    def test_sets_all_delay_params(self, mock_resources: MagicMock) -> None:
        """All delay-related parameters are set correctly."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="random_delay",
            analysis="random_delay",
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=10000,
            delay_min_ns=100,
            delay_mode="random",
            delay_dump_path="/tmp/dump.json",
            delay_load_path="/tmp/load.json",
        )
        self.assertEqual(env["CUTRACER_DELAY_NS"], "10000")
        self.assertEqual(env["CUTRACER_DELAY_MIN_NS"], "100")
        self.assertEqual(env["CUTRACER_DELAY_MODE"], "random")
        self.assertEqual(env["CUTRACER_DELAY_DUMP_PATH"], "/tmp/dump.json")
        self.assertEqual(env["CUTRACER_DELAY_LOAD_PATH"], "/tmp/load.json")

    @patch("cutracer.runner.resources")
    def test_passes_an_explicit_delay_seed(self, mock_resources: MagicMock) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")

        def seed(delay_seed: int | None) -> str | None:
            env = _build_cutracer_env(
                cutracer_so="/path/to/cutracer.so",
                instrument="random_delay",
                analysis="random_delay",
                kernel_filters=None,
                instr_categories=None,
                trace_format=None,
                output_dir=None,
                verbose=None,
                zstd_level=None,
                delay_ns=10000,
                delay_dump_path="/tmp/dump.json",
                delay_seed=delay_seed,
                base_env={},
                use_bundled_cuda_tools=False,
            )
            return env.get("CUTRACER_DELAY_SEED")

        self.assertEqual(seed(9), "9")
        self.assertIsNone(seed(None))

    def test_warp_mask_drops_an_inherited_warpgroup_selector(self) -> None:
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="random_delay",
            analysis="random_delay",
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=10000,
            delay_warp_mask="0x4",
            base_env={"CUTRACER_DELAY_WARPGROUP_ID": "0"},
            use_bundled_cuda_tools=False,
        )
        self.assertEqual(env["CUTRACER_DELAY_WARP_MASK"], "0x4")
        self.assertNotIn("CUTRACER_DELAY_WARPGROUP_ID", env)

        explicit = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="random_delay",
            analysis="random_delay",
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=10000,
            delay_warp_mask="0x4",
            delay_warpgroup_id=1,
            base_env={"CUTRACER_DELAY_WARPGROUP_ID": "0"},
            use_bundled_cuda_tools=False,
        )
        self.assertEqual(explicit["CUTRACER_DELAY_WARPGROUP_ID"], "1")

    @patch("cutracer.runner.resources")
    def test_sets_targeted_trace_filters(self, mock_resources: MagicMock) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="reg_trace",
            analysis=None,
            kernel_filters="kernel",
            instr_categories="sync,mma",
            trace_instr_categories="sync",
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            trace_launch_id=7,
            trace_warp_mask="0xf0",
            trace_pc_offsets="0x100,0x200",
        )
        self.assertEqual(env["CUTRACER_TRACE_LAUNCH_ID"], "7")
        self.assertEqual(env["CUTRACER_TRACE_WARP_MASK"], "0xf0")
        self.assertEqual(env["CUTRACER_TRACE_PC_OFFSETS"], "0x100,0x200")
        self.assertEqual(env["CUTRACER_TRACE_INSTR_CATEGORIES"], "sync")

    @patch("cutracer.runner.resources")
    def test_dump_cubin_flag(self, mock_resources: MagicMock) -> None:
        """CUTRACER_DUMP_CUBIN is set to '1' when dump_cubin is True."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            dump_cubin=True,
        )
        self.assertEqual(env["CUTRACER_DUMP_CUBIN"], "1")

    @patch("cutracer.runner.resources")
    def test_default_timeout_values(self, mock_resources: MagicMock) -> None:
        """Default timeout values are set correctly."""
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
        )
        self.assertEqual(env["CUTRACER_TRACE_SIZE_LIMIT_MB"], "0")
        self.assertEqual(env["CUTRACER_KERNEL_TIMEOUT_S"], "0")
        self.assertEqual(env["CUTRACER_NO_DATA_TIMEOUT_S"], "15")
        self.assertEqual(env["CUTRACER_HANG_CHECK_INTERVAL_MS"], "1000")
        self.assertEqual(env["CUTRACER_HANG_CHECK_HITS"], "3")
        self.assertEqual(env["CUTRACER_HANG_MIN_STALL_S"], "0")
        self.assertEqual(env["CUTRACER_EXIT_QUARANTINE_NS"], "0")
        self.assertEqual(env["CUTRACER_NONBLOCKING_LAUNCHES"], "0")

    @patch("cutracer.runner.resources")
    def test_sets_the_exit_quarantine(self, mock_resources: MagicMock) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        common = {
            "cutracer_so": "/path/to/cutracer.so",
            "instrument": "random_delay",
            "analysis": None,
            "kernel_filters": None,
            "instr_categories": None,
            "trace_format": None,
            "output_dir": None,
            "verbose": None,
            "zstd_level": None,
            "delay_ns": None,
        }
        env = _build_cutracer_env(**common, exit_quarantine_ns=50000)
        self.assertEqual(env["CUTRACER_EXIT_QUARANTINE_NS"], "50000")
        for invalid in (-1, 1 << 32):
            with self.subTest(exit_quarantine_ns=invalid):
                with self.assertRaisesRegex(ValueError, "unsigned 32-bit"):
                    _build_cutracer_env(**common, exit_quarantine_ns=invalid)
        disabled = _build_cutracer_env(
            **common, exit_quarantine_ns=0, nonblocking_launches=True
        )
        self.assertEqual(disabled["CUTRACER_EXIT_QUARANTINE_NS"], "0")
        # Overlapping kernels would share the per-CTA exit counters.
        with self.assertRaisesRegex(ValueError, "blocking launches"):
            _build_cutracer_env(
                **common, exit_quarantine_ns=50000, nonblocking_launches=True
            )

    @patch("cutracer.runner.resources")
    def test_sets_the_deadlock_check_policy(self, mock_resources: MagicMock) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis="deadlock_detection",
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            hang_check_interval_ms=500,
            hang_check_hits=4,
            hang_min_stall_s=30,
        )
        self.assertEqual(env["CUTRACER_HANG_CHECK_INTERVAL_MS"], "500")
        self.assertEqual(env["CUTRACER_HANG_CHECK_HITS"], "4")
        self.assertEqual(env["CUTRACER_HANG_MIN_STALL_S"], "30")

    @patch("cutracer.runner.resources")
    def test_sets_nonblocking_launches(self, mock_resources: MagicMock) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="opcode_only",
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            nonblocking_launches=True,
        )
        self.assertEqual(env["CUTRACER_NONBLOCKING_LAUNCHES"], "1")

    @patch("cutracer.runner.resources")
    def test_group_tags_turn_on_the_runtime_identity(
        self, mock_resources: MagicMock
    ) -> None:
        mock_resources.files.side_effect = ModuleNotFoundError("no resource")
        tags = "run_id=r1,attempt_id=0,communicator_generation=3,collective_sequence=7"

        def env_with(group_tags: str | None) -> dict:
            return _build_cutracer_env(
                cutracer_so="/path/to/cutracer.so",
                instrument="reg_trace",
                analysis=None,
                kernel_filters=None,
                instr_categories=None,
                trace_format=None,
                output_dir=None,
                verbose=None,
                zstd_level=None,
                delay_ns=None,
                base_env={},
                group_tags=group_tags,
            )

        env = env_with(tags)
        self.assertEqual(env["CUTRACER_GROUP_TAGS"], tags)
        self.assertEqual(env["CUTRACER_RUNTIME_IDENTITY"], "1")
        self.assertNotIn("CUTRACER_GROUP_TAGS", env_with(None))
        with self.assertRaises(ValueError):
            env_with("run_id=r1")


class ParseGroupTagsTest(unittest.TestCase):
    def test_parses_every_tag_in_any_order(self) -> None:
        self.assertEqual(
            parse_group_tags(
                "collective_sequence=41,run_id=job-7/step:3,"
                "communicator_generation=2,attempt_id=0"
            ),
            {
                "collective_sequence": "41",
                "run_id": "job-7/step:3",
                "communicator_generation": "2",
                "attempt_id": "0",
            },
        )

    def test_rejects_what_the_tool_rejects(self) -> None:
        complete = "attempt_id=0,communicator_generation=0,collective_sequence=1"
        for text in (
            "",
            "run_id=r,attempt_id=0,communicator_generation=0",
            f"run_id=r,{complete},rank=2",
            f"run_id=r,run_id=s,{complete}",
            f"run_id=,{complete}",
            f"run_id=a b,{complete}",
            f"run_id=café,{complete}",
            os.fsdecode(b"run_id=\xff,") + complete,
            f"run_id=r,{complete},",
            f"run_id={'r' * 257},{complete}",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_group_tags(text)

    def test_malformed_items_are_identified_by_position(self) -> None:
        for raw, expected in (
            (b"run_id=r,\xff\xfe", "group tag 2 is not key=value"),
            (b"run_id=r,bogus\xff=1", "group tag 2 has an unknown key"),
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as raised:
                    parse_group_tags(os.fsdecode(raw))
                self.assertEqual(str(raised.exception), expected)

    def test_summary_does_not_echo_or_replace_invalid_inherited_tags(self) -> None:
        raw = b"run_id=r,\xff=1"
        env = {"CUTRACER_GROUP_TAGS": os.fsdecode(raw)}
        with redirect_stdout(io.StringIO()) as output:
            _print_config_summary(env)
        self.assertIn(
            "CUTRACER_GROUP_TAGS = <invalid: group tag 2 has an unknown key>",
            output.getvalue(),
        )
        self.assertTrue(output.getvalue().isascii())
        self.assertEqual(os.fsencode(env["CUTRACER_GROUP_TAGS"]), raw)

    @patch("cutracer.runner._resolve_bundled_cuda_tools")
    def test_sets_persistent_cuda_tool_paths(self, resolve_tools) -> None:
        resolve_tools.return_value = _BundledCudaTools(
            bin_dir=Path("/cache/aarch64/digest/bin"),
            nvdisasm=Path("/cache/aarch64/digest/bin/nvdisasm"),
            cuobjdump=Path("/cache/aarch64/digest/bin/cuobjdump"),
        )
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument=None,
            analysis=None,
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            base_env={"PATH": "/usr/bin"},
        )

        self.assertEqual(env["NVDISASM"], "/cache/aarch64/digest/bin/nvdisasm")
        self.assertEqual(env["PATH"], "/cache/aarch64/digest/bin:/usr/bin")

    @patch("cutracer.runner._resolve_bundled_cuda_tools")
    def test_preserves_explicit_pinned_cuda_tools(self, resolve_tools) -> None:
        env = _build_cutracer_env(
            cutracer_so="/path/to/cutracer.so",
            instrument="random_delay",
            analysis="random_delay",
            kernel_filters=None,
            instr_categories=None,
            trace_format=None,
            output_dir=None,
            verbose=None,
            zstd_level=None,
            delay_ns=1000,
            base_env={
                "NVDISASM": "/pinned/cuda/bin/nvdisasm",
                "PATH": "/pinned/cuda/bin:/usr/bin",
            },
            use_bundled_cuda_tools=False,
        )

        resolve_tools.assert_not_called()
        self.assertEqual(env["NVDISASM"], "/pinned/cuda/bin/nvdisasm")
        self.assertEqual(env["PATH"], "/pinned/cuda/bin:/usr/bin")


class PersistExtractedSoTest(unittest.TestCase):
    def test_so_outlives_extracted_resource(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src = root / "extracted" / "cutracer.so"
            src.parent.mkdir(parents=True)
            src.write_bytes(b"cutracer-v1")
            with patch("cutracer.runner.tempfile.gettempdir", return_value=tmpdir):
                with patch("cutracer.runner.platform.machine", return_value="x86_64"):
                    persisted = _persist_extracted_so(src)

            shutil.rmtree(src.parent)
            self.assertEqual(persisted.read_bytes(), b"cutracer-v1")
            self.assertTrue(os.access(persisted, os.X_OK))
            self.assertEqual(persisted.name, "cutracer.so")
            self.assertIn("x86_64", persisted.parts)

    def test_same_size_different_content_get_distinct_cache_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src = root / "cutracer.so"
            src.write_bytes(b"aaaaaaaa")
            with patch("cutracer.runner.tempfile.gettempdir", return_value=tmpdir):
                with patch("cutracer.runner.platform.machine", return_value="x86_64"):
                    first = _persist_extracted_so(src)
                    src.write_bytes(b"bbbbbbbb")
                    second = _persist_extracted_so(src)
                    again = _persist_extracted_so(src)

            self.assertNotEqual(first, second)
            self.assertEqual(second, again)
            self.assertEqual(first.read_bytes(), b"aaaaaaaa")
            self.assertEqual(second.read_bytes(), b"bbbbbbbb")


class PersistExtractedCudaToolsTest(unittest.TestCase):
    def _write_tools(self, directory: Path, suffix: bytes = b"v1") -> dict[str, Path]:
        directory.mkdir(parents=True)
        tools = {
            "nvdisasm": directory / "nvdisasm",
            "cuobjdump": directory / "cuobjdump",
        }
        for name, path in tools.items():
            path.write_bytes(name.encode() + suffix)
        return tools

    def test_tools_outlive_extracted_resources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            extracted_dir = root / "extracted"
            extracted = self._write_tools(extracted_dir)
            with patch("cutracer.runner.tempfile.gettempdir", return_value=tmpdir):
                with patch("cutracer.runner.platform.machine", return_value="x86_64"):
                    persisted = _persist_extracted_cuda_tools(extracted)

            shutil.rmtree(extracted_dir)
            self.assertEqual(persisted.nvdisasm.read_bytes(), b"nvdisasmv1")
            self.assertEqual(persisted.cuobjdump.read_bytes(), b"cuobjdumpv1")
            self.assertTrue(os.access(persisted.nvdisasm, os.X_OK))
            self.assertIn("x86_64", persisted.bin_dir.parts)

    def test_host_arch_and_content_have_distinct_cache_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            extracted = self._write_tools(root / "extracted")
            with patch("cutracer.runner.tempfile.gettempdir", return_value=tmpdir):
                with patch("cutracer.runner.platform.machine", return_value="x86_64"):
                    x86 = _persist_extracted_cuda_tools(extracted)
                with patch("cutracer.runner.platform.machine", return_value="aarch64"):
                    arm = _persist_extracted_cuda_tools(extracted)

                extracted["nvdisasm"].write_bytes(b"nvdisasmv2")
                with patch("cutracer.runner.platform.machine", return_value="x86_64"):
                    updated = _persist_extracted_cuda_tools(extracted)

            self.assertNotEqual(x86.bin_dir, arm.bin_dir)
            self.assertNotEqual(x86.bin_dir, updated.bin_dir)

    @patch("cutracer.runner.resources")
    def test_missing_bundled_tools_are_optional(self, mock_resources) -> None:
        package = mock_resources.files.return_value
        package.joinpath.return_value.is_file.return_value = False

        self.assertIsNone(_resolve_bundled_cuda_tools())
        mock_resources.as_file.assert_not_called()

    @patch("cutracer.runner._persist_extracted_cuda_tools")
    @patch("cutracer.runner.resources")
    def test_persistence_failure_is_not_swallowed(
        self, mock_resources, persist_tools
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            nvdisasm = Path(tmpdir) / "nvdisasm"
            cuobjdump = Path(tmpdir) / "cuobjdump"
            nvdisasm.touch()
            cuobjdump.touch()

            tool_refs = {
                "bin/nvdisasm": MagicMock(),
                "bin/cuobjdump": MagicMock(),
            }
            for ref in tool_refs.values():
                ref.is_file.return_value = True
            package = mock_resources.files.return_value
            package.joinpath.side_effect = tool_refs.__getitem__
            mock_resources.as_file.side_effect = [
                nullcontext(nvdisasm),
                nullcontext(cuobjdump),
            ]
            persist_tools.side_effect = PermissionError("read-only cache")

            with self.assertRaises(click.ClickException) as ctx:
                _resolve_bundled_cuda_tools()

        self.assertIn("Failed to prepare bundled CUDA tools", ctx.exception.message)
        self.assertIn("read-only cache", ctx.exception.message)


class WorkgroupTargetTest(unittest.TestCase):
    def test_the_default_platform_cannot_target_one_block(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".so") as so:
            config = InstrumentationConfig(
                cutracer_so=so.name, delay_ns=1000, delay_workgroup_id=3
            )
            with self.assertRaises(ValueError):
                _resolve_and_build_env(config, reject_inherited_injection=False)


class RunInstrumentedTargetTest(unittest.TestCase):
    def test_exact_kernel_selector_is_explicit_and_not_csv(self) -> None:
        inherited = {
            "CUTRACER_EXACT_KERNEL_NAME": "stale-kernel",
            "CUTRACER_EXACT_KERNEL_CHECKSUM": "stale-hash",
        }
        for name in (None, "bug(int*, int*)", "_Z3bugPiS_"):
            with self.subTest(name=name):
                calls = []

                def runner(command, *, captured=calls, **kwargs):
                    captured.append(kwargs["env"])
                    return MagicMock(returncode=0, stdout="", stderr="")

                with tempfile.NamedTemporaryFile(suffix=".so") as so:
                    run_instrumented_target(
                        ["./oracle"],
                        InstrumentationConfig(
                            cutracer_so=so.name,
                            kernel_filters="foo,bar",
                            exact_kernel_name=name,
                            exact_kernel_checksum=None if name is None else "hash",
                            base_env=inherited,
                        ),
                        runner=runner,
                    )

                env = calls[0]
                self.assertEqual(env["KERNEL_FILTERS"], "foo,bar")
                if name is None:
                    self.assertNotIn("CUTRACER_EXACT_KERNEL_NAME", env)
                    self.assertNotIn("CUTRACER_EXACT_KERNEL_CHECKSUM", env)
                else:
                    self.assertEqual(env["CUTRACER_EXACT_KERNEL_NAME"], name)
                    self.assertEqual(env["CUTRACER_EXACT_KERNEL_CHECKSUM"], "hash")

    def test_invalid_exact_selector_does_not_launch_target(self) -> None:
        runner = MagicMock()
        for name, checksum in (
            ("kernel", None),
            (None, "hash"),
            ("", "hash"),
            ("kernel", " "),
        ):
            with self.subTest(name=name, checksum=checksum):
                with tempfile.NamedTemporaryFile(suffix=".so") as so:
                    with self.assertRaisesRegex(ValueError, "exact kernel"):
                        run_instrumented_target(
                            ["./oracle"],
                            InstrumentationConfig(
                                cutracer_so=so.name,
                                exact_kernel_name=name,
                                exact_kernel_checksum=checksum,
                            ),
                            runner=runner,
                        )
        runner.assert_not_called()

    @patch("cutracer.runner.resolve_cutracer_so", return_value="/current/cutracer.so")
    def test_programmatic_runner_overrides_inherited_injection(self, resolve) -> None:
        calls = []

        def fake_runner(command, **kwargs):
            calls.append((command, kwargs))
            return MagicMock(returncode=0, stdout="", stderr="")

        run_instrumented_target(
            ["./oracle"],
            InstrumentationConfig(
                instrument="random_delay",
                base_env={"CUDA_INJECTION64_PATH": "/feature/cutracer.so"},
            ),
            runner=fake_runner,
        )

        resolve.assert_called_once_with(None, reject_inherited_injection=False)
        self.assertEqual(
            calls[0][1]["env"]["CUDA_INJECTION64_PATH"], "/current/cutracer.so"
        )

    def test_programmatic_runner_uses_structured_argv_and_explicit_runtime(
        self,
    ) -> None:
        calls = []

        def fake_runner(command, **kwargs):
            calls.append((command, kwargs))
            return MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.NamedTemporaryFile(suffix=".so") as so:
            result = run_instrumented_target(
                ["python", "test.py"],
                InstrumentationConfig(
                    cutracer_so=so.name,
                    instrument="random_delay",
                    analysis="random_delay",
                    delay_load_path="/tmp/replay.json",
                    base_env={"KEEP": "yes"},
                    cwd="/tmp",
                    timeout=12,
                ),
                runner=fake_runner,
            )

        self.assertEqual(result.returncode, 0)
        command, kwargs = calls[0]
        self.assertEqual(command, ["python", "test.py"])
        self.assertFalse(kwargs["shell"])
        self.assertEqual(kwargs["cwd"], "/tmp")
        self.assertEqual(kwargs["timeout"], 12)
        self.assertEqual(kwargs["env"]["KEEP"], "yes")
        self.assertEqual(kwargs["env"]["CUTRACER_INSTRUMENT"], "random_delay")
        self.assertEqual(
            kwargs["env"]["CUTRACER_DELAY_LOAD_PATH"],
            str(Path("/tmp/replay.json").resolve()),
        )

    def test_shell_mode_requires_explicit_shell_for_operators(self) -> None:
        calls = []

        def fake_runner(command, **kwargs):
            calls.append((command, kwargs))
            return MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.NamedTemporaryFile(suffix=".so") as so:
            run_instrumented_target(
                ["sh", "-c", "producer | consumer"],
                InstrumentationConfig(cutracer_so=so.name, shell=True),
                runner=fake_runner,
            )

        command, kwargs = calls[0]
        self.assertEqual(command, "sh -c 'producer | consumer'")
        self.assertTrue(kwargs["shell"])


class WithRunDelaySeedTest(unittest.TestCase):
    """A delay-dump run gets one seed for all its processes."""

    def test_dump_run_without_a_seed_gets_one(self) -> None:
        seed = with_run_delay_seed(
            InstrumentationConfig(delay_dump_path="/tmp/dump.json", base_env={})
        ).delay_seed
        assert seed is not None
        self.assertTrue(0 <= seed < 2**64)

    def test_given_or_inherited_seed_and_non_dump_runs_are_unchanged(self) -> None:
        for config in (
            InstrumentationConfig(base_env={}),
            InstrumentationConfig(
                delay_dump_path="/tmp/dump.json", delay_seed=9, base_env={}
            ),
            InstrumentationConfig(
                delay_dump_path="/tmp/dump.json",
                base_env={"CUTRACER_DELAY_SEED": "5"},
            ),
        ):
            with self.subTest(config=config):
                self.assertEqual(with_run_delay_seed(config), config)

    def test_run_passes_the_pinned_seed_to_the_target(self) -> None:
        runner = MagicMock()
        with tempfile.NamedTemporaryFile(suffix=".so") as so:
            run_instrumented_target(
                ["app"],
                InstrumentationConfig(
                    cutracer_so=so.name,
                    instrument="random_delay",
                    analysis="random_delay",
                    delay_ns=1000,
                    delay_dump_path="/tmp/dump.json",
                    base_env={"PATH": "/usr/bin"},
                    use_bundled_cuda_tools=False,
                ),
                runner=runner,
            )
        self.assertIn("CUTRACER_DELAY_SEED", runner.call_args.kwargs["env"])


def _alive(pid: int) -> bool:
    """Whether `pid` is a live (not zombie) process."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            state = stat.read().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False
    return state != "Z"


def _gone_within(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while _alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


class RunProcessGroupTest(unittest.TestCase):
    def test_returns_output_and_exit_code(self) -> None:
        result = run_process_group(
            ["sh", "-c", "echo out; echo err >&2; exit 3"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.stdout, "out\n")
        self.assertEqual(result.stderr, "err\n")

    def test_check_raises_on_failure(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            run_process_group(["sh", "-c", "exit 2"], check=True)

    def test_timeout_kills_every_process_of_the_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            with self.assertRaises(subprocess.TimeoutExpired):
                run_process_group(
                    ["sh", "-c", f"sleep 300 & echo $! > {pid_file}; wait"],
                    timeout=1,
                    capture_output=True,
                    text=True,
                    kill_grace_s=1,
                )
            with open(pid_file) as fh:
                worker = int(fh.read())
        self.assertTrue(_gone_within(worker, 10))

    def test_timeout_kills_a_worker_that_left_the_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            worker = (
                "import os, time\n"
                "os.setpgrp()\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(300)\n"
            )
            parent = (
                "import os, subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {worker!r}])\n"
                f"while not os.path.exists({pid_file!r}):\n"
                "    time.sleep(0.01)\n"
                "time.sleep(300)\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_process_group(
                    [sys.executable, "-c", parent],
                    timeout=1,
                    capture_output=True,
                    text=True,
                    kill_grace_s=1,
                )
            with open(pid_file) as fh:
                worker_pid = int(fh.read())
        self.assertTrue(_gone_within(worker_pid, 10))

    def test_timeout_kills_a_worker_behind_a_same_group_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            worker = (
                "import os, time\n"
                "os.setpgrp()\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(300)\n"
            )
            launcher = (
                "import os, subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {worker!r}])\n"
                f"while not os.path.exists({pid_file!r}):\n"
                "    time.sleep(0.01)\n"
                "time.sleep(300)\n"
            )
            parent = (
                "import subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {launcher!r}])\n"
                "time.sleep(300)\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_process_group(
                    [sys.executable, "-c", parent],
                    timeout=1,
                    capture_output=True,
                    text=True,
                    kill_grace_s=1,
                )
            with open(pid_file) as fh:
                worker_pid = int(fh.read())
        self.assertTrue(_gone_within(worker_pid, 10))

    def test_timeout_kills_a_double_forked_worker_in_the_same_session(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            worker = (
                "import os, time\n"
                "os.setpgrp()\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(300)\n"
            )
            # The intermediate child exits at once, so the worker is
            # reparented out of the target's process tree and leaves its
            # process group, but stays in the target's session.
            parent = (
                "import os, subprocess, sys, time\n"
                "if os.fork() == 0:\n"
                f"    subprocess.Popen([sys.executable, '-c', {worker!r}])\n"
                "    os._exit(0)\n"
                f"while not os.path.exists({pid_file!r}):\n"
                "    time.sleep(0.01)\n"
                "time.sleep(300)\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_process_group(
                    [sys.executable, "-c", parent],
                    timeout=1,
                    capture_output=True,
                    text=True,
                    kill_grace_s=1,
                )
            with open(pid_file) as fh:
                worker_pid = int(fh.read())
        self.assertTrue(_gone_within(worker_pid, 10))

    def test_timeout_preserves_binary_output_when_the_drain_times_out(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            worker = (
                "import os, time\n"
                "os.setsid()\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(300)\n"
            )
            # The intermediate child exits at once, so the worker holds the
            # captured stdout pipe from outside the target's process tree,
            # process group, and session.
            parent = (
                "import os, subprocess, sys, time\n"
                "if os.fork() == 0:\n"
                f"    subprocess.Popen([sys.executable, '-c', {worker!r}])\n"
                "    os._exit(0)\n"
                f"while not os.path.exists({pid_file!r}):\n"
                "    time.sleep(0.01)\n"
                "os.write(1, b'\\xff\\xfeout\\n')\n"
                "time.sleep(300)\n"
            )
            worker_pid = None
            try:
                with self.assertRaises(subprocess.TimeoutExpired) as raised:
                    run_process_group(
                        [sys.executable, "-c", parent],
                        timeout=1,
                        capture_output=True,
                        text=False,
                        kill_grace_s=1,
                    )
                self.assertEqual(raised.exception.output, b"\xff\xfeout\n")
                self.assertIsInstance(raised.exception.stderr, bytes)
                with open(pid_file) as fh:
                    worker_pid = int(fh.read())
            finally:
                if worker_pid is not None:
                    try:
                        os.kill(worker_pid, 9)
                    except ProcessLookupError:
                        pass

    def test_timeout_returns_when_an_escaped_worker_holds_the_output_pipe(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            worker = (
                "import os, time\n"
                "os.setsid()\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(300)\n"
            )
            # The intermediate child exits at once, so the worker is
            # reparented out of the target's process tree, group, and session
            # while still holding the captured stdout pipe.
            parent = (
                "import os, subprocess, sys, time\n"
                "if os.fork() == 0:\n"
                f"    subprocess.Popen([sys.executable, '-c', {worker!r}])\n"
                "    os._exit(0)\n"
                f"while not os.path.exists({pid_file!r}):\n"
                "    time.sleep(0.01)\n"
                "time.sleep(300)\n"
            )
            worker_pid = None
            started = time.monotonic()
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_process_group(
                        [sys.executable, "-c", parent],
                        timeout=1,
                        capture_output=True,
                        text=True,
                        kill_grace_s=1,
                    )
                self.assertLess(time.monotonic() - started, 30)
                with open(pid_file) as fh:
                    worker_pid = int(fh.read())
            finally:
                if worker_pid is not None:
                    try:
                        os.kill(worker_pid, 9)
                    except ProcessLookupError:
                        pass

    def test_processes_left_after_the_target_exits_are_killed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = os.path.join(tmp, "worker.pid")
            result = run_process_group(
                ["sh", "-c", f"sleep 300 >/dev/null 2>&1 & echo $! > {pid_file}"],
                timeout=30,
            )
            with open(pid_file) as fh:
                worker = int(fh.read())
        self.assertEqual(result.returncode, 0)
        self.assertTrue(_gone_within(worker, 10))
