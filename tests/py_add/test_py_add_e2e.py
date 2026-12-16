# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
E2E test: CUTracer trace format validation with PT2 compiled kernel.

Uses a @torch.compile kernel (test_add.py) to verify that CUTracer correctly
instruments and traces GPU kernels across all three trace formats:
  - Mode 0: Text (.log)
  - Mode 1: NDJSON + Zstd (.ndjson.zst)
  - Mode 2: NDJSON (.ndjson)

Also validates kernel filter functionality and cross-format consistency.

This is the Buck equivalent of the GitHub CI tests:
  - test_py_add_with_kernel_filters (from .ci/run_tests.sh)
  - test_trace_formats (from .ci/run_tests.sh)

Equivalent CLI usage::

    cutracer trace \\
        -i reg_trace,mem_addr_trace -k triton_poi_fused --trace-format 0 \\
        -- python test_add.py

Output Layout
-------------
Each ``_run_py_add()`` call writes its trace files to a freshly-allocated
isolated subdirectory under ``<trace_dir>/<test_method>/``. Concretely::

    <trace_dir>/                                # cutracer_py_add_<rand>
    ├── test_kernel_filter_reg_trace/
    │   └── run_001_fmt0/
    │       └── kernel_*.log
    ├── test_trace_format_mode0_text/
    │   └── run_001_fmt0/
    │       └── kernel_*triton_poi_fused*.log
    ├── test_trace_format_mode1_ndjson_zstd/
    │   └── run_001_fmt1/
    │       └── kernel_*triton_poi_fused*.ndjson.zst
    ├── test_trace_format_mode2_ndjson/
    │   └── run_001_fmt2/
    │       └── kernel_*triton_poi_fused*.ndjson
    └── test_cross_format_consistency/
        ├── run_001_mode0/
        │   └── kernel_*triton_poi_fused*.log
        └── run_002_mode2/
            └── kernel_*triton_poi_fused*.ndjson

This layout means:
  - Tests don't pollute each other's output (each has its own subdir).
  - Multiple subprocess invocations within one test (cross-format) get
    independent inspectable directories — no inter-run cleaning, no
    backup-file gymnastics.
  - With TEST_KEEP_OUTPUT=1 the entire tree is preserved verbatim, so
    every produced file remains attributable to a specific (test, run)
    pair for post-mortem inspection.

Environment Variables
---------------------
TEST_KEEP_OUTPUT=1
    Skip the final rmtree in tearDownClass and print the preserved paths
    plus a cleanup command to stderr. Useful for debugging test failures
    or inspecting produced traces interactively.

    CAVEAT: under ``buck2 test`` with remote-execution, the sandbox
    container is wiped after the test ends regardless of this flag. To
    actually keep files around, run the test locally with::

        # Run all tests in this file
        TEST_KEEP_OUTPUT=1 buck2 run \\
            fbcode//triton/tools/CUTracer/tests/py_add:test_py_add_e2e

        # Run a single test by regex (fb's PAR runner uses -r, NOT -k)
        TEST_KEEP_OUTPUT=1 buck2 run \\
            fbcode//triton/tools/CUTracer/tests/py_add:test_py_add_e2e -- \\
            -r test_kernel_filter_reg_trace

        # Run a single test by fully-qualified dotted path
        TEST_KEEP_OUTPUT=1 buck2 run \\
            fbcode//triton/tools/CUTracer/tests/py_add:test_py_add_e2e -- \\
            triton.tools.CUTracer.tests.py_add.test_py_add_e2e.TestPyAddE2E.test_kernel_filter_reg_trace

        # List discovered tests (also useful to learn the dotted path)
        buck2 run \\
            fbcode//triton/tools/CUTracer/tests/py_add:test_py_add_e2e -- \\
            --list-tests

    Note: fb's ``python_unittest_remote_gpu`` PAR runner uses ``-r REGEX``
    for filtering (NOT ``-k`` like vanilla ``python -m unittest``). Bare
    ``TestPyAddE2E.<method>`` is interpreted as a module name and fails;
    use either the full ``triton.tools.CUTracer.tests.py_add.test_py_add_e2e.<...>``
    dotted path or the ``-r`` regex.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pkg_resources
import zstandard
from cutracer.runner import _build_cutracer_env, resolve_cutracer_so
from cutracer.validation.consistency import get_trace_statistics

KEEP_OUTPUT_ENV = "TEST_KEEP_OUTPUT"


class TestPyAddE2E(unittest.TestCase):
    """E2E: CUTracer tracing of a PT2 compiled kernel (py_add)."""

    @classmethod
    def setUpClass(cls):
        # Clear CUDA_INJECTION64_PATH if pre-set in the environment to avoid
        # conflict with resolve_cutracer_so() which rejects pre-set values.
        os.environ.pop("CUDA_INJECTION64_PATH", None)

        cls.cutracer_so = resolve_cutracer_so()
        cls.keep_output = bool(os.environ.get(KEEP_OUTPUT_ENV))

        # Extract the bundled test script to a temp file so the subprocess
        # can import it normally (resources can't be exec'd directly).
        script_content = pkg_resources.resource_string(
            "py_add_test_resources",
            "test_add.py",
        ).decode()
        tmp = tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False, prefix="py_add_"
        )
        tmp.write(script_content)
        tmp.flush()
        tmp.close()
        cls.script_path = tmp.name

        # Class-level temp roots. Per-test and per-run subdirectories are
        # allocated lazily by setUp() / _allocate_run_dir().
        cls.trace_dir = tempfile.mkdtemp(prefix="cutracer_py_add_")

        # Shared Triton/Inductor cache directory for all subprocesses.
        # This ensures torch.compile produces the same kernel binary across
        # multiple runs (Mode 0, Mode 1, Mode 2), which is required for
        # cross-format consistency checks.
        cls.triton_cache_dir = tempfile.mkdtemp(prefix="triton_cache_")

        if cls.keep_output:
            print(
                f"\n[{KEEP_OUTPUT_ENV}=1] Output will be preserved at:\n"
                f"  trace root:   {cls.trace_dir}\n"
                f"  triton cache: {cls.triton_cache_dir}\n"
                f"  test script:  {cls.script_path}\n",
                file=sys.stderr,
                flush=True,
            )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "keep_output", False):
            print(
                f"\n[{KEEP_OUTPUT_ENV}=1] Preserved (manual cleanup):\n"
                f"  rm -rf {cls.trace_dir} {cls.triton_cache_dir}\n"
                f"  rm -f {cls.script_path}\n",
                file=sys.stderr,
                flush=True,
            )
            return

        if hasattr(cls, "script_path") and os.path.exists(cls.script_path):
            os.unlink(cls.script_path)
        for path in (
            getattr(cls, "trace_dir", None),
            getattr(cls, "triton_cache_dir", None),
        ):
            if path and os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

    def setUp(self):
        # Per-test root for all run subdirectories. Test methods that call
        # _run_py_add() multiple times (e.g. cross-format) get independent
        # numbered subdirectories under here — no inter-run cleanup needed.
        self._test_root = Path(self.trace_dir) / self._testMethodName
        self._test_root.mkdir(parents=True, exist_ok=True)
        self._run_counter = 0

    def _allocate_run_dir(self, label: str = "") -> Path:
        """Allocate a fresh isolated output directory for one subprocess run.

        Each call returns a new ``run_<NNN>[_<label>]`` subdirectory under
        ``self._test_root``. Label is sanitized for filesystem safety.
        """
        self._run_counter += 1
        name = f"run_{self._run_counter:03d}"
        if label:
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in label)
            name = f"{name}_{safe}"
        run_dir = self._test_root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _run_py_add(
        self,
        trace_format=None,
        instrument="reg_trace",
        kernel_filter="triton_poi_fused",
        dump_cubin=False,
        extra_env=None,
        run_label: str = "",
        umask: int = -1,
    ):
        """Run test_add.py as a subprocess with CUTracer instrumentation.

        This mirrors the pattern used by cutracer trace CLI and the
        datarace_test E2E test: build environment via _build_cutracer_env,
        then subprocess.run the target script.

        Args:
            trace_format: Trace output format (0=text, 1=ndjson+zstd, 2=ndjson).
            instrument: Instrumentation mode(s), comma-separated.
            kernel_filter: Kernel name filter substring.
            dump_cubin: If True, set CUTRACER_DUMP_CUBIN=1.
            extra_env: Additional env vars to override (applied after
                _build_cutracer_env, so can override any CUTracer var).
            run_label: Optional label appended to the allocated run-dir name.
                Defaults to "fmt<N>" when trace_format is given.
            umask: File creation mask for the child process, or -1 to inherit.

        Returns:
            (CompletedProcess, output_dir) tuple. The freshly-allocated run
            directory is returned so callers can glob for produced files
            without depending on shared state.
        """
        if not run_label and trace_format is not None:
            run_label = f"fmt{trace_format}"
        run_dir = self._allocate_run_dir(label=run_label)

        env = _build_cutracer_env(
            cutracer_so=self.cutracer_so,
            instrument=instrument,
            analysis=None,
            kernel_filters=kernel_filter,
            instr_categories=None,
            trace_format=str(trace_format) if trace_format is not None else None,
            output_dir=str(run_dir),
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            dump_cubin=dump_cubin,
        )
        # Make Buck's bundled packages visible to the raw Python subprocess.
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        if extra_env:
            env.update(extra_env)
        # Pin Triton/Inductor cache so all subprocesses share the same
        # compiled kernels (deterministic CTA/warp config across runs).
        env["TRITON_CACHE_DIR"] = self.triton_cache_dir
        env["TORCHINDUCTOR_CACHE_DIR"] = self.triton_cache_dir

        result = subprocess.run(
            [sys.executable, self.script_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            umask=umask,
        )
        return result, run_dir

    # ------------------------------------------------------------------
    # Test: Kernel filter + reg_trace (mirrors test_py_add_with_kernel_filters)
    # ------------------------------------------------------------------

    def test_kernel_filter_reg_trace(self):
        """Kernel filter ensures only triton_poi_fused kernel is traced."""
        result, run_dir = self._run_py_add(trace_format=0, instrument="reg_trace")
        self.assertEqual(
            result.returncode,
            0,
            f"test_add.py failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        # Verify kernel log files were generated
        log_files = sorted(run_dir.glob("kernel_*.log"))
        self.assertGreater(
            len(log_files),
            0,
            f"No kernel log files generated in {run_dir}",
        )

        # All generated logs must match the kernel filter
        for f in log_files:
            self.assertIn(
                "triton_poi_fused",
                f.name,
                f"Kernel log does not match filter: {f.name}",
            )

        # Verify EXIT pattern exists in the log (proves tracing completed)
        log_content = log_files[0].read_text()
        exit_pattern = r"CTA \d+,\d+,\d+ - warp \d+ - .*EXIT"
        self.assertRegex(
            log_content,
            exit_pattern,
            f"EXIT pattern not found in {log_files[0].name}",
        )

    def _assert_mixed_trace(self, path: Path) -> None:
        stats = get_trace_statistics(path)
        counts = stats["message_types"]
        kinds = (
            ("reg_info", "mem_access")
            if stats["format"] == "text"
            else ("reg_trace", "mem_addr_trace")
        )
        for kind in kinds:
            self.assertGreater(
                counts.get(kind, 0), 0, f"Missing {kind} in {path}: {counts}"
            )

    # ------------------------------------------------------------------
    # Test: Mode 0 text format (mirrors test_trace_formats Mode 0)
    # ------------------------------------------------------------------

    def test_trace_format_mode0_text(self):
        """Mode 0 (text) generates a valid .log trace file."""
        result, run_dir = self._run_py_add(
            trace_format=0, instrument="reg_trace,mem_addr_trace"
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Mode 0 run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        log_files = sorted(run_dir.glob("kernel_*triton_poi_fused*.log"))
        self.assertGreater(len(log_files), 0, "No .log file generated for Mode 0")

        from cutracer.validation.text_validator import validate_text_trace

        metadata = validate_text_trace(log_files[0])
        self.assertTrue(
            metadata["valid"],
            f"Text validation failed: {metadata['errors']}",
        )
        self._assert_mixed_trace(log_files[0])

    # ------------------------------------------------------------------
    # Test: Mode 2 NDJSON format (mirrors test_trace_formats Mode 2)
    # ------------------------------------------------------------------

    def test_trace_format_mode2_ndjson(self):
        """Mode 2 (NDJSON) generates a valid .ndjson trace file."""
        result, run_dir = self._run_py_add(
            trace_format=2, instrument="reg_trace,mem_addr_trace"
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Mode 2 run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        ndjson_files = sorted(run_dir.glob("kernel_*triton_poi_fused*.ndjson"))
        self.assertGreater(len(ndjson_files), 0, "No .ndjson file generated for Mode 2")

        from cutracer.validation.json_validator import validate_json_trace

        metadata = validate_json_trace(ndjson_files[0])
        self.assertTrue(
            metadata["valid"],
            f"JSON validation failed: {metadata['errors']}",
        )
        self._assert_mixed_trace(ndjson_files[0])

    # ------------------------------------------------------------------
    # Test: Mode 1 NDJSON+Zstd format (mirrors test_trace_formats Mode 1)
    # ------------------------------------------------------------------

    def test_trace_format_mode1_ndjson_zstd(self):
        """Mode 1 (NDJSON+Zstd) generates a valid .ndjson.zst file."""
        result, run_dir = self._run_py_add(
            trace_format=1, instrument="reg_trace,mem_addr_trace"
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Mode 1 run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        zst_files = sorted(run_dir.glob("kernel_*triton_poi_fused*.ndjson.zst"))
        self.assertGreater(
            len(zst_files), 0, "No .ndjson.zst file generated for Mode 1"
        )

        # Verify decompression works and content is valid NDJSON.
        # CUTracer uses streaming zstd (multiple frames from periodic flush),
        # so we must use a streaming reader — decompress() only handles
        # a single frame and would silently return partial data.
        dctx = zstandard.ZstdDecompressor()
        chunks = []
        with open(zst_files[0], "rb") as f:
            with dctx.stream_reader(f) as reader:
                while True:
                    chunk = reader.read(1024 * 1024)
                    if not chunk:
                        break
                    chunks.append(chunk)
        decompressed = b"".join(chunks)
        lines = [
            line for line in decompressed.decode().strip().split("\n") if line.strip()
        ]
        self.assertGreater(len(lines), 0, "Decompressed file is empty")

        self._assert_mixed_trace(zst_files[0])

        # Each line must be valid JSON with a 'type' field
        for i, line in enumerate(lines[:20]):
            record = json.loads(line)
            self.assertIn(
                "type",
                record,
                f"Line {i} missing 'type' field: {line[:100]}",
            )

    # ------------------------------------------------------------------
    # Test: Cubin dump — explicit enable
    # ------------------------------------------------------------------

    def test_cubin_dump_enabled(self):
        """CUTRACER_DUMP_CUBIN=1 generates .cubin files in output dir."""
        result, run_dir = self._run_py_add(
            trace_format=0,
            instrument="reg_trace",
            dump_cubin=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        cubin_files = sorted(run_dir.glob("kernel_*.cubin"))
        self.assertGreater(
            len(cubin_files),
            0,
            f"No .cubin files generated in {run_dir}",
        )

        # Verify filename format: kernel_{hex_checksum}_{name}.cubin
        for f in cubin_files:
            self.assertRegex(
                f.name,
                r"^kernel_[0-9a-f]+_.+\.cubin$",
                f"Cubin filename does not match expected format: {f.name}",
            )

        # Verify cubin files are non-empty (actual binary content)
        for f in cubin_files:
            self.assertGreater(
                f.stat().st_size,
                0,
                f"Cubin file is empty: {f.name}",
            )

    def test_cubin_dump_respects_umask(self):
        """Published cubins preserve the caller's file creation mask."""
        for mask in (0o022, 0o002, 0o077):
            with self.subTest(umask=f"{mask:03o}"):
                result, run_dir = self._run_py_add(
                    trace_format=2,
                    dump_cubin=True,
                    run_label=f"umask_{mask:03o}",
                    umask=mask,
                )
                self.assertEqual(
                    result.returncode,
                    0,
                    f"Run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
                )
                cubins = sorted(run_dir.glob("kernel_*.cubin"))
                self.assertTrue(cubins, f"No cubins generated in {run_dir}")
                for path in cubins:
                    self.assertEqual(
                        stat.S_IMODE(path.stat().st_mode),
                        0o666 & ~mask,
                        f"Unexpected permissions for {path.name}",
                    )
                self.assertFalse(list(run_dir.glob(".cutracer-cubin-*")))

    # ------------------------------------------------------------------
    # Test: Cubin dump — explicit disable
    # ------------------------------------------------------------------

    def test_cubin_dump_disabled(self):
        """CUTRACER_DUMP_CUBIN=0 suppresses cubin file generation."""
        result, run_dir = self._run_py_add(
            trace_format=0,
            instrument="reg_trace",
            extra_env={"CUTRACER_DUMP_CUBIN": "0"},
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        cubin_files = sorted(run_dir.glob("kernel_*.cubin"))
        self.assertEqual(
            len(cubin_files),
            0,
            f"Cubin files should NOT be generated when CUTRACER_DUMP_CUBIN=0, "
            f"but found: {[f.name for f in cubin_files]}",
        )

    # ------------------------------------------------------------------
    # Test: Cubin dump — default behavior (auto-enabled with instrumentation)
    # ------------------------------------------------------------------

    def test_cubin_dump_default_with_instrumentation(self):
        """Cubin dump auto-enables when instrumentation is active (default)."""
        result, run_dir = self._run_py_add(
            trace_format=0,
            instrument="reg_trace",
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Run failed.\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}",
        )

        # Without explicit CUTRACER_DUMP_CUBIN, the C++ code defaults to
        # has_any_instrumentation_enabled(), which is true here.
        cubin_files = sorted(run_dir.glob("kernel_*.cubin"))
        self.assertGreater(
            len(cubin_files),
            0,
            f"Cubin files should be auto-generated when instrumentation is "
            f"enabled, but none found in {run_dir}",
        )

    # ------------------------------------------------------------------
    # Test: Cross-format consistency (mirrors test_trace_formats cross-validation)
    # ------------------------------------------------------------------

    def test_cross_format_consistency(self):
        """Mode 0 and Mode 2 produce consistent trace data.

        Runs a warmup subprocess first (without CUTracer) to populate the
        Triton compilation cache, ensuring both Mode 0 and Mode 2 runs
        use the exact same compiled kernel binary.

        Each CUTracer run goes to its own subdirectory, so the Mode 0
        text file naturally persists while Mode 2 runs — no backup
        tempfile dance needed.
        """
        # --- Warmup: populate Triton/Inductor cache without CUTracer ---
        # The first torch.compile call triggers Triton compilation + autotuner,
        # which launches benchmark kernels that CUTracer would also trace.
        # Running warmup without CUTracer populates the shared cache so that
        # subsequent Mode 0 and Mode 2 runs only execute the final kernel.
        warmup_env = os.environ.copy()
        warmup_env["TRITON_CACHE_DIR"] = self.triton_cache_dir
        warmup_env["TORCHINDUCTOR_CACHE_DIR"] = self.triton_cache_dir
        warmup = subprocess.run(
            [sys.executable, self.script_path],
            env=warmup_env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(
            warmup.returncode,
            0,
            f"Warmup failed.\nSTDOUT: {warmup.stdout}\nSTDERR: {warmup.stderr}",
        )

        # --- Run Mode 0 (text) — output isolated in its own subdir ---
        result_m0, mode0_dir = self._run_py_add(
            trace_format=0, instrument="reg_trace,mem_addr_trace", run_label="mode0"
        )
        self.assertEqual(
            result_m0.returncode,
            0,
            f"Mode 0 failed.\nSTDOUT: {result_m0.stdout}\nSTDERR: {result_m0.stderr}",
        )
        log_files = sorted(mode0_dir.glob("kernel_*triton_poi_fused*.log"))
        self.assertGreater(len(log_files), 0, "No .log file for cross-format test")

        # --- Run Mode 2 (NDJSON) — separate subdir, no backup needed ---
        result_m2, mode2_dir = self._run_py_add(
            trace_format=2, instrument="reg_trace,mem_addr_trace", run_label="mode2"
        )
        self.assertEqual(
            result_m2.returncode,
            0,
            f"Mode 2 failed.\nSTDOUT: {result_m2.stdout}\nSTDERR: {result_m2.stderr}",
        )
        ndjson_files = sorted(mode2_dir.glob("kernel_*triton_poi_fused*.ndjson"))
        self.assertGreater(
            len(ndjson_files), 0, "No .ndjson file for cross-format test"
        )

        # --- Cross-format comparison: both files persist in their own dirs ---
        from cutracer.validation.consistency import compare_trace_formats

        comparison = compare_trace_formats(log_files[0], ndjson_files[0])
        self.assertTrue(
            comparison["consistent"],
            f"Cross-format inconsistency detected:\n"
            f"  Text records: {comparison['text_records']}\n"
            f"  JSON records: {comparison['json_records']}\n"
            f"  Differences: {comparison['differences']}",
        )
        self._assert_mixed_trace(log_files[0])
        self._assert_mixed_trace(ndjson_files[0])
