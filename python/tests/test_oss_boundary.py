# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Public modules that reach internal analyzers keep working without them."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import click
from cutracer.analyze import common as analyze_common
from cutracer.debugger import (
    analyze_cuda_samples,
    CudaKernelSample,
    CudaWarpIdentity,
    CudaWarpSample,
    HangVerdict,
)
from cutracer.runner import resolve_cutracer_so
from cutracer.service import trace_analysis
from cutracer.service.catalog import (
    CatalogAdapter,
    WorkloadCatalog,
    WorkloadCatalogEntry,
)
from cutracer.service.catalog_adapters import (
    default_tritonbench_launcher,
    expand_workload_catalog,
    TritonbenchCatalogAdapter,
)
from cutracer.service.contracts import ExecutionStatus


def _warp_sample() -> CudaWarpSample:
    return CudaWarpSample(
        identity=CudaWarpIdentity(
            kernel_name="hang_kernel()",
            device=0,
            sm=0,
            cta=(0, 0, 0),
            warp_id=0,
        ),
        sample_index=0,
        pc="0x100",
        sass="BAR.SYNC.DEFER_BLOCKING 0x0",
    )


class CudaHangAnalysisTest(unittest.TestCase):
    def test_samples_without_warps_need_no_deadlock_analyzer(self) -> None:
        with mock.patch(
            "cutracer.debugger.cuda_hang_analysis._deadlock_backend"
        ) as backend:
            result = analyze_cuda_samples([CudaKernelSample(0, "hang_kernel()")])

        backend.assert_not_called()
        self.assertEqual(HangVerdict.NO_ACTIVE_KERNEL, result.verdict)

    def test_warps_without_the_deadlock_analyzer_raise_a_clear_error(self) -> None:
        sample = CudaKernelSample(0, "hang_kernel()", [_warp_sample()])

        with mock.patch.dict(sys.modules, {"cutracer.analyze.fb.deadlock": None}):
            with self.assertRaisesRegex(RuntimeError, "deadlock analyzer"):
                analyze_cuda_samples([sample])


class AnalysisContextTest(unittest.TestCase):
    def test_a_cubin_path_without_internal_source_mapping(self) -> None:
        metadata = {
            "type": "kernel_metadata",
            "unmangled_name": "test_kernel",
            "grid": [1, 1, 1],
            "block": [128, 1, 1],
            "cubin_path": "kernel.cubin",
        }
        record = {"type": "reg_trace", "cta": [0, 0, 0], "warp": 0, "pc": "0x100"}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.ndjson"
            trace.write_text(f"{json.dumps(metadata)}\n{json.dumps(record)}\n")
            with (
                mock.patch.object(analyze_common, "is_fbcode", return_value=False),
                mock.patch.dict(
                    sys.modules, {"cutracer.analyze.fb.source_mapping": None}
                ),
            ):
                context = analyze_common.build_analysis_context(
                    trace, include_sass=True
                )

        kernel_config = context.kernel_config
        if kernel_config is None:
            self.fail("the trace's kernel metadata gave no kernel config")
        self.assertEqual("kernel.cubin", kernel_config.cubin_path)
        self.assertEqual(1, len(context.trace_records))
        self.assertEqual({}, context.pc_mappings)
        self.assertIsNone(context.sass_text)


class CutracerSoHintTest(unittest.TestCase):
    def test_without_the_internal_help_only_the_public_options_are_listed(
        self,
    ) -> None:
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with (
                    mock.patch("cutracer.runner.resources") as package_resources,
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch.dict(
                        sys.modules, {"cutracer.fb": None, "cutracer.fb.help": None}
                    ),
                ):
                    package_resources.files.side_effect = ModuleNotFoundError()
                    with self.assertRaises(click.ClickException) as raised:
                        resolve_cutracer_so()
            finally:
                os.chdir(original_cwd)

        hint = raised.exception.message
        self.assertIn("--cutracer-so", hint)
        self.assertIn("CUTracer project root", hint)
        self.assertNotIn("(Internal)", hint)
        self.assertNotIn("bundled automatically", hint)


class TraceAnalysisTest(unittest.TestCase):
    def test_the_default_analyzer_reports_that_it_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.ndjson"
            trace.write_text("{}\n")
            with mock.patch.object(trace_analysis, "is_fbcode", return_value=False):
                evidence = trace_analysis.run_trace_analysis(
                    str(trace), arch="sm_90a", out_dir=directory
                )

        self.assertEqual(ExecutionStatus.INFRA_ERROR, evidence.execution_status)
        error = evidence.error
        if error is None:
            self.fail("the evidence carries no error")
        self.assertIn("pass an analyzer to run_trace_analysis", error)


class TritonbenchLauncherTest(unittest.TestCase):
    def test_without_the_internal_launcher_runs_tritonbench_run_py(self) -> None:
        with mock.patch("importlib.util.find_spec", return_value=None):
            launcher = default_tritonbench_launcher()
        entry = WorkloadCatalogEntry(
            entry_id="tritonbench-gemm",
            adapter=CatalogAdapter.TRITONBENCH,
            selectors=("gemm",),
            architectures=("sm_90a",),
            source_revision="source-1",
            scope_id="nightly",
            cwd="tritonbench",
        )

        (target,) = expand_workload_catalog(
            WorkloadCatalog("r1", (entry,)),
            adapters={CatalogAdapter.TRITONBENCH: TritonbenchCatalogAdapter(launcher)},
        )

        self.assertEqual(
            [
                "python",
                "run.py",
                "--op",
                "gemm",
                "--metrics",
                "accuracy",
                "--num-inputs",
                "1",
                "--test-only",
                "--isolate",
            ],
            target.unit.argv,
        )
