# Copyright (c) Meta Platforms, Inc. and affiliates.

"""E2E: a first launch issued into a CUDA graph capture, and graph node traces.

`graph_capture_workload.py` makes the context's first kernel launch inside a
global-mode stream capture, then replays the graph twice. CUTracer sets up its
per-context state at that launch, so the setup must not fail or break the
capture. Each replay's kernel node is traced, and its trace is complete: the
node completes with the `cuGraphLaunch` that ran it.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pkg_resources
from cutracer.runner import _build_cutracer_env, resolve_cutracer_so


class TestGraphCaptureE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.pop("CUDA_INJECTION64_PATH", None)
        cls.cutracer_so = resolve_cutracer_so()
        cls.work_dir = tempfile.mkdtemp(prefix="cutracer_graph_")
        cls.script_path = os.path.join(cls.work_dir, "graph_capture_workload.py")
        Path(cls.script_path).write_text(
            pkg_resources.resource_string(
                "launch_test_resources", "graph_capture_workload.py"
            ).decode()
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.work_dir, ignore_errors=True)

    def _run(self, output_dir: str, instrument: str | None) -> str:
        env = _build_cutracer_env(
            cutracer_so=self.cutracer_so,
            instrument=instrument,
            analysis=None,
            kernel_filters="FillFunctor" if instrument else None,
            instr_categories=None,
            trace_format="2",
            output_dir=output_dir,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
        )
        result = subprocess.run(
            [sys.executable, self.script_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output[-4000:])
        self.assertIn("DONE", output)
        return output

    def test_launch_logger_survives_a_first_launch_inside_the_capture(self) -> None:
        self._run(tempfile.mkdtemp(dir=self.work_dir), instrument=None)

    def test_graph_node_traces_complete_with_their_graph_launch(self) -> None:
        trace_dir = tempfile.mkdtemp(dir=self.work_dir)
        output = self._run(trace_dir, instrument="opcode_only")
        traces = sorted(Path(trace_dir).glob("*FillFunctor*.ndjson"))
        # The capture launches nothing; each of the two replays runs the node.
        self.assertEqual(len(traces), 2, output[-4000:])
        for trace in traces:
            lines = trace.read_text().splitlines()
            header, footer = json.loads(lines[0]), json.loads(lines[-1])
            with self.subTest(trace=trace.name):
                self.assertEqual(header["capture_config"]["launch_kind"], "graph")
                self.assertEqual(footer["type"], "capture_completion")
                self.assertEqual(footer["errors"], [])
                self.assertEqual(footer["status"], "complete")
                self.assertEqual(footer["trace_records_written"], len(lines) - 2)
