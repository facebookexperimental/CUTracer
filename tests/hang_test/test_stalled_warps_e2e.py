# Copyright (c) Meta Platforms, Inc. and affiliates.

"""E2E: the online deadlock check ends `stalled_warps` and reports its warps.

In `stalled_warps`, warp 0 of CTA 0 spins on an mbarrier that never completes,
warps 1-3 wait at a named barrier only they reach, and CTA 1 exits (see
stalled_warps.cu). Needs sm_90+.
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from cutracer.runner import _build_cutracer_env, resolve_cutracer_so

KERNEL_TIMEOUT_S = 60
OLD_GPU_EXIT_CODE = 77
DEADLOCK_MARKER = "Deadlock sustained for "


class StalledWarpsE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # An inherited CUDA_INJECTION64_PATH makes resolve_cutracer_so() fail.
        os.environ.pop("CUDA_INJECTION64_PATH", None)
        cls.cutracer_so = resolve_cutracer_so()
        cls.binary = os.environ["STALLED_WARPS"]

    def setUp(self) -> None:
        self.output_dir = tempfile.mkdtemp(prefix="cutracer_stalled_warps_")
        self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

    def _run(
        self,
        *binary_args: str,
        instr_categories: str | None = None,
        no_data_timeout_s: int = 15,
    ) -> tuple[str, dict[str, Any]]:
        """Run the binary under the deadlock check.

        Returns the output and the last warp status snapshot.
        """
        env = _build_cutracer_env(
            cutracer_so=self.cutracer_so,
            instrument="reg_trace",
            analysis="deadlock_detection",
            kernel_filters="stalled_warps_kernel",
            instr_categories=instr_categories,
            trace_format=None,
            output_dir=self.output_dir,
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            kernel_timeout_s=KERNEL_TIMEOUT_S,
            no_data_timeout_s=no_data_timeout_s,
        )
        result = subprocess.run(
            [self.binary, *binary_args],
            env=env,
            capture_output=True,
            text=True,
            timeout=KERNEL_TIMEOUT_S + 120,
        )
        if result.returncode == OLD_GPU_EXIT_CODE:
            self.skipTest(result.stdout.strip())
        output = result.stdout + result.stderr
        self.assertIn(DEADLOCK_MARKER, output)
        status_files = list(Path(self.output_dir).glob("*_warp_status_summary.ndjson"))
        self.assertEqual(len(status_files), 1, status_files)
        last_snapshot = status_files[0].read_text().splitlines()[-1]
        return output, json.loads(last_snapshot)

    @staticmethod
    def _statuses(snapshot: dict[str, Any]) -> dict[int, str]:
        return {warp["warp_id"]: warp["status"] for warp in snapshot["active_warps"]}

    def test_reports_the_barrier_each_waiting_warp_is_at(self) -> None:
        _, snapshot = self._run()

        self.assertEqual(
            self._statuses(snapshot),
            {0: "LOOPING", 1: "BARRIER", 2: "BARRIER", 3: "BARRIER"},
        )
        # Each waiting warp has sent only a few records, fewer than the
        # detector's instruction history holds.
        last_instructions = {
            warp["last_instruction"]["mnemonic"]
            for warp in snapshot["active_warps"]
            if warp["status"] == "BARRIER"
        }
        self.assertEqual(len(last_instructions), 1, last_instructions)
        self.assertIn("BAR.SYNC", last_instructions.pop())

    def test_category_filter_keeps_the_exits(self) -> None:
        # The last synchronization CTA 1's warps execute is a non-blocking poll.
        _, snapshot = self._run(instr_categories="sync")

        self.assertEqual(
            self._statuses(snapshot),
            {0: "LOOPING", 1: "BARRIER", 2: "BARRIER", 3: "BARRIER"},
        )
        self.assertEqual(snapshot["warp_statistics"]["summary"]["finished_warps"], 4)

    def test_warp_that_stops_sending_records_is_silent(self) -> None:
        # Warp 1 spins on plain loads, which the sync filter leaves untraced,
        # while warp 0 keeps sending records.
        output, snapshot = self._run(
            "--spin", instr_categories="sync", no_data_timeout_s=5
        )

        self.assertEqual(
            self._statuses(snapshot),
            {0: "LOOPING", 1: "SILENT", 2: "BARRIER", 3: "BARRIER"},
        )
        self.assertIn("(looping=1, barrier=2, silent=1)", output)
        self.assertRegex(output, r"silent=1, progressing=0\) for \d+ ms\.")
