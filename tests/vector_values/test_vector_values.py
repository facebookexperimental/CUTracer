# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Check every active lane of the vector copy and zero stores in vector_values.cu."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from cutracer.runner import build_cutracer_env, resolve_cutracer_so


def _capture(output: Path) -> list[dict[str, Any]]:
    env = build_cutracer_env(
        cutracer_so=resolve_cutracer_so(os.environ.get("VECTOR_VALUES_SO")),
        instrument="mem_value_trace",
        analysis=None,
        kernel_filters="vector_values",
        instr_categories=None,
        trace_format="2",
        output_dir=str(output),
        verbose=None,
        zstd_level=None,
        delay_ns=None,
        cpu_callstack="0",
    )
    subprocess.run(
        [os.environ["VECTOR_VALUES_PROBE"]], env=env, check=True, timeout=120
    )
    (trace,) = output.glob("kernel_*.ndjson")
    with trace.open() as src:
        return [json.loads(line) for line in src]


class VectorValuesTest(unittest.TestCase):
    def _check_event(
        self, event: dict[str, Any], ins: dict[str, Any]
    ) -> tuple[int, str, int]:
        self.assertEqual(event["type"], "mem_value_trace")
        self.assertEqual(event["ipoint"], "A")
        sass = ins["sass"]
        tokens = sass.split()
        op = tokens[int(tokens[0].startswith("@"))].split(".")
        size = event["access_size"]
        self.assertEqual(size, ins["mem"]["size"], sass)
        self.assertIn(str(size * 8), op, sass)
        self.assertEqual(op[0], "LDG" if event["is_load"] else "STG")
        data = sass.rpartition("]")[2].strip(" ,;").split(",")
        zero = all(operand.strip() == "RZ" for operand in data)
        kind = "load" if event["is_load"] else "zero" if zero else "copy"
        warp = event["warp"]
        mask = int(event["active_mask"], 16)
        self.assertEqual(mask, (0xFFFFFFFF, 0xA5298045)[warp])
        self.assertEqual(len(event["values"]), 32)
        for lane, values in enumerate(event["values"]):
            if mask & (1 << lane):
                first = 0x81204010 + (32 * warp + lane) * 8
                words = size // 4
                want = [0] * words if zero else list(range(first, first + words))
                self.assertEqual(values, want, f"{sass} warp {warp} lane {lane}")
        return warp, kind, size

    def test_vector_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta, *events, end = _capture(Path(tmp))
        self.assertEqual(end["type"], "capture_completion")
        self.assertEqual(end["status"], "complete")
        self.assertTrue(end["kernel_completed"] and end["channel_drained"])
        self.assertEqual(end["trace_records_written"], len(events))
        self.assertEqual(end["dropped_records"], 0)
        self.assertFalse(end["errors"])
        self.assertEqual(meta["capture_config"]["instrumentation_errors"], 0)
        width = 32 if meta["sm_family"] >= 100 else 16
        expected = set()
        for warp in range(2):
            expected.add((warp, "load", width))
            expected.add((warp, "copy", width))
            expected.add((warp, "zero", 8))
            expected.add((warp, "zero", 16))
            if width == 32:
                expected.add((warp, "zero", 32))
        actual = [
            self._check_event(event, meta["instructions"][str(event["opcode_id"])])
            for event in events
        ]
        self.assertCountEqual(actual, expected)
