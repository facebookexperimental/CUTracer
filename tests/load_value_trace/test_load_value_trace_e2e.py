# Copyright (c) Meta Platforms, Inc. and affiliates.

"""E2E: load_value_trace records what strong loads and atomics returned.

``load_value_probe`` runs one warp through every strong-load and
value-returning-atomic form the mode records (relaxed, acquire and volatile
global loads, a generic load, a 64-bit load, atomic add, exchange and
compare-and-swap, a shared-memory atomic, a predicated load) plus a weak load
and a reduction it must not record, and prints what each lane read. The test
captures the probe with ``reg_trace,mem_addr_trace,load_value_trace`` and
checks, per recorded instruction, that each lane's recorded value is the value
the instruction returned in that lane, that each record follows its
instruction's ``reg_trace`` record, and that nothing else is recorded.

Set ``LOAD_VALUE_PROBE`` to the probe binary.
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

# The probe's slots each recorded instruction must reproduce exactly; slot 10
# is the predicated load (lanes 0-15), slot 11 the weak load (not recorded).
RECORDED_SLOTS = (0, 1, 2, 3, 6, 7, 8, 9, 10)
PREDICATED_SLOT = 10
PREDICATED_LANES = 0xFFFF


def _lanes(mask: int) -> list[int]:
    return [lane for lane in range(32) if mask >> lane & 1]


def _opcode(sass: str) -> str:
    """The opcode with its modifiers (``LDG.E.STRONG.GPU``), without a guard."""
    tokens = sass.split()
    if tokens and tokens[0].startswith("@"):
        tokens = tokens[1:]
    return tokens[0] if tokens else ""


class LoadValueTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.pop("CUDA_INJECTION64_PATH", None)
        cls.cutracer_so = resolve_cutracer_so()
        cls.probe = os.environ["LOAD_VALUE_PROBE"]
        cls.root = Path(tempfile.mkdtemp(prefix="cutracer_load_value_"))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def capture(
        self, instrument: str
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[int]]]:
        output = self.root / f"{self._testMethodName}-{instrument.replace(',', '-')}"
        output.mkdir()
        env = _build_cutracer_env(
            cutracer_so=self.cutracer_so,
            instrument=instrument,
            analysis=None,
            kernel_filters="load_value_probe",
            instr_categories=None,
            trace_format="2",
            output_dir=str(output),
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            dump_cubin=False,
        )
        result = subprocess.run(
            [self.probe], env=env, capture_output=True, text=True, timeout=600
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(result.stdout.strip().splitlines()[-1])["rows"]
        (trace,) = [
            path
            for path in output.glob("*.ndjson")
            if not path.name.startswith("cutracer_")
        ]
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        return records[0], records[1:], rows

    def test_graph_replays_keep_addresses_and_observed_values_together(self) -> None:
        output = self.root / "graph"
        output.mkdir()
        env = _build_cutracer_env(
            cutracer_so=self.cutracer_so,
            instrument="reg_trace,mem_addr_trace,load_value_trace",
            analysis=None,
            kernel_filters="graph_load_value_probe",
            instr_categories=None,
            trace_format="2",
            output_dir=str(output),
            verbose=None,
            zstd_level=None,
            delay_ns=None,
            dump_cubin=False,
        )
        result = subprocess.run(
            [self.probe, "graph"], env=env, capture_output=True, text=True, timeout=600
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        observed = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith('{"replay":')
        ]
        self.assertEqual([r["replay"] for r in observed], [0, 1])
        self.assertNotEqual(observed[0]["values"], observed[1]["values"])
        traces = [
            [json.loads(line) for line in trace.read_text().splitlines()]
            for trace in output.glob("*graph_load_value_probe*.ndjson")
        ]
        self.assertEqual(len(traces), 2, result.stderr[-2000:])
        traces.sort(key=lambda rows: rows[0]["capture_config"]["grid_launch_id"])
        launches = set()
        for replay, records in zip(observed, traces, strict=True):
            header, *body, footer = records
            config = header["capture_config"]
            launch = config["grid_launch_id"]
            self.assertNotIn(launch, launches)
            launches.add(launch)
            self.assertEqual(config["launch_kind"], "graph")
            self.assertEqual(footer["type"], "capture_completion")
            self.assertEqual(footer["status"], "complete")
            self.assertEqual(footer["dropped_records"], 0)
            self.assertEqual(footer["trace_records_written"], len(body))
            self.assertEqual({r["grid_launch_id"] for r in records[1:]}, {launch})
            (value,) = [r for r in body if r["type"] == "load_value_trace"]
            (address,) = [
                r
                for r in body
                if r["type"] == "mem_addr_trace"
                and r["opcode_id"] == value["opcode_id"]
            ]
            self.assertEqual(address["pc"], value["pc"])
            self.assertEqual(address["active_mask"], value["active_mask"])
            self.assertEqual(int(value["active_mask"], 16), 0xFFFFFFFF)
            self.assertEqual([lane[0] for lane in value["values"]], replay["values"])
            print(
                json.dumps(
                    {
                        "launch": launch,
                        "replay": replay["replay"],
                        "records": len(body),
                        "observed": replay["values"],
                    }
                )
            )

    def test_recorded_values_are_what_the_instructions_returned(self) -> None:
        metadata, records, rows = self.capture(
            "reg_trace,mem_addr_trace,load_value_trace"
        )
        sass = {int(k): v["sass"] for k, v in metadata["instructions"].items()}
        selected = set(metadata["capture_config"]["load_value_opcodes"])
        self.assertEqual(metadata["instrument_ipoints"]["load_value_trace"], "AFTER")
        mnemonics = {_opcode(sass[op]).split(".")[0] for op in selected}
        self.assertLessEqual(mnemonics, {"LD", "LDG", "ATOM", "ATOMG", "ATOMS"})
        for op, text in sass.items():
            modifiers = _opcode(text).split(".")
            if modifiers[0] in ("LD", "LDG") and "STRONG" not in modifiers:
                self.assertNotIn(op, selected, text)
            if modifiers[0] in ("RED", "REDG", "ST", "STG", "STS"):
                self.assertNotIn(op, selected, text)

        # Each value record follows a reg_trace record of the same instruction
        # and lanes in its warp.
        last: dict[tuple[Any, ...], dict[str, Any]] = {}
        values: list[dict[str, Any]] = []
        for record in records:
            if record.get("type") == "reg_trace":
                last[(tuple(record["cta"]), record["warp"])] = record
            elif record.get("type") == "load_value_trace":
                before = last.get((tuple(record["cta"]), record["warp"]))
                self.assertIsNotNone(before, record)
                assert before is not None
                self.assertEqual(before["opcode_id"], record["opcode_id"])
                self.assertEqual(before["active_mask"], record["active_mask"])
                self.assertIn(record["opcode_id"], selected)
                self.assertEqual(record["ipoint"], "A")
                values.append(record)

        # Every recorded instruction's lanes reproduce one probe slot exactly.
        matched = set()
        for record in values:
            mask = int(record["active_mask"], 16)
            lanes = _lanes(mask)
            words = [record["values"][lane] for lane in lanes]
            self.assertEqual(len(record["values"]), 32)
            inactive = _lanes(~mask)
            self.assertEqual(
                [record["values"][lane] for lane in inactive],
                [[0] * len(words[0])] * len(inactive),
                hex(mask),
            )
            if len(words[0]) == 2:
                got = [(w[0], w[1]) for w in words]
                self.assertEqual(
                    got, [(rows[lane][4], rows[lane][5]) for lane in lanes]
                )
                matched.add(4)
                continue
            got = [w[0] for w in words]
            slots = [
                s for s in RECORDED_SLOTS if got == [rows[lane][s] for lane in lanes]
            ]
            if (
                not slots
                and len(lanes) == 1
                and ".ADD" in _opcode(sass[record["opcode_id"]])
            ):
                # A warp-aggregated addition: one leader lane adds for the
                # warp and receives the old value the first lane's slot holds.
                slots = [s for s in (6, 9) if got[0] == min(row[s] for row in rows)]
            self.assertEqual(len(slots), 1, (sass[record["opcode_id"]], got))
            if slots[0] == PREDICATED_SLOT:
                self.assertEqual(mask, PREDICATED_LANES)
            matched.add(slots[0])
        self.assertEqual(matched, {*RECORDED_SLOTS, 4})
        # The weak load's values appear in no record.
        weak = [rows[lane][11] for lane in range(32)]
        for record in values:
            self.assertNotEqual([w[0] for w in record["values"]], weak)
        # Atomic add returns each old value once.
        olds = sorted(row[6] for row in rows)
        self.assertEqual(olds, list(range(olds[0], olds[0] + 32)))

    def test_full_value_trace_agrees_on_global_memory(self) -> None:
        """mem_value_trace records the same returned values for the global
        and generic instructions both modes record. (For shared memory it
        reads the bytes again instead of the destination register, which can
        differ from what the instruction returned.)"""
        metadata, targeted, _ = self.capture(
            "reg_trace,mem_addr_trace,load_value_trace"
        )
        _, full, _ = self.capture("reg_trace,mem_value_trace")
        shared = {
            int(op)
            for op, entry in metadata["instructions"].items()
            if _opcode(entry["sass"]).split(".")[0] in ("ATOMS", "LDS")
        }

        def by_instruction(
            records: list[dict[str, Any]], kind: str
        ) -> dict[tuple[int, str], list[list[int]]]:
            found = {}
            for record in records:
                if record.get("type") == kind and record.get("ipoint") == "A":
                    lanes = _lanes(int(record["active_mask"], 16))
                    key = (record["opcode_id"], record["active_mask"])
                    found[key] = [record["values"][lane][:2] for lane in lanes]
            return found

        loads = by_instruction(targeted, "load_value_trace")
        values = by_instruction(full, "mem_value_trace")
        self.assertTrue(loads)
        for key, got in loads.items():
            if key[0] not in shared:
                self.assertIn(key, values)
                width = len(got[0])
                self.assertEqual(got, [v[:width] for v in values[key]], key)
