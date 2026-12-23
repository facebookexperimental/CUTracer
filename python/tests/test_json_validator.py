# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Unit tests for JSON validator module.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

import zstandard as zstd
from cutracer.query.reader import TraceReader
from cutracer.validation.json_validator import (
    JsonValidationError,
    validate_json_schema,
    validate_json_syntax,
    validate_json_trace,
)
from tests.test_base import (
    BaseValidationTest,
    INVALID_SCHEMA_NDJSON,
    INVALID_SYNTAX_NDJSON,
    PLAN_CAPTURE_NDJSON,
    REG_TRACE_NDJSON,
    REG_TRACE_NDJSON_RECORD_COUNT,
    REG_TRACE_NDJSON_ZST,
    REG_TRACE_NDJSON_ZST_RECORD_COUNT,
)


def _capture_records(count: int) -> list[dict[str, Any]]:
    with REG_TRACE_NDJSON.open() as source:
        event = json.loads(source.readline())
    header = {
        "type": "kernel_metadata",
        "mangled_name": "kernel",
        "unmangled_name": "kernel",
        "kernel_checksum": "1",
        "func_addr": "0x0",
        "nregs": 1,
        "shmem_static": 0,
        "shmem_dynamic": 0,
        "grid": [1, 1, 1],
        "block": [32, 1, 1],
    }
    footer = {
        "type": "capture_completion",
        "version": 1,
        "grid_launch_id": event["grid_launch_id"],
        "status": "complete",
        "kernel_completed": True,
        "channel_drained": True,
        "trace_records_written": count,
        "dropped_records": 0,
        "errors": [],
    }
    return [header, *({**event, "trace_index": i} for i in range(count)), footer]


def _memory_value(size: int, *, load: bool = True) -> dict[str, Any]:
    return {
        "type": "mem_value_trace",
        "ctx": "0x1",
        "trace_index": 0,
        "timestamp": 1,
        "grid_launch_id": 0,
        "cta": [0, 0, 0],
        "warp": 0,
        "opcode_id": 7,
        "pc": "0x70",
        "ipoint": "A",
        "mem_space": 3,
        "is_load": load,
        "access_size": size,
        "active_mask": "0x80000001",
        "addrs": [lane * size for lane in range(32)],
        "values": [list(range((size + 3) // 4)) for _ in range(32)],
    }


class JsonValidatorTest(BaseValidationTest):
    """Core tests for JSON validator functions."""

    def test_memory_value_256_round_trip(self) -> None:
        for load, sass in (
            (True, "@!P0 LDG.E.ENL2.256 R8, R4, desc[UR4][R2.64] ;"),
            (False, "STG.E.ENL2.256 desc[UR4][R2.64], R4, R8 ;"),
        ):
            with self.subTest(sass=sass):
                header = _capture_records(0)[0]
                mem = {
                    "space": "GLOBAL",
                    "load": load,
                    "store": not load,
                    "size": 32,
                    "mrefs": 1,
                }
                header["instructions"] = {"7": {"sass": sass, "mem": mem}}
                row = _memory_value(32, load=load)
                row["values"][31][-1] = 0xFFFFFFFF
                path = self.create_temp_file(
                    "wide.ndjson", f"{json.dumps(header)}\n{json.dumps(row)}\n"
                )
                result = validate_json_trace(path)
                self.assertTrue(result["valid"], result["errors"])
                metadata, record = TraceReader(path).iter_records()
                self.assertEqual(metadata["instructions"]["7"]["mem"]["size"], 32)
                self.assertEqual(record["access_size"], 32)
                self.assertEqual(record["sass"], sass)
                self.assertEqual(record["values"], row["values"])

    def test_memory_value_word_count_and_range(self) -> None:
        for size, words in (
            (32, [0] * 4),
            (32, [0] * 7),
            (32, [0] * 9),
            (32, [0] * 7 + [1 << 32]),
            (16, [0] * 8),
            (24, [0] * 4),
        ):
            with self.subTest(size=size, words=words):
                row = _memory_value(size)
                row["values"][31] = words
                path = self.create_temp_file("bad.ndjson", json.dumps(row))
                with self.assertRaises(JsonValidationError):
                    validate_json_schema(path, "mem_value_trace")

    def test_memory_value_256_only_requires_active_lane_payloads(self) -> None:
        row = _memory_value(32)
        row["values"][1] = []
        path = self.create_temp_file("partial.ndjson", json.dumps(row))
        self.assertTrue(validate_json_schema(path, "mem_value_trace"))
        del row["active_mask"]
        path.write_text(json.dumps(row))
        with self.assertRaises(JsonValidationError):
            validate_json_schema(path, "mem_value_trace")

    def test_memory_value_legacy_widths(self) -> None:
        rows = [_memory_value(size) for size in range(1, 17)]
        for row in rows:
            del row["active_mask"]
        path = self.create_temp_file(
            "legacy.ndjson", "\n".join(json.dumps(row) for row in rows)
        )
        self.assertTrue(validate_json_schema(path, "mem_value_trace"))

    def test_rz_store_without_a_mask_keeps_legacy_unknown_lanes(self) -> None:
        row = _memory_value(16, load=False)
        row["sass"] = "STG.E.128 [R2.64], RZ ;"
        del row["active_mask"]
        path = self.create_temp_file("old.ndjson", json.dumps(row))
        self.assertTrue(validate_json_schema(path, "mem_value_trace"))

    def test_rz_store_checks_only_active_lanes_and_only_the_zero_group(self) -> None:
        for size, operands, low, high in (
            (8, "RZ", 0, 2),
            (16, "RZ", 0, 4),
            (32, "RZ, R24", 0, 4),
            (32, "R4, RZ", 4, 8),
            (32, "RZ, RZ", 0, 8),
        ):
            with self.subTest(size=size, operands=operands):
                row = _memory_value(size, load=False)
                header = _capture_records(0)[0]
                header["instructions"] = {
                    "7": {
                        "sass": f"@!P0 STG.E.{8 * size} desc[UR4][R2.64], {operands} ;"
                    }
                }
                # Inactive lane values are deliberately left nonzero.
                for lane in (0, 31):
                    row["values"][lane][low:high] = [0] * (high - low)
                path = self.create_temp_file(
                    "zero.ndjson", f"{json.dumps(header)}\n{json.dumps(row)}\n"
                )
                self.assertTrue(validate_json_schema(path, allow_mixed_types=True))
                row["values"][31][high - 1] = 1
                path.write_text(f"{json.dumps(header)}\n{json.dumps(row)}\n")
                with self.assertRaisesRegex(JsonValidationError, "values.31: .*RZ"):
                    validate_json_schema(path, allow_mixed_types=True)

        row = _memory_value(16, load=False)
        row["sass"] = "STG.E.128 [RZ.64], R8 ;"
        path = self.create_temp_file("address.ndjson", json.dumps(row))
        self.assertTrue(validate_json_schema(path, "mem_value_trace"))
        row["sass"] = "STG.E.128 [R2.64], RZ ;"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(JsonValidationError, "nonzero word in an RZ"):
            validate_json_schema(path, "mem_value_trace")

    def test_memory_value_256_rejects_stale_widths(self) -> None:
        sass = "@P1 LDG.E.ENL2.256 R8, R4, desc[UR4][R2.64] ;"
        for size, static in ((4, None), (4, 4), (16, 32), (32, 16)):
            with self.subTest(size=size, static=static):
                header = _capture_records(0)[0]
                entry: dict[str, Any] = {"sass": sass}
                if static is not None:
                    entry["mem"] = {
                        "space": "GLOBAL",
                        "load": True,
                        "store": False,
                        "size": static,
                        "mrefs": 1,
                    }
                header["instructions"] = {"7": entry}
                path = self.create_temp_file(
                    "stale.ndjson",
                    f"{json.dumps(header)}\n{json.dumps(_memory_value(size))}\n",
                )
                with self.assertRaisesRegex(JsonValidationError, "Line 2: .*32-byte"):
                    validate_json_schema(path, allow_mixed_types=True)

        inline = {**_memory_value(16, load=False), "sass": "STG.E.ENL2.256 [R4], R8 ;"}
        path = self.create_temp_file("inline.ndjson", json.dumps(inline))
        with self.assertRaisesRegex(JsonValidationError, "32-byte"):
            validate_json_schema(path, "mem_value_trace")

    def test_metadata_and_completion_are_not_counted_as_instructions(self) -> None:
        for count, compressed in ((0, False), (2, False), (0, True), (2, True)):
            with self.subTest(count=count, compressed=compressed):
                content = (
                    "\n".join(json.dumps(row) for row in _capture_records(count)) + "\n"
                )
                suffix = ".ndjson.zst" if compressed else ".ndjson"
                path = self.temp_dir / f"completion{suffix}"
                if compressed:
                    path.write_bytes(zstd.ZstdCompressor().compress(content.encode()))
                else:
                    path.write_text(content)
                self.assertEqual(validate_json_syntax(path), (count + 2, []))
                result = validate_json_trace(path)
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["record_count"], count)
                self.assertEqual(result["message_type"], "reg_trace" if count else None)
                self.assertEqual(
                    result["compression"], "zstd" if compressed else "none"
                )

    def test_completion_schema_is_checked_even_though_it_is_not_counted(self) -> None:
        records = _capture_records(1)
        del records[-1]["channel_drained"]
        path = self.create_temp_file(
            "invalid_footer.ndjson",
            "\n".join(json.dumps(row) for row in records) + "\n",
        )
        result = validate_json_trace(path)
        self.assertFalse(result["valid"])
        self.assertEqual(result["record_count"], 1)
        self.assertIn("channel_drained", result["errors"][0])

    def test_plan_capture_counts_only_observations(self) -> None:
        result = validate_json_trace(PLAN_CAPTURE_NDJSON)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["message_type"], "plan_observation")
        self.assertEqual(result["record_count"], 4)

    def test_valid_json_with_an_unsupported_record_is_not_a_valid_trace(self) -> None:
        for record in ({"type": "unknown"}, 42):
            with self.subTest(record=record):
                rows = [*_capture_records(1), record]
                path = self.create_temp_file(
                    "unsupported.ndjson",
                    "\n".join(json.dumps(row) for row in rows) + "\n",
                )
                self.assertEqual(validate_json_syntax(path), (4, []))
                result = validate_json_trace(path)
                self.assertFalse(result["valid"])
                self.assertTrue(result["errors"])

    def test_validate_json_syntax_valid_file(self):
        """Test validation of real NDJSON trace file."""
        valid_count, errors = validate_json_syntax(REG_TRACE_NDJSON)

        self.assertEqual(valid_count, REG_TRACE_NDJSON_RECORD_COUNT)
        self.assertEqual(len(errors), 0)

    def test_validate_json_syntax_invalid_json(self):
        """Test detection of invalid JSON syntax."""
        valid_count, errors = validate_json_syntax(INVALID_SYNTAX_NDJSON)

        self.assertEqual(valid_count, 2)
        self.assertEqual(len(errors), 1)
        self.assertIn("Line 2", errors[0])

    def test_validate_json_syntax_file_not_found(self):
        """Test handling of non-existent file."""
        non_existent = self.temp_dir / "missing.ndjson"

        with self.assertRaises(FileNotFoundError):
            validate_json_syntax(non_existent)

    def test_validate_json_schema_valid(self):
        """Test schema validation with real trace data."""
        result = validate_json_schema(REG_TRACE_NDJSON, message_type="reg_trace")

        self.assertTrue(result)

    def test_validate_json_schema_invalid(self):
        """Test schema validation with invalid records."""
        with self.assertRaises(JsonValidationError) as ctx:
            validate_json_schema(INVALID_SCHEMA_NDJSON, message_type="reg_trace")

        self.assertIn("Schema validation failed", str(ctx.exception))

    def test_validate_json_trace_complete(self):
        """Test complete validation of real trace file."""
        result = validate_json_trace(REG_TRACE_NDJSON)

        self.assertTrue(result["valid"])
        self.assertEqual(result["record_count"], REG_TRACE_NDJSON_RECORD_COUNT)
        self.assertEqual(result["message_type"], "reg_trace")
        self.assertEqual(len(result["errors"]), 0)

    def test_validate_json_trace_empty_file(self):
        """Test validation of empty file."""
        empty_file = self.create_temp_file("empty.ndjson", "")

        result = validate_json_trace(empty_file)

        self.assertFalse(result["valid"])
        self.assertEqual(result["record_count"], 0)


class JsonValidatorCompressedTest(BaseValidationTest):
    """Tests for JSON validator with compressed files."""

    def test_validate_json_syntax_compressed(self):
        """Test validation of Zstd compressed NDJSON trace file."""
        if not REG_TRACE_NDJSON_ZST.exists():
            self.skipTest("Zstd test file not available")

        valid_count, errors = validate_json_syntax(REG_TRACE_NDJSON_ZST)

        self.assertEqual(valid_count, REG_TRACE_NDJSON_ZST_RECORD_COUNT)
        self.assertEqual(len(errors), 0)

    def test_validate_json_schema_compressed(self):
        """Test schema validation with compressed trace data."""
        if not REG_TRACE_NDJSON_ZST.exists():
            self.skipTest("Zstd test file not available")

        result = validate_json_schema(REG_TRACE_NDJSON_ZST, message_type="reg_trace")

        self.assertTrue(result)

    def test_validate_json_trace_compressed(self):
        """Test complete validation of compressed trace file."""
        if not REG_TRACE_NDJSON_ZST.exists():
            self.skipTest("Zstd test file not available")

        result = validate_json_trace(REG_TRACE_NDJSON_ZST)

        self.assertTrue(result["valid"])
        self.assertEqual(result["record_count"], REG_TRACE_NDJSON_ZST_RECORD_COUNT)
        self.assertEqual(result["message_type"], "reg_trace")
        self.assertEqual(result["compression"], "zstd")
        self.assertEqual(len(result["errors"]), 0)

    def test_validate_json_trace_compression_field_uncompressed(self):
        """Test that uncompressed files have compression='none'."""
        result = validate_json_trace(REG_TRACE_NDJSON)

        self.assertEqual(result["compression"], "none")


if __name__ == "__main__":
    unittest.main()
