# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
JSON Schema definitions for CUTracer trace formats.

This module loads JSON Schema definitions from external .json files for validating
NDJSON trace files produced by CUTracer. Each schema corresponds to a specific
message type.

Schema files are located in the 'schemas/' subdirectory:
- reg_trace.schema.json: Schema for register trace records
- mem_trace.schema.json: Legacy memory access schema (addrs only); kept for
  backward compatibility. Current writer emits mem_value_trace / mem_addr_trace.
- mem_value_trace.schema.json: Schema for MSG_TYPE_MEM_VALUE_ACCESS records
- mem_addr_trace.schema.json: Schema for MSG_TYPE_MEM_ADDR_ACCESS records
- tma_trace.schema.json: Schema for MSG_TYPE_TMA_ACCESS records
- load_value_trace.schema.json: Schema for MSG_TYPE_LOAD_VALUE records
- opcode_only.schema.json: Schema for opcode-only trace records
- cuda_gdb_opcode_only.schema.json: Schema for cuda-gdb opcode_only records
- plan_applied.schema.json, plan_observation.schema.json and
  plan_capture_completion.schema.json: Schemas for instrumentation plan captures

An internal build may extend a schema with the fields that only its own
writers emit: see `_internal_extensions`.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

from tritonparse._json_compat import load, loads

if sys.version_info >= (3, 11):
    import importlib.resources as resources
else:
    import importlib_resources as resources


def _merge(base: Any, extension: Any) -> Any:
    """`extension` merged into `base`: objects key by key, `enum` and
    `required` lists united (`base`'s items first), other values replaced."""
    if not isinstance(base, dict) or not isinstance(extension, dict):
        return extension
    merged = dict(base)
    for key, value in extension.items():
        if (
            key in ("enum", "required")
            and isinstance(merged.get(key), list)
            and isinstance(value, list)
        ):
            merged[key] = merged[key] + [
                item for item in value if item not in merged[key]
            ]
        elif key in merged:
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@functools.lru_cache(maxsize=None)
def _extension_directories() -> tuple[Any, ...]:
    """The directories of the internal `cutracer.fb` package, which the
    open-source build does not ship."""
    try:
        package = resources.files("cutracer.fb")
    except ModuleNotFoundError as error:
        # An unnamed error: a finder that hides the internal package.
        if error.name not in (None, "cutracer.fb"):
            raise
        return ()
    return tuple(
        sorted(
            (entry for entry in package.iterdir() if entry.is_dir()),
            key=lambda entry: entry.name,
        )
    )


def _internal_extensions(schema_name: str) -> list[dict[str, Any]]:
    """The internal build's extensions of a schema: each
    `cutracer/fb/<directory>/<schema_name>.schema.json`, with the fields that
    only internal writers emit, in directory name order."""
    extensions = []
    for directory in _extension_directories():
        candidate = directory.joinpath(f"{schema_name}.schema.json")
        if candidate.is_file():
            extensions.append(loads(candidate.read_text(encoding="utf-8")))
    return extensions


def _load_schema(schema_name: str) -> dict[str, Any]:
    """Load a JSON schema from the schemas directory, with the internal
    build's extensions merged in (see `_internal_extensions`)."""
    schema = _load_public_schema(schema_name)
    for extension in _internal_extensions(schema_name):
        schema = _merge(schema, extension)
    return schema


def _load_public_schema(schema_name: str) -> dict[str, Any]:
    """
    Load a JSON schema from the schemas directory.

    Args:
        schema_name: Name of the schema file (without .schema.json extension)

    Returns:
        Parsed JSON schema as a dictionary

    Raises:
        FileNotFoundError: If schema file does not exist
        json.JSONDecodeError: If schema file contains invalid JSON
    """
    # Try using importlib.resources first (for installed packages)
    try:
        schema_files = resources.files("cutracer.validation.schemas")
        schema_path = schema_files.joinpath(f"{schema_name}.schema.json")
        schema_text = schema_path.read_text(encoding="utf-8")
        return loads(schema_text)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        # Fall back to file system loading (for development)
        pass

    # Fallback: load from file system relative to this module
    schema_dir = Path(__file__).parent / "schemas"
    schema_file = schema_dir / f"{schema_name}.schema.json"

    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    with open(schema_file, "r", encoding="utf-8") as f:
        return load(f)


# Load schemas from JSON files
REG_INFO_SCHEMA: dict[str, Any] = _load_schema("reg_trace")
MEM_ACCESS_SCHEMA: dict[str, Any] = _load_schema("mem_trace")
MEM_VALUE_TRACE_SCHEMA: dict[str, Any] = _load_schema("mem_value_trace")
MEM_ADDR_TRACE_SCHEMA: dict[str, Any] = _load_schema("mem_addr_trace")
TMA_TRACE_SCHEMA: dict[str, Any] = _load_schema("tma_trace")
LOAD_VALUE_TRACE_SCHEMA: dict[str, Any] = _load_schema("load_value_trace")
OPCODE_ONLY_SCHEMA: dict[str, Any] = _load_schema("opcode_only")
DEBUGGER_OPCODE_ONLY_SCHEMA: dict[str, Any] = _load_schema("cuda_gdb_opcode_only")
DELAY_CONFIG_SCHEMA: dict[str, Any] = _load_schema("delay_config")
KERNEL_METADATA_SCHEMA: dict[str, Any] = _load_schema("kernel_metadata")
CAPTURE_COMPLETION_SCHEMA: dict[str, Any] = _load_schema("capture_completion")
PLAN_APPLIED_SCHEMA: dict[str, Any] = _load_schema("plan_applied")
PLAN_OBSERVATION_SCHEMA: dict[str, Any] = _load_schema("plan_observation")
PLAN_CAPTURE_COMPLETION_SCHEMA: dict[str, Any] = _load_schema("plan_capture_completion")

# Mapping from type field to schema (for trace records with "type" field).
# Keys are the exact `type` strings emitted by the C++ writer
# (trace_writer.cpp:657-674). `mem_trace` is retained for backward
# compatibility with old fixtures; the current writer emits the distinct
# `mem_value_trace` / `mem_addr_trace` / `tma_trace` types.
SCHEMAS_BY_TYPE: dict[str, dict[str, Any]] = {
    "reg_trace": REG_INFO_SCHEMA,
    "mem_trace": MEM_ACCESS_SCHEMA,
    "mem_value_trace": MEM_VALUE_TRACE_SCHEMA,
    "mem_addr_trace": MEM_ADDR_TRACE_SCHEMA,
    "tma_trace": TMA_TRACE_SCHEMA,
    "load_value_trace": LOAD_VALUE_TRACE_SCHEMA,
    "opcode_only": OPCODE_ONLY_SCHEMA,
    "kernel_metadata": KERNEL_METADATA_SCHEMA,
    "capture_completion": CAPTURE_COMPLETION_SCHEMA,
    "plan_applied": PLAN_APPLIED_SCHEMA,
    "plan_observation": PLAN_OBSERVATION_SCHEMA,
    "plan_capture_completion": PLAN_CAPTURE_COMPLETION_SCHEMA,
}
