# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Opcode-id lookups in a CUTracer kernel_metadata header."""

from __future__ import annotations

import re
from typing import Any, Mapping

_GLOBAL_256 = re.compile(r"^\s*(?:@!?U?P\w+\s+)?(?:LDG|STG)(?:\.\w+)*\.256(?=[.\s;]|$)")


def is_global_256(sass: str) -> bool:
    """Match a width modifier on the opcode, not an operand or LDGSTS."""
    return _GLOBAL_256.match(sass) is not None


def rz_store_word_indices(sass: str, size: int) -> tuple[int, ...]:
    """Words supplied by RZ, not by a register whose address contains RZ."""
    if size not in (8, 16, 32) or "RZ" not in sass:
        return ()
    # Match only the data operands after the final address bracket. A wide
    # store can have a zero low half and a nonzero high half, or vice versa.
    opcode = sass.lstrip().split()
    if opcode and opcode[0].startswith("@"):
        opcode = opcode[1:]
    if not opcode or opcode[0].split(".")[0] not in ("STG", "STL", "ST"):
        return ()
    _, sep, tail = sass.rpartition("]")
    if not sep or not tail.lstrip().startswith(","):
        return ()
    operands = tail.lstrip()[1:].partition(";")[0].split(",")
    if len(operands) != (2 if size == 32 else 1):
        return ()
    return tuple(i for i in range(size // 4) if operands[i // 4].strip() == "RZ")


def instruction_entries(metadata: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The instruction entry of every opcode id a kernel_metadata header describes.

    Keys are the ids as the header writes them (decimal strings), from the
    launch root's ``instructions`` and from the table of each
    ``device_functions`` entry, whose ids (2^30 and up) never repeat a root
    id; if a malformed header repeats one, the root's entry wins. An id that
    no table holds is absent, so its instruction stays unresolved.
    """
    tables = [metadata.get("instructions")]
    functions = metadata.get("device_functions")
    if isinstance(functions, list):
        tables.extend(
            function.get("instructions")
            for function in functions
            if isinstance(function, Mapping)
        )
    entries: dict[str, Mapping[str, Any]] = {}
    for table in tables:
        if not isinstance(table, Mapping):
            continue
        for opcode_id, entry in table.items():
            if isinstance(entry, Mapping) and "sass" in entry:
                entries.setdefault(str(opcode_id), entry)
    return entries


def instruction_sass(metadata: Mapping[str, Any]) -> dict[str, str]:
    """The SASS of every opcode id a kernel_metadata header describes."""
    return {key: entry["sass"] for key, entry in instruction_entries(metadata).items()}
