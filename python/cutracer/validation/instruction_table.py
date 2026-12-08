# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Opcode-id lookups in a CUTracer kernel_metadata header."""

from __future__ import annotations

from typing import Any, Mapping


def instruction_sass(metadata: Mapping[str, Any]) -> dict[str, str]:
    """The SASS of every opcode id a kernel_metadata header describes.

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
    sass: dict[str, str] = {}
    for table in tables:
        if not isinstance(table, Mapping):
            continue
        for opcode_id, entry in table.items():
            if isinstance(entry, Mapping) and "sass" in entry:
                sass.setdefault(str(opcode_id), entry["sass"])
    return sass
