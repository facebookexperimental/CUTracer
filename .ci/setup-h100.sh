#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Use the shared GPU defaults when invoked outside the H100 workflow.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/setup-gpu.sh" "$@"
