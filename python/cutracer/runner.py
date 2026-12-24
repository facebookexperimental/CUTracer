# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
CUTracer trace runner.

Wraps user commands with CUTracer environment variables for trace collection.
Resolves cutracer.so automatically via buck resource or explicit path.

Usage:
    cutracer trace --instrument=tma_trace -- ./vectoradd
    cutracer trace --instrument=tma_trace --instr-categories=tma -- python -m pytest test.py
"""

import hashlib
import importlib
import importlib.resources as resources
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import FrameType
from typing import Any, Callable, Mapping, Optional, Sequence, TypeVar

import click
from cutracer.file_utils import file_sha256
from cutracer.platforms import (
    DEFAULT_DEVICE,
    DEVICE_FLAG,
    FATAL_PATTERN_ENV,
    get_platform,
    Platform,
    PLATFORM_ENV,
    Settings,
)

RunTarget = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class InstrumentationConfig:
    """Programmatic configuration for one CUTracer-instrumented target run."""

    cutracer_so: Optional[str] = None
    instrument: Optional[str] = None
    analysis: Optional[str] = None
    kernel_filters: Optional[str] = None
    instr_categories: Optional[str] = None
    trace_instr_categories: Optional[str] = None
    trace_launch_id: Optional[int] = None
    trace_warp_mask: Optional[str] = None
    trace_pc_offsets: Optional[str] = None
    trace_format: Optional[str] = None
    output_dir: Optional[str] = None
    verbose: Optional[int] = None
    zstd_level: Optional[int] = None
    delay_ns: Optional[int] = None
    delay_min_ns: Optional[int] = None
    delay_enable_prob: Optional[float] = None
    delay_mode: Optional[str] = None
    delay_cluster_cta_id: Optional[int] = None
    delay_warpgroup_id: Optional[int] = None
    delay_warp_mask: Optional[str] = None
    # The x id of the blocks (workgroups) that get delays (None: every block),
    # on a platform that can target one.
    delay_workgroup_id: Optional[int] = None
    delay_patterns: Optional[str] = None
    delay_dump_path: Optional[str] = None
    delay_load_path: Optional[str] = None
    delay_seed: Optional[int] = None
    cpu_callstack: Optional[str] = None
    channel_records: Optional[int] = None
    kernel_events: Optional[str] = None
    dump_cubin: Optional[bool] = False
    trace_size_limit_mb: int = 0
    kernel_timeout_s: int = 0
    no_data_timeout_s: int = 15
    hang_check_interval_ms: int = 1000
    hang_check_hits: int = 3
    hang_min_stall_s: int = 0
    exit_quarantine_ns: int = 0
    nonblocking_launches: bool = False
    group_tags: Optional[str] = None
    cwd: Optional[str] = None
    timeout: Optional[int] = None
    base_env: Optional[Mapping[str, str]] = None
    capture_output: bool = True
    shell: bool = False
    use_bundled_cuda_tools: bool = True
    exact_kernel_name: Optional[str] = None
    exact_kernel_checksum: Optional[str] = None
    # The --device that runs the target (`cutracer.platforms`), and the
    # settings of that platform's own options (`Platform.settings`).
    platform: str = DEFAULT_DEVICE
    platform_options: Settings = ()


@dataclass(frozen=True)
class _BundledCudaTools:
    """Filesystem paths for CUDA host tools bundled with CUTracer."""

    bin_dir: Path
    nvdisasm: Path
    cuobjdump: Path


def _is_under_tempdir(path: Path) -> bool:
    try:
        path.resolve().relative_to(Path(tempfile.gettempdir()).resolve())
        return True
    except ValueError:
        return False


def _host_arch() -> str:
    machine = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


def _persist_extracted_so(src: Path) -> Path:
    """Copy a temporary cutracer.so into an immutable content-addressed cache.

    ``importlib.resources.as_file`` removes files extracted from a zip/PEX when
    its context exits. NVBit loads the library later in a child process via
    CUDA_INJECTION64_PATH, so the library must outlive that context. The user
    id, host architecture and content digest keep concurrent processes,
    x86_64/aarch64 packages and CUTracer releases isolated: each version gets
    its own file, so no process ever overwrites a library another process is
    about to load. Publishing through a temporary file plus ``os.replace``
    means readers only ever see a complete file.
    """
    digest = file_sha256(src)
    cache_dir = (
        Path(tempfile.gettempdir())
        / f"cutracer_so_cache_{os.getuid()}"
        / _host_arch()
        / digest
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / "cutracer.so"
    if dst.is_file() and file_sha256(dst) == digest:
        return dst

    fd, temporary_name = tempfile.mkstemp(prefix=".cutracer.so.", dir=str(cache_dir))
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(src, temporary)
        temporary.chmod(0o755)
        os.replace(temporary, dst)
    finally:
        temporary.unlink(missing_ok=True)
    return dst


def _persist_extracted_cuda_tools(
    extracted: Mapping[str, Path],
) -> _BundledCudaTools:
    """Copy temporary fbpkg resources into an immutable runtime cache.

    ``importlib.resources.as_file`` removes files extracted from a zip/PEX when
    its context exits. NVBit starts later in a child process, so the bundled
    host tools must outlive that context. The host architecture and content
    digest keep x86_64/aarch64 packages and CUTracer releases isolated.
    """
    tool_digests = {name: file_sha256(path) for name, path in extracted.items()}
    bundle_digest = hashlib.sha256()
    for name in sorted(tool_digests):
        bundle_digest.update(name.encode())
        bundle_digest.update(b"\0")
        bundle_digest.update(tool_digests[name].encode())
        bundle_digest.update(b"\0")

    cache_root = (
        Path(tempfile.gettempdir())
        / f"cutracer_runtime_{os.getuid()}"
        / _host_arch()
        / bundle_digest.hexdigest()
        / "bin"
    )
    cache_root.mkdir(parents=True, exist_ok=True)

    for name, source in extracted.items():
        destination = cache_root / name
        if destination.is_file() and file_sha256(destination) == tool_digests[name]:
            continue

        fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=str(cache_root))
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(source, temporary)
            temporary.chmod(0o755)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    return _BundledCudaTools(
        bin_dir=cache_root,
        nvdisasm=cache_root / "nvdisasm",
        cuobjdump=cache_root / "cuobjdump",
    )


def _resolve_bundled_cuda_tools() -> Optional[_BundledCudaTools]:
    """Resolve bundled nvdisasm/cuobjdump to paths valid for child processes."""
    try:
        package = resources.files("cutracer")
    except (FileNotFoundError, ModuleNotFoundError):
        return None

    tool_refs = {
        name: package.joinpath(f"bin/{name}") for name in ("nvdisasm", "cuobjdump")
    }
    if not all(ref.is_file() for ref in tool_refs.values()):
        return None

    try:
        with ExitStack() as stack:
            extracted = {
                name: stack.enter_context(resources.as_file(ref))
                for name, ref in tool_refs.items()
            }

            parents = {path.parent for path in extracted.values()}
            if len(parents) == 1 and not any(
                _is_under_tempdir(path) for path in extracted.values()
            ):
                bin_dir = parents.pop()
                return _BundledCudaTools(
                    bin_dir=bin_dir,
                    nvdisasm=bin_dir / "nvdisasm",
                    cuobjdump=bin_dir / "cuobjdump",
                )

            return _persist_extracted_cuda_tools(extracted)
    except OSError as exc:
        raise click.ClickException(
            f"Failed to prepare bundled CUDA tools: {exc}"
        ) from exc


def resolve_cutracer_so(
    explicit_path: Optional[str] = None,
    *,
    reject_inherited_injection: bool = True,
) -> str:
    """Resolve cutracer.so path.

    Resolution order:
    1. Explicit --cutracer-so path
    2. Buck resource (bundled with python_library via resources = {})
    3. CWD auto-discovery: ./lib/cutracer.so

    If CUDA_INJECTION64_PATH is already set, raises ClickException
    (it conflicts with cutracer trace's automatic configuration).

    If all fail, raises ClickException with clear instructions.
    """
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise click.ClickException(f"cutracer.so not found at: {explicit_path}")
        return str(p.resolve())

    # Fail if CUDA_INJECTION64_PATH is already set — cutracer trace sets
    # this variable itself, and a conflicting value indicates a misconfiguration.
    env_injection = (
        os.environ.get("CUDA_INJECTION64_PATH") if reject_inherited_injection else None
    )
    if env_injection:
        raise click.ClickException(
            f"CUDA_INJECTION64_PATH is set in your environment:\n"
            f"  Path: {env_injection}\n\n"
            f"This conflicts with CUTracer's bundled cutracer.so and may cause\n"
            f"stale or mismatched behavior. Please either:\n"
            f"  1. Unset it:  unset CUDA_INJECTION64_PATH\n"
            f"  2. Use --cutracer-so to explicitly specify a path:\n"
            f"     cutracer trace --cutracer-so {env_injection} -i tma_trace -- ./app"
        )

    # Buck resource (internal): cutracer.so bundled via python_library resources.
    # Use as_file() to get a proper filesystem Path from the Traversable.
    # For on-disk resources (buck2 run, pip install), the path persists after
    # context exit and is returned directly. For zip-packaged resources (fbpkg
    # fetch, PEX), the temp file is removed when the context exits — copy the
    # bytes to a persistent cache path inside the system temp dir so the .so
    # is still on disk when libcuda dlopen()s it via CUDA_INJECTION64_PATH.
    try:
        so_ref = resources.files("cutracer").joinpath("cutracer.so")
        with resources.as_file(so_ref) as so_path:
            if so_path.is_file():
                if so_path.is_absolute() and not _is_under_tempdir(so_path):
                    click.echo(f"Using bundled cutracer.so: {so_path}")
                    return str(so_path)
                cached = _persist_extracted_so(so_path)
                click.echo(f"Using bundled cutracer.so: {cached}")
                return str(cached)
    except Exception:
        pass

    # CWD auto-discovery: supports running from the CUTracer project root
    # after `make`, which produces lib/cutracer.so.
    cwd_candidate = Path.cwd() / "lib" / "cutracer.so"
    if cwd_candidate.is_file():
        click.echo(f"Using cutracer.so found at: {cwd_candidate}")
        return str(cwd_candidate)

    options = [
        "  1. Use --cutracer-so /path/to/cutracer.so",
        "  2. Run from the CUTracer project root after 'make':\n"
        "     cd CUTracer && cutracer trace ...",
    ]
    internal_hint = _internal_cutracer_so_hint()
    if internal_hint:
        options.append(internal_hint)
    raise click.ClickException(
        "Could not find cutracer.so. Options:\n" + "\n".join(options)
    )


def _internal_cutracer_so_hint() -> Optional[str]:
    # Not `is_fbcode()`: this module is also built into narrow targets that
    # carry neither `cutracer.shared_vars` nor the internal help text, so the
    # help module is looked up when it is needed.
    try:
        help_module = importlib.import_module("cutracer.fb.help")  # @manual
    except ModuleNotFoundError as error:
        if error.name not in ("cutracer.fb", "cutracer.fb.help"):
            raise
        return None
    hint: str = help_module.CUTRACER_SO_HINT
    return hint


GROUP_TAG_KEYS: tuple[str, ...] = (
    "run_id",
    "attempt_id",
    "communicator_generation",
    "collective_sequence",
)
_GROUP_TAG_VALUE = re.compile(r"[A-Za-z0-9._:/-]{1,256}")


def parse_group_tags(text: str) -> dict[str, str]:
    """The group tags of ``CUTRACER_GROUP_TAGS`` text, as the tool reads
    them: ``key=value`` pairs separated by commas, each of ``GROUP_TAG_KEYS``
    exactly once, each value 1-256 characters of ``[A-Za-z0-9._:/-]``.
    Raises ValueError otherwise."""
    tags: dict[str, str] = {}
    for position, item in enumerate(text.split(","), start=1):
        key, equals, value = item.partition("=")
        if not equals:
            raise ValueError(f"group tag {position} is not key=value")
        if key not in GROUP_TAG_KEYS:
            raise ValueError(f"group tag {position} has an unknown key")
        if key in tags:
            raise ValueError(f"group tag {key!r} is given twice")
        if not _GROUP_TAG_VALUE.fullmatch(value):
            raise ValueError(
                f"group tag {key!r} needs 1-256 characters of [A-Za-z0-9._:/-]"
            )
        tags[key] = value
    missing = [key for key in GROUP_TAG_KEYS if key not in tags]
    if missing:
        raise ValueError(f"group tags {', '.join(missing)} are missing")
    return tags


def build_cutracer_env(
    cutracer_so: str,
    instrument: Optional[str],
    analysis: Optional[str],
    kernel_filters: Optional[str],
    instr_categories: Optional[str],
    trace_format: Optional[str],
    output_dir: Optional[str],
    verbose: Optional[int],
    zstd_level: Optional[int],
    delay_ns: Optional[int],
    trace_launch_id: Optional[int] = None,
    trace_warp_mask: Optional[str] = None,
    trace_pc_offsets: Optional[str] = None,
    trace_instr_categories: Optional[str] = None,
    delay_min_ns: Optional[int] = None,
    delay_enable_prob: Optional[float] = None,
    delay_mode: Optional[str] = None,
    delay_cluster_cta_id: Optional[int] = None,
    delay_warpgroup_id: Optional[int] = None,
    delay_warp_mask: Optional[str] = None,
    delay_patterns: Optional[str] = None,
    delay_dump_path: Optional[str] = None,
    delay_load_path: Optional[str] = None,
    delay_seed: Optional[int] = None,
    cpu_callstack: Optional[str] = None,
    channel_records: Optional[int] = None,
    kernel_events: Optional[str] = None,
    dump_cubin: bool = False,
    trace_size_limit_mb: int = 0,
    kernel_timeout_s: int = 0,
    no_data_timeout_s: int = 15,
    hang_check_interval_ms: int = 1000,
    hang_check_hits: int = 3,
    hang_min_stall_s: int = 0,
    exit_quarantine_ns: int = 0,
    nonblocking_launches: bool = False,
    base_env: Optional[Mapping[str, str]] = None,
    use_bundled_cuda_tools: bool = True,
    exact_kernel_name: Optional[str] = None,
    exact_kernel_checksum: Optional[str] = None,
    group_tags: Optional[str] = None,
) -> dict:
    """Build environment dict with CUTracer variables."""
    if group_tags is not None:
        parse_group_tags(group_tags)
    if nonblocking_launches:
        serial = [
            name
            for name in ("deadlock_detection", "proton_instr_histogram")
            if name in (analysis or "")
        ]
        if serial:
            raise ValueError(
                "nonblocking launches let kernels overlap, which "
                f"{' and '.join(serial)} does not support"
            )
    if not 0 <= exit_quarantine_ns <= 0xFFFFFFFF:
        raise ValueError("the exit quarantine must be an unsigned 32-bit ns value")
    if exit_quarantine_ns and nonblocking_launches:
        raise ValueError(
            "the exit quarantine needs blocking launches: overlapping kernels "
            "would share its per-CTA exit counters"
        )
    if (exact_kernel_name is None) != (exact_kernel_checksum is None):
        raise ValueError("exact kernel name and checksum must be provided together")
    if exact_kernel_name is not None and (
        not exact_kernel_name.strip()
        or not exact_kernel_checksum
        or not exact_kernel_checksum.strip()
    ):
        raise ValueError("exact kernel name and checksum must be non-empty")
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_INJECTION64_PATH"] = cutracer_so
    # Exact selection is owned by this invocation, never inherited by discovery.
    env.pop("CUTRACER_EXACT_KERNEL_NAME", None)
    env.pop("CUTRACER_EXACT_KERNEL_CHECKSUM", None)
    if exact_kernel_name is not None and exact_kernel_checksum is not None:
        env["CUTRACER_EXACT_KERNEL_NAME"] = exact_kernel_name
        env["CUTRACER_EXACT_KERNEL_CHECKSUM"] = exact_kernel_checksum

    if instrument is not None:
        env["CUTRACER_INSTRUMENT"] = instrument

    if analysis is not None:
        env["CUTRACER_ANALYSIS"] = analysis
    if kernel_filters is not None:
        env["KERNEL_FILTERS"] = kernel_filters
    if instr_categories is not None:
        env["CUTRACER_INSTR_CATEGORIES"] = instr_categories
    if trace_launch_id is not None:
        env["CUTRACER_TRACE_LAUNCH_ID"] = str(trace_launch_id)
    if trace_warp_mask is not None:
        env["CUTRACER_TRACE_WARP_MASK"] = trace_warp_mask
    if trace_pc_offsets is not None:
        env["CUTRACER_TRACE_PC_OFFSETS"] = trace_pc_offsets
    if trace_instr_categories is not None:
        env["CUTRACER_TRACE_INSTR_CATEGORIES"] = trace_instr_categories
    if trace_format is not None:
        env["CUTRACER_TRACE_FORMAT"] = str(trace_format)
    if output_dir is not None:
        # Resolve to absolute path so subprocesses that chdir (e.g. tests
        # using `cwd=tmp_dir`) still write logs to the user-visible location.
        env["CUTRACER_OUTPUT_DIR"] = str(Path(output_dir).resolve())
    if verbose is not None:
        env["TOOL_VERBOSE"] = str(verbose)
    if zstd_level is not None:
        env["CUTRACER_ZSTD_LEVEL"] = str(zstd_level)
    if delay_ns is not None:
        env["CUTRACER_DELAY_NS"] = str(delay_ns)
    if delay_min_ns is not None:
        env["CUTRACER_DELAY_MIN_NS"] = str(delay_min_ns)
    if delay_enable_prob is not None:
        env["CUTRACER_DELAY_ENABLE_PROB"] = str(delay_enable_prob)
    if delay_mode is not None:
        env["CUTRACER_DELAY_MODE"] = delay_mode
    if delay_cluster_cta_id is not None:
        env["CUTRACER_CLUSTER_CTA_ID"] = str(delay_cluster_cta_id)
    if delay_warpgroup_id is not None:
        env["CUTRACER_DELAY_WARPGROUP_ID"] = str(delay_warpgroup_id)
    elif delay_warp_mask is not None:
        # A warp mask is a complete warp selector, and the device resolves a
        # set warpgroup id over it. An inherited warpgroup must therefore not
        # survive an explicit mask (for example a stress isolate attempt's).
        env.pop("CUTRACER_DELAY_WARPGROUP_ID", None)
    if delay_warp_mask is not None:
        env["CUTRACER_DELAY_WARP_MASK"] = delay_warp_mask
    if delay_patterns is not None:
        env["CUTRACER_DELAY_PATTERNS"] = delay_patterns
    if delay_dump_path is not None:
        env["CUTRACER_DELAY_DUMP_PATH"] = str(Path(delay_dump_path).resolve())
    if delay_load_path is not None:
        env["CUTRACER_DELAY_LOAD_PATH"] = str(Path(delay_load_path).resolve())
    if delay_seed is not None:
        env["CUTRACER_DELAY_SEED"] = str(delay_seed)
    if cpu_callstack is not None:
        env["CUTRACER_CPU_CALLSTACK"] = str(cpu_callstack)
    if channel_records is not None:
        env["CUTRACER_CHANNEL_RECORDS"] = str(channel_records)
    if kernel_events is not None:
        env["CUTRACER_KERNEL_EVENTS"] = kernel_events
    if dump_cubin:
        env["CUTRACER_DUMP_CUBIN"] = "1"
    env["CUTRACER_TRACE_SIZE_LIMIT_MB"] = str(trace_size_limit_mb)
    env["CUTRACER_KERNEL_TIMEOUT_S"] = str(kernel_timeout_s)
    env["CUTRACER_NO_DATA_TIMEOUT_S"] = str(no_data_timeout_s)
    env["CUTRACER_HANG_CHECK_INTERVAL_MS"] = str(hang_check_interval_ms)
    env["CUTRACER_HANG_CHECK_HITS"] = str(hang_check_hits)
    env["CUTRACER_HANG_MIN_STALL_S"] = str(hang_min_stall_s)
    env["CUTRACER_EXIT_QUARANTINE_NS"] = str(exit_quarantine_ns)
    env["CUTRACER_NONBLOCKING_LAUNCHES"] = "1" if nonblocking_launches else "0"
    if group_tags is not None:
        # The launch records of the runtime identity manifest carry the tags.
        env["CUTRACER_GROUP_TAGS"] = group_tags
        env["CUTRACER_RUNTIME_IDENTITY"] = "1"

    # NVBit launches nvdisasm after importlib's resource context has exited.
    # Zip/PEX resources therefore need a persistent path, not the temporary
    # path returned directly by resources.as_file(). Set the absolute override
    # as well as PATH so both NVBit and other CUDA-tool consumers resolve the
    # host-architecture binaries bundled in this CUTracer package. NVBit has an
    # explicit NVDISASM override but invokes cuobjdump by name, so cuobjdump is
    # intentionally provided through PATH.
    cuda_tools = _resolve_bundled_cuda_tools() if use_bundled_cuda_tools else None
    if cuda_tools is not None:
        env["NVDISASM"] = str(cuda_tools.nvdisasm)
        env["PATH"] = os.pathsep.join(
            p for p in (str(cuda_tools.bin_dir), env.get("PATH")) if p
        )

    return env


# Compatibility for existing callers while the public API rolls through the stack.
_build_cutracer_env = build_cutracer_env


def _resolve_and_build_env(
    config: InstrumentationConfig,
    *,
    reject_inherited_injection: bool = True,
) -> tuple[str, dict]:
    """Resolve the runtime and assemble the environment of a config's run, on
    the config's platform (`cutracer.platforms`).

    Shared by the ``trace`` CLI path and the programmatic run path so both
    resolve the library and build env vars identically. Programmatic callers
    pass ``reject_inherited_injection=False`` because they intentionally own
    the child environment and overwrite CUDA_INJECTION64_PATH; the CLI path
    keeps the stricter inherited-environment diagnostic for direct invocations.
    """
    target_platform = get_platform(config.platform)
    runtime, run_env = target_platform.build_env(
        config, reject_inherited_injection=reject_inherited_injection
    )
    # Oracles recognize a run on another platform by these variables, which
    # an inherited environment must not set for a run on this one.
    run_env.pop(PLATFORM_ENV, None)
    run_env.pop(FATAL_PATTERN_ENV, None)
    if target_platform.name != DEFAULT_DEVICE:
        run_env[PLATFORM_ENV] = target_platform.name
        if target_platform.fatal_pattern:
            run_env[FATAL_PATTERN_ENV] = target_platform.fatal_pattern
    return runtime or "", run_env


def _cleanup_env(config: InstrumentationConfig, run_env: Mapping[str, str]) -> None:
    """Remove what the config's platform created for a run's environment."""
    get_platform(config.platform).cleanup_env(run_env)


def _build_env(config: InstrumentationConfig, *, cutracer_so: str) -> dict:
    """The CUTracer environment of a config, with `cutracer_so` injected."""
    return build_cutracer_env(
        cutracer_so=cutracer_so,
        instrument=config.instrument,
        analysis=config.analysis,
        kernel_filters=config.kernel_filters,
        exact_kernel_name=config.exact_kernel_name,
        exact_kernel_checksum=config.exact_kernel_checksum,
        instr_categories=config.instr_categories,
        trace_format=config.trace_format,
        output_dir=config.output_dir,
        verbose=config.verbose,
        zstd_level=config.zstd_level,
        delay_ns=config.delay_ns,
        trace_launch_id=config.trace_launch_id,
        trace_warp_mask=config.trace_warp_mask,
        trace_pc_offsets=config.trace_pc_offsets,
        trace_instr_categories=config.trace_instr_categories,
        delay_min_ns=config.delay_min_ns,
        delay_enable_prob=config.delay_enable_prob,
        delay_mode=config.delay_mode,
        delay_cluster_cta_id=config.delay_cluster_cta_id,
        delay_warpgroup_id=config.delay_warpgroup_id,
        delay_warp_mask=config.delay_warp_mask,
        delay_patterns=config.delay_patterns,
        delay_dump_path=config.delay_dump_path,
        delay_load_path=config.delay_load_path,
        delay_seed=config.delay_seed,
        cpu_callstack=config.cpu_callstack,
        channel_records=config.channel_records,
        kernel_events=config.kernel_events,
        dump_cubin=bool(config.dump_cubin),
        trace_size_limit_mb=config.trace_size_limit_mb,
        kernel_timeout_s=config.kernel_timeout_s,
        no_data_timeout_s=config.no_data_timeout_s,
        hang_check_interval_ms=config.hang_check_interval_ms,
        hang_check_hits=config.hang_check_hits,
        hang_min_stall_s=config.hang_min_stall_s,
        exit_quarantine_ns=config.exit_quarantine_ns,
        nonblocking_launches=config.nonblocking_launches,
        base_env=config.base_env,
        use_bundled_cuda_tools=config.use_bundled_cuda_tools,
        group_tags=config.group_tags,
    )


def _build_cuda_env(
    config: InstrumentationConfig, *, reject_inherited_injection: bool
) -> tuple[str, dict]:
    """--device cuda: NVBit injects cutracer.so into the target."""
    if config.delay_workgroup_id is not None:
        raise ValueError(f"{DEVICE_FLAG} cuda cannot target the blocks of one x id")
    so_path = resolve_cutracer_so(
        config.cutracer_so,
        reject_inherited_injection=reject_inherited_injection,
    )
    return so_path, _build_env(config, cutracer_so=so_path)


def _cuda_stress_modes() -> dict:
    # Imported here: the stress package imports this module.
    from cutracer.stress.modes import cuda_modes

    return cuda_modes()


# The default platform (`cutracer.platforms`).
CUDA_PLATFORM = Platform(
    name=DEFAULT_DEVICE,
    summary="NVBit injects cutracer.so (CUDA_INJECTION64_PATH)",
    build_env=_build_cuda_env,
    injection_env=("CUDA_INJECTION64_PATH",),
    stress_modes=_cuda_stress_modes,
)


_ConfigT = TypeVar("_ConfigT", bound=InstrumentationConfig)


def with_run_delay_seed(config: _ConfigT) -> _ConfigT:
    """Give a delay-dump run one seed unless the caller or environment set one.

    Every process of the run shares it, so they make the same delay choices and
    their writes to the dump path merge into one config.
    """
    env = os.environ if config.base_env is None else config.base_env
    if (
        config.delay_dump_path is None
        or config.delay_seed is not None
        or "CUTRACER_DELAY_SEED" in env
    ):
        return config
    return replace(config, delay_seed=secrets.randbits(64))


def run_instrumented_target(
    argv: Sequence[str],
    config: InstrumentationConfig,
    *,
    runner: Optional[RunTarget] = None,
) -> "subprocess.CompletedProcess[str]":
    """Run a target with the CUTracer library bundled with this Python package."""
    if not argv:
        raise ValueError("instrumented target argv must not be empty")

    config = with_run_delay_seed(config)
    _so_path, run_env = _resolve_and_build_env(config, reject_inherited_injection=False)
    try:
        return _run_with_environment(argv, config, run_env, runner=runner)
    finally:
        _cleanup_env(config, run_env)


def _run_with_environment(
    argv: Sequence[str],
    config: InstrumentationConfig,
    run_env: Mapping[str, str],
    *,
    runner: Optional[RunTarget] = None,
) -> "subprocess.CompletedProcess[str]":
    command: object
    if config.shell:
        import shlex

        command = shlex.join(argv)
    else:
        command = list(argv)
    run = runner or subprocess.run
    return run(
        command,
        shell=config.shell,
        env=run_env,
        cwd=config.cwd,
        timeout=config.timeout,
        capture_output=config.capture_output,
        text=True,
        check=False,
    )


class ProcessTerminated(subprocess.TimeoutExpired):
    """The supervising process received SIGTERM and stopped its owned targets."""


def run_process_group(  # noqa: C901
    command: str | Sequence[str],
    *,
    shell: bool = False,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[str] = None,
    timeout: Optional[float] = None,
    capture_output: bool = False,
    text: bool = False,
    check: bool = False,
    kill_grace_s: float = 10.0,
    terminate_on_sigterm: bool = False,
) -> "subprocess.CompletedProcess[str]":
    """`subprocess.run` for a target that starts processes of its own.

    `subprocess.run` kills only its direct child on timeout, so the workers of
    a multi-process target (for example torch elastic ranks stuck in a hung
    kernel) keep running and keep their GPUs. Here the target runs in its own
    process group: on timeout the group and the target's live descendants get
    SIGTERM, then SIGKILL after `kill_grace_s`, before
    `subprocess.TimeoutExpired` is raised, and processes still left in the
    group after the target exits are killed as well. A descendant that leaves
    the group, the target's process tree, and its session (for example a
    daemon that double-forks and calls `setsid()`) can outlive the target; it
    cannot block the timeout, because the final output drain is bounded by
    `kill_grace_s` as well. A `RunTarget` for `run_instrumented_target`.

    With `terminate_on_sigterm`, call from the main thread. SIGTERM received
    during launch is deferred until the target is owned; during the wait it
    triggers the same cleanup as a timeout, then raises `ProcessTerminated`.
    The previous signal handler is restored before returning or raising.
    """
    stdio = subprocess.PIPE if capture_output else None
    terminated = False
    active = False
    timed_out = False

    def on_sigterm(_signum: int, _frame: Optional[FrameType]) -> None:
        nonlocal terminated, active
        terminated = True
        if active:
            active = False
            raise subprocess.TimeoutExpired(command, timeout or 0)

    previous_handler = signal.getsignal(signal.SIGTERM)
    if terminate_on_sigterm:
        signal.signal(signal.SIGTERM, on_sigterm)
    try:
        with subprocess.Popen(
            command,
            shell=shell,
            env=env,
            cwd=cwd,
            stdout=stdio,
            stderr=stdio,
            text=text,
            start_new_session=True,
        ) as process:
            try:
                try:
                    active = True
                    if terminated:
                        raise subprocess.TimeoutExpired(process.args, timeout or 0)
                    stdout, stderr = process.communicate(timeout=timeout)
                finally:
                    active = False
                if terminated:
                    raise subprocess.TimeoutExpired(process.args, timeout or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                related = _related_pids(process.pid)
                _signal_process_group(process.pid, signal.SIGTERM)
                _signal_pids(related, signal.SIGTERM)
                try:
                    process.wait(timeout=kill_grace_s)
                except subprocess.TimeoutExpired:
                    pass
                related |= _related_pids(process.pid)
                _signal_process_group(process.pid, signal.SIGKILL)
                _signal_pids(related, signal.SIGKILL)
                stdout, stderr = _drain_output(process, kill_grace_s, text=text)
            finally:
                _signal_process_group(process.pid, signal.SIGKILL)
    finally:
        if terminate_on_sigterm:
            signal.signal(signal.SIGTERM, previous_handler)
    if terminated:
        raise ProcessTerminated(
            process.args, timeout or 0, output=stdout, stderr=stderr
        ) from None
    if timed_out:
        raise subprocess.TimeoutExpired(
            process.args, timeout or 0, output=stdout, stderr=stderr
        ) from None
    result = subprocess.CompletedProcess(
        process.args, process.returncode, stdout, stderr
    )
    if check:
        result.check_returncode()
    return result


def _signal_process_group(process_id: int, sig: signal.Signals) -> None:
    """Send `sig` to the process group led by a `run_process_group` target."""
    try:
        os.killpg(process_id, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _signal_pids(process_ids: set[int], sig: signal.Signals) -> None:
    for process_id in process_ids:
        try:
            os.kill(process_id, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _related_pids(root_pid: int) -> set[int]:
    """Live descendants of `root_pid` and the members of its group and session.

    Descendants matter because a worker can leave the target's process group
    with `setpgrp()` while staying in its process tree; the group alone would
    then miss it. Session members matter for the same reason after a double
    fork: the worker leaves both the group and the process tree (it is
    reparented) while staying in the session the target was started in with
    `start_new_session`, which no outside process can join. Only a worker
    that also leaves the session with `setsid()` escapes this collection.
    Read from `/proc` where available (Linux targets).
    """
    related: set[int] = set()
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return related
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{entry}/stat", "rb") as stat_file:
                stat = stat_file.read()
            fields = stat[stat.rindex(b")") + 2 :].split()
            parent_pid, process_group, session = (
                int(fields[1]),
                int(fields[2]),
                int(fields[3]),
            )
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(parent_pid, []).append(pid)
        if pid != root_pid and (process_group == root_pid or session == root_pid):
            related.add(pid)
    pending = list(children.get(root_pid, ()))
    pending.extend(
        child for group_pid in related for child in children.get(group_pid, ())
    )
    visited: set[int] = set()
    while pending:
        pid = pending.pop()
        if pid == root_pid or pid in visited:
            continue
        visited.add(pid)
        related.add(pid)
        pending.extend(children.get(pid, ()))
    return related


def _decode_drained_output(data: Optional[Any], stream: Optional[Any]) -> Optional[Any]:
    """Decode output `communicate` collected before it timed out.

    `TimeoutExpired` carries raw bytes even for a text-mode process, so decode
    with the stream's encoding and apply the universal-newline translation a
    completed text-mode `communicate` would have done.
    """
    if not isinstance(data, bytes):
        return data
    encoding = getattr(stream, "encoding", None) or "utf-8"
    return (
        data.decode(encoding, errors="replace")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def _drain_output(
    process: "subprocess.Popen[str]", grace_s: float, *, text: bool = False
) -> tuple[Optional[Any], Optional[Any]]:
    """Collect a killed target's output, bounded by `grace_s`.

    A descendant that escaped cleanup can hold the captured output pipes
    open, which would otherwise keep `communicate` waiting for an EOF that
    only that descendant can produce.
    """
    try:
        return process.communicate(timeout=max(grace_s, 0.1))
    except subprocess.TimeoutExpired as exc:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        try:
            process.wait(timeout=max(grace_s, 0.1))
        except subprocess.TimeoutExpired:
            _signal_process_group(process.pid, signal.SIGKILL)
            process.wait()
        if not text:
            # `TimeoutExpired` leaves a stream with no collected data as
            # None; a captured stream must still read as bytes (as it does
            # when `communicate` returns normally), or callers checking
            # `isinstance(exc.stderr, bytes)` see a spurious None.
            return (
                bytes(exc.output)
                if isinstance(exc.output, (bytes, bytearray))
                else (b"" if process.stdout is not None else None),
                bytes(exc.stderr)
                if isinstance(exc.stderr, (bytes, bytearray))
                else (b"" if process.stderr is not None else None),
            )
        return (
            _decode_drained_output(exc.output, process.stdout)
            or ("" if process.stdout is not None else None),
            _decode_drained_output(exc.stderr, process.stderr)
            or ("" if process.stderr is not None else None),
        )


def _print_config_summary(env: dict) -> None:
    """Print a summary of the active CUTracer configuration."""
    cutracer_keys = [
        "CUDA_INJECTION64_PATH",
        "NVDISASM",
        "CUTRACER_INSTRUMENT",
        "CUTRACER_ANALYSIS",
        "KERNEL_FILTERS",
        "CUTRACER_EXACT_KERNEL_NAME",
        "CUTRACER_EXACT_KERNEL_CHECKSUM",
        "CUTRACER_INSTR_CATEGORIES",
        "CUTRACER_TRACE_FORMAT",
        "CUTRACER_OUTPUT_DIR",
        "CUTRACER_DUMP_CUBIN",
        "TOOL_VERBOSE",
        "CUTRACER_ZSTD_LEVEL",
        "CUTRACER_DELAY_NS",
        "CUTRACER_DELAY_MIN_NS",
        "CUTRACER_DELAY_ENABLE_PROB",
        "CUTRACER_DELAY_MODE",
        "CUTRACER_CLUSTER_CTA_ID",
        "CUTRACER_DELAY_WARPGROUP_ID",
        "CUTRACER_DELAY_WARP_MASK",
        "CUTRACER_DELAY_PATTERNS",
        "CUTRACER_DELAY_DUMP_PATH",
        "CUTRACER_DELAY_LOAD_PATH",
        "CUTRACER_DELAY_SEED",
        "CUTRACER_CPU_CALLSTACK",
        "CUTRACER_CHANNEL_RECORDS",
        "CUTRACER_KERNEL_EVENTS",
        "CUTRACER_TRACE_SIZE_LIMIT_MB",
        "CUTRACER_KERNEL_TIMEOUT_S",
        "CUTRACER_NO_DATA_TIMEOUT_S",
        "CUTRACER_HANG_CHECK_INTERVAL_MS",
        "CUTRACER_HANG_CHECK_HITS",
        "CUTRACER_HANG_MIN_STALL_S",
        "CUTRACER_EXIT_QUARANTINE_NS",
        "CUTRACER_NONBLOCKING_LAUNCHES",
        "CUTRACER_RUNTIME_IDENTITY",
        "CUTRACER_GROUP_TAGS",
    ]
    click.echo("=" * 60)
    click.echo("CUTracer Configuration:")
    for key in cutracer_keys:
        if key not in env:
            continue
        value = env[key]
        if key == "CUTRACER_GROUP_TAGS" and value:
            # Inherited tags can contain undecodable bytes. Leave them for the
            # runtime to diagnose on each launch, but never print them verbatim.
            try:
                parse_group_tags(value)
            except ValueError as error:
                value = f"<invalid: {error}>"
        click.echo(f"  {key} = {value}")
    click.echo("=" * 60)


# Common options shared between trace and report commands
_CUTRACER_OPTIONS = [
    click.option(
        "--instrument",
        "-i",
        default=None,
        help="Instrumentation type(s), comma-separated: "
        "opcode_only (PC and opcode per warp); "
        "reg_trace (register values, recorded before the instruction executes); "
        "mem_addr_trace (32-lane addresses of memory instructions); "
        "mem_value_trace (addresses and loaded or stored values, recorded after "
        "the instruction executes); "
        "load_value_trace (the value each strong load or value-returning atomic "
        "returned, recorded after it from its destination registers only); "
        "tma_trace (TMA descriptors); "
        "random_delay (delays before synchronization instructions). "
        "If omitted, CUTracer acts as a kernel launch logger (no trace files).",
    ),
    click.option(
        "--analysis",
        "-a",
        default=None,
        help="Analysis type(s): "
        "deadlock_detection (classifies each warp as BARRIER, LOOPING, SILENT "
        "(no record for --no-data-timeout-s), or PROGRESSING, prints a warp "
        "report, and ends a hung run; enables reg_trace); "
        "random_delay (injects delays to expose races; needs --delay-ns); "
        "proton_instr_histogram (instruction counts per clock-delimited region; "
        "enables opcode_only)",
    ),
    click.option(
        "--kernel-filters",
        "-k",
        default=None,
        help="Comma-separated kernel name substring filters",
    ),
    click.option(
        "--instr-categories",
        default=None,
        help=(
            "Instruction category filters: mma, tma, sync, mem, async, ctrl, "
            "fence, or race (all of them: the instructions a race analysis "
            "reads). With -a deadlock_detection, EXIT is traced too, so the "
            "check can retire warps that exit"
        ),
    ),
    click.option(
        "--trace-format",
        default=None,
        help="Trace format: text (0), zstd (1), ndjson (2, default), clp (3)",
    ),
    click.option(
        "--output-dir",
        "--trace-output-dir",
        "-o",
        default=None,
        help="Output directory for trace files",
    ),
    click.option(
        "--verbose",
        "-v",
        type=int,
        default=None,
        help="Verbosity level (0/1/2)",
    ),
    click.option(
        "--cutracer-so",
        default=None,
        help="Path to cutracer.so. Needed for a pip install unless you run from "
        "a CUTracer checkout that has lib/cutracer.so",
    ),
    click.option(
        "--zstd-level",
        type=int,
        default=None,
        help="Zstd compression level (1-22)",
    ),
    click.option(
        "--delay-ns",
        type=int,
        default=None,
        help="Max delay in nanoseconds for random_delay instrumentation",
    ),
    click.option(
        "--delay-min-ns",
        type=int,
        default=None,
        help="Min delay in nanoseconds (floor for random mode, default: 0). "
        "Setting min > 0 ensures every thread gets at least this much delay.",
    ),
    click.option(
        "--delay-enable-prob",
        type=click.FloatRange(0.0, 1.0),
        default=None,
        help="Probability per PC of enabling delay during recording (0.0-1.0, default 0.5). "
        "Set to 1.0 for deterministic injection (strongly recommended with "
        "--delay-warpgroup-id / --delay-warp-mask, where the default 0.5 gate halves "
        "the active warpgroup PCs). No effect in replay mode.",
    ),
    click.option(
        "--delay-mode",
        type=click.Choice(["random", "fixed", "cluster", "cluster_fixed"]),
        default=None,
        help="Delay mode (combines distribution and CTA targeting): "
        "'random' = per-thread random delay, all CTAs (default); "
        "'fixed' = same delay for all threads, all CTAs (often masks races); "
        "'cluster' = per-thread random delay, one CTA per cluster (exposes inter-CTA sync issues); "
        "'cluster_fixed' = fixed delay, one CTA per cluster (per-CTA timing skew without intra-CTA jitter).",
    ),
    click.option(
        "--delay-cluster-cta-id",
        type=int,
        default=None,
        help="Cluster mode only: force every instrumentation point to delay this CTA "
        "index in every cluster (e.g. 0 = always slow CTA 0). Default: random per point. "
        "Useful for deterministic A/B bisection of inter-CTA sync issues. "
        "Precedence: when set together with --delay-load-path, this override wins over "
        "the per-point cluster_seed in the replay config — replay is no longer bit-identical "
        "to the recording. Unset (or omit) for exact replay.",
    ),
    click.option(
        "--delay-warpgroup-id",
        type=int,
        default=None,
        help="Warp-targeted delay: warpgroup index (>= 0 selects warps [4N..4N+3]). "
        "Use to stall one warpgroup while peers race ahead (exposes warpgroup-scheduler races, "
        "e.g. TMEM dealloc on Blackwell). Resolved to a 32-bit warp mask on the host side. "
        "Wins over --delay-warp-mask when both are set (a startup warning is emitted). "
        "With --delay-mode cluster or cluster_fixed, only the selected CTA of each cluster "
        "stalls these warps.",
    ),
    click.option(
        "--delay-warp-mask",
        type=str,
        default=None,
        help="Warp-targeted delay: explicit bitmask of CTA-local warp ids (hex or decimal, "
        "e.g. '0xF' for warps 0-3, '0xF0' for warps 4-7). Bit N == 1 means warp N is delayed. "
        "Warps >= 32 are silently skipped. Accepts strings so '0xF' works; C++ side parses "
        "via strtoul(_, nullptr, 0). Ignored when --delay-warpgroup-id is also set. "
        "With --delay-mode cluster or cluster_fixed, only the selected CTA of each cluster "
        "stalls these warps.",
    ),
    click.option(
        "--delay-patterns",
        default=None,
        help="Comma-separated SASS instruction substrings for delay injection "
        "(overrides built-in patterns). Example: 'SYNCS.EXCH' for mbarrier init only",
    ),
    click.option(
        "--delay-dump-path",
        default=None,
        help="Output path to dump delay config JSON for replay",
    ),
    click.option(
        "--delay-load-path",
        default=None,
        help="Load delay config JSON for replay mode",
    ),
    click.option(
        "--cpu-callstack",
        type=click.Choice(["auto", "auto_gil", "pytorch", "backtrace", "0", "1"]),
        default=None,
        help="CPU call stack mode: auto (default), auto_gil (acquire GIL for Triton), "
        "pytorch, backtrace, 0=disabled",
    ),
    click.option(
        "--channel-records",
        type=int,
        default=None,
        help="Channel buffer capacity in records (default: auto/4MB). "
        "Set to 1 for per-record flush (useful for hang debugging)",
    ),
    click.option(
        "--kernel-events",
        type=click.Choice(["0", "dedup", "full", "nostack"]),
        default=None,
        help="Kernel events recording: 0=disabled (default), dedup=callstack dedup, "
        "full=full callstack per launch, nostack=metadata only",
    ),
    click.option(
        "--dump-cubin/--no-dump-cubin",
        default=None,
        help="Dump cubin files for instrumented kernels (for SASS disassembly via nvdisasm). "
        "Auto-enabled when --instrument is set; use --no-dump-cubin to override.",
    ),
    click.option(
        "--trace-size-limit-mb",
        type=int,
        default=0,
        show_default=True,
        help="Maximum trace file size in MB (0 = disabled, default: 0). "
        "Stops tracing when any file exceeds this limit; "
        "kernel execution continues normally.",
    ),
    click.option(
        "--kernel-timeout-s",
        type=int,
        default=0,
        show_default=True,
        help="Kernel execution timeout in seconds (0 = disabled, default: 0). "
        "Auto-terminates any kernel running longer than this value. "
        "Independent of deadlock detection.",
    ),
    click.option(
        "--no-data-timeout-s",
        type=int,
        default=15,
        show_default=True,
        help="No-data timeout in seconds for silent hang detection (default: 15). "
        "Terminates the process when no trace data arrives for this duration. "
        "Independent of deadlock detection (does not require -a deadlock_detection); "
        "with it, a warp that sends no record for this long counts as SILENT, "
        "not progressing. Set to 0 to disable.",
    ),
    click.option(
        "--hang-check-interval-ms",
        type=click.IntRange(min=1),
        default=1000,
        show_default=True,
        help="With -a deadlock_detection: minimum time between two checks of "
        "whether any active warp is still making progress.",
    ),
    click.option(
        "--hang-check-hits",
        type=click.IntRange(min=1),
        default=3,
        show_default=True,
        help="With -a deadlock_detection: consecutive checks without a "
        "progressing warp that end the process.",
    ),
    click.option(
        "--hang-min-stall-s",
        type=click.IntRange(min=0),
        default=0,
        show_default=True,
        help="With -a deadlock_detection: also require the stall to last this "
        "many seconds, counted from the first check without progress, before "
        "ending the process. Set it above the longest wait a correct kernel "
        "can spend spinning (for example on another rank). 0 = hits alone.",
    ),
    click.option(
        "--nonblocking-launches",
        is_flag=True,
        default=False,
        help="Do not block the launching thread around kernel launches: "
        "return to the application without waiting for a launch to finish "
        "and drain, and wait for the device to go idle before a launch only "
        "when it changes code an earlier launch may still be running. Kernels "
        "can then overlap as they do natively (PDL launch-before-wait, "
        "kernels that wait for a later launch), except PDL inside a CUDA "
        "graph. Not compatible with -a deadlock_detection, "
        "-a proton_instr_histogram or an instrumentation plan.",
    ),
    click.option(
        "--exit-quarantine-ns",
        type=click.IntRange(min=0, max=0xFFFFFFFF),
        default=0,
        show_default=True,
        help="When the last thread of an instrumented CTA (sm_90+) exits, fill "
        "the CTA's shared memory with a poison pattern, wait this many ns, and "
        "log every word that changed ('Exit quarantine: shared memory of CTA "
        "...' in the main log): an st.async or bulk copy that landed after the "
        "CTA finished. A copy that still reads the shared memory then reads the "
        "poison, so its consumer sees wrong values. A late mbarrier arrive is "
        "not seen (an arrive on a poisoned barrier word changes nothing). "
        "0 = off. Needs an instrumentation mode (-i) and direct blocking launches. "
        "Mixed static/dynamic shared-memory layouts, graph capture/build/launch, "
        "instrumentation plans and legacy launch APIs are rejected.",
    ),
    click.option(
        "--group-tags",
        default=None,
        help="Name the launches of this process for cross-rank alignment: "
        "'run_id=R,attempt_id=A,communicator_generation=G,collective_sequence=S', "
        "each value 1-256 characters of [A-Za-z0-9._:/-]. Sets "
        "CUTRACER_GROUP_TAGS and turns on the runtime identity manifest, whose "
        "launch records carry the tags; the program may change "
        "CUTRACER_GROUP_TAGS before each launch. Tags only name launches: they "
        "do not order anything.",
    ),
]


def cutracer_options(func):
    """Decorator to apply all common CUTracer options to a click command."""
    for option in reversed(_CUTRACER_OPTIONS):
        func = option(func)
    return func


@click.command(
    name="trace",
    context_settings={"ignore_unknown_options": True},
)
@cutracer_options
@click.argument("cmd", nargs=-1, type=click.UNPROCESSED, required=True)
def trace_command(
    instrument: Optional[str],
    analysis: Optional[str],
    kernel_filters: Optional[str],
    instr_categories: Optional[str],
    trace_format: Optional[str],
    output_dir: Optional[str],
    verbose: Optional[int],
    cutracer_so: Optional[str],
    zstd_level: Optional[int],
    delay_ns: Optional[int],
    delay_min_ns: Optional[int],
    delay_enable_prob: Optional[float],
    delay_mode: Optional[str],
    delay_cluster_cta_id: Optional[int],
    delay_warpgroup_id: Optional[int],
    delay_warp_mask: Optional[str],
    delay_patterns: Optional[str],
    delay_dump_path: Optional[str],
    delay_load_path: Optional[str],
    cpu_callstack: Optional[str],
    channel_records: Optional[int],
    kernel_events: Optional[str],
    dump_cubin: Optional[bool],
    trace_size_limit_mb: int,
    kernel_timeout_s: int,
    no_data_timeout_s: int,
    hang_check_interval_ms: int,
    hang_check_hits: int,
    hang_min_stall_s: int,
    nonblocking_launches: bool,
    exit_quarantine_ns: int,
    group_tags: Optional[str],
    cmd: tuple,
) -> None:
    """Trace a CUDA application with CUTracer.

    Sets up CUTracer environment variables and runs the specified command.
    cutracer.so comes from --cutracer-so, a copy bundled with the package if
    there is one, or ./lib/cutracer.so in a CUTracer checkout.

    When --instrument is omitted, CUTracer acts as a lightweight kernel launch
    logger: kernel names, grid/block dims, and shared memory usage are printed
    but no trace files are created and no instrumentation overhead is added.

    \b
    Examples:
      cutracer trace --instrument=tma_trace -- ./vectoradd
      cutracer trace -i tma_trace --instr-categories=tma --trace-format=2 -- ./my_app
      cutracer trace -i reg_trace --kernel-filters=matmul_kernel -- python -m pytest test.py
      cutracer trace -i tma_trace --cutracer-so=/path/to/cutracer.so -- ./app
      cutracer trace -- ./my_app  # kernel launch logger only (no instrumentation)
      cutracer trace -i reg_trace -a deadlock_detection --channel-records 1 \\
          --kernel-timeout-s 60 -k my_kernel -o out -- ./hanging_app

    \b
    Output files in the output directory:
      kernel_<checksum>_iter<N>_pid<pid>_<name>.ndjson   one per launch of a kernel
      kernel_<checksum>_<hash>_<name>.cubin              the kernel's code, for `cutracer sass`
      kernel_..._warp_status_summary.ndjson              warp report (deadlock_detection)
      cutracer_kernel_events_<time>_<pid>.ndjson         one record per launch (--kernel-events)
      cutracer_main_<time>_<pid>.log                     CUTracer's log, one per process

    \b
    Instrument only part of a kernel with environment variables:
      INSTR_BEGIN=<i> INSTR_END=<j> cutracer trace ...
    i and j are static instruction indices (the SASS PC divided by 16), in
    decimal, counted per function, with j excluded.

    \b
    Exit status is the command's. When CUTracer ends a hung run (timeouts or
    deadlock_detection) it sends SIGTERM, then SIGKILL, so the status is 241
    or 247. See docs/ in https://github.com/facebookexperimental/CUTracer for
    every environment variable and record field.
    """
    if not cmd:
        raise click.UsageError(
            "No command specified. Usage: cutracer trace [OPTIONS] -- COMMAND"
        )

    # `ignore_unknown_options=True` lets us forward arbitrary args to the wrapped
    # command after `--`, but it also silently turns a typo'd flag (e.g. `-o`
    # before `-o` was added) into the first token of `cmd`. The wrapped shell
    # then chokes with a cryptic message like `/bin/sh: - : invalid option`.
    # Catch that case here and point the user at the likely fix.
    if cmd[0].startswith("-"):
        raise click.UsageError(
            f"Unrecognized option {cmd[0]!r} before '--'. "
            "If this is meant for the wrapped command, separate CUTracer flags "
            "from the command with '--', e.g.: "
            "cutracer trace [OPTIONS] -- COMMAND [ARGS...]. "
            "Run `cutracer trace --help` to see available options."
        )

    # `buck2 test` dispatches the actual test binary through TPX in a sandbox
    # that scrubs environment variables, so CUDA_INJECTION64_PATH never reaches
    # the GPU process and cutracer.so is never loaded — no logs, silent no-op.
    # Warn early so users don't waste a full test run wondering where the logs
    # went. `buck2 run <test_target>` works because the test binary inherits
    # our env directly.
    if cmd[0] in ("buck", "buck2") and len(cmd) > 1 and cmd[1] == "test":
        click.echo(
            f"WARNING: Wrapping `{cmd[0]} test` is unsupported. TPX runs the "
            "test binary in a sandbox that strips CUDA_INJECTION64_PATH, so "
            "cutracer.so will not be loaded and no traces will be produced. "
            f"Use `{cmd[0]} run <test_target>` instead, or run the test binary "
            "from buck-out directly.",
            err=True,
        )

    # Auto-enable cubin dumping when instrumentation is active, unless
    # the user explicitly passed --no-dump-cubin.
    if dump_cubin is None:
        dump_cubin = instrument is not None

    config = InstrumentationConfig(
        cutracer_so=cutracer_so,
        instrument=instrument,
        analysis=analysis,
        kernel_filters=kernel_filters,
        instr_categories=instr_categories,
        trace_format=trace_format,
        output_dir=output_dir,
        verbose=verbose,
        zstd_level=zstd_level,
        delay_ns=delay_ns,
        delay_min_ns=delay_min_ns,
        delay_enable_prob=delay_enable_prob,
        delay_mode=delay_mode,
        delay_cluster_cta_id=delay_cluster_cta_id,
        delay_warpgroup_id=delay_warpgroup_id,
        delay_warp_mask=delay_warp_mask,
        delay_patterns=delay_patterns,
        delay_dump_path=delay_dump_path,
        delay_load_path=delay_load_path,
        cpu_callstack=cpu_callstack,
        channel_records=channel_records,
        kernel_events=kernel_events,
        dump_cubin=dump_cubin,
        trace_size_limit_mb=trace_size_limit_mb,
        kernel_timeout_s=kernel_timeout_s,
        no_data_timeout_s=no_data_timeout_s,
        hang_check_interval_ms=hang_check_interval_ms,
        hang_check_hits=hang_check_hits,
        hang_min_stall_s=hang_min_stall_s,
        nonblocking_launches=nonblocking_launches,
        exit_quarantine_ns=exit_quarantine_ns,
        group_tags=group_tags,
        capture_output=False,
        shell=True,
    )
    config = with_run_delay_seed(config)

    try:
        so_path, run_env = _resolve_and_build_env(config)
    except ValueError as error:
        raise click.UsageError(str(error)) from error

    _print_config_summary(run_env)

    import shlex

    # The CLI preserves shell execution for environment-assignment compatibility.
    # Operators are intentionally quoted as argv tokens; callers that need pipes
    # or chaining must pass an explicit shell command such as `sh -c 'a | b'`.
    import sys

    cmd_string = shlex.join(cmd)
    click.echo(f"Running: {cmd_string}")
    click.echo("=" * 60)

    result = run_instrumented_target(cmd, replace(config, cutracer_so=so_path))
    sys.exit(result.returncode)
