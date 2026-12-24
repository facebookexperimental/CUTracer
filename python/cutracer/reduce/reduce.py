# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Core reduction algorithm for finding minimal race-triggering delay configurations.

Implements two strategies:
- Linear: tests each point one by one (O(N) test runs)
- Bisect: ddmin-style bisection (O(N log N) worst case, often much faster)
"""

import glob
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Optional, Sequence

from click import ClickException, echo
from cutracer.cutracer_logger import get_logger
from cutracer.platforms import DEFAULT_DEVICE, Settings
from cutracer.reduce.config_mutator import DelayConfigMutator, DelayPoint
from cutracer.runner import (
    InstrumentationConfig,
    run_instrumented_target,
    run_process_group,
    RunTarget,
)
from cutracer.watchdog import (
    exit_quarantine_changes,
    exit_quarantine_failures,
    main_logs,
    watchdog_terminations,
)

logger = get_logger("reduce")


class ReplayOutcome(str, Enum):
    """Classification of one deterministic delay-config replay."""

    INTERESTING = "interesting"
    NOT_INTERESTING = "not_interesting"
    INFRA_ERROR = "infra_error"
    TIMED_OUT = "timed_out"
    STALE_INPUT = "stale_input"


@dataclass(frozen=True)
class ReplayConfig:
    """Inputs needed to replay a candidate with this CUTracer build."""

    oracle_argv: Sequence[str]
    cutracer_so: Optional[str] = None
    kernel_filters: Optional[str] = None
    delay_mode: Optional[str] = None
    delay_warpgroup_id: Optional[int] = None
    delay_warp_mask: Optional[str] = None
    # The rest of the targeting a candidate was recorded under (a delay config
    # records which points are on, not how the delay was targeted), e.g. from
    # the `replay_args` of a `cutracer stress --strategy isolate` report.
    delay_cluster_cta_id: Optional[int] = None
    delay_patterns: Optional[str] = None
    # CUTracer's per-kernel timeout for each replay (0 = off); a positive value
    # turns the no-data watchdog off, as in `cutracer stress`.
    kernel_timeout_s: int = 0
    # A replay whose kernel CUTracer's watchdog ended (a hang) is interesting,
    # whatever the oracle's exit code.
    hang_is_bug: bool = False
    # CUTracer's exit quarantine in each replay (ns, 0 = off); a replay in which
    # a CTA's shared memory changed after its last thread exited is interesting,
    # whatever the oracle's exit code.
    exit_quarantine_ns: int = 0
    # How the candidate's launches ran: `cutracer stress --strategy pdl` lets
    # them overlap, captures no CPU call stacks and records kernel events, and
    # a replay must too.
    nonblocking_launches: bool = False
    cpu_callstack: Optional[str] = None
    kernel_events: Optional[str] = None
    output_dir: Optional[str] = None
    timeout: int = 300
    cwd: Optional[str] = None
    base_env: Optional[Mapping[str, str]] = None
    capture_output: bool = True
    expected_kernel_name: Optional[str] = None
    expected_kernel_checksum: Optional[str] = None
    # Exact non-zero oracle codes that mean a valid non-reproduction. An empty
    # tuple makes every non-zero code unexpected rather than accepting all.
    not_interesting_exit_codes: tuple[int, ...] = (1,)
    exact_kernel_name: Optional[str] = None
    exact_kernel_checksum: Optional[str] = None
    # The platform that replays each candidate (see InstrumentationConfig).
    platform: str = DEFAULT_DEVICE
    platform_options: Settings = ()

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("replay timeout must be positive")
        if self.kernel_timeout_s < 0:
            raise ValueError("replay kernel timeout must be >= 0")
        if not 0 <= self.exit_quarantine_ns <= 0xFFFFFFFF:
            raise ValueError(
                "replay exit quarantine must be an unsigned 32-bit ns value"
            )
        if (self.expected_kernel_name is None) != (
            self.expected_kernel_checksum is None
        ):
            raise ValueError(
                "expected replay kernel name and checksum must be provided together"
            )
        if self.expected_kernel_name is not None and (
            not self.expected_kernel_name.strip()
            or not self.expected_kernel_checksum
            or not self.expected_kernel_checksum.strip()
        ):
            raise ValueError(
                "expected replay kernel name and checksum must be non-empty"
            )


@dataclass(frozen=True)
class ReplayResult:
    """Structured result of one deterministic delay-config replay."""

    outcome: ReplayOutcome
    returncode: Optional[int]
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None

    @property
    def interesting(self) -> bool:
        return self.outcome == ReplayOutcome.INTERESTING


ReplayEvaluator = Callable[[str, ReplayConfig], ReplayResult]


class ReplayExecutionError(RuntimeError):
    """Raised when a reducer candidate could not be evaluated reliably."""

    def __init__(self, message: str, outcome: ReplayOutcome) -> None:
        super().__init__(message)
        self.outcome = outcome


class ConfigDoesNotTriggerError(ValueError):
    """Raised when the initial config does not reproduce the race.

    Subclasses ``ValueError`` so callers that catch ``ValueError`` keep working,
    while in-process callers (e.g. the service) can match this stale-config case
    with ``except ConfigDoesNotTriggerError`` instead of string-matching the
    human-readable message.
    """


@dataclass
class ReduceResult:
    """Result of a reduction run."""

    total_points: int
    essential_points: list[DelayPoint]
    iterations: int
    strategy: str = "linear"
    minimal_config_path: Optional[str] = None
    # Points the minimal config also keeps because a replay without them could
    # not be evaluated: nothing showed whether they are needed.
    unevaluated_points: list[DelayPoint] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """Whether reduction kept any point."""
        return len(self.essential_points) + len(self.unevaluated_points) > 0

    def summary(self) -> str:
        """Generate a summary string."""
        lines = [
            "Reduction complete!",
            f"  Total points tested: {self.total_points}",
            f"  Essential points found: {len(self.essential_points)}",
            f"  Iterations: {self.iterations}",
        ]
        if self.essential_points:
            lines.append("\nEssential delay points:")
            for i, point in enumerate(self.essential_points, 1):
                lines.append(f"  {i}. {point.sass}")
                lines.append(f"     PC: {point.pc_offset}, Kernel: {point.kernel_name}")
        return "\n".join(lines)


@dataclass
class ReduceConfig:
    """Configuration for reduction."""

    config_path: str
    test_script: Optional[str] = None
    output_path: Optional[str] = None
    verbose: bool = False
    validate_schema: bool = True
    replay: Optional[ReplayConfig] = None
    replay_runner: Optional[RunTarget] = None
    replay_evaluator: Optional[ReplayEvaluator] = None

    def __post_init__(self) -> None:
        if self.replay_runner is not None and self.replay_evaluator is not None:
            raise ValueError(
                "replay_runner and replay_evaluator are mutually exclusive"
            )
        if self.replay is None and (
            self.replay_runner is not None or self.replay_evaluator is not None
        ):
            raise ValueError("replay execution hooks require a replay config")


def _replay_delay_ns(config_path: str) -> int:
    mutator = DelayConfigMutator(config_path, validate=False)
    delay_ns = int(mutator.config.get("delay_ns", 0))
    if delay_ns <= 0:
        delay_ns = max((point.delay_ns for point in mutator.delay_points), default=0)
    if delay_ns <= 0:
        raise ValueError(f"delay config has no positive delay value: {config_path}")
    return delay_ns


_MAX_KERNEL_EVENT_LINE_BYTES = 1024 * 1024


def _scan_kernel_event_file(
    event_path: str,
    *,
    expected_checksum: str,
    sample_limit: int,
) -> tuple[bool, list[tuple[str, str]], list[str]]:
    observed: list[tuple[str, str]] = []
    parse_errors: list[str] = []
    with open(event_path, "rb") as events:
        while line := events.readline(_MAX_KERNEL_EVENT_LINE_BYTES + 1):
            if len(line) > _MAX_KERNEL_EVENT_LINE_BYTES:
                while line and not line.endswith(b"\n"):
                    line = events.readline(_MAX_KERNEL_EVENT_LINE_BYTES + 1)
                if len(parse_errors) < 3:
                    parse_errors.append(
                        f"{os.path.basename(event_path)}: kernel event line "
                        f"exceeds {_MAX_KERNEL_EVENT_LINE_BYTES} bytes"
                    )
                continue
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (TypeError, ValueError) as exc:
                if len(parse_errors) < 3:
                    parse_errors.append(f"{os.path.basename(event_path)}: {exc}")
                continue
            if not isinstance(event, dict) or event.get("type") != "kernel_launch":
                continue
            identity = (
                str(event.get("kernel_name") or ""),
                str(event.get("kernel_checksum") or ""),
            )
            # Delay configs record the mangled kernel name, while launch events
            # record the demangled name. The checksum is their shared identity;
            # retain names only for mismatch diagnostics.
            if identity[1] == expected_checksum:
                return True, observed, parse_errors
            if len(observed) < sample_limit:
                observed.append(identity)
    return False, observed, parse_errors


def _scan_replay_kernel_events(
    event_paths: list[str],
    *,
    expected_checksum: str,
) -> tuple[bool, list[tuple[str, str]], list[str], list[str]]:
    observed: list[tuple[str, str]] = []
    parse_errors: list[str] = []
    read_errors: list[str] = []
    for event_path in event_paths:
        try:
            matched, samples, errors = _scan_kernel_event_file(
                event_path,
                expected_checksum=expected_checksum,
                sample_limit=max(0, 5 - len(observed)),
            )
        except OSError as exc:
            if len(read_errors) < 3:
                read_errors.append(f"{os.path.basename(event_path)}: {exc}")
            continue
        observed.extend(samples)
        if len(parse_errors) < 3:
            parse_errors.extend(errors[: 3 - len(parse_errors)])
        if matched:
            return True, observed, parse_errors, read_errors
    return False, observed, parse_errors, read_errors


def _validate_replay_kernel_identity(
    output_dir: str,
    *,
    expected_name: str,
    expected_checksum: str,
) -> Optional[tuple[ReplayOutcome, str]]:
    """Classify missing/corrupt replay evidence for the pinned kernel."""
    event_paths = sorted(
        glob.glob(os.path.join(output_dir, "cutracer_kernel_events_*.ndjson"))
    )
    if not event_paths:
        return (
            ReplayOutcome.INFRA_ERROR,
            "replay emitted no kernel event files for identity validation",
        )

    matched, observed, parse_errors, read_errors = _scan_replay_kernel_events(
        event_paths,
        expected_checksum=expected_checksum,
    )
    if matched:
        return None

    # A corrupt record could contain the expected launch, so incomplete
    # evidence cannot prove that the observed checksum mismatch is stale input.
    if read_errors:
        return (
            ReplayOutcome.INFRA_ERROR,
            "could not validate replay kernel events: " + "; ".join(read_errors[:3]),
        )

    if parse_errors:
        return (
            ReplayOutcome.INFRA_ERROR,
            "could not parse replay kernel events: " + "; ".join(parse_errors[:3]),
        )

    if not observed:
        return (
            ReplayOutcome.INFRA_ERROR,
            "replay emitted no valid kernel launch events for identity validation",
        )

    detail = ", ".join(f"{name}:{checksum}" for name, checksum in observed[:5])
    return (
        ReplayOutcome.STALE_INPUT,
        f"replay did not launch pinned kernel {expected_name}:{expected_checksum}; "
        f"observed {detail}",
    )


def _classify_replay_process(
    proc: subprocess.CompletedProcess[str],
    config: ReplayConfig,
) -> ReplayResult:
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode == 0:
        return ReplayResult(
            outcome=ReplayOutcome.INTERESTING,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    if proc.returncode in config.not_interesting_exit_codes:
        return ReplayResult(
            outcome=ReplayOutcome.NOT_INTERESTING,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    return ReplayResult(
        outcome=ReplayOutcome.INFRA_ERROR,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        error=f"oracle exited with unexpected code {proc.returncode}",
    )


def _run_replay_once(  # noqa: C901
    config_path: str,
    config: ReplayConfig,
    *,
    output_dir: Optional[str],
    runner: Optional[RunTarget] = None,
) -> ReplayResult:
    # Without an output directory, CUTracer writes its main logs to the
    # effective environment's CUTRACER_OUTPUT_DIR (the runner builds that
    # environment from `base_env` when one is given, not from the caller's
    # environment; the runner only overrides it for an explicit output dir),
    # else to the target's working directory. A relative output path in the
    # environment resolves against the target's working directory, which is
    # where the child runs.
    if output_dir is not None:
        log_dir = output_dir
    else:
        effective_env = config.base_env if config.base_env is not None else os.environ
        env_output_dir = effective_env.get("CUTRACER_OUTPUT_DIR")
        if env_output_dir:
            log_dir = (
                env_output_dir
                if os.path.isabs(env_output_dir)
                else os.path.join(config.cwd or os.getcwd(), env_output_dir)
            )
        else:
            log_dir = config.cwd or os.getcwd()
    logs_before = (
        main_logs(log_dir)
        if config.hang_is_bug or config.exit_quarantine_ns > 0
        else set()
    )

    def hang_lines() -> list[str]:
        if not config.hang_is_bug:
            return []
        return watchdog_terminations(log_dir, before=logs_before)

    def late_write_lines() -> list[str]:
        if config.exit_quarantine_ns <= 0:
            return []
        return exit_quarantine_changes(log_dir, before=logs_before)

    proc: Optional[subprocess.CompletedProcess[str]] = None
    timeout_error = ""
    timeout_output: tuple[str | bytes | None, ...] = ()
    try:
        proc = run_instrumented_target(
            config.oracle_argv,
            InstrumentationConfig(
                cutracer_so=config.cutracer_so,
                instrument="random_delay",
                analysis="random_delay",
                kernel_filters=config.kernel_filters,
                exact_kernel_name=config.exact_kernel_name,
                exact_kernel_checksum=config.exact_kernel_checksum,
                output_dir=output_dir,
                delay_ns=_replay_delay_ns(config_path),
                delay_mode=config.delay_mode,
                delay_cluster_cta_id=config.delay_cluster_cta_id,
                delay_warpgroup_id=config.delay_warpgroup_id,
                delay_warp_mask=config.delay_warp_mask,
                delay_patterns=config.delay_patterns,
                delay_load_path=config_path,
                kernel_events=config.kernel_events
                or ("nostack" if config.expected_kernel_name is not None else None),
                nonblocking_launches=config.nonblocking_launches,
                cpu_callstack=config.cpu_callstack,
                kernel_timeout_s=config.kernel_timeout_s,
                no_data_timeout_s=(
                    0
                    if config.kernel_timeout_s > 0
                    else InstrumentationConfig.no_data_timeout_s
                ),
                exit_quarantine_ns=config.exit_quarantine_ns,
                cwd=config.cwd,
                timeout=config.timeout,
                base_env=config.base_env,
                capture_output=config.capture_output or config.exit_quarantine_ns > 0,
                platform=config.platform,
                platform_options=config.platform_options,
            ),
            runner=runner or run_process_group,
        )
    except subprocess.TimeoutExpired as exc:
        timeout_error = str(exc)
        timeout_output = (exc.stdout, exc.stderr)
    except (ClickException, OSError, TypeError, ValueError) as exc:
        return ReplayResult(
            outcome=ReplayOutcome.INFRA_ERROR,
            returncode=None,
            error=str(exc),
        )

    output = timeout_output if proc is None else (proc.stdout, proc.stderr)
    if not config.capture_output and config.exit_quarantine_ns > 0:
        for text, err in zip(output, (False, True)):
            if text:
                echo(
                    text.decode(errors="replace") if isinstance(text, bytes) else text,
                    err=err,
                    nl=False,
                )
    fatal = exit_quarantine_failures(log_dir, before=logs_before, output=output)
    if fatal:
        return ReplayResult(
            outcome=ReplayOutcome.INFRA_ERROR,
            returncode=None if proc is None else proc.returncode,
            stdout="" if proc is None else proc.stdout or "",
            stderr="" if proc is None else proc.stderr or "",
            error=fatal[0],
        )
    watchdog = hang_lines()
    late_writes = late_write_lines()
    if watchdog or late_writes:
        replay_result = ReplayResult(
            outcome=ReplayOutcome.INTERESTING,
            returncode=None if proc is None else proc.returncode,
            stdout="" if proc is None else proc.stdout or "",
            stderr="" if proc is None else proc.stderr or "",
            error=("hang: " + watchdog[0])
            if watchdog
            else "late write: " + late_writes[0],
        )
    elif timeout_error:
        return ReplayResult(
            outcome=ReplayOutcome.TIMED_OUT,
            returncode=None,
            error=timeout_error,
        )
    else:
        assert proc is not None
        replay_result = _classify_replay_process(proc, config)
    if replay_result.outcome == ReplayOutcome.INFRA_ERROR:
        return replay_result

    if config.expected_kernel_name is not None:
        assert config.expected_kernel_checksum is not None
        assert output_dir is not None
        identity_failure = _validate_replay_kernel_identity(
            output_dir,
            expected_name=config.expected_kernel_name,
            expected_checksum=config.expected_kernel_checksum,
        )
        if identity_failure is not None:
            outcome, reason = identity_failure
            return ReplayResult(
                outcome=outcome,
                returncode=replay_result.returncode,
                stdout=replay_result.stdout,
                stderr=replay_result.stderr,
                error=reason,
            )
    return replay_result


def run_replay(
    config_path: str,
    config: ReplayConfig,
    *,
    runner: Optional[RunTarget] = None,
) -> ReplayResult:
    """Replay one candidate using the CUTracer library from this Python package."""
    if not config.oracle_argv:
        return ReplayResult(
            outcome=ReplayOutcome.INFRA_ERROR,
            returncode=None,
            error="replay oracle argv must not be empty",
        )

    if config.expected_kernel_name is None:
        return _run_replay_once(
            config_path,
            config,
            output_dir=config.output_dir,
            runner=runner,
        )

    parent = config.output_dir or tempfile.gettempdir()
    try:
        os.makedirs(parent, exist_ok=True)
        # Per-candidate kernel events are verification scratch, not user-facing
        # evidence. ReplayResult retains stdout/stderr and a compact identity
        # failure summary; deleting the raw directory avoids one leak per
        # reducer candidate. The service preserves the final reduction report.
        with tempfile.TemporaryDirectory(
            prefix="cutracer_replay_",
            dir=parent,
            ignore_cleanup_errors=True,
        ) as replay_output_dir:
            return _run_replay_once(
                config_path,
                config,
                output_dir=replay_output_dir,
                runner=runner,
            )
    except OSError as exc:
        return ReplayResult(
            outcome=ReplayOutcome.INFRA_ERROR,
            returncode=None,
            error=f"could not manage replay evidence directory: {exc}",
        )


def run_test(
    test_script: str,
    config_path: str,
    verbose: bool = False,
) -> bool:
    """
    Run the test script with a given delay config.

    Args:
        test_script: Path to the test script.
        config_path: Path to the delay config JSON file.
        verbose: Whether to print test output.

    Returns:
        True if data race occurred (exit code 0), False otherwise.
    """
    env = os.environ.copy()
    env["CUTRACER_DELAY_LOAD_PATH"] = config_path

    try:
        result = subprocess.run(
            test_script,
            shell=True,
            env=env,
            capture_output=not verbose,
            timeout=300,  # 5 minute timeout
        )
        return result.returncode == 0  # 0 = bad (race), non-zero = good
    except subprocess.TimeoutExpired:
        logger.debug("Test timed out (treating as no race)")
        return False
    except Exception as e:
        logger.debug(f"Test error: {e}")
        return False


def _candidate_is_interesting(config: ReduceConfig, config_path: str) -> bool:
    if config.replay is not None:
        if config.replay_evaluator is None:
            result = run_replay(
                config_path,
                config.replay,
                runner=config.replay_runner,
            )
        else:
            result = config.replay_evaluator(config_path, config.replay)
        if result.outcome in (
            ReplayOutcome.INFRA_ERROR,
            ReplayOutcome.TIMED_OUT,
            ReplayOutcome.STALE_INPUT,
        ):
            detail = result.error or result.stderr or result.outcome.value
            raise ReplayExecutionError(
                f"could not evaluate replay candidate: {detail}",
                result.outcome,
            )
        return result.interesting
    if config.test_script is not None:
        return run_test(config.test_script, config_path, config.verbose)
    raise ValueError("reduce requires either replay config or test_script")


def _cleanup_temp_file(path: str) -> None:
    """Safely remove a temporary file."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _find_point_in_mutator(
    mutator: DelayConfigMutator, kernel_key: str, pc_offset: str
) -> Optional[DelayPoint]:
    """Find a matching point in a mutator by kernel_key and pc_offset."""
    for p in mutator.enabled_points:
        if p.kernel_key == kernel_key and p.pc_offset == pc_offset:
            return p
    return None


def _test_point_essentiality(
    point: DelayPoint,
    mutator: DelayConfigMutator,
    config: ReduceConfig,
    confidence_runs: int = 1,
) -> tuple[bool, str]:
    """
    Test if a point is essential by disabling it and running the test.

    Returns:
        Tuple of (is_essential, temp_config_path).
    """
    test_mutator = mutator.clone()
    cloned_point = _find_point_in_mutator(
        test_mutator, point.kernel_key, point.pc_offset
    )
    if cloned_point:
        test_mutator.set_point_enabled(cloned_point, False)

    test_config_path = test_mutator.save()
    try:
        race_occurs = _run_test_with_confidence(
            config, test_config_path, confidence_runs
        )
    except Exception:
        _cleanup_temp_file(test_config_path)
        raise
    is_essential = not race_occurs

    return is_essential, test_config_path


def _validate_initial_config(
    mutator: DelayConfigMutator,
    config: ReduceConfig,
) -> str:
    """
    Validate that the initial config triggers a race.

    Returns:
        Path to the saved initial config.

    Raises:
        ValueError: If there are no enabled delay points.
        ConfigDoesNotTriggerError: If the initial config does not trigger the
            race (a ``ValueError`` subclass).
    """
    enabled_points = mutator.enabled_points

    if not enabled_points:
        raise ValueError("No enabled delay points in config")

    logger.debug(f"Loaded {len(enabled_points)} enabled delay points")

    initial_config_path = mutator.save()
    try:
        initial_is_interesting = _candidate_is_interesting(config, initial_config_path)
    except Exception:
        _cleanup_temp_file(initial_config_path)
        raise
    if not initial_is_interesting:
        _cleanup_temp_file(initial_config_path)
        raise ConfigDoesNotTriggerError(
            "Initial config does not trigger the race! "
            "Oracle must return 0 (race) with the original config."
        )

    logger.debug("Initial config triggers the race")

    return initial_config_path


def reduce_delay_points(
    config: ReduceConfig,
    confidence_runs: int = 1,
    progress_callback: Optional[Callable[[int, int, DelayPoint, bool], None]] = None,
) -> ReduceResult:
    """
    Find minimal set of delay points that trigger a data race.

    Uses delta debugging algorithm:
    1. Start with all enabled points
    2. For each point, disable it and test
    3. If race still occurs, the point is not essential
    4. If race disappears, the point is essential
    5. If the test cannot be evaluated, the point is kept, as unevaluated

    Args:
        config: Reduction configuration.
        confidence_runs: Number of test runs per point for majority voting
            (default: 1). Use odd numbers (3, 5) for probabilistic races.
        progress_callback: Optional callback for progress updates.
            Called with (current_iteration, total, point, is_essential).

    Returns:
        ReduceResult with essential points and statistics.
    """
    mutator = DelayConfigMutator(config.config_path, validate=config.validate_schema)
    initial_config_path = _validate_initial_config(mutator, config)

    points_to_test = list(mutator.enabled_points)
    essential_points: list[DelayPoint] = []
    unevaluated_points: list[DelayPoint] = []
    iteration = 0

    for point in points_to_test:
        iteration += 1

        logger.debug(f"[{iteration}/{len(points_to_test)}] Testing: {point.sass}")

        try:
            is_essential, test_config_path = _test_point_essentiality(
                point, mutator, config, confidence_runs
            )
        except ReplayExecutionError as error:
            # A candidate that could not be evaluated neither removes the point
            # nor shows that it is needed: keep it and go on.
            logger.warning(f"Kept {point.sass}: {error}")
            unevaluated_points.append(point)
            continue
        except Exception:
            _cleanup_temp_file(initial_config_path)
            raise

        if is_essential:
            logger.debug("   -> Race disappears (point IS essential)")
            essential_points.append(point)
        else:
            logger.debug("   -> Race still occurs (point NOT essential)")
            # Update mutator to keep this point disabled
            original_point = _find_point_in_mutator(
                mutator, point.kernel_key, point.pc_offset
            )
            if original_point:
                mutator.set_point_enabled(original_point, False)

        if progress_callback:
            progress_callback(iteration, len(points_to_test), point, is_essential)

        _cleanup_temp_file(test_config_path)

    # Save minimal config if output path specified
    minimal_config_path = None
    if config.output_path:
        minimal_config_path = mutator.save(config.output_path)
        logger.debug(f"Minimal config saved to: {minimal_config_path}")

    _cleanup_temp_file(initial_config_path)

    return ReduceResult(
        total_points=len(points_to_test),
        essential_points=essential_points,
        iterations=iteration,
        strategy="linear",
        minimal_config_path=minimal_config_path,
        unevaluated_points=unevaluated_points,
    )


def _run_test_with_confidence(
    config: ReduceConfig,
    config_path: str,
    confidence_runs: int,
) -> bool:
    """
    Run test multiple times and use majority voting for probabilistic races.

    Args:
        config: Reduction configuration containing the replay oracle.
        config_path: Path to the delay config JSON file.
        confidence_runs: Number of times to run the test (must be odd).
    Returns:
        True if data race occurred in majority of runs.
    """
    if confidence_runs <= 1:
        return _candidate_is_interesting(config, config_path)

    race_count = 0
    threshold = confidence_runs // 2 + 1

    for i in range(confidence_runs):
        if _candidate_is_interesting(config, config_path):
            race_count += 1
            if race_count >= threshold:
                return True
        else:
            no_race_count = (i + 1) - race_count
            if no_race_count >= threshold:
                return False

    return race_count >= threshold


def _make_config_with_points(
    base_mutator: DelayConfigMutator,
    points_to_enable: list[DelayPoint],
) -> DelayConfigMutator:
    """
    Create a config with only the specified points enabled.

    Args:
        base_mutator: The base mutator to clone from.
        points_to_enable: The points that should be enabled.

    Returns:
        A new mutator with only the specified points enabled.
    """
    mutator = base_mutator.clone()
    mutator.set_all_enabled(False)

    enable_set = {(p.kernel_key, p.pc_offset) for p in points_to_enable}

    for point in mutator.delay_points:
        if (point.kernel_key, point.pc_offset) in enable_set:
            mutator.set_point_enabled(point, True)

    return mutator


def _test_subset(
    base_mutator: DelayConfigMutator,
    points: list[DelayPoint],
    config: ReduceConfig,
    confidence_runs: int,
) -> Optional[bool]:
    """
    Test if a subset of points triggers the race.

    Returns:
        True if the race occurs with only these points enabled, None if the
        test could not be evaluated.
    """
    mutator = _make_config_with_points(base_mutator, points)
    config_path = mutator.save()
    try:
        return _run_test_with_confidence(config, config_path, confidence_runs)
    except ReplayExecutionError as error:
        logger.warning(f"Skipped a candidate of {len(points)} point(s): {error}")
        return None
    finally:
        _cleanup_temp_file(config_path)


def reduce_bisect(
    config: ReduceConfig,
    confidence_runs: int = 1,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> ReduceResult:
    """
    Find minimal set of delay points using bisection (ddmin algorithm).

    Much faster than linear reduction for large configs. Instead of testing
    each point one by one (O(N) tests), this splits points in half and
    recursively narrows down (typically O(N log N) worst case, often faster).

    The algorithm (adapted from Zeller's ddmin):
    1. Split current points into n chunks
    2. Test each chunk alone - if it triggers, recurse on that chunk
    3. Test complement of each chunk - if it triggers, the chunk is not needed
    4. If neither works, increase granularity (more chunks) and retry
    5. Stop when granularity equals number of points (fully reduced)

    A test that cannot be evaluated removes nothing: a chunk whose complement
    cannot be evaluated stays, and the points kept that way at the end are
    reported as unevaluated, not essential.

    For probabilistic races (e.g., random delay mode), use confidence_runs > 1
    to run each test multiple times with majority voting.

    Args:
        config: Reduction configuration.
        confidence_runs: Number of test runs for majority voting (default: 1).
            Use odd numbers (3, 5) for probabilistic races.
        progress_callback: Optional callback for progress updates.
            Called with (message, current_size, original_size).

    Returns:
        ReduceResult with the minimal set of points.
    """
    base_mutator = DelayConfigMutator(
        config.config_path, validate=config.validate_schema
    )

    initial_config_path = _validate_initial_config(base_mutator, config)
    _cleanup_temp_file(initial_config_path)

    points = list(base_mutator.enabled_points)
    total_points = len(points)
    iteration = 0
    unevaluated: list[DelayPoint] = []

    def _ddmin(current_points: list[DelayPoint], n: int) -> list[DelayPoint]:
        nonlocal iteration

        size = len(current_points)

        if size <= 1:
            return current_points

        if n > size:
            n = size

        chunk_size = max(1, size // n)
        chunks = []
        for i in range(0, size, chunk_size):
            chunk = current_points[i : i + chunk_size]
            if chunk:
                chunks.append(chunk)

        logger.debug(
            f"Bisecting {size} points into {len(chunks)} chunks "
            f"(chunk_size ~{chunk_size})"
        )

        # Phase 1: Test each chunk alone
        for i, chunk in enumerate(chunks):
            iteration += 1
            logger.debug(
                f"[{iteration}] Testing chunk {i + 1}/{len(chunks)} "
                f"({len(chunk)} points alone)..."
            )

            if _test_subset(base_mutator, chunk, config, confidence_runs):
                logger.debug(
                    f"-> Chunk {i + 1} alone triggers race! "
                    f"Recursing on {len(chunk)} points"
                )
                if progress_callback:
                    progress_callback(
                        f"Chunk {i + 1} triggers alone", len(chunk), total_points
                    )
                return _ddmin(chunk, 2)

        # Phase 2: Test complement of each chunk
        kept: list[DelayPoint] = []
        for i, chunk in enumerate(chunks):
            iteration += 1
            complement = []
            for j, other_chunk in enumerate(chunks):
                if j != i:
                    complement.extend(other_chunk)

            logger.debug(
                f"[{iteration}] Testing complement of chunk {i + 1} "
                f"({len(complement)} points without chunk)..."
            )

            triggers = _test_subset(base_mutator, complement, config, confidence_runs)
            if triggers is None:
                kept.extend(chunk)
            elif triggers:
                logger.debug(
                    f"-> Complement triggers race! "
                    f"Chunk {i + 1} not needed, recursing on {len(complement)}"
                )
                if progress_callback:
                    progress_callback(
                        f"Chunk {i + 1} not needed", len(complement), total_points
                    )
                return _ddmin(complement, max(n - 1, 2))

        # Phase 3: Neither worked, increase granularity
        if n < size:
            new_n = min(2 * n, size)
            logger.debug(f"-> No reduction at granularity {n}, increasing to {new_n}")
            return _ddmin(current_points, new_n)

        logger.debug(f"-> Fully reduced to {size} points (cannot split further)")
        unevaluated.extend(kept)
        return current_points

    logger.debug(f"Starting bisection reduction on {total_points} enabled points")
    logger.debug(f"Confidence runs per test: {confidence_runs}")

    minimal_points = _ddmin(points, 2)

    minimal_config_path = None
    if config.output_path:
        mutator = _make_config_with_points(base_mutator, minimal_points)
        minimal_config_path = mutator.save(config.output_path)
        logger.debug(f"Minimal config saved to: {minimal_config_path}")

    return ReduceResult(
        total_points=total_points,
        essential_points=[p for p in minimal_points if p not in unevaluated],
        iterations=iteration,
        strategy="bisect",
        minimal_config_path=minimal_config_path,
        unevaluated_points=unevaluated,
    )
