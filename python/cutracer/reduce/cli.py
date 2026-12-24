# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
CLI for CUTracer reduce command.

Provides command-line interface for reducing delay injection configurations.
"""

import logging
import os
import shlex
import sys
from typing import Any, NoReturn

import click
from cutracer.cutracer_logger import get_logger
from cutracer.platforms import device_option, get_platform, platform_options
from cutracer.reduce.config_mutator import DelayPoint
from cutracer.reduce.reduce import (
    reduce_bisect,
    reduce_delay_points,
    ReduceConfig,
    ReduceResult,
    ReplayConfig,
)
from cutracer.reduce.report import generate_report, save_report

logger = get_logger("reduce")


def progress_callback_linear(
    current: int, total: int, point: DelayPoint, is_essential: bool
) -> None:
    """Print progress during linear reduction."""
    status = "ESSENTIAL" if is_essential else "  not essential"
    click.echo(f"[{current}/{total}] {point.sass[:50]:<50} {status}")


def progress_callback_bisect(
    message: str, current_size: int, original_size: int
) -> None:
    """Print progress during bisection reduction."""
    click.echo(f"  [{current_size}/{original_size} points] {message}")


def _exit_with_error(
    message: str, verbose: bool = False, exception: Exception | None = None
) -> NoReturn:
    """Print error message and exit."""
    logger.error(message)
    click.echo(f"Error: {message}", err=True)
    if verbose and exception:
        import traceback

        traceback.print_exc()
    sys.exit(1)


def _run_reduction(
    reduce_config: ReduceConfig,
    strategy: str,
    confidence_runs: int,
    verbose: bool,
) -> ReduceResult:
    """Run the reduction algorithm and handle errors."""
    try:
        if strategy == "bisect":
            return reduce_bisect(
                config=reduce_config,
                confidence_runs=confidence_runs,
                progress_callback=progress_callback_bisect if not verbose else None,
            )
        else:
            return reduce_delay_points(
                config=reduce_config,
                progress_callback=progress_callback_linear if not verbose else None,
            )
    except ValueError as e:
        _exit_with_error(str(e))
    except Exception as e:
        _exit_with_error(f"Unexpected error: {e}", verbose=verbose, exception=e)


@click.command(name="reduce")
@click.option(
    "--config",
    "-c",
    required=True,
    type=click.Path(exists=True),
    help="Path to delay config JSON file (repro config).",
)
@click.option(
    "--test",
    "-t",
    required=True,
    type=str,
    help="Oracle command, parsed with shlex.split and run directly as an argv "
    "list (NOT through a shell). Exit 0 if the race occurs, 1 if it does not. "
    "Shell composition (&&, |, globs, $VAR) must live inside a wrapper script "
    "that exits 0 on manifest, e.g. the issue1996_pytest_race.sh convention.",
)
@click.option(
    "--cutracer-so",
    default=None,
    help="Path to cutracer.so (default: bundled / auto-discovered).",
)
@click.option("-k", "--kernel-filters", default=None, help="Kernel name filter.")
@click.option(
    "--delay-mode",
    type=click.Choice(["random", "fixed", "cluster", "cluster_fixed"]),
    default=None,
    help="Delay mode the config was recorded under (as for `cutracer trace`).",
)
@click.option(
    "--delay-cluster-cta-id",
    type=int,
    default=None,
    help="CTA index in each cluster that the config delays (cluster modes).",
)
@click.option(
    "--delay-warpgroup-id",
    type=int,
    default=None,
    help="Warpgroup that the config delays.",
)
@click.option(
    "--delay-warp-mask",
    default=None,
    help="CTA-local warp mask that the config delays, e.g. 0x10.",
)
@click.option(
    "--delay-patterns",
    default=None,
    help="SASS substrings the config was recorded with.",
)
@click.option(
    "--kernel-timeout-s",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="CUTracer's per-kernel timeout in each replay (0 = off); also turns the "
    "no-data watchdog off.",
)
@click.option(
    "--hang-is-bug/--no-hang-is-bug",
    default=False,
    show_default=True,
    help="Treat a replay whose kernel CUTracer's watchdog ended (a hang) as "
    "interesting, whatever the oracle's exit code.",
)
@click.option(
    "--exit-quarantine-ns",
    type=click.IntRange(min=0, max=0xFFFFFFFF),
    default=0,
    show_default=True,
    help="CUTracer's exit quarantine in each replay (0 = off, see `cutracer "
    "trace --exit-quarantine-ns`). A replay in which a CTA's shared memory "
    "changed after its last thread exited is interesting, whatever the "
    "oracle's exit code.",
)
@click.option(
    "--nonblocking-launches",
    is_flag=True,
    default=False,
    help="Replay with non-blocking launches (as for `cutracer trace`), as a "
    "config found by `cutracer stress --strategy pdl` needs.",
)
@click.option(
    "--cpu-callstack",
    type=click.Choice(["auto", "auto_gil", "pytorch", "backtrace", "0", "1"]),
    default=None,
    help="CPU call stack mode of each replay (as for `cutracer trace`).",
)
@click.option(
    "--kernel-events",
    type=click.Choice(["0", "dedup", "full", "nostack"]),
    default=None,
    help="Kernel launch events of each replay (as for `cutracer trace`).",
)
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    default=300,
    show_default=True,
    help="Per-replay timeout (s).",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="reduce_report.json",
    help="Output path for the report JSON.",
)
@click.option(
    "--minimal-config",
    "-m",
    type=click.Path(),
    default="minimal_config.json",
    help="Output path for the minimal config.",
)
@click.option(
    "--strategy",
    "-s",
    type=click.Choice(["linear", "bisect"]),
    default="linear",
    help="Reduction strategy: 'linear' tests each point one by one (O(N)), "
    "'bisect' uses ddmin bisection (much faster, O(N log N) worst case).",
)
@click.option(
    "--confidence-runs",
    type=int,
    default=1,
    help="Number of test runs for majority voting (bisect strategy only). "
    "Use odd numbers (3, 5) for probabilistic races (e.g., random delay mode). "
    "Default: 1 (single run, for deterministic races).",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose output.",
)
@click.option(
    "--no-validate-schema",
    is_flag=True,
    help="Skip JSON schema validation of the config file.",
)
@device_option()
@platform_options("reduce")
def reduce_command(
    config: str,
    test: str,
    cutracer_so: str | None,
    kernel_filters: str | None,
    delay_mode: str | None,
    delay_cluster_cta_id: int | None,
    delay_warpgroup_id: int | None,
    delay_warp_mask: str | None,
    delay_patterns: str | None,
    kernel_timeout_s: int,
    hang_is_bug: bool,
    exit_quarantine_ns: int,
    nonblocking_launches: bool,
    cpu_callstack: str | None,
    kernel_events: str | None,
    timeout: int,
    output: str,
    minimal_config: str,
    strategy: str,
    confidence_runs: int,
    verbose: bool,
    no_validate_schema: bool,
    device: str,
    **platform_values: Any,
) -> None:
    """
    Reduce a delay config to the minimal race trigger.

    Uses delta debugging to find the minimal set of delay points
    that trigger a data race.

    Strategies:
      - linear: Tests each point one by one. Simple but O(N) test runs.
      - bisect: ddmin-style bisection. Much faster, splits points in half
        and recursively narrows down. Use --confidence-runs for probabilistic races.

    Oracle convention (same as llvm-reduce):

    \b
      - Exit 0: Interesting (race occurred)
      - Exit 1: Not interesting (no race)
      - Other exits: Infrastructure error

    The oracle (-t) is parsed with shlex.split and run directly as an argv list,
    NOT through a shell. Shell composition (&&, |, globs, $VAR) must live inside
    a wrapper script that exits 0 on manifest (the issue1996_pytest_race.sh
    convention).

    A config found by ``cutracer stress --strategy isolate`` replays only with
    the targeting it was recorded under (the last example), and one found by
    ``--strategy pdl`` only with its fixed delays and non-blocking launches;
    ``cutracer stress`` prints that command.

    Examples:

    \b
      cutracer reduce -c repro.json -t ./test_race.sh
      cutracer reduce -c repro.json -t ./test_race.sh --strategy bisect
      cutracer reduce -c repro.json -t ./test_race.sh -s bisect --confidence-runs 3
      cutracer reduce -c triggering_config.json -t ./oracle.sh --delay-mode cluster_fixed \\
          --delay-cluster-cta-id 1 --delay-warp-mask 0x10 --delay-patterns SYNCS.PHASECHK \\
          --kernel-timeout-s 60 --hang-is-bug
    """
    if verbose:
        get_logger().setLevel(logging.DEBUG)

    click.echo("=" * 60)
    click.echo(" CUTRACER REDUCE")
    click.echo("=" * 60)
    click.echo(f"Config: {config}")
    click.echo(f"Test script: {test}")
    click.echo(f"Strategy: {strategy}")
    if strategy == "bisect" and confidence_runs > 1:
        click.echo(f"Confidence runs: {confidence_runs}")
    click.echo("")

    oracle_argv = shlex.split(test)
    if not oracle_argv:
        raise click.UsageError("--test must contain a non-empty oracle command")
    platform = get_platform(device)
    try:
        settings = platform.settings("reduce", platform_values)
    except ValueError as error:
        raise click.UsageError(str(error)) from error

    # The oracle runs under this package's CUTracer runtime. It must not invoke
    # another `cutracer` binary to load the replay config.
    reduce_config = ReduceConfig(
        config_path=config,
        output_path=minimal_config,
        verbose=verbose,
        validate_schema=not no_validate_schema,
        replay=ReplayConfig(
            oracle_argv=oracle_argv,
            cutracer_so=cutracer_so,
            kernel_filters=kernel_filters,
            delay_mode=delay_mode,
            delay_cluster_cta_id=delay_cluster_cta_id,
            delay_warpgroup_id=delay_warpgroup_id,
            delay_warp_mask=delay_warp_mask,
            delay_patterns=delay_patterns,
            kernel_timeout_s=kernel_timeout_s,
            hang_is_bug=hang_is_bug,
            exit_quarantine_ns=exit_quarantine_ns,
            nonblocking_launches=nonblocking_launches,
            cpu_callstack=cpu_callstack,
            kernel_events=kernel_events,
            output_dir=os.path.dirname(os.path.abspath(minimal_config)),
            timeout=timeout,
            capture_output=not verbose,
            platform=platform.name,
            platform_options=settings,
        ),
    )

    # Run reduction
    click.echo(f"\nStarting {strategy} reduction...\n")
    result = _run_reduction(reduce_config, strategy, confidence_runs, verbose)

    # Generate report
    click.echo("\n" + "=" * 60)
    click.echo(" REDUCTION COMPLETE")
    click.echo("=" * 60)

    if result.essential_points:
        click.echo(f"\nFound {len(result.essential_points)} essential point(s):\n")
        for i, point in enumerate(result.essential_points, 1):
            click.echo(f"  {i}. {point.sass}")
            click.echo(f"     PC: {point.pc_offset}")
            click.echo(f"     Kernel: {point.kernel_name}")
            click.echo("")
    elif not result.unevaluated_points:
        click.echo("\nNo essential points found.")
        click.echo("    This may indicate the race is not deterministically triggered")
        click.echo("    by the delay injection points in this config.")
    if result.unevaluated_points:
        click.echo(
            f"\nKept {len(result.unevaluated_points)} point(s) because a replay "
            "without them could not be evaluated (not shown to be essential):\n"
        )
        for i, point in enumerate(result.unevaluated_points, 1):
            click.echo(f"  {i}. {point.sass}")
            click.echo(f"     PC: {point.pc_offset}")
            click.echo(f"     Kernel: {point.kernel_name}")
            click.echo("")

    # Generate and save report
    report = generate_report(
        result=result,
        config_path=config,
        test_script=test,
    )
    save_report(report, output)
    click.echo(f"\nReport saved to: {output}")

    if result.minimal_config_path:
        click.echo(f"Minimal config saved to: {result.minimal_config_path}")

    # Print summary stats
    click.echo("\nStats:")
    click.echo(f"   Strategy: {result.strategy}")
    click.echo(f"   Total points: {result.total_points}")
    kept = len(result.essential_points) + len(result.unevaluated_points)
    click.echo(f"   Minimal set: {kept}")
    click.echo(f"   Iterations: {result.iterations}")

    click.echo("")
