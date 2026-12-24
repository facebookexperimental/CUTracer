# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The delay modes of ``cutracer stress`` and their defaults, in one table per
platform (``--device``; see ``cutracer.platforms``)."""

from __future__ import annotations

from dataclasses import dataclass

from cutracer.platforms import DEFAULT_DEVICE, get_platform

# What one attempt of a mode that isolates targets stalls, with a fixed delay.
# One CTA-local warp of one cluster rank, before the mode's delay points.
ISOLATE_BY_WARP = "warp"
# Every warp, before the points of one named barrier only: every site of one
# immediate barrier id, or one site of a barrier whose id is in a register.
ISOLATE_BY_BARRIER = "barrier"
ISOLATE_KINDS = (ISOLATE_BY_WARP, ISOLATE_BY_BARRIER)


@dataclass(frozen=True)
class StressMode:
    """How one delay mode places its delays, and the defaults it searches with."""

    name: str
    summary: str
    delay_ladder_ns: tuple[int, ...]
    attempts_per_delay: int
    # CUTracer's per-kernel timeout in every run (0 = off: the 15 s no-data
    # watchdog then ends any kernel that runs that long).
    kernel_timeout_s: int
    # Whether a hang that CUTracer's watchdog ends counts as a reproduction.
    hang_is_bug: bool
    # SASS substrings to delay at; None = CUTracer's built-in patterns. A mode
    # that isolates targets discovers them at these points in its control arm.
    delay_patterns: str | None
    # One of ISOLATE_KINDS: each attempt stalls one target, and the targets
    # come from the control arm. None: every warp (or one warpgroup) is
    # delayed at the mode's delay points.
    isolate_by: str | None
    # Probability that each delay point is on in an attempt (ignored by
    # modes that isolate targets, which turn every point of a target on).
    enable_prob: float = 1.0
    # CUTracer's exit quarantine in every run (ns, 0 = off): a CTA whose shared
    # memory changes after its last thread exited counts as a reproduction.
    exit_quarantine_ns: int = 0
    # Whether `--strategy all` (the default plan) runs the mode.
    in_default_plan: bool = True
    # For the "Mode defaults" of `cutracer stress --help`: which points an
    # attempt turns on, when "every point of the target" or the enable
    # probability does not say it, and anything else the row should say.
    points: str | None = None
    notes: str = ""
    # How an enabled point delays each thread: "random" draws a per-thread
    # delay in [0, delay], "fixed" waits the whole delay in every thread.
    # Modes that isolate targets ignore it: the target picks the delay mode.
    delay_mode: str = "random"
    # Every run of the mode, its control arm included, launches without
    # blocking the launching thread (`--nonblocking-launches`) and without CPU
    # call stacks, so kernels overlap as they do natively.
    nonblocking_launches: bool = False
    # The mode applies only to a program that launches a kernel with
    # programmatic dependent launch (PDL) outside a CUDA graph.
    needs_pdl: bool = False
    # When no explicit warpgroup_ids are given, sweep all warps at once and
    # then each live warpgroup observed in the control arm's geometries.
    auto_warpgroups: bool = False
    # With `isolates_targets`, each target is every warp of the blocks
    # (workgroups) with one x id instead of one warp, chosen from the control
    # arm's grids.
    isolates_workgroups: bool = False

    def __post_init__(self) -> None:
        if self.delay_mode not in ("random", "fixed"):
            raise ValueError(f"unknown delay mode {self.delay_mode!r}")

    @property
    def isolates_targets(self) -> bool:
        return self.isolate_by is not None


# The defaults of lds, random and isolate come from three known races
# reproduced on GB200 (2026-11-06): two softmax running-max races, where a warp
# reads the running max from shared memory after a faster warp's next update,
# and a DistMoE consumer that never releases its ring slot. Instrumentation
# alone slows these kernels 40 to 200 times, so useful delays are tens of
# microseconds and up.
#
# Delaying only shared-memory loads separates one reader from the writers:
# both running-max races reproduce at 100 us (6 of 6 attempts).
LDS = StressMode(
    name="lds",
    summary="random per-thread delays before shared-memory loads only, every "
    "point on: a late reader of a value other warps keep updating",
    delay_ladder_ns=(100_000, 10_000),
    attempts_per_delay=2,
    kernel_timeout_s=0,
    hang_is_bug=False,
    delay_patterns="LDS",
    isolate_by=None,
)

# Delaying shared-memory stores, TMA/bulk global stores and TMEM transfers
# (both stores and loads) separates a producer or TMEM stage from a consumer
# that reads before the write lands. Substring `STS` also matches `STSM`
# (`stmatrix`) and `LDGSTS` (`cp.async` global-to-shared producer copies) by
# design, and `LDT`/`STT` also match `LDTM`/`STTM`. Only the `STS` pattern is
# calibrated on a known race (`pc_missing_wait` on B200, missing an mbarrier
# wait between an `STS.128` producer and an `LDS.128` consumer, which
# reproduces on the first 50 us attempt and reduces to `STS.128`).
STS = StressMode(
    name="sts",
    summary="random per-thread delays before shared-memory, TMEM and TMA "
    "stores and TMEM loads, every point on: a late producer or TMEM transfer "
    "whose consumer reads before the write lands",
    delay_ladder_ns=(50_000, 10_000),
    attempts_per_delay=2,
    kernel_timeout_s=0,
    hang_is_bug=False,
    delay_patterns="STS,STAS,UTMASTG,UBLKCP.G,LDT,STT",
    isolate_by=None,
)

# CUTracer's built-in point set (memory accesses and synchronization) delays
# almost every warp at almost every step when every point is on, which keeps
# their relative order: 0 of 18 attempts on the two running-max races. With a
# tenth of the points on, it still reaches points other than shared loads
# (3 of 6 on one of them).
RANDOM = StressMode(
    name="random",
    summary="random per-thread delays at a random tenth of CUTracer's built-in "
    "points (memory accesses and synchronization), all warps at once or one "
    "warpgroup at a time",
    delay_ladder_ns=(10_000, 100_000),
    attempts_per_delay=2,
    kernel_timeout_s=0,
    hang_is_bug=False,
    delay_patterns=None,
    isolate_by=None,
    enable_prob=0.1,
    auto_warpgroups=True,
)

# A single 1 ms rung lets a producer lap an unreleasing consumer by many phases,
# every hang is a finding, and the kernel timeout ends it. Mbarrier waits are
# delayed because a consumer that never releases its slot misbehaves when it
# reaches its wait late (the parity it waits for may then name a later phase),
# while arriving late at a load only makes it read a newer value.
ISOLATE = StressMode(
    name="isolate",
    summary="stall one (cluster rank, CTA-local warp) per attempt with a fixed "
    "delay before each mbarrier wait while every other warp runs at full speed; "
    "finds a warp the protocol does not wait for, such as a consumer that never "
    "releases its ring slot",
    delay_ladder_ns=(1_000_000,),
    attempts_per_delay=1,
    kernel_timeout_s=60,
    hang_is_bug=True,
    delay_patterns="SYNCS.PHASECHK",
    isolate_by=ISOLATE_BY_WARP,
)


# A named-barrier token imbalance (an FP8-KV decode attention kernel): one warp
# arrives at a barrier twice before another reaches its first sync, so that
# sync completes on the wrong arrivals and a later one never completes. It
# reproduces only with a fixed delay on every warp before one barrier's syncs
# (GB200: 30 of 30 hangs before the fix at 1, 10 and 100 us alike, 0 of 30
# after it). Delaying the barrier's arrive too slows the arriving warp just as
# much and removes the hang (0 of 20), so arrives are not delayed; `BAR.ARV` is
# still matched, to put the barriers some warps only arrive at first. The
# delays also slow a correct launch by the delay times the delayed syncs it
# runs in sequence, which one 10 us rung keeps far from the kernel timeout
# (about 6,000,000 of them reach 60 s).
BAR = StressMode(
    name="bar",
    summary="a fixed delay on every warp before the syncs of one named barrier "
    "per attempt (every site of an immediate barrier id, or one site of each "
    "kernel whose barrier id is in a register); finds warps that arrive a phase "
    "ahead of a late sync",
    delay_ladder_ns=(10_000,),
    attempts_per_delay=1,
    kernel_timeout_s=60,
    hang_is_bug=True,
    delay_patterns="BAR.SYNC,BAR.ARV,BAR.RED",
    isolate_by=ISOLATE_BY_BARRIER,
    points="every sync and reduction of the target (arrives only order the targets)",
)


# The SASS instructions that write global memory on sm_90 and sm_100, as ptxas
# 13.0 lowers every PTX global writer: STG (st.global at any width and
# strength, and UTMASTG, the TMA store), ST.E (generic st), REDG (red.global,
# multimem.red, and UTMAREDG, the TMA reduction), ATOMG (atom.global), ATOM.E
# (generic atom and red), UBLKCP.G and UBLKRED.G (bulk copy and reduction from
# shared to global memory), SUST and SURED (surface stores and reductions).
# None of them matches STS, STL, STAS, ATOMS, REDUX, LDG, LDGSTS, SULD or
# UBLKCP.S.G.
GLOBAL_STORE_PATTERNS = "STG,ST.E,REDG,ATOMG,ATOM.E,UBLKCP.G,UBLKRED.G,SUST,SURED"

# A kernel launched with PDL may start once every CTA of the previous kernel
# has triggered (griddepcontrol.launch_dependents, SASS PREEXIT) or exited;
# only griddepcontrol.wait (ACQBULK) orders its reads after that kernel's
# stores. CUTracer's default blocking launches never let the two overlap, and
# with non-blocking launches the producer's stores still land before the
# consumer reads unless something holds them back. So every warp waits a fixed
# delay before every global store: delaying loads would move the consumer's
# read later, and random per-thread delays would leave some stores on time.
# The delay must outlast the host work between the two launches, which
# CUTracer adds to: on GB200, 10 and 100 us reproduced none of the four PDL
# races of a PDL microbenchmark (0 of 24 attempts; the consumer started
# 0.1-0.8 ms after the producer ended), while 300 us, 1 ms and 3 ms reproduced
# each in 3 of 3 attempts, and its two correct variants stayed clean. Every
# run skips CPU call stacks because a slower launch closes the window too.
# PDL inside a CUDA graph does not overlap under CUTracer, so graph launches
# alone do not make the mode apply. pdl runs second: a plan decides from the
# control arms that ran before it whether any launch uses PDL, so a program
# without PDL never pays for its control arm, and it comes before isolate,
# whose search tries every warp.
PDL = StressMode(
    name="pdl",
    summary="with non-blocking launches, a fixed delay on every warp before each "
    "global-memory store; finds a kernel launched with programmatic dependent "
    "launch (PDL) that reads an earlier kernel's output before it is written "
    "(skipped when no launch uses PDL)",
    delay_ladder_ns=(300_000, 1_000_000),
    attempts_per_delay=2,
    kernel_timeout_s=0,
    hang_is_bug=False,
    delay_patterns=GLOBAL_STORE_PATTERNS,
    isolate_by=None,
    delay_mode="fixed",
    nonblocking_launches=True,
    needs_pdl=True,
    points="enable prob 1, the same fixed delay on every warp",
    notes="every run, control arm included, lets launches overlap "
    "(--nonblocking-launches, --cpu-callstack 0); skipped unless a launch uses "
    "programmatic dependent launch",
)


# TODO: Add modes as new races need them. Each mode above delays what the race
# it was calibrated on needed. A race between instructions none of them delays
# (for example distributed shared memory) needs a new mode, with its ladder and
# attempts calibrated on a race it reproduces; widening an existing mode's
# patterns would change what that mode was calibrated for. The essential points
# of a confirmed finding (`--confirm`) name the instructions a race needed
# delayed.
def cuda_modes() -> dict[str, StressMode]:
    """The modes of the default platform (--device cuda), in the order a
    multi-mode search runs them."""
    return {mode.name: mode for mode in (LDS, PDL, STS, RANDOM, ISOLATE, BAR)}


def get_modes(platform: str = DEFAULT_DEVICE) -> dict[str, StressMode]:
    """Every mode of `platform` (--device) by name, in the order a multi-mode
    search runs them (the default plan runs those `in_default_plan`)."""
    return get_platform(platform).stress_modes()


def get_mode(name: str, platform: str = DEFAULT_DEVICE) -> StressMode:
    modes = get_modes(platform)
    if name not in modes:
        raise ValueError(f"unknown stress mode {name!r}; known: {', '.join(modes)}")
    return modes[name]
