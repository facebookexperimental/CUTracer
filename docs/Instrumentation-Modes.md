## opcode_only (lightweight) 🪶
- Emits: opcode ID, warp ID, PC, kernel_launch_id, CTA IDs
- Use for: Proton instruction histogram; lowest overhead
- Instrument via: `CUTRACER_INSTRUMENT=opcode_only`
- May be auto-enabled by analyses (see below)

## reg_trace (medium) 🔬
- Emits: per-thread register values (plus unified registers), opcode ID, PC
- Use for: register value tracing and dataflow inspection
- Instrument via: `CUTRACER_INSTRUMENT=reg_trace`

## mem_addr_trace (heavy) 🧠
- Emits: 32-lane memory addresses for memory-reference instructions at
  `IPOINT_BEFORE` by default (`CUTRACER_INSTRUMENT_IPOINT` can move the hook;
  each record's `ipoint` says where it ran)
- On SM90+: also emits static memory space, a cluster-shared lane mask, issuer
  cluster rank, and 32 lane-indexed target CTA ranks. CUDA 12.8 is the minimum
  supported toolkit for this runtime DSM attribution path.
- On pre-SM90: emits `cluster_attribution="unsupported_arch"`; the device
  variant does not reference cluster PTX.
- Use for: memory access pattern analysis
- Instrument via: `CUTRACER_INSTRUMENT=mem_addr_trace`
- Binary channel record size: 456 bytes (320 bytes before DSM attribution).
  NDJSON size varies with numeric values; a supported record retains all 32
  target-rank slots so lane indices remain stable.

## mem_value_trace (heaviest) 💾
- Emits: 32-lane memory addresses **and** values (up to 256 bits per active lane)
- Additional fields: memory space (`GLOBAL`=3, `SHARED`=4, `LOCAL`=1), load/store indicator, access size in bytes
- Use for: detailed data flow analysis, value-level tracing
- Instrument via: `CUTRACER_INSTRUMENT=mem_value_trace`
- Record size: eight words of channel storage per lane; the trace serializes only the words covered by the access.
- Captured at `IPOINT_AFTER` by default, so loaded values are visible; `CUTRACER_INSTRUMENT_IPOINT` can move the hook, and each record's `ipoint` says where it ran
- ⚠️ `mem_value_trace` already includes address information; usually no need to enable both `mem_addr_trace` and `mem_value_trace`

## load_value_trace (light) 🎯
- Emits: the value each strong load (`LD`/`LDG` with `STRONG`: `ld.relaxed`, `ld.acquire`, `ld.volatile`) or value-returning atomic (`ATOM`, `ATOMG`, `ATOMS`) returned, one or two 32-bit words per lane, read from its destination registers after the instruction
- Never reads memory again, so a record holds what the instruction itself returned; an atomic's record holds the old value it read. Weak loads, stores and reductions get no record
- Use for: naming the write a flag or counter read observed (release/acquire hand-offs) without paying for `mem_value_trace` on every memory instruction; pair it with `mem_addr_trace` and `reg_trace`, whose records before the instruction carry its address and operands
- Instrument via: `CUTRACER_INSTRUMENT=reg_trace,mem_addr_trace,load_value_trace`
- Always captured at `IPOINT_AFTER` (its entry in `CUTRACER_INSTRUMENT_IPOINT` is ignored); binary channel record size: 312 bytes (`mem_value_trace`: 1,352)
- The kernel metadata's `capture_config.load_value_opcodes` lists the instructions of the launch root it records

## tma_trace (medium) 📦
- Emits: `tma_param_size`, `tma_transfer_info` (the TMA parameter handle parsed on the host by NVBit's `nvbit_parse_tma_transfer_info()`: bulk/tensor kind, source and destination memory spaces, shared-memory data and mbarrier addresses, the global address of a non-tensor bulk copy (`global_address`) or the tensor map of a tensor copy (`tensor_map_address`), tiled tensor map) and `desc_addr` (the tiled tensor's global address, a stable per-tensor key; for a non-tensor bulk copy, the copy's global address)
- Targets: instructions NVBit classifies as TMA (`isTMAMem()` / `isTMATensor()`): `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UTMAPF`, `UBLKCP`, `UBLKRED`, `UBLKPF`
- Use for: analyzing Tensor Memory Access patterns on Hopper (sm_90) and Blackwell (sm_100+) GPUs
- Instrument via: `CUTRACER_INSTRUMENT=tma_trace`

## random_delay (low overhead) 🔀
- Injects a fixed delay before synchronization instructions (mbarrier try_wait, mbarrier arrive, TMA loads, warpgroup depbar)
- Each instrumentation point is randomly enabled/disabled (50% probability)
- Use for: data race detection by disrupting timing
- Instrument via: `CUTRACER_INSTRUMENT=random_delay` (usually auto-enabled by `CUTRACER_ANALYSIS=random_delay`)
- Requires: `CUTRACER_DELAY_NS` to be set to a positive value

## Combining modes ➕
- `CUTRACER_INSTRUMENT` accepts comma-separated values. Analyses may also enable required modes implicitly.
- `proton_instr_histogram` auto-enables `opcode_only`.
- `deadlock_detection` auto-enables `reg_trace`.
- `random_delay` analysis auto-enables `random_delay` instrumentation.
- ⚠️ Enabling both `mem_addr_trace` and `mem_value_trace` produces a warning; prefer `mem_value_trace` alone if you need value data.
- `load_value_trace` adds only the values of strong loads and atomics to `mem_addr_trace`: use it with `mem_addr_trace` when those are the values you need.

## Notes 📝
- When an analysis auto-enables a mode, you do not need to repeat it in `CUTRACER_INSTRUMENT`.
- Enabling additional modes increases overhead and output volume; prefer the minimal set that satisfies your analysis.
- Use `CUTRACER_INSTR_CATEGORIES` to further narrow instrumentation to specific instruction categories (MMA, TMA, SYNC, MEM, ASYNC, CTRL, FENCE, or `race` for all of them). It narrows every mode above but `random_delay`, the memory modes included. See [Configuration](Configuration.md#instruction-category-filtering).
