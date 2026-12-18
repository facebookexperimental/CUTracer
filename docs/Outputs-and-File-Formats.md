## Main Tool Log 🗒️

- Filename: `cutracer_main_YYYYMMDD_HHMMSS_<pid>.log`, one per process
- Contents: Initialization, kernel launch lines (ctx, grid/block sizes, kernel checksum), analysis messages.

## Per-kernel Trace Log 🧾

- Filename: `kernel_<checksum>_iter<idx>_pid<pid>_<mangled_name>.{log,ndjson,ndjson.zst,clp}`
- `<idx>` counts the launches of the kernel in its process and `<pid>` is that process's ID, so processes that share the output directory, such as the ranks of a distributed job, write separate files.
- Purpose: Detailed per-kernel trace output (register, memory, TMA, or opcode records) when relevant instrumentation modes are active.
- The file extension depends on the trace format selected via `CUTRACER_TRACE_FORMAT` (see below).
- With the [runtime identity manifest](#runtime-identity-manifest-) enabled, a launch that has a launch record is written to `capture_<launch>.{log,ndjson,ndjson.zst,clp}` instead, where `<launch>` is that record's key.
- An NDJSON trace ends with a `capture_completion` record: `status` is `complete` only when the kernel completed, the channel drained, no record was dropped and `errors` is empty. A CUDA graph node's trace completes with the `cuGraphLaunch` that ran it: NVBit reports each kernel node while the launching thread is inside that call, so a node reported by that thread for that stream belongs to the launch, and once the graph has completed and the channel has drained its trace is complete. A node reported outside such a call (another thread or stream, or no graph launch in progress) cannot be tied to a launch and its trace keeps the error `graph_launch_completion_unverified`.
- NVBit sets a graph node's tool argument at the node's first launch and keeps it, so a replayed node's records carry the launch id of that first launch. CUTracer writes such records into the trace of the node's launch in flight. When two launches of one node are in flight at once (possible with `--nonblocking-launches`), their records cannot be told apart and both traces carry the error `graph_node_launches_overlap`.

## Histogram CSV 📄

- Filename: `kernel_<checksum>_iter<idx>_pid<pid>_<mangled_name>_hist.csv`
- Columns:
  - `warp_id` (int): Global warp ID.
  - `region_id` (int): Region ordinal within the warp (clock-to-clock segment).
  - `instruction` (str): SASS mnemonic (with dot modifiers), extracted from static decoding.
  - `count` (int): Occurrence count in the region.

Example rows:
```
warp_id,region_id,instruction,count
0,0,LDG.E.SYS,64
0,0,IMAD.MOV.U32,32
```

## Trace Format 📁

CUTracer supports multiple trace output formats, controlled by `CUTRACER_TRACE_FORMAT` (accepts string names or numeric values). See [Configuration](Configuration.md#output-configuration) for full details.

| String | Numeric | Format | Extension | Description |
|--------|---------|--------|-----------|-------------|
| `text` | `0` | Text | `.log` | Plain-text, human-readable |
| `zstd` | `1` | NDJSON + Zstd | `.ndjson.zst` | Compressed Newline-Delimited JSON. Compression level controlled by `CUTRACER_ZSTD_LEVEL` (default 9) |
| `ndjson` | `2` | NDJSON | `.ndjson` | **Default**. Uncompressed NDJSON, useful for debugging format issues |
| `clp` | `3` | CLP Archive | `.clp` | First writes `.ndjson`, then converts to CLP archive via `clp-s` and removes the intermediate `.ndjson` file |

> **Deprecated:** The old `TRACE_FORMAT_NDJSON` env var is still accepted as a fallback but will print a deprecation notice.

### NDJSON Record Types

Each line in an NDJSON trace file is a self-contained JSON object. The `type` field identifies the record kind:

| `type` value | Instrumentation Mode | Key Fields |
|--------------|---------------------|------------|
| `"reg_trace"` | `reg_trace` | `regs[reg][thread]`, `regs_indices`, `uregs`, `uregs_indices` |
| `"mem_addr_trace"` | `mem_addr_trace` | `addrs[32]`, `ipoint` (`"B"`, or `"A"` when the hook is moved after the instruction), optional DSM attribution fields |
| `"mem_value_trace"` | `mem_value_trace` | `addrs[32]`, `values[32][N]`, `mem_space`, `is_load`, `access_size`, `ipoint` (`"A"`, or `"B"` when the hook is moved before the instruction) |
| `"load_value_trace"` | `load_value_trace` | `values[32][N]` (N = 1, or 2 for an 8-byte value; an atomic's old value), `ipoint` (always `"A"`) |
| `"opcode_only"` | `opcode_only` | (common fields only) |
| `"tma_trace"` | `tma_trace` | `tma_param_size`, `tma_transfer_info`, `desc_addr` (older traces: `desc_raw[16]`) |

All records share common fields: `ctx`, `grid_launch_id`, `cta`, `warp`, `opcode_id`, `pc`, `sass`, `trace_index`, `timestamp`.

`opcode_id` names the record's instruction: its index in the launch root, or, for an instruction of a separate device function the root calls (for example a `__noinline__` function compiled with relocatable device code and called through `CALL.ABS`), an id from that function's own range, which starts at 2^30. Subroutines inside the root's own code keep root indices. The kernel metadata header lists every instrumented device function under `device_functions`, with its `func_addr`, `opcode_id_base`, `instruction_count` and an instruction table keyed, like `instructions`, by the ids its records carry; such a record's `pc` is an offset within that device function. NVBit does not always report a module's device functions (it can miss them after the module is unloaded and loaded again), so an executed `CALL.ABS` whose target is not the `func_addr` of a listed function, or a call through a register, ran uninstrumented. In traces written before `device_functions` existed, a callee's records carry its callee-local index, indistinguishable from a root index.

`instrument_ipoints` in the header gives the resolved capture position, `BEFORE` or `AFTER` the instruction executes, of each enabled `reg_trace`, `mem_addr_trace`, `mem_value_trace`, `tma_trace` and `load_value_trace` hook. `CUTRACER_INSTRUMENT_IPOINT` and `CUTRACER_INSTRUMENT_IPOINT_UNIFORM` can move all of them but `tma_trace` (always before) and `load_value_trace` (always after); the `ipoint` of an address or value record says the same. With `load_value_trace`, `capture_config.load_value_opcodes` lists the launch root's instructions it records; each of its records follows the `reg_trace` record of the same execution in its warp.

[Instrumentation plan](Instrumentation-Plans.md#output) captures contain
`plan_observation` records instead, between a `plan_applied` record after the
header and a `plan_capture_completion` record before the footer.

### `mem_addr_trace` DSM attribution

Current SM90+ captures add these backward-compatible fields:

| Field | Meaning |
| --- | --- |
| `static_memory_space` | NVBit's static memory-space value; diagnostic only for generic `ST.E` |
| `cluster_attribution` | `supported`, `unsupported_arch`, or `unavailable` |
| `cluster_shared_mask` | Active lanes whose effective address belongs to cluster shared memory |
| `issuer_cluster_rank` | Issuing CTA's linear rank in the dynamic cluster |
| `target_cluster_ranks[32]` | Target rank per lane; inactive/non-DSM lanes use `4294967295` |

The rank vector is serialized only when attribution is `supported`. It remains
fixed-width so element `N` always describes lane `N`; use `active_mask` and
`cluster_shared_mask` to select meaningful lanes. Older traces omit all of
these fields and remain valid.

Kernel metadata records cluster geometry once per launch as `cluster_dim`,
`cluster_size`, and `cluster_dim_source` (`launch_attribute`,
`required_function_attribute`, or `unknown`). Direct and CUDA Graph launches
share this contract.

When the runtime identity manifest is enabled, the kernel metadata header also
carries `runtime_identity`: the same launch record that the manifest writes.

Kernel metadata and kernel launch events also describe how the kernel was
launched:

- `launch_attributes` (direct launches): the attributes passed to
  `cuLaunchKernelEx`, or `cooperative` for `cuLaunchCooperativeKernel`. Only
  attributes the launch set appear, so `{}` means none. A PDL launch has
  `programmatic_stream_serialization: true`; `programmatic_event.event` is the
  `CUevent` handle a consumer on another stream waits on. Ids this build does
  not decode are listed under `unrecognized`.
- `captured_launch_attributes` (CUDA graph node launches): the attributes of the
  stream-captured launch that made the function's node. NVBit reports no node
  attributes, and capture turns PDL into a programmatic graph edge. Absent when
  the function was not captured, was captured with different attributes, or
  its node came from the graph API.
- `function_attributes`: `cuFuncGetAttribute` values that affect the launch
  (dynamic shared memory, carveout with `-1` meaning no preference, required and
  non-portable cluster sizes, scheduling policy). Attributes the driver cannot
  report are left out.
- `nonblocking_launches`: whether CUTracer ran with `--nonblocking-launches`.
  Without it CUTracer waits for the device around every direct launch, so a PDL
  launch cannot overlap its predecessor.

A missing key means unknown, for example in traces written before these fields
existed.

### NDJSON Example

```json
{"type":"reg_trace","ctx":"0x5591abcd","grid_launch_id":1,"cta":[0,0,0],"warp":0,"opcode_id":42,"pc":"0x43d0","sass":"HGMMA.64x128x32 ...","trace_index":7,"timestamp":1234567890,"regs":[[1,2,3,...]],"regs_indices":[4,5],"uregs":[100],"uregs_indices":[7]}
```

## Kernel Events NDJSON 🚀

Enabled by `CUTRACER_KERNEL_EVENTS` (see [Configuration](Configuration.md#kernel-metadata-events-ndjson)).
This is a **separate** NDJSON file (not the per-kernel trace) that records
metadata about every kernel launch — useful for offline correlation, callstack
analysis, and dedup studies.

- Filename: `cutracer_kernel_events_YYYYMMDD_HHMMSS_<pid>.ndjson`, one per process
  (placed under `CUTRACER_OUTPUT_DIR` if set, otherwise the working directory)
- Writer: `g_kernel_events_writer` in `src/cutracer.cu`
  (output produced by `src/trace_writer.cpp`)
- Format: NDJSON, one JSON object per line, always uncompressed

### Record types

| `type` value | When emitted | Key fields |
|--------------|--------------|------------|
| `"kernel_launch"` | Every kernel launch | `kernel_launch_id`, `kernel_name` (demangled), `mangled_name`, `kernel_checksum`, `grid` (`[x,y,z]`), `block` (`[x,y,z]`), `cluster_dim` (`[x,y,z]`, `[1,1,1]` without clusters), `cluster_size`, `nregs`, `shmem`, `stream_id`, `launch_attributes` or `captured_launch_attributes`, `function_attributes`, `nonblocking_launches` (see kernel metadata above) |
| `"callstack_def"` | First time a unique CPU callstack is seen (mode=`dedup`) | `callstack_id` (hex hash), `frames` (array of strings), `source` |

`kernel_name` remains the human-readable demangled name. `mangled_name` is the
exact CUDA symbol used when another tool, such as Compute Sanitizer, requires a
vendor-facing kernel filter. Readers accept legacy events without this field,
but such events cannot safely drive a pinned Compute Sanitizer run.

Mode-specific fields on `kernel_launch`:

- `dedup` — adds `callstack_id` (or `null`); `callstack_def` records are
  emitted exactly once per distinct callstack.
- `full` — embeds the entire callstack inline as `cpu_callstack` (array of
  strings) plus `cpu_callstack_source`.
- `nostack` — no callstack fields are added.

## Runtime Identity Manifest 🪪

Enabled by `CUTRACER_RUNTIME_IDENTITY=1` (see [Configuration](Configuration.md#runtime-identity-manifest)).
The manifest records what actually ran, from CUDA and NVBit callbacks, so a
trace can be bound to the exact binary and launch that produced it.

- Filename: `cutracer_runtime_<pid>_<nonce>.ndjson`, created exclusively
  under `CUTRACER_OUTPUT_DIR` if set, otherwise the working directory
- Format: NDJSON with sorted keys. Every line is
  `{"schema": "cutracer.runtime/v1", "process": <key>, "sequence": <n>, "type": <type>, "data": {...}}`
- Keys (`process`, `context`, `module`, `function`, `launch`) are SHA-256
  digests of the identifying record, so equal handles reused by the driver
  get distinct keys

| `type` value | When emitted | Key fields in `data` |
|--------------|--------------|----------------------|
| `"process_start"` | Tool initialization | `pid`, `parent_pid`, `start_ticks`, `boot_id`, `nonce`, `tool_sha256` (SHA-256 of the loaded tool), unauthenticated `run_hint`, `worker_hint`, `rank_hint`, `world_size_hint` |
| `"context_begin"` / `"context_end"` | CUDA context creation and teardown | `context`, `handle`; `incomplete_launches` at the end |
| `"module_begin"` / `"module_end"` | Module load, or the first launch from a module loaded before the tool | `module`, `context`, `handle`, `load_observed`, `api` |
| `"function"` | First launch of a function | `function`, `function_handle`, `entry`, `cubin_sha256` of the dumped CUBIN bytes, `instructions` (`pc`, `bytes`, `opcode_index`, `sass` per instruction), `module_load_observed`, `device_uuid`, `sm_family`, CUDA binary and driver versions |
| `"launch"` | Every direct launch or graph node launch | `launch`, `launch_id`, `kernel_ordinal`, `grid`, `block`, `cluster_dim`, `cluster_dim_source`, `launch_kind`, `graph_invocation`, `capture_selected`, `device_uuid`; `group_tags` when `CUTRACER_GROUP_TAGS` is set (null, with `group_tags_error`, when it does not parse) |
| `"driver_completion"` | The launch's CUDA completion was observed | `launch`, `launch_id`, `context`, `kernel_completed`, `channel_drained`, `trace_footer_required` |
| `"launch_incomplete"` | A context ended before a launch completed | `launch`, `reason` |
| `"stream_order"` | A call that succeeded and can order work between kernel launches (see below) | `call`, `context`, `thread`, `t0_ns`, and per call `launch`, `stream`, `event`, `flags`, `launch_attributes`, `graph_invocation` |
| `"gap"` | Identity could not be established | `reason` |
| `"plan_loaded"` | An [instrumentation plan](Instrumentation-Plans.md) was loaded | `plan_id`, `canonical`, `canonical_sha256`, `file_sha256` |
| `"plan_applied"`, `"plan_capture_completion"` | A plan launch was bound or finished | Same as the trace records of the same name |
| `"plan_gap"`, `"plan_error"` | A context ended with unfinished plan captures, or plan capture was disabled | `reason` |
| `"memory_create"`, `"memory_import"`, `"multicast_create"` | `cuMemCreate`, `cuMemImportFromShareableHandle` or `cuMulticastCreate` returned success | `allocation` or `multicast` (a key per lifetime), `handle`, `context`; `size`, `location` (`type`, `id`, `device`) and `handle_types` of a creation; `shareable` of an import; `size`, `num_devices` of a multicast object |
| `"memory_export"`, `"memory_release"` | `cuMemExportToShareableHandle` or `cuMemRelease` returned success | `handle`, `object` (the key the handle was created with, null when the creation was not recorded), `object_kind`; `shareable` of an export |
| `"memory_map"` | `cuMemMap` returned success | `mapping` (a key per lifetime), `va`, `size`, `offset`, `handle`, `object`, `object_kind` (`allocation` or `multicast`); `replaced_mappings` when the range overlapped mappings whose end was not recorded |
| `"memory_access"` | `cuMemSetAccess` returned success | `va`, `size`, `mappings` the range overlaps, `grants` (`location`, `flags` per access descriptor) |
| `"memory_alloc"` | `cuMemAlloc` returned success | `mapping`, `allocation`, `va`, `size`, `device` |
| `"ipc_export"` | `cuIpcGetMemHandle` returned success | `pointer`, `handle_sha256`, `va` and `size` of the allocation holding `pointer` (`range_known`), `mappings` |
| `"ipc_open"` | `cuIpcOpenMemHandle` returned success | `mapping`, `va`, `size`, `handle_sha256`, `flags` |
| `"memory_unmap"`, `"memory_free"`, `"ipc_close"` | `cuMemUnmap`, `cuMemFree`, `cuMemFreeAsync` or `cuIpcCloseMemHandle` was called (`phase: "call"`) and returned (`phase: "return"`, `result`) | `va`, `size`, `mappings` as of the call; `stream_ordered: true` for `cuMemFreeAsync` (including its per-thread variant) |
| `"multicast_add_device"`, `"multicast_bind"`, `"multicast_unbind"` | `cuMulticastAddDevice`, `cuMulticastBindMem`/`cuMulticastBindAddr` returned success; `cuMulticastUnbind` was called and returned (`phase`, `result`) | `handle`, `object`, `device`; a bind's `mc_offset`, `size` and either `allocation` with `mem_offset` or `va` with `mappings` |
| `"stream_synchronize"`, `"context_synchronize"` | `cuStreamSynchronize` or `cuCtxSynchronize` was called (`phase: "call"`) and returned (`phase: "return"`, `result`) | `context`; `stream_handle` of a stream wait |
| `"process_end"` | Tool termination | `pending_launches`, `live_contexts`, `has_gaps` |

The manifest contains host and device identifiers (process IDs, boot ID and
GPU UUID). Driver completion is recorded separately from trace completion: a
trace is complete only when its own `capture_completion` footer says so.

- The memory records say what the program asked of the driver: which physical allocations it created, imported, exported and released, which address ranges map them (`cuMemMap`, `cuMemAlloc`, `cuIpcOpenMemHandle`), and which allocations a multicast object binds. Every allocation, multicast object and mapping gets a key per lifetime, so a handle value or address range the driver reuses names a new object; a handle created before the tool started, or through an API that is not recorded (pitched, managed and stream-ordered allocations), appears with a null `object`. A record that creates something is written after the call returns success. A mapping teardown is recorded at call and return. Both phases name the mappings seen at entry, even if the driver has since reused the address. A successful `cuMemRelease` likewise names the handle lifetime at entry. A successful `cuMemFreeAsync` ends the ledger's view of a tracked allocation at enqueue. It does not prove that the GPU has executed the free. A new mapping lists any overlapping live keys it displaces in `replaced_mappings`. `cuMemAlloc` ranges and IPC imports also end with their context. An IPC handle or a fabric handle is recorded as the SHA-256 of its bytes, the same in the exporting and the importing process; a POSIX file descriptor is recorded as its number, which names nothing outside its process.
- A host wait that returns `CUDA_SUCCESS` shows that the work issued to its stream (or, for `cuCtxSynchronize`, to its context) before its call record has completed; with `--nonblocking-launches` it can precede the launch's own `driver_completion` record. Waits the tool makes itself are not recorded.
- Every direct launch also carries `stream_mem_sync_domain`: the memory synchronization domain (`domain`) and domain map (`map`) of the stream it was launched into, or null when the driver does not report them. Attributes the launch itself passed are recorded with its trace (`launch_attributes`) and take precedence.
- `group_tags` is the object `{run_id, attempt_id, communicator_generation, collective_sequence}` the program gave the launch (see [Configuration](Configuration.md#runtime-identity-manifest)). Equal tags in two processes say that the program meant their launches as one collective step; they are not evidence that either launch ran before, after or with the other. `device_uuid` is the GPU of the launch's context, the same value as its function record's.
- `stream_order` records give what CUDA enforces between launches, one per call, in the order the driver took each host thread's calls (`thread` is the kernel thread id; `t0_ns` and, except for launches, `t1_ns` are `CLOCK_MONOTONIC` times at the call's entry and exit). `call` is `launch` (a direct launch, written with its launch record before the driver call: `launch` is that record's key, `launch_attributes` its attributes, including `programmatic_stream_serialization`, `programmatic_event` and `launch_completion_event`), `captured_launch` (a launch issued into a stream capture, which runs only when its graph does), `graph_launch` (`graph_invocation` matches the `graph_invocation` of its kernel nodes' launch records), `event_record`, `stream_wait_event`, `event_destroy`, `ipc_event_get`, `ipc_event_open`, `event_synchronize`, `stream_synchronize`, `context_synchronize`, `event_query` and `stream_query` (only when they returned success, so the host saw the work done), `capture_begin`, `capture_end`, `capture_dependencies`, or `other` (`api` names any other call that may order work: memory copies and sets, host functions, stream memory operations, stream-ordered allocation, prefetches). `stream` gives the call's stream: `handle`, whether handle 0 meant the `legacy` or the calling thread's `per_thread` stream, its unique `id` and `non_blocking` flag (null while it captures), and `capture` (`status` and `id`). Calls made inside CUTracer and calls that failed are not recorded.
- A launch made with a CUDA runtime `CUkernel` is recorded under the
  context's `CUfunction`, the handle NVBit reports for graph nodes.
- A graph node takes its cluster geometry from graph construction. When one
  function was captured with different cluster shapes, its graph launches
  report `cluster_dim_source: "unknown"`.
- After a module unload, the driver can hand the same `CUfunction` value to a
  function of a later module. NVBit keeps per-handle state across that reuse,
  so such a launch runs uninstrumented, gets no trace and no launch record,
  and the manifest records a `gap`.
- Every launched function is inspected once per module lifetime, selected or
  not: its instructions are walked and its CUBIN is dumped.

## Warp Status NDJSON 🧭

With `-a deadlock_detection` and an NDJSON trace format, CUTracer appends a snapshot of the launch's warps to `<kernel log basename>_warp_status_summary.ndjson`, one JSON object per line. The file is appended to across runs.

- The online hang check writes one at its first stalled check and one when it ends the kernel. The kernel and no-data timeouts write one when they end it.
- Each snapshot has `kernel_launch_id`, `warp_statistics` (grid, block and finished, active and never-executed warps), `active_warps` (per-warp state, loop and last instruction; `status` is `LOOPING`, `BARRIER`, `SILENT` or `PROGRESSING`) and `trigger`:

| `trigger` field | Meaning |
|---|---|
| `source` | `hang_check`, `kernel_timeout` or `no_data_timeout` |
| `terminating` | true for the snapshot written as CUTracer ends the kernel |
| `stalled_checks` | consecutive hang checks without progress so far |
| `stalled_ms` | how long that run of checks has lasted |

A `hang_check` snapshot with `terminating: true` means the check saw no progress for `--hang-check-hits` checks over at least `--hang-min-stall-s`.

## Delay Config JSON 🔀

When using the `random_delay` analysis with `CUTRACER_DELAY_DUMP_PATH`, CUTracer writes a delay configuration JSON file for deterministic replay. This file is consumed by `CUTRACER_DELAY_LOAD_PATH`.

- Filename: user-specified via `CUTRACER_DELAY_DUMP_PATH`
- Written after each newly instrumented kernel and when the last CUDA context ends. All processes of a run write the same file: when the file's `seed` and `delay_ns` match their own, they add their kernels to it under the lock `<path>.lock`, otherwise they replace it.
- See [Analyses](Analyses.md#data-race-detection-random_delay) for the full schema and dump/replay workflow.

Top-level structure:
```json
{
  "version": "1.0",
  "delay_ns": 10000,
  "seed": 4242,
  "kernels": {
    "<kernel_name>_<checksum>": {
      "kernel_name": "matmul_kernel",
      "kernel_checksum": "7fa21c3",
      "timestamp": "2026-02-03T21:15:21.567",
      "instrumentation_points": {
        "10192": { "pc": 10192, "sass": "SYNCS.PHASECHK...", "delay": 10000, "on": true },
        "10864": { "pc": 10864, "sass": "WARPGROUP.DEPBAR...", "delay": 10000, "on": false }
      }
    }
  }
}
```

## Output Directory 📂

By default, all output files are written to the traced process's current working directory.

Set `CUTRACER_OUTPUT_DIR` to redirect trace files (per-kernel logs, histograms) to a custom directory. The directory must already exist and be writable. See [Configuration](Configuration.md#output-configuration).

## Notes 📝
- When `CUTRACER_OUTPUT_DIR` is set, per-kernel trace files and histogram CSVs are prefixed with that directory path. The main tool log (`cutracer_main_*.log`) is always written to the current working directory.
- `<checksum>` is an FNV-1a hash of the kernel name + all SASS instructions (hex string), providing robust kernel identification across recompilations.
- `<idx>` is a per-kernel iteration counter that distinguishes repeated launches of the same kernel.
- `<mangled_name>` is truncated to 150 characters in filenames for readability.
- Use the Python CLI tools (`cutracer validate`, `cutracer query`) to read and process NDJSON and Zstd-compressed trace files.
