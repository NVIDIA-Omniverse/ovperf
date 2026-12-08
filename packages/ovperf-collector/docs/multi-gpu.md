# Multi-GPU collection

The Python wrapper loads only a native library of its own major and minor
version.

Select physical devices at initialization with Python `gpu_devices`, C++
`Config::gpu_devices`, or repeatable C `ovpc_config_entry_gpu_device` entries.
Use full `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` UUIDs or qualified
`pci:0000:01:00.0` identifiers. Obtain the actual values with
`nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader`.

Omitting selection observes all NVML-accessible devices. CUDA-visible ordinals
are not NVML ordinals. `CUDA_VISIBLE_DEVICES` and `NVIDIA_VISIBLE_DEVICES` are
recorded as provenance, including explicit empty values. Device utilization
includes other processes on the selected device.

```python
import ovperf_collector as pc

# Replace with this machine's PCI locations, or use its full GPU UUIDs.
assert pc.init(gpu_devices=["pci:0000:01:00.0", "pci:0000:02:00.0"]) == pc.OK
snapshot = pc.snapshot(mode="fresh")
print(snapshot["gpu_devices"])
pc.start_collection()
# Run the workload here, or observe it in another process.
pc.stop_collection()
pc.export_csv("samples.csv", include_context=True)
pc.export_summary_csv("summary.csv", include_context=True)
pc.export_parquet("samples.parquet")  # requires optional pyarrow dependency
pc.shutdown()
```

Empty, ordinal, abbreviated UUID, MIG-instance, unknown, ambiguous, duplicate,
and GPU-disabled selections fail. A nested owner can repeat the same resolved
set, including through PCI aliases. A conflicting explicit set acquires no
reference. Omitted selection keeps the first owner's configuration. Explicit
selection uses an extensible native configuration key; the flat `ovpc_config`
structure has no device field.

The bundled validation tools in `tools/multi_gpu_*.py` run on Linux.
Windows supports the native selection and manifest APIs above; driver limitations
(such as unavailable WDDM process memory) are described in [platforms](platforms.md).

## Identity and exports

`gpu_devices` records selection mode, requested selectors, inventory count and
completeness, diagnostics, the 16-device capacity, and selected entries. Each
entry includes canonical `id`, `identity_kind`, `identity_stable`, actual UUID
and PCI location when available, `nvml_index`, and `series_prefix`.
Metric names use `gpu.<nvml_index>`, for example `gpu.0.memory.used_bytes`.
Selecting only inventory index 3 retains `gpu.3`; selection order and CUDA
visibility do not renumber devices. NVML indices are run-local labels, not stable
physical identities or CUDA ordinals. Join runs by UUID, or by PCI location with
its location-based limitations. PCI identity does not identify a replacement card.
`hardware.gpus[].pci_bus_id` retains the actual PCI location, or null when
unavailable. The manifest maps every index prefix to its UUID and PCI location,
even when PCI queries fail or two devices report the same PCI address.

Consumers should read `series_prefix` from the manifest instead of building
it from PCI. CSV consumers needing physical identity must retain the context
companion (`include_context=True`).

For example, a device entry maps the short name to its hardware:

```json
{"nvml_index": 0, "series_prefix": "gpu.0", "pci_bus_id": "00000000:01:00.0",
 "uuid": "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"}
```

In Nsight Systems, the `ovperf_collector.gpu_devices:<JSON>` mark under the
collector's NVTX domain contains this mapping at each recording start. Join
hardware and manifest entries by their NVML index only within the same
document; that index is not a stable ID.

Owned snapshots retain their manifest after shutdown or another initialization.
Whole-run/session JSON and hardware context include it. Parquet carries a
`gpu_devices` metadata field. With `include_context=True`, each CSV writer
also writes `<path>.metadata.json` from the same owned run document as its rows.
Either file failure raises; the two-file bundle is not atomically published.
Default CSV columns and context-free behavior remain unchanged.

NVTX counter mirroring emits `ovperf_collector.gpu_devices:<JSON>` once per
recording start, including restarts. Counter names use their `gpu.<nvml_index>`
prefix.

## Process memory and completeness

Each `(device, PID)` is independent. Compute/graphics duplicates on one device
contribute the maximum reported memory once only when both queries succeed
and every duplicate memory value is available. An unavailable driver value
never becomes zero or a huge sentinel measurement. These are driver-reported
PIDs and allocations; they do not establish unique physical-page ownership or
per-process GPU utilization. MIG-instance attribution is not supported.

When any process-memory consumer is enabled, four automatic diagnostic metrics
share its acquisition at the fastest enabled consumer rate:

- `gpu.<device>.process.compute_status_code`
- `gpu.<device>.process.graphics_status_code`
- `gpu.<device>.process.complete_code`
- `gpu.<device>.process.observed_count`

These companions are resolved from the enabled consumers and do not cause an
additional process-list query. `complete_code` is 1 for complete enumeration
and 0 for incomplete enumeration. Both source status codes use unit `code`,
as does completeness; `observed_count` uses unit `count`.
Source status 0 means success; positive values are
NVML errors, including insufficient size after bounded retries and allocation
failure. A missing API is -1. A reusable process buffer allows at most four
attempts per source and is bounded at 65,536 source entries.
At most 64 PIDs per device are published in a poll/history registration set,
reserving the first entry for the collector PID; capacity loss makes
completeness false. Partial source failure makes memory unavailable even for
PIDs returned by the successful source. With process-memory collection enabled,
`query_status_code` summarizes complete, empty, partial, failed, or truncated
queries, and the collector PID’s `active_count` tracks activity independently
of memory availability.

Complete empty lists yield attributed zero. Incomplete enumeration suppresses
full attributed/residual totals. Residual is device-used minus attributed
memory; it can be negative because the underlying queries are sequential and
allocations can be shared. Missing refreshes invalidate previous observations
without erasing history or fabricating fresh samples.

## Aggregates

`tools/multi_gpu_check.py::snapshot_totals` demonstrates complete fresh-snapshot
memory sums with acquisition timestamps. Every selected device must contribute.
Its optional PID sum requires verified PID scope and complete enumeration;
duplicate device/PID pairs are counted once. Missing data invalidates the full
sum. A verified PID mapping must contain every selected device: an explicit
empty list means verified no workload PIDs on that device, while an omitted
entry means unknown coverage and makes the total unavailable. Do not add attributed/reserved bytes to used memory, sum utilization
percentages, or sum independently timed per-device peaks.

## Local workload validation

The harness runs in an environment with ovperf-collector and `psutil`. Its two
bundled profiles use PyTorch in an explicitly supplied CUDA Python environment;
PyTorch is not a collector runtime dependency. Run these commands from the
repository root:

```bash
python packages/ovperf-collector/tools/multi_gpu_check.py \
  --gpu-devices "$GPU_UUID_0,$GPU_UUID_1" --require-multi-gpu \
  --output /absolute/new-output-directory \
  --profile synthetic --workload-python /path/to/cuda-env/bin/python
```

`synthetic` uses one PID on both GPUs. `workers` uses two independent torchrun
ranks, one GPU each. Both run bounded CUDA matrix workloads and record their
physical UUID/PID placement. `--timeout` defaults to 600 seconds.

For any external application, pass its command after `--`:

```bash
python packages/ovperf-collector/tools/multi_gpu_check.py \
  --gpu-devices "$GPU_UUID_0,$GPU_UUID_1" --require-multi-gpu \
  --output /absolute/new-output-directory \
  --workload-cwd /path/to/application \
  -- ./python.sh benchmark.py --application-option value
```

The default working directory is the caller's directory. Relative executable,
script, and asset paths resolve there, or under `--workload-cwd` when supplied.
Arguments are passed directly without a shell. The raw-command path preserves
the caller's CUDA visibility; the bundled profiles set it to the selected UUIDs.
The child receives `OVPC_WORKLOAD_OUTPUT`, an absolute, created `<output>/native`
directory where a workload wrapper can save application results.

Application-specific launch configuration, assets, output parsing, and success
criteria belong in that external wrapper. It must exit nonzero if its benchmark
fails or required results are absent, even if its underlying runtime exits zero.
The observer validates collector observations and exit status; it does not
certify application-specific benchmark phases or FPS. It retains argv, working
directory, selected visibility provenance, logs, exit status, PID/start/rank
identities, snapshots, JSON, and CSV context. A workload must remain active long
enough for its PID memory to be observed on every selected GPU.

## Two-GPU validation

`tools/multi_gpu_ci.py` runs both bundled profiles and audits their output. It
needs a Linux host with exactly two physical NVIDIA GPUs and `nvidia-smi`; MIG
instances do not satisfy it. Run it from the package directory, with a new
output directory:

```bash
python tools/multi_gpu_ci.py \
  --workload-python /absolute/cuda-environment/bin/python \
  --output /absolute/new-results-directory
```

It runs a single PID on both GPUs and two independently placed torchrun workers.
It validates CUDA UUID/PID declarations against collector observations, memory
and utilization samples, process source success/completeness, fresh snapshots,
PID-memory sums, residual arithmetic, and CSV identity companions. It writes
`validation.json` and exits 0 only when both profiles pass; missing hardware
fails instead of skipping. In a container, share the host PID namespace
(`--pid=host` for Docker) so NVML driver PIDs match the workload PIDs. The
dedicated `mgpu` Nsight test (`tests/test_nsys_capture.py`) requires both
physical-device memory/utilization counters and identity marks after recording
restarts.

Layouts of more than two devices and the discovery limit are covered by tests
against a scripted NVML. GPM metrics need a GPU and a driver that support them
on every selected device.

## Performance regression checks

Hardware-independent tests enforce one acquisition per enabled source and
selected device for 1/2/4/8 GPU layouts, including metric aliases and automatic
diagnostics. Cached snapshots and run exports add no NVML polls. The capped
retention test accelerates registered GPU/PID series at 1/2/8 GPUs, verifies
that RSS plateaus after warmup, and checks that late data survives decimation.
These tests preserve the existing per-metric `max_samples` behavior.

`tools/multi_gpu_perf.py` compares separately built reference and candidate
libraries and Python wrappers on the same machine. The reference must be a
build with GPU selection.

The CUDA workload always uses both physical GPUs. Seven paired repetitions
measure observing one and two GPUs, with two reference controls per candidate
and alternating order. Both builds use 10 Hz, `max_samples=2048`, GPM off, and
NVTX off. The workload warms CUDA for three seconds with 4096-square matrix
operations on both devices before signaling ready. Observer CPU time is
normalized to the steady workload interval; initialization is separate. RSS is
the isolated observer process's resident size. Fresh-snapshot p50/p95 are
measured after periodic collection stops, while CUDA allocations remain alive.
Export time includes writing one JSON document. Cadence and workload throughput
are retained with revisions, native hashes, workload identity, and every trial.
The harness copies both scripts into its output directory before measurement.

To run it, build both revisions in Release mode, then run from the repository
root (the workload Python must have a CUDA build of PyTorch):

```bash
python packages/ovperf-collector/tools/multi_gpu_perf.py \
  --reference-source /path/to/reference/packages/ovperf-collector/src \
  --reference-library /path/to/reference/build/libovperf_collector.so.0 \
  --reference-revision REFERENCE_SHA \
  --candidate-library packages/ovperf-collector/build/libovperf_collector.so.0 \
  --candidate-revision CANDIDATE_SHA \
  --workload-python /path/to/cuda-env/bin/python \
  --output /path/to/new-results-directory
```

For each metric, the regression envelope is twice the largest absolute
reference/reference log ratio (at least one RSS page). Candidate measurements
cannot widen it. Seven consistent candidate exceedances fail; a median
exceedance without seven consistent pairs is inconclusive. Throughput-control
noise above the existing 3% host-gate ceiling is also inconclusive. Exit codes
are 0 for no detected regression at the reported sensitivity, 1 for regression
or invalid/incomplete data, and 2 for inconclusive. Do not treat exit 2 as
a pass. Review each metric's reported envelope: this is not an absolute CPU/RAM
budget or a claim of zero overhead.

This comparison does not replace the absolute host-workload gate in
`bench/overhead.c`.

### In-process regression scenarios

`tools/multi_gpu_in_process.py` runs four small CUDA cases on exactly two physical
GPUs. `single-process` cases put one collector and one workload PID on both devices.
`distributed` cases use `torchrun --nproc_per_node=2`, one CUDA device and native
collector per rank, separate `rank-N.json` sidecars, and only rank zero writes
`report.json`. Both layouts run with periodic capture off and on.

The collector calls initialize once, warm up outside measurement, take fresh
snapshots around measured batches, optionally start/stop capture, and preserve
`run()` before shutdown. Each worker uses explicit UUID selection and optional
accounting metrics. Gloo coordinates ranks without creating CUDA communication
contexts. Matrix multiplies provide GPU work, with explicit CUDA synchronization
before the after-boundary. Both layouts run with capture off and on.

```bash
python packages/ovperf-collector/tools/multi_gpu_in_process.py \
  --workload-python /path/to/torch-cuda/bin/python \
  --output /tmp/multi-gpu-in-process
```

The driver reopens rank files and validates actual per-PID memory, fresh/available
observations, distinct CUDA UUID placement, complete NVML enumeration, residual
and PID-sum accounting, exported series, snapshot-only empty history, and clean
shutdown. The two-rank case also proves rank one can still query after rank
zero shuts down, with retained history unchanged. It prints observed memory/utilization ranges as well as sample counts.
Missing hardware or rank output fails instead of skipping.
These focused contracts validate the collector lifecycle and attribution; they
do not certify any external application or distributed training performance.
