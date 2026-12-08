# Omniverse API conventions

This page maps the collector's Omniverse-style C API to its implementation.
Use the [native reference](native-api.md) for signatures and
[lifecycle and timing](lifecycle-and-timing.md) for ownership.

## Implemented surfaces

| Convention | Implementation |
|---|---|
| Typed API status and status-only result | `ovpc_api_status_t`, `ovpc_result_t` |
| Length-bearing borrowed string | `ovpc_string_t` with `ptr` and `length` |
| Thread-local error detail | `ovpc_get_last_error()` |
| Process lifecycle | Reference-counted `ovpc_initialize()` / `ovpc_shutdown()` |
| Explicit recording lifecycle | Reference-counted `ovpc_start_collection()` / `ovpc_stop_collection()` |
| No Python `atexit` shutdown | Owners release their references explicitly |
| Runtime and compile-time version | `ovpc_get_version()`, `OVPC_VERSION_MAJOR/MINOR/PATCH` |
| Deprecation macro | `OVPC_DEPRECATED(msg)` |
| Logging callback, severity and flush | `ovpc_set_log_callback()`, `ovpc_flush_log()`; the callback is registered but this release emits no log events |
| Metric callbacks | Gauge, histogram, span and counter events |
| Callback delivery controls | `ovpc_set_metrics_enabled()`, `ovpc_set_metrics_filter()` |
| Metric names | [Naming convention](naming.md) |
| Python ABI declarations | `src/ovperf_collector/_binding.py`; signatures declared on first native use |
| Python/native version check | `_check_version_skew()` requires a native library of the wrapper's own major and minor version |
| CMake package | `find_package(ovperf_collector)` and `ovperf_collector::ovperf_collector` |

Callback setters are C ABI functions. Python exposes the ctypes declarations
through the private `_binding` module; there are no public high-level Python
callback setters. The [callback example](../examples/05_metric_callbacks.py)
shows how to retain callback objects while registered and unregister them
before releasing those objects.

## Metric-event delivery

| Callback | Trigger |
|---|---|
| Gauge | Valid registered values recorded by the sampler or application, including scope durations |
| Histogram | A recorded scope completion, carrying its duration in milliseconds |
| Span | A recorded scope completion, carrying begin and end timestamps |
| Counter | A frame tick, carrying the batch frame count, including the first baseline tick |

Callbacks observe recording events alongside retained history. They run inline
on the producing thread, outside the registry mutex. Blocking a callback delays
that thread; for periodic readings it delays the sampler. Keep callbacks short,
copy borrowed data before retaining it, and do not call back into the collector.
Lifecycle changes and snapshot captures are explicitly refused from callbacks.

The metrics enable switch and prefix filter apply to callback delivery. They do
not disable automatic source acquisition or remove exported data. Use `metrics`
rules at initialization to control acquisition. Fresh point snapshots emit no
metric callbacks. Log delivery would also be synchronous; `ovpc_flush_log()` has
no queued work to drain. This release emits no log events, so a registered log
callback receives nothing. A call's failure comes back through its return value
and `ovpc_get_last_error()`; an automatic flush's failure is not reported, so
call `ovpc_flush_now()` for a flush status.

## Process ownership

The collector uses a process singleton with no instance handle. Consumers of
the same native library share selected sources, the registry and one sampler.
The first initialization fixes configuration. Later successful joins acquire
references without reconfiguring it; `ALREADY_RUNNING` still acquires a reference.
Collection ownership is separate. The final stop retains results, and final
shutdown releases resources. There is no automatic export at shutdown.

## Scope of the API

The public API has no async-operation handles, GPU buffer map/unmap surface,
DLPack interchange or capture/replay API. The background sampler is controlled
through synchronous start/stop operations.

`ovpc_string_t` and `OVPC_DEPRECATED` are local public definitions in
`c/include/ovperf_collector/ovperf_collector.h`. Consumers should compile against
these definitions rather than assume compatibility with another library's types.
