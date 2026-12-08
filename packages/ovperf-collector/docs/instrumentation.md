# Select timing, recording, and NVTX independently

`Region` adds one contract for C, C++, and Python instrumentation. It uses the
same shared runtime as the existing collector interfaces. Existing `Timer`,
`Scope`, and `Range` APIs keep their behavior. They do not acquire category
filters automatically. Migrate marked regions to `Region` to use filtering.

Region and category APIs are available starting with ovperf-collector 0.4.7.
Startup-only Python decorators and compile-out annotation macros are available
starting with 0.4.8. The 0.4.6 package does not include these APIs.

## Operations and lifetime

| Requested operation | Application result | Requirements |
| --- | --- | --- |
| `TIMING` | Elapsed CPU wall time, without retained samples | No initialization or collection |
| `RECORD` | Named `scope.<name>.duration_ms` samples and elapsed time | Active collection |
| `NVTX` | An NVTX interval for external profiler capture | Initialization and an enabled NVTX gate |

Combine the mode bits to request several operations. Recording includes
timing. A timing filter cannot disable the clock needed by permitted
recording. A filtered or unavailable recording operation does not implicitly
enable standalone timing. Request `TIMING` as well to retain local timing
when collection is inactive.

No region starts or stops collection. The application owns initialization,
collection, and shutdown. A region selects its operations when it starts.
Later filter changes apply to subsequent regions. The matching end still
closes an active region after a filter excludes its category.

Recording regions follow the existing scope contract: start and end on the
same thread, in stack order. Do not copy an active region. C++ permits moving
ownership without ending the region twice. Python context managers close on
exceptions and can be reused after completion. Do not share one region object
between concurrent calls.

`ovpc_region_begin_into` initializes caller-owned C state in place. The state
can be reused after its matching end. Do not overwrite an active region.
The by-value `ovpc_region_begin` interface remains available. C++ and Python
use the in-place interface. Python keeps the native state for subsequent
entries of the same context manager.

If collection stops before a region ends, the region returns local elapsed
time without recording into a subsequent collection. Successful recording
returns the exact duration retained in the series. The local fallback uses
a monotonic clock independent of collector initialization. Final shutdown
retires NVTX domains. An old region does not end a range in a replacement
runtime. The application should wait for active instrumentation before final
shutdown.

Timing does not synchronize GPU work. An annotated caller that executes an
excluded library still includes that library's execution in its duration.
NVTX filtering removes annotations, not execution or other Nsight capture
sources such as CPU sampling or CUDA tracing.

## Select libraries A, B, and D

Register a category once per library or subsystem. Dot-separated prefixes
select descendants: `library.A` includes `library.A.physics`, but not
`library.AA`. Exclusion overrides inclusion. Filters survive collector
shutdown, so a new application session must explicitly replace them when its
policy changes. See [category filtering](category-filtering.md) for limits.

```python
import ovperf_collector as ovpc

Mode = ovpc.InstrumentationMode
LIBRARY_A = ovpc.Category("library.A.physics")
LIBRARY_C = ovpc.Category("library.C")

# The application configures filters, then starts its workers.
ovpc.set_category_filter(Mode.NVTX, include=["library.A", "library.B", "library.D"])
ovpc.init("application", gpu=False, nvtx=True, metrics={"*": False})
ovpc.start_collection()  # Omit this call for NVTX without duration recording.
try:
    with ovpc.region("step", category=LIBRARY_A, modes=Mode.ALL) as measured:
        step()
    with ovpc.region("work", category=LIBRARY_C, modes=Mode.ALL):
        work()  # Records duration and returns time, but emits no NVTX interval.
    print(measured.elapsed_seconds)
    ovpc.stop_collection()
    ovpc.export("run.json")
finally:
    ovpc.shutdown()
```

The recording filter remains independent from the NVTX filter:

```python
ovpc.set_category_filter(Mode.RECORD, exclude=["library.C"])
ovpc.set_category_filter(Mode.ALL, include=[])  # Disable every new region.
ovpc.set_category_filter(Mode.ALL)             # Restore permission for all.
```

## C++ scopes and function macros

```cpp
#include <ovperf_collector/regions.hpp>

static const ovpc::Category physics("library.A.physics");

void update()
{
    OVPC_FUNCTION(physics, OVPC_INSTRUMENT_ALL);
    // The region uses the caller's function name and closes at scope exit.
}

void step()
{
    OVPC_REGION(physics, OVPC_INSTRUMENT_ALL, expensive_label());
    // expensive_label() runs only if at least one operation is available.
    // The region also closes on early return or exception.
}
```

`OVPC_REGION` evaluates the label inside a lambda, so the label expression
must yield a `std::string` or a pointer to storage that outlives the
statement. Pass `make_label()`, not `make_label().c_str()`: the temporary
string would be destroyed before the region reads it.

For a duration result, create an explicit object:

```cpp
auto region = ovpc::Region::lazy(physics, [] { return "step"; },
                                OVPC_INSTRUMENT_TIMING | OVPC_INSTRUMENT_NVTX);
work();
double seconds = region.end();
```

## C start and end

```c
#include <ovperf_collector/ovperf_regions.h>

ovpc_category_t category = ovpc_category_register("library.A.physics");
OVPC_REGION_BEGIN(region, category, OVPC_INSTRUMENT_ALL, expensive_label());
work();
double seconds = OVPC_REGION_END(region);
```

C requires an explicit end on every exit path. Use `OVPC_FUNCTION_BEGIN`
to select `__func__` as the label. C++ callers should use RAII instead.

Python also accepts lazy labels:

```python
with ovpc.region(lambda: expensive_label(), category=LIBRARY_A):
    work()
```

An excluded region does not evaluate its lazy label, read clocks, register
duration series, or call NVTX. It still performs the category and enablement
checks. Ordinary function arguments follow normal language evaluation rules.
Use a lazy helper when label construction is expensive.

The Python `Region` constructor checks and encodes string labels.
Reuse a context manager to avoid repeating this work for a fixed label.
An eagerly formatted string is also accepted, but the caller constructs that
string before `Region` can check its filters. Each enabled entry evaluates
and encodes callable labels. After the callback returns, the native start
operation checks the filters and runtime state again. The callback can change
both. Disabled lazy entries make no native start or end call.

A lazy label can disable recording or stop collection. If the caller requests
only `RECORD`, that change must not activate standalone timing. Request
`TIMING | RECORD` to retain timing when the label disables recording.

A Python label callback must not enter or end its own region. Both operations
raise `RuntimeError` during the callback. If the callback raises an exception,
the region returns to its idle state. A later entry can reuse the region.

## Thread names and unsupported features

Use [thread naming](thread-names.md) to name the calling OS thread and, when
enabled, annotate it through NVTX. This does not start collection.

The instrumentation described here does not include structured source
locations, causal flow events, or
distinct process-wide instant events.
