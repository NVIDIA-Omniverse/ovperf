# Select instrumentation by category

A category identifies a library or a subsystem. Register the category once.
Keep its handle for subsequent instrumentation calls. Registration does not
require collector initialization. Handles remain valid after collection stops
and after collector shutdown.

The application can select different categories for timing, duration recording,
and NVTX annotations. A filter does not start collection or enable NVTX. It
only permits or excludes the selected instrumentation mode.

```c
#include <ovperf_collector/ovperf_categories.h>

/* Each library registers its category once. */
ovpc_category_t library_a = ovpc_category_register("library.A");
ovpc_category_t library_c = ovpc_category_register("library.C");

/* Permit NVTX annotations from A, B, and D. Exclude A's file I/O subsystem.
 * Timing and duration recording retain their previous filters. */
ovpc_result_t result = ovpc_category_set_filter(
    OVPC_INSTRUMENT_NVTX, "library.A,library.B,library.D", "library.A.io");
if (result.status != OVPC_API_SUCCESS) {
    /* Report invalid configuration. No filter changed. */
}

/* This reads the category filter. Runtime availability is a separate check. */
uint32_t modes = ovpc_category_enabled_modes(library_a);
```

Use the instrumentation wrappers to apply this mask before label construction
and to pair each begin operation with its end operation. A direct call to an
existing timer, scope, or NVTX function does not apply category filters.

## Filter rules

| Input | Meaning |
| --- | --- |
| Include `NULL` or `"*"` | Permit all category names. |
| Include `""` | Permit no category names. |
| Exclude `NULL` or `""` | Exclude no category names. |
| Exclude `"*"` | Exclude all category names. |
| `"library.A"` | Match `library.A` and its dot-separated descendants. Do not match `library.AA`. |
| `"library.A,library.D"` | Match either category and its descendants. |

Exclusion takes precedence over inclusion. Names are case-sensitive. Each name
contains 1 to 127 ASCII bytes. Each dot-separated component contains one or
more letters, digits, underscores, or hyphens. Empty components are invalid.
Spaces and glob patterns such as `library.*` are invalid. Only a standalone
`*` token matches every category.

Each include or exclude list permits at most 32 elements and 4095 bytes,
excluding the string terminator. Invalid names, lists, or mode bits cause
`OVPC_API_ERROR_INVALID_ARGUMENT`. The previous filters remain unchanged.
The function copies the lists. The caller can release or modify its buffers
after the call returns.

The registry permits 256 categories, including category 0, named `default`.
Re-registering a name returns its existing handle, even when the registry is
full. There is no unregister operation. Use stable library and subsystem names;
do not create a new category for each object, frame, or request.

## Timing, recording, and NVTX are separate selections

| Library C selection | Duration recording | NVTX annotations |
| --- | --- | --- |
| Exclude C from NVTX only | Permitted if recording is active | Suppressed |
| Exclude C from recording only | Suppressed | Permitted if NVTX is active |
| Exclude C from all modes | Suppressed | Suppressed |

Recording an elapsed duration requires a clock measurement. The instrumentation
layer therefore measures time when recording is selected, even if the standalone
timing mode is not selected. The category mask itself keeps all three selections
independent.

Library C still executes when its annotations are suppressed. If a zone in
library A calls C, the elapsed time for that zone includes the call to C.
Other profiler mechanisms, such as CPU sampling and CUDA tracing, can still
show work from C.

## Runtime updates and thread safety

Registration and filter changes share a mutex. A category check reads one
atomic mask. It does not allocate memory, compare strings, or acquire the
registry mutex. Register categories before entering frequently executed code.

A filter update publishes all three mode bits together for each category.
Concurrent readers cannot see a partial mask for one category. Publication is
not simultaneous across different categories. Configure filters before
starting worker threads if the application requires one global boundary.

Instrumentation uses the selection from the beginning of a zone. Changing a
filter does not cancel zones that have already started. Their end operations
must still execute. Newly registered categories use the current filters.

On POSIX systems, fork handlers acquire the registry mutex before a fork and
release it in both processes. The child inherits stable handles and filter
selections. This prevents the child from inheriting a mutex owned by a thread
that no longer exists. Category APIs are not async-signal-safe and must not be
called from signal handlers.
