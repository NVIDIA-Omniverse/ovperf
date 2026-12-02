# ovperf-profile-generator

## Before installation or external downloads

Read this notice before installing dependencies or enabling optional symbol downloads with `OVPERF_SYMBOL_SERVER_URL`. Symbol downloads remain disabled when that variable is unset or blank.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Requires Python 3.10+; initial package qualification targets 3.10–3.13,
including the optional `fast-json` extra. Native reader/tool qualification is
separate. The package page ([README.pypi.md](README.pypi.md)) and the
reference ([docs/reference.md](docs/reference.md)) are the user
documentation; this file adds design notes.

Install this wheel in a separate Python environment and provide a compatible
Nsight Systems CLI on PATH. No repository checkout, remote lab service,
database, artifact-store credentials, or AI executable is required.

```sh
ovperf-profile-generator capture.nsys-rep --nsys /path/to/nsys \
  --start-ns 1000000 --end-ns 2000000
```

The default output is `capture.nsys-rep.hot-path/`, using the v3 bundle
contract. V3 defaults to nullable count limits within finite 3,600-second,
16-GiB RSS, 64-GiB scratch and 4-GiB output limits. Local generation writes
bundles for the viewer they carry and needs no reader-compatibility setting.
Use `--bundle-version 2` for explicit legacy generation
(250,000 samples and 2,000 windows unless overridden). Generation runs
on the current host with time/memory/disk/output limits and atomic publication;
it preserves native input and prior output on failure. Invoke once per capture.
Use `ovperf.profile_generator.generate_bundle` for Python callers.

V3 generation and full validation own a fresh subprocess and private scratch beside
the output. SQLite sorter files stay there through validation; visible and unlinked
files, decoder memory and elapsed time count against the same limits. Cancellation
and storage/worker failures preserve the native capture and previous bundle.
Progress and AI callbacks run in the calling thread. The internal Store `augment`
hook runs in the worker and must be importable; it is not a public generator API.


`python -m ovperf.hot_path` and `python -m ovperf.profile_generator` run the
same local command as `ovperf-profile-generator`: one capture, on this
machine, with no AI analysis and no AI model or service named in the bundle.
Remote dispatch, whole-report-folder generation and AI analysis are not in
this wheel. Upload and registration are a separate publisher operation; a
successful conversion uploads nothing.

`ovperf-profile-ui export DIRECTORY` exports the same packaged UI assets for a
hosting application; [docs/reference.md](docs/reference.md#host-the-viewer)
describes what such a host provides.

## CUDA graph evidence

Version 3 GPU evidence includes whole CUDA graph executions from
`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, alongside kernels, copies, sets and Vulkan
workloads. Graph records preserve device timing, graph and available executable
IDs, stream/context/process identity, and recorded host launch correlations.
They do not expose individual nodes when capture used graph-level tracing.
Overlapping graph/kernel durations remain separate evidence and must not be
added as device utilization. Regenerate older bundles to include graph activity
already present in their retained native captures.

## Reuse an already verified export

Local worker generation accepts `--sqlite-export capture.sqlite` together with
`--sqlite-export-provenance export.json`. The provenance JSON uses schema
`ovperf-nsys-sqlite-export-v1`, the native report's `source_sha256`, the export's
`sqlite_sha256`, and `include_json: true`. Produce it only after exporting that
report with `nsys export --type=sqlite --include-json=true` and verifying the
required capture evidence. Both hashes are checked before use and publication.
The supplied export stays read-only and is included in the disk budget.

Without these options generation exports the native capture normally. Export
reuse is unavailable through the service package's own command. Generated
v3 bundles keep the existing format; no viewer migration is needed. Progress
adds cumulative `operation_seconds` to help distinguish selection, sample
aggregation, support/detail page writing and lane overviews.

The disposable analysis workspace is finalized and removed before bundle
validation. `OVPERF_PROFILE_SCRATCH_JOURNAL=off` can additionally avoid rollback
journals for that temporary database; the default is `delete`. This option
never changes the read-only source export, published artifacts, validation or
atomic bundle promotion. A failed workspace is discarded, never resumed.

## Host presentation tokens

Supporting source and hosted shells advertise exactly
`<meta name="ovperf-theme-contract" content="1">`. After normal authorization,
resource-integrity and release checks, a host can append its fixed application
stylesheet to the served head, after upstream styles. Recognize version `1`
before using this contract; absent or unknown versions keep the host's existing
legacy styling adapter. The marker is included in the viewer build identity;
release descriptor keys, bundle schemas and data capabilities are unchanged.
Stored bundles and immutable release assets must keep their original bytes.

Declare these CSS custom properties on `:root`. No private viewer selector or
private custom property is needed. Omitted properties preserve the existing
upstream presentation, including each rule's own fallback.

| Public token | Presentation |
| --- | --- |
| `--ovperf-ui-background` | Page and prepaint background |
| `--ovperf-ui-surface` | Cards and loading/failure panels |
| `--ovperf-ui-surface-alt` | Secondary buttons, table headers and placeholders |
| `--ovperf-ui-border` | Neutral shell borders |
| `--ovperf-ui-text`, `--ovperf-ui-muted` | Main and secondary text colors |
| `--ovperf-ui-masthead-background` | Header CSS background, including a flat color; defaults to the original gradient |
| `--ovperf-ui-font-family` | Shell and loading/failure font family |
| `--ovperf-ui-title-size` | h1 font size |
| `--ovperf-ui-heading-size`, `--ovperf-ui-subheading-size` | h2 and h3 font sizes |
| `--ovperf-ui-heading-weight` | h2 and h3 font weight |
| `--ovperf-ui-input-background` | Input and select surface |
| `--ovperf-ui-focus-outline` | Keyboard focus CSS outline; the original outline offsets remain |
| `--ovperf-ui-page-padding` | Masthead, main and footer CSS padding, accepting a length or padding shorthand |
| `--ovperf-ui-panel-radius`, `--ovperf-ui-control-radius` | Panel and control corner radii |
| `--ovperf-ui-plot-background`, `--ovperf-ui-plot-ruler` | Timeline background and ruler fill |
| `--ovperf-ui-plot-lane`, `--ovperf-ui-plot-lane-collapsed` | Expanded and collapsed neutral lane fills |
| `--ovperf-ui-plot-border`, `--ovperf-ui-plot-text` | Plot separators and labels, including collector/GPU and Summary plots |

For example, a dashboard can choose these shell styles in its own stylesheet:

```css
:root {
  --ovperf-ui-background: #1a1a2e;
  --ovperf-ui-surface: #16213e;
  --ovperf-ui-surface-alt: #243451;
  --ovperf-ui-masthead-background: #16213e;
  --ovperf-ui-heading-size: 1rem;
  --ovperf-ui-subheading-size: .875rem;
  --ovperf-ui-heading-weight: 600;
  --ovperf-ui-input-background: #1a1a2e;
  --ovperf-ui-focus-outline: 2px solid #76b900;
  --ovperf-ui-page-padding: 1rem;
  --ovperf-ui-panel-radius: .25rem;
  --ovperf-ui-control-radius: .125rem;
  --ovperf-ui-plot-background: #16213e;
  --ovperf-ui-plot-ruler: #243451;
  --ovperf-ui-plot-lane: #1a1a2e;
  --ovperf-ui-plot-lane-collapsed: #16213e;
  --ovperf-ui-plot-border: #435572;
  --ovperf-ui-plot-text: #afb9c8;
}
```

Use valid CSS values. Plot colors resolve once when initial styles are usable,
with upstream fallbacks for missing or invalid colors. Reload to apply palette
changes. Supply host styling in the initial head so it is available before the
first usable plot paint, including when upstream CSS loads asynchronously.
A failed optional host stylesheet leaves the upstream defaults usable.
This contract adds no theme URL parameters, stylesheet fetching, messages,
external fonts or sandbox permissions.

The tokens affect neutral presentation. Event, sample, GPU, warning, selection
and search colors retain their meanings; lane geometry, navigation, analysis
and retained evidence are unchanged. Link/control accents and browser-specific
scrollbars retain upstream styling in version 1.

SVG and PNG exports use the visible view's resolved neutral palette and existing
scope limits. Standalone HTML embeds the running release's original packaged
CSS/JS and initializes upstream defaults offline. It contains no host stylesheet,
host palette configuration or signed host URL; its rebuilt head may omit the
theme marker. Publishing a new viewer does not update previously stored bundles or
regenerate stored captures. Keep legacy styling for old bundles and retain
compatible older hosted releases for rollback.


For V3 bundles, `OVPERF_PROFILE_VIEWER_CACHE_MIB` configures the browser's decoded
page budget. Supported values are `64`, `128`, `256` (default), `512`, and `1024`. For example,
set `OVPERF_PROFILE_VIEWER_CACHE_MIB=256` in the environment when generating a
comparison bundle. The integrity-bound manifest records the budget, and the
viewer displays it in provenance. This controls viewer page caching and complete
analysis admission; it does not change capture settings or generator memory
limits. Larger budgets can use substantially more browser memory than their
serialized page size. Legacy or unsupported manifest values use 64 MiB.

The timeline's **Detail memory** control changes this budget during browsing,
from 64 MiB to 1 GiB, without resetting the selected thread, range, or zoom.
Lowering it evicts cached pages; raising it admits more complete detail.
The setting lasts for the current page and is retained in an exported HTML view.
It is a decoded-page admission budget, not a limit on total browser heap or host
RAM. When sampled stacks exceed it, separately paged NVTX ranges take priority;
sampled stacks retain a labeled overview until zoom or more memory admits them.
At dense time scales, NVTX remains an overview; zooming automatically reveals
exact recorded nested zones and their tooltips when the pages and display fit.

`OVPERF_PROFILE_GENERATOR_WORKERS` enables bounded parallel V3 page encoding.
The default is `1`; values `2` through `8` use spawned workers. Generation keeps
page IDs, directory ordering and resource bytes identical. The existing memory,
time and output limits remain active and include worker processes. More workers
can use more memory; measure on the intended worker before changing CI settings.

`OVPERF_PROFILE_FAST_JSON=1` optionally accelerates V3 JSON decoding and flat scalar row encoding. Install
`ovperf-profile-generator[fast-json]` to enable it. Canonical output bytes are
unchanged; incompatible input falls back to the original decoder, including
strict UTF-8 checks for compressed pages. The default needs no extra dependency.

Vulkan host correlations use an internal interval index followed by exact
integer, process and context checks. SQLite builds without RTree, and atypical
backwards host ranges, retain the existing lookup path. This changes only
private lookup work, including ambiguity detection; viewer evidence is unchanged.


The optional fast JSON encoder also handles ordinary nested scalar trees while
preserving canonical bytes; floats and incompatible values use the standard
encoder. Support-page frame/prefix templates use bounded private caches. Progress
reports `identity_pages` separately from `identity_catalog_index`. These changes
preserve viewer resources and complete validation, including all source aliases
and resources outside the selected page directories.


`OVPERF_PROFILE_VALIDATION_WORKERS` optionally parallelizes V3 bounded page
hashing, decoding, and local record checks. The default is `1`; values `2`
through `8` use spawned workers. Global record/source uniqueness, parent
references, identity ordering and reconciliation, directory completeness, and
all registered resource hashes remain required. Independent CI validation is
retained. Queues hold at most one leaf page per worker (plus the bounded parent
directory traversal). Timing counters aggregate worker work and must not be
summed as disjoint wall-time phases.

`OVPERF_PROFILE_SQLITE_CACHE_MIB` optionally sets the private generator/export
SQLite cache per connection, from `1` through `1024` MiB. Defaults remain 16 MiB
for working storage, 2 MiB for CPU export reads, and 8 MiB for GPU export reads.
The validation cache remains 64 MiB. Generator process-tree memory limits still
apply; cache tuning changes no source data or output.

`OVPERF_PROFILE_BULK_SUMMARY=1` enables exact native SQLite zone aggregation when
both integer-limb sums provably fit signed 64-bit integers. Final totals combine
in Python arbitrary-precision integers. Unknown self time remains unknown; an
unproven bound uses the existing aggregate. The default remains disabled pending
full-capture performance acceptance.

Support emission retains only callback facts alongside canonical record bytes;
full objects remain available through ordinary readers. Noncolumnar encoders
reuse those bytes without decoding them again. The optional fast JSON encoder
can retain canonical raw value slices for uniform event/identity columns,
including exact float spelling; other inputs keep the existing fallback.
Repeated native frame formatting uses a bounded cache only for ordinary source
scalars without per-sample source attribution. Set
`OVPERF_PROFILE_NATIVE_FRAME_CACHE=0` for comparison. Private sampled-stack memo
keys may use locally encoded marshal bytes, never persisted or decoded; exact
canonical JSON still determines scratch digests and all emitted evidence.

Ordinary native NVTX detail rows can use equivalent SQLite JSON construction
with shared JSONP escaping. Unsupported source types or arithmetic, negative
times, custom event insertions and custom augmentation retain object emission.
Identity emission joins per-page canonical metadata from private scratch
storage; public readers and emitted page fields remain unchanged.


Private local replay experiments may enable `OVPERF_PROFILE_COMPACT_EVENTS=1`
and `OVPERF_PROFILE_COMPACT_CATALOG=1` (both default off). These deduplicate
shared native event metadata and represent detail/support catalog membership
with compact scratch references. They do not reduce captured evidence or change
the viewer format. Custom augmentation retains the existing storage path;
unusual native metadata retains the ordinary event constructor. Missing scratch
references reject completion. Compare every registered resource hash and repeat
independent validation before adopting these settings in CI.

Known event and identity pages reuse canonical column arrays to avoid decoding
and encoding the same records again. Mixed or unsupported rows keep the existing
encoder. The strict validator can prove ordinary scalar columns during its first
parse; unusual values use its existing decoder and spelling checks. Linux memory
checks include descendants created by all process threads and retain portable
fallbacks and failure checks.


`OVPERF_PROFILE_PAGE_EXECUTOR=thread` optionally runs page encoders in bounded
threads rather than copying prepared bytes to spawned processes. The default is
`process`; `OVPERF_PROFILE_GENERATOR_WORKERS` still limits queued encoders and
memory accounting includes their allocations. File writing stays ordered in the
main process. Known scalar event/identity pages now emit only column arrays,
check exact expanded object sizes, and reconstruct smaller singleton tails or
unsupported/mixed rows when needed. This preserves the existing page format,
compression, bounds and bytes.


Two further local options default off:
- `OVPERF_PROFILE_RELEASE_SCRATCH_INDEXES=1` frees completed GPU staging tables
  and, for exactly one retained window, caches original lane headers/counts before
  dropping the nesting index. SQLite can reuse freed pages for later work.
  Multiple-window and custom augmentation paths retain their original index.
- `OVPERF_PROFILE_PROJECT_SUPPORT_VALIDATION=1` avoids allocating unused nested
  support data during private compressed evidence checks, with strict syntax,
  full UTF-8 validation, expansion bounds, hashes and reference fallback for
  unsupported shapes. Public page readers still return complete records.


The opt-in `OVPERF_PROFILE_COLUMN_BATCHES=1` path emits identity columns in bounded
`PAGE_ROWS` batches. Complete batches require the exact expanded object-width
proof; partial, oversized, mixed-layout and callback cases use the ordinary row
path. The shared leaf submission and directory promotion code preserves page
IDs, limits, compression, ordering and bytes. No evidence or public reader
fields are removed. Native event arrays can also use SQLite UTF-8 blobs to
avoid a redundant decode/encode, and overview scans reuse exact integer bin
edges. Alias collision checks retain the complete unique ID/source indexes and
restrict lookups to their indexed BINARY ID range.


The opt-in `OVPERF_PROFILE_GPU_HOST_BATCHES=1` path validates all recorded host
calls before device correlation, buffers at most 256 rows or a conservative
1 MiB string-storage estimate, and builds the lookup index after insertion.
A single oversized row is inserted immediately. Private host payloads may use
the existing optional JSON backend; published GPU records retain canonical
bytes, recorded process/context ownership, exact correlation matching, Vulkan
interval matching and explicit ambiguous/unmatched associations. No host
call is discarded or inferred from temporal overlap.


`OVPERF_PROFILE_NATIVE_BATCHES=1` uses the same column leaf submission for
recorded native NVTX events. The producer streams one SQLite row at a time and
bounds batches by `PAGE_ROWS` and a conservative 8 MiB storage estimate; it does
not fetch an unbounded block of large labels. Only complete, size-proven batches
bypass individual row preparation. Partial, oversized and unusual integer scopes
retain the ordinary path. Full event interval facts and scratch record identities
reach the original page-registration callback, preserving lane bounds, membership,
page IDs, native nesting and canonical bytes. Custom augmentation retains its
reference event preparation.


NVTX nesting scans may use a cursor-local tuple row factory and transfer fresh
private stack dictionaries without making a second copy. Generic stack pushes
retain copying. Preserve SQL order, all parent/depth/ambiguity/uncertainty updates,
bounded tail storage and deep-stack spill/restore semantics. Accept this change
only with exact parent-state and complete bundle hash comparisons.


## CUDA host wait inspection

The GPU evidence panel retains CUDA Runtime/Driver synchronization calls and
other recorded host API calls lasting at least 100 us. The declared policy and
omitted short-call counts describe the extraction scope. Selecting a call picks
its thread and time interval for sampled Python/native stack inspection;
samples are not an exact API backtrace. Host elapsed time includes asynchronous
waiting, and nested Runtime/Driver spans may overlap, so it must not be summed
as device work or CPU computation. Whole graphs retain distinct graph and
available executable IDs in rankings; a missing executable ID does not discard
the recorded graph interval.

V3 generator version `2026.10.14.5` defaults to a measured primary frame/iteration
group, preferring explicit measurement over inferred cohorts and primary boundaries
over nested totals. Among equivalent groups it selects the largest occurrence count;
ties use the representative's start time, published ordinal, then stable group ID.
The selected occurrence is the real retained one nearest that group's exact duration
median, with earliest-start/original-order ties. GPU presence and short duration do
not influence group selection, and different workloads are never pooled into one
median. The hosted reader applies the same rule to an older bundle's default plus
its first catalog page (at most 50 groups); regeneration gives globally ranked
defaults for larger catalogs. This changes the initial selection, not the records
or their process/time ownership.
It invalidates older graph-omitting and initial graph-only bundles. New host records require a reader declaring
`cuda-api-spans-v1`; deploy compatible hosted readers before publishing rebuilt
bundles. Regeneration here does not deploy readers or replace published artifacts.

Recorded groups with CUDA evidence open with a device lane alongside NVTX.
The group list labels GPU activity counts for the retained representative,
not an aggregate across occurrences. GPU evidence can remain usable when CPU
statistics exceed their detail limit; GPU limits and page failures remain
explicit, and no activity from another process or time scope is substituted.
Standalone HTML retains those CUDA and NVTX lanes in its main timeline.

## Resolve Linux library symbols before bundle generation

The standalone wheel includes `ovperf-profile-symbols` (also available as
`python -m ovperf.profile_symbols`). This is an explicit post-capture operation;
it never modifies the original report, installed libraries, or an existing
viewer. It uses NVIDIA's Host-package `ResolveSymbols`, not a custom symbolizer.

The resolver prepares exact-build debug ELFs in a private directory and applies
all available libraries in one native pass. It matches requested modules once
in the export's string table before scanning sampled frames. Part of the total
deadline is reserved for native resolution and the independent after-export
checks; libraries deferred by that budget are explicitly reported as skipped.
CLI progress is emitted as JSON lines on stderr for each export, evidence
fingerprint phase, library preparation and native pass. Sample identities use all
composite-event fields and the complete ordered IP/module callchain, preserving
duplicate occurrences; export-local numeric IDs are diagnostic only. Progress
records retain per-field digests and all mismatched invariants when validation
rejects an output. The final machine-readable receipt remains the only JSON object on stdout. API callers may supply a
`progress` callback to receive the same events.

A compatible `nsys` export CLI, `readelf` from GNU binutils, matching local/cache
symbols or a configured symbol store, and the exact original runtime libraries are required.
Do not substitute a newer installed wheel for a historical capture.

Downloads require `OVPERF_SYMBOL_SERVER_URL` in the resolving process's
environment (or the `env` mapping passed to `resolve_report`). Set it to your
HTTPS symbol-store base URL, such as `https://symbols.example.com/store`, without
credentials, a query, or a fragment. Trailing slashes are ignored. There is no
default server: an unset or blank value disables downloads, while validated
local/cache symbols remain usable. A missing library is reported as unavailable;
if no symbols can be prepared, the command exits unsuccessfully and preserves
the original report.

```bash
ovperf-profile-symbols capture.nsys-rep \
  --runtime /retained/ovstage/bin/libovstage.so \
  --runtime /retained/ovrtx/bin/libovrtx-dynamic.so \
  --runtime /retained/ovrtx/bin/plugins/rtx/libovrtx.dylib.so \
  --runtime /retained/ovphysx/lib/libovphysx.so \
  --resolver /opt/nvidia/nsight-systems/host-linux-x64/ResolveSymbols \
  --nsys /opt/nvidia/nsight-systems/bin/nsys \
  --output capture.resolved.nsys-rep > symbol-resolution.json

ovperf-profile-generator capture.resolved.nsys-rep \
  --nsys /opt/nvidia/nsight-systems/bin/nsys \
  --bundle-version 3
```

Repeat `--runtime` for other captured shared libraries, including Fabric,
USDRT, OVXR or your own `.so` modules. Names are taken from the supplied files;
OVRTX's public wrapper and `libovrtx.dylib.so` are separate modules and need
separate exact binaries. A module is processed only when the selected process
has unresolved sampled frames for it. Each debug ELF is downloaded from
`<OVPERF_SYMBOL_SERVER_URL>/<module>/<Breakpad-id>/<module>.debug`
and validated against the runtime's **full GNU build ID**. File availability
is build-specific; support for one library is not evidence that another
library's symbols have been published. This URL is not a Debuginfod endpoint.

The `NSYS_CONFIG_DIRECTIVES=DbgFileSearchPath=...` override and the CA
settings (`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `SSL_CERT_DIR`) remain
authoritative. The symbol cache and build-ID layout are shared with ovperf
capture tooling through the `ovperf.ovstage_symbols` module.

With multiple sampled processes, select the exported serialized global PID
with `--process`. If the vendor resolver also needs a process selector, run
`ResolveSymbols --report capture.nsys-rep --process-list` and pass its exact
native ID through `--resolver-process`. These IDs are not assumed to have the
same textual representation. No force or guessed-base-address option is used.

The command exports temporary SQLite evidence before and after resolution.
Publication requires newly resolved sampled frames, unchanged native sample
and frame identities, unchanged NVTX timing, and unchanged NVTX/CUDA row counts.
JSON stdout records input/output SHA-256, selected process, per-library full
build IDs, resolved frame counts and missing-symbol diagnostics. One missing
library does not discard another library's resolved symbols. No improvement or
invalid native evidence returns nonzero and publishes no report. Callers can
record the diagnostic and explicitly continue with the original capture.
The default total deadline is 600 seconds (`--timeout`); it also bounds symbol
downloads, which keep a 10-second stall timeout and a 4-GiB size limit. Input
and debug data remain local.

In a CI pipeline, run this command **before capture verification and
export reuse**. On success, use the resolved report for the subsequent fresh
SQLite export, export-provenance hashes, bundle generation, verification and
artifact registration. Upload that report with its matching completed bundle.
Never reuse an original report's SQLite export or bundle under the resolved
report's new hash. Existing generator provenance checks reject that mismatch.
On unavailability, leave the original capture/bundle pair intact and record
that symbols remain unavailable. Publishing the new pair or changing an
existing Profile link remains the CI/publisher caller's responsibility.

## Contributions

This project is currently not accepting contributions.
