# Named spans

```text
[<producer>-op] name=<operation> sim_time_ns=<time> mono_start_ns=<time> <duration> ms
```

Producer and operation are caller-chosen nonempty tokens without whitespace.
Simulation time is an integer nanosecond watermark; `-1` means unknown.
Monotonic start is a nonnegative integer nanosecond timestamp. Duration is a
nonnegative decimal number of milliseconds. Emit one complete line after the
operation finishes. Log prefixes are allowed before the record.

The parser preserves producer, name, watermark, start, and duration. It ignores
unrelated and malformed lines. The caller supplies valid instrument arguments;
instruments do not validate or normalize them.

The C++ instrument appends `pid=<process> tid=<thread>` after `ms`, followed by
optional caller details. Identifiers belong to the thread emitting the record,
including when that thread times asynchronous work performed elsewhere.
Details are single-line text without embedded NUL characters, no longer than
`INT_MAX` bytes. They are appended verbatim, without escaping or interpretation.
On Linux, file-backed sinks receive complete formatted records through `write`,
retrying interrupted or partial writes. Other sinks use `fprintf`.
Reports preserve `pid` and `tid`
when present; other trailing fields remain uninterpreted details. Older records without those
identifiers remain supported. Source log, producer, and process identify timeline
groups; equal producer names in different logs do not merge. Nonoverlapping
spans share rows across threads. Each span retains its recorded thread identity.

## Recorded relationships

Optional fields let a capture carry its own relationships, so `yatp links`
can produce [application relationships](#application-relationships) without
an application adapter. Records without them are unchanged and still valid.

```text
[yatp-process] instance=<instance> service=<service> role=<role> host=<host> pid=<pid> [<key>=<value> ...]
[<producer>-op] name=<operation> ... ms pid=<pid> tid=<tid> [key.<name>=<value> ...]
```

A process record declares one process, once, before its first operation.
`instance` is unique in a capture; the instruments use `<host>-<pid>-<start>`.
`service`, `role`, and `host` name what the process is; other fields are kept.
Operations in the same log with the record's `pid` belong to that process; a
log with one process record also owns its operations without `pid`.

`key.<name>=<value>` records an identifier the other side of a call also
records: a request id, a sequence number, or a tick time. Keys may repeat with
different names; names and values are whitespace-free tokens. Keys link
nothing by themselves: a rule of the capture definition names the two
operations, the key, and the endpoints it joins (start or end of each), and
resolves to `observed` links.

A capture definition names what the capture's operations mean. Its
`match_rules` use the [exact-key matching](#optional-exact-key-matching) rule
format:

```json
{
  "schema": "yatp-definition-v1",
  "step": {"anchor": "WorldAdvance", "service": "world"},
  "phases": ["WorldBarrierPhase1", "WorldBarrierPhase2"],
  "match_rules": [
    {"from": "PeerSend", "to": "PeerReceive", "key": "wire", "from_endpoint": "start", "to_endpoint": "start"},
    {"from": "ClientRPC.Exchange", "to": "ExchangeHost", "key": "watermark", "scope": "service",
     "from_endpoint": "start", "to_endpoint": "start"}]
}
```

Each step anchor operation becomes a root anchor (`step-0`, `step-1`, ..., in
start order, like report frames); each named phase operation of the same log
that starts inside a step becomes its child anchor.

A barrier is a phase whose owner dispatches work to branches and waits for each:

```json
"barrier": {"phase": "WorldBarrierPhase{n}", "branch": "RegionPhase{n}", "wait": "RegionAckPhase{n}",
            "dispatch_key": "phase", "ack_key": "ack"}
```

The phase and its branches record the same `key.<dispatch_key>` (a fan-out
link, start to start); each branch and the owner's wait for it record the same
`key.<ack_key>` (end to end). Each phase operation in a step becomes a child
anchor, each branch a child of its phase (`branch: true`). The branch that
ended last on the aligned clock is marked `latest: true`, and branches within
the clocks' combined uncertainty of it `possibly_latest: true`. Without
alignment for every branch, the wait that ended last decides; that is only
right when the owner waits for its branches concurrently, since an owner that
receives acknowledgements in a fixed order always ends its last wait last.

With `"breakdown": true`, each step gets a breakdown on its owner's clock:
outside phases the owner's work; in a phase, the dispatch delay, the latest
branch, then the acknowledgement tail; inside followed work, at each moment the
innermost active operation of its thread or of the remote work its observed
links reached. Segments carry `kind` (`local`, `remote`, `wait`, `gap`) and
add up exactly to the step. Hosts without clock alignment are not entered.
Segment times are on the step owner's clock, which is the `reference` domain.

With a barrier, the enrichment also has a top-level `phases` summary: one entry
per barrier phase of a step, in step then start order. Times are integer
nanoseconds on the reference clock (`null` on a host without alignment).

| Field | Meaning |
|---|---|
| `step`, `anchor`, `name` | The root anchor, the phase's anchor and its operation name |
| `start_ns`, `end_ns` | The phase operation |
| `branches` | Per branch: `anchor`, `event`, `service`, `host`, `start_ns`, `end_ns`, `uncertainty_ns` (its host's alignment; 0 on the reference, `null` unaligned), `latest`, `possibly_latest`, `wait` (the owner's wait event, or `null`) |
| `segments` | The step breakdown clipped to the phase (empty without `breakdown`), each with a `role`: `dispatch` (wait before the latest branch), `branch` (inside it), `ack` (wait after it) or `owner` (the owner's own work, when no branch is latest) |

Segments tile the phase window exactly.

Clock domains are hosts. The enrichment's top-level `reference` names the
step owner's host (without a step, the first host by name); alignments map
every other domain onto it:
`reference = local + offset_ns + drift * (local - origin_ns)` (`drift` and
`origin_ns` optional). They come from, in order: `--alignment` (measured, for
example by a benchmark runner); or bounds from observed cross-host links (a
cause never follows its effect), which need links in both directions. A host
with neither stays unaligned and is reported. Each alignment records its
`basis` and `uncertainty_ns`. A given alignment outside the bounds the links
allow is reported as a problem.

Given alignments may refer to any host, not only the reference. Each row is
an exact affine map, used as given or inverted, and a host reachable through
several rows gets their composition onto the reference: the path with the
smallest summed `uncertainty_ns` (ties: fewest rows, then input order), whose
uncertainty is that sum. A single row onto the reference is used unchanged.
A derived alignment's `basis` joins its rows' bases and names the hosts it
passes (`via h0`) and the rows it inverts (`inverting h0->h2`); drift composes
exactly as `(1+k1)(1+k2) - 1`, its `origin_ns` is that of the row on the
host's own clock (or the next row's, carried back through constant offsets),
and only `offset_ns` is rounded to whole nanoseconds. A row mapping a host
onto itself is ignored, a given row that disagrees with the chosen paths by
more than their summed uncertainties and hosts the rows do not connect to the
reference are reported as problems. The written `alignments` all refer to the
reference directly.

`yatp links --log ... --definition capture.json --out enrichment.json` writes
the enrichment document and `enrichment.check.json`. The check lists
operations of no declared process, rules that matched nothing or were
ambiguous, a missing step anchor, hosts without alignment, contradictory
alignments and incomplete breakdowns; `passed` is true when none occurred. It
also lists the chosen alignment per host and the bounds the links allowed.
`--strict` exits 1 otherwise. Resolution reads only the records; it never
infers relationships from time.

Python callers use the same resolution without files of their own:

```python
from yatp.links import Capture, resolve

capture = Capture()
capture.read("world", Path("world.log"))          # one call per log, with a unique source id
enrichment, check = resolve(capture, definition, alignment)
```

`definition` is the parsed capture definition, its path, or `None`;
`alignment` is an optional list of measured alignments in the `alignments` row
format. `yatp.links.load_definition(source)` (a path or parsed dict) returns
the validated definition with absent optional fields filled (`step` and
`barrier` `None`, `phases` and `match_rules` `[]`, `breakdown` `false`), or
raises `ValueError` naming what is malformed: the schema, step, phases, a rule,
the barrier or breakdown. `resolve` and `yatp links --definition` use it.

`capture.events` maps each event id to `source`, `name`, `start_ns`, `end_ns`,
`sim_time_ns`, `process` (its `[yatp-process]` fields, or `None`), `thread`
and `producer`: the record's producer without a trailing thread suffix
(`physx.p12.t34` and `physx.t34` are `physx`).
`yatp.report.parse_log(text, source=...)` returns the parsed operations of one
log; `yatp.links.producer_thread(lane)` splits such a record's producer into
`(producer, thread)` for callers that stream logs without a `Capture`.
`yatp.links.step_anchors(capture, definition)` returns the step and phase
anchors before linking, for callers that need the steps to measure their
clocks.

## Continuous timeline

The canvas contains every parsed span once, independent of frame assignment.
It uses capture-relative monotonic time, retaining simulation watermarks as
labels. Display rows separate overlapping intervals, without claiming nesting
or causality. Zoomed-out aggregation changes drawing, not retained records.

Frame markers navigate the timeline. Selecting frame IDs or ranges creates
frame-relative views and tables. The initial viewport and frame selection use
the middle ten consecutive eligible anchors in chronological order, or all
eligible anchors when fewer than ten exist. Clearing selection removes those
views. `--skip-first` affects eligible frame details and summaries,
not raw span visibility. Existing generated HTML remains serveable unchanged.

Lanes follow page scrolling, with a sticky time axis and toolbar. A boxed ruler
marks a capture-relative monotonic interval across lanes. Panning, zooming, and
scrolling preserve that interval; it neither selects frames nor filters metrics.

## Frame correlation

Choose an anchor operation that spans one completed frame, including work
between callbacks when that belongs to the frame. Anchors must belong to one
producer. Sort anchors by monotonic start. Frame views include spans overlapping
`[anchor.start, anchor.start + anchor.duration)`, including earlier starts.

Simulation watermarks label frames and spans but do not determine membership.
Different services can observe different watermarks during the same frame.
The final anchor is usable because its recorded duration closes its window.
Frame-relative bars clip to their anchor windows; hover details and tables retain
full recorded durations and offsets. Crossing spans appear in each overlapping
frame, without duplicating records in the continuous timeline. Frame-based
aggregates retain start-based membership, including repeated membership under
overlapping anchors.

Producer lanes are discovered from the records. Overlapping and nested spans
occupy separate rows. Aggregates sum recorded durations per producer and
operation; overlapping work can exceed frame wall time.

Without enrichment, all starts must use the same host monotonic clock.
Cross-host presentation requires explicit clock declarations and optional alignment
evidence described below. YATP performs no automatic clock alignment or capture
completeness checks. Missing operations simply produce fewer bars.

## Application relationships

`yatp report --enrichment relationships.json` accepts `schema: "yatp-enrichment-v1"`.
All collections below default to empty; the `reference` and `phases` fields
`yatp links` adds are summaries for consumers, ignored by the report.
Application adapters generate this data;
the reporting tool does not infer protocol relationships from timestamp proximity.

```json
{
  "schema": "yatp-enrichment-v1",
  "sources": [{"id": "worker", "path": "worker.log", "clock_domain": "host"}],
  "anchors": [{"id": "frame-1", "event": "worker:12", "label": "Step 1"},
              {"id": "phase-1", "event": "worker:13", "parent": "frame-1", "label": "Compute"}],
  "memberships": [{"anchor": "frame-1", "event": "worker:14"}],
  "links": [{"from": "worker:13", "to": "worker:14", "from_endpoint": "end",
             "to_endpoint": "start", "kind": "observed", "label": "Request",
             "evidence": "request_id=42", "relationship": "communication"}]
}
```

Sources have unique string IDs. Optional `path` resolves relative to the
enrichment file and binds a `--log` input to that ID. Unmapped logs retain
their supplied path as their source ID. A raw event ID is `<source>:<line>`,
using the original one-based line number, including ignored lines.
Optional `label` and `process_instance` are display metadata, never join keys.

`events` imports records from other application-owned captures or reports.
Each event has a unique `id`, declared `source`, `name`, `start_ns`, and `end_ns`.
Optional fields are `producer`, `sim_time_ns` (default `-1`), `pid`, `tid`,
`details`, `line`, and `record` (the original record reference).
Use decimal strings for integer timestamps and large correlation identifiers.
Details may be text or JSON; they are never executable HTML.
Imported events join raw events in the same timeline and never replace them.
When importing a representation of an existing raw event, supply that event once,
not once in a log and again in `events`.

Anchors reference interval events and optionally another anchor through `parent`.
Roots select frame occurrences. Roots must share one raw clock domain.
Without explicit anchors, `--frame-anchor` supplies roots from matching operations.
Each anchor may have a `label`; children can overlap or extend beyond parents.
Zero-duration events remain milestones. Structural parents are not dependencies.
`memberships` associate events with anchors without duplicating metric totals.

Links name event IDs and start/end endpoints. Defaults are end-to-start and
`relationship: "communication"`; use `completion` for a supplied completion
dependency. `kind` is `observed` or `inferred`, and `evidence` describes its basis.
Optional `id` and `label` identify and label links. Missing events leave links
unresolved. Communication alone never establishes a completion barrier.

`breakdowns` contain `anchor`, `method`, optional `label`, and `segments`.
Each segment has `start_ns`, `end_ns`, `label`, and optional `event`.
Segments must not overlap. They describe supplied attribution, not inferred CPU
time or a proven critical path. Uncovered intervals remain unprofiled.

Source `clock_domain` defaults to `host`, preserving existing same-host behavior.
Explicitly independent clocks have separate axes. `alignments` may declare
`domain`, `reference`, `offset_ns`, `uncertainty_ns`, and `basis` for display.
Offsets are added to source timestamps; uncertainty is nonnegative.
Chained alignments are unsupported here (`yatp links` writes rows onto its
reference only). Alignment never certifies synchronization.
Frame metrics and temporal membership use only the anchor's raw domain, even
when another domain has a display offset. Other-domain metric samples remain
available with domain labels, without cross-domain frame aggregation.

Malformed enrichment produces actionable input errors; missing observations
remain visible as incomplete information. Raw-log parsing remains permissive.
Enrichment performs no mandatory hashing, emitter admission, completeness,
application-success, or protocol-validation checks.

Application adapters can use `yatp.report.parse_log(text, source=...,
first_line=1)` for canonical decoding. Returned spans preserve original line,
details, and exact `duration_ns`. `yatp.enrichment.exact_event(span)` serializes
event identity and integer times. `yatp.enrichment.json_safe` preserves large
integers and nanosecond fields when serializing application report details.

### Optional exact-key matching

Add `match_rules` to the enrichment document to resolve communication links during
`yatp report`. No separate command or instrument dependency is required:

```json
{
  "schema": "yatp-enrichment-v1",
  "sources": [
    {"id": "client", "path": "client.log", "clock_domain": "h0"},
    {"id": "server", "path": "server.log", "clock_domain": "h1"}
  ],
  "match_rules": [
    {"from": "PeerSend", "to": "PeerReceive", "key": "wire",
     "from_endpoint": "start", "to_endpoint": "start"},
    {"from": "PeerReceive", "to": "PeerSend", "key": "wire",
     "from_endpoint": "end", "to_endpoint": "end"}
  ]
}
```

Append `key.wire=run7:request42` to both operation records using existing instrument
details. Keys are nonempty, whitespace-delimited opaque strings, compared exactly
without numeric conversion or escaping. Both rule endpoints are required.
Operation names select candidates across all input sources. Each selected span
must contain exactly one nonempty token for the rule's key.
The producer owns key uniqueness across the capture, including runs, process
restarts, retries, and recipients where needed. Local span IDs are not join keys;
links use the existing source-and-line event identity.

Only distinct one-to-one matches produce links. Missing keys, repeated key fields,
unmatched values, and multiple candidates produce diagnostics instead of guesses.
Diagnostics retain rule indices and candidate event IDs in `match_diagnostics`
and appear in the report's Correlation diagnostics section. They do not prevent
report generation. Invalid rules are input errors. Rules without candidates
produce no links or diagnostics.

Generated links have `kind: "observed"` and `relationship: "communication"`;
evidence records the rule index, operation names, and exact key. This means an
observed key match under the application's declared rule, not independently
verified protocol semantics. Explicit application links remain supported alongside
matched links. Generated IDs use the reserved `match:` prefix.

Matching does not infer parentage, completion barriers, phase membership, or clock
alignment; [recorded relationships](#recorded-relationships) add those with `yatp links`. Declare independent host clocks through `sources` as above.
Existing logs remain valid; details are interpreted only when rules are supplied.
Imported events can participate when their `details` are text in this same format;
JSON details provide no correlation tokens.

Rules accept optional fields; rules without them behave as above:

- placeholders in operation names: `WorldBarrierPhase{n}` matches
  `WorldBarrierPhase2` and captures `n=2`; both sides must capture equal values;
- `"fan_out": true`: one `from` operation joins every `to` operation sharing its
  key (one dispatch, many workers);
- `"scope"`: `host`, `service` or `instance` compares keys only within one, for
  keys every process shares (tick times); it needs the process records of
  [recorded relationships](#recorded-relationships), so `yatp links` resolves it;
- `"relationship"`: `completion` instead of `communication`.

Python callers can use `yatp.match.resolve(spans, rules, scope_of=None)` to obtain
`(links, diagnostics)` from canonically parsed spans; `scope_of(span, scope)`
names a span's host, service or instance. The function performs no file I/O.

## Metrics

```text
[<producer>-metric] kind=<counter|gauge|value> name=<metric> sim_time_ns=<time> mono_time_ns=<time> value=<value> unit=<unit>
```

Producer, metric name, and unit are nonempty tokens without whitespace.
Simulation time is a signed integer nanosecond watermark, with `-1` meaning
unknown. Monotonic time is a nonnegative integer nanosecond timestamp.
Values are finite decimal numbers; scientific notation is accepted.
Counter values are nonnegative increments, never cumulative readings.
Gauges are point samples. Malformed records are ignored.

Values are caller-computed capture-level scalars, displayed without aggregation
or interpretation of their names or units. They remain visible independently
of anchors, frame selection, and `--skip-first`, including values emitted after
the final anchor. For each `(producer, name, unit)`, the latest monotonic
timestamp wins; equal timestamps use the last record in input order.
They do not produce time-series charts. Producers own their measurement scope
and should name it explicitly when reports also contain narrower frame windows.

For two or more completed anchors, the measurement interval is
`[first selected anchor start, last selected anchor start)`. Only metric samples
inside that interval contribute to capture aggregates. `--skip-first` changes
the selected interval. The final anchor closes the interval but its frame's
metrics do not contribute to capture aggregates.

Simulation-to-real ratio is `(last watermark - first watermark) / wall interval`,
using seconds for both. Unknown or decreasing watermarks make it unavailable.
Frame rate, displayed as Frames/s, is `(anchor count - 1) / wall interval seconds`.
Fewer than two anchors or a zero wall interval makes rates unavailable.

Counters with `unit=outputs` and `unit=bytes` are paired by `(producer, name)`.
Outputs/s is summed output increments divided by wall seconds.
Gbps is summed payload bytes times eight, divided by wall seconds and `1e9`.
These are payload rates, not measured network wire bandwidth.
Missing units display as unavailable; samples are not inferred.
The report also sums stream rates across all recorded streams.

Gauges are grouped by `(producer, name, unit)` and summarized with count,
arithmetic mean, minimum, and maximum. A gauge mean is sample-weighted, not
time-weighted. Label device-wide metrics explicitly in their caller-chosen names.
Each frame also lists its metric samples by the same start-inclusive,
end-exclusive timestamp rule used for span assignment.

## Report summary

Generating `timeline.html` also publishes `timeline.summary.json` atomically.
Other HTML filenames use the same stem. The report and summary share one metric
aggregation; the viewer neither parses report HTML nor reads source logs.

```json
{
  "schema": "yatp-summary-v1",
  "metrics": [
    {"label": "Simulation-to-real", "value": 0.21, "unit": "×"},
    {"label": "Outputs/s", "value": 10.6, "unit": ""},
    {"label": "Payload Gbps", "value": 0.209, "unit": ""},
    {"label": "worker · whole-capture.duration", "value": 20.5, "unit": "s"}
  ]
}
```

Values use the report's selected frame interval, including `--skip-first`.
Unavailable values are omitted, not zero. Caller-emitted capture values are
included with their producer and metric names. Gauges retain their detailed
statistics; a producer can emit a capture value for any desired headline.
YATP does not recognize device names or assign application-specific meanings.
The cards format this list without interpreting metric names.

Capture runners retain both files and declare the HTML artifact as before.
The viewer automatically reads its same-stem summary; no additional manifest
entry is needed. Declaring a report permits reading its companion metadata.
Existing artifact containment rules apply to both files. The summary is not
independently downloadable unless also declared as an artifact.
Absent, unreadable, or unsupported
summaries leave the original card usable. Capture manifests and status remain
owned by the runner; report generation does not edit them.
The HTML remains self-contained and needs no summary file when shared alone.

## Frame-aligned charts

The default overview plots each selected anchor's recorded duration.
Frame-rate and simulation-to-real charts use adjacent anchor-start intervals.
Nonpositive wall intervals are omitted. Unknown or decreasing simulation
watermarks also omit the corresponding simulation-to-real point.

Metric charts group records by `(producer, name, kind, unit)` without interpreting
application names. Gauges show recorded samples without interpolation.
Their horizontal position reflects their timestamp within the containing frame.
Output and byte counters show throughput lines, labeled outputs/s and Gbps.
For each adjacent pair of anchor starts, sum increments in the start-inclusive,
end-exclusive interval and divide by its wall seconds. Convert bytes to
gigabits with `8 / 1e9`. Nonpositive intervals yield no point. The final anchor
has no following start, so it has no throughput point.
These intervals match capture aggregates, including any gaps between spans.
Chart titles describe the rate; subtitles identify the producer and stream.
Other counters show sums of recorded increments per frame, in the recorded unit.
Missing samples remain blank; an explicitly recorded zero remains visible.
Series with only one frame or timestamp display values instead of a chart.

Gauges and other counters use the same anchor windows as per-frame details,
including the final anchor's window. Samples outside those windows are omitted.
Raw records remain available in per-frame details. Frame alignment describes
when activity happened, not which frame caused it.
Individual metric charts start collapsed. Charts use inline SVG and require
neither JavaScript nor external assets.

## Capture status

Each immediate capture directory under the browser root contains `capture.json`.
An entry may be a symlink to another capture directory accessible on the host.
The entry name identifies its HTTP routes, independently of the manifest's ID.
Discovery is not recursive; broken directory links are ignored.

Example manifest:

```json
{
  "schema": "yatp-capture-v1",
  "id": "example",
  "title": "Example capture",
  "state": "completed",
  "started_at": "2026-09-21T00:00:00Z",
  "elapsed_s": 30.0,
  "latest_anchor": 100,
  "latest_sim_time_ns": 2000000000,
  "artifacts": [
    {"label": "Frame report", "path": "timeline.html", "media_type": "text/html"}
  ],
  "completed_at": "2026-09-21T00:00:30Z"
}
```

`latest_anchor` and `latest_sim_time_ns` may be null before an anchor completes.
Timestamps are UTC ISO strings. A running manifest omits `completed_at` and
`error`. Completed manifests provide `completed_at` and a report artifact.
Failed manifests provide `completed_at` and a nonempty `error` summary, plus
any retained artifacts. The runner supplies status; YATP does not derive it.

`write_capture(capture_dir, **fields)` atomically replaces `capture.json` using
an adjacent temporary file. It accepts the fields above, excluding `schema`,
which it adds. The instrument files do not depend on this reporting helper.

Artifact paths are relative to the capture directory. The browser ignores
absolute paths, traversal paths, missing files, and symlinks escaping that
directory after resolving the capture-directory link. The browser root is a
user-controlled collection: adding a capture-directory link explicitly exposes
that capture's declared artifacts. Adding or removing links takes effect on
the next request without restarting the server or changing the capture files.
Only manifest-declared files are served. HTTP provides no capture control or
filesystem mutation routes. A declared report's contained same-stem summary
is read as card metadata without requiring a separate artifact declaration.
The static report itself never needs this manifest,
the HTTP server, or the original logs after generation.


## Live observation

A capture may publish `live_view: {"attachment": "runtime.json"}` through
`write_capture`. The attachment path must remain inside its resolved capture
directory; absolute paths, traversal, and escaping symlinks are rejected.
Repeat the association in terminal updates so the browser can show ended state.
The descriptor contains a loopback port and authentication token. It is read
only by YATP and is not a declared downloadable artifact.

`yatp serve` consumes the producer's local observation protocol.
The producer owns that contract and the installed sensor catalog. YATP performs
only the token handshake and `observe_sensors` requests, using advertised
support and stable sensor identity. It imports no runtime or native SDK modules.
Desktop attachment and capture ownership remain with the producer.

YATP accepts completed `rgba8_srgb` images with `top_left` origin, validating
shape and payload size before PNG conversion. Other layouts show unavailable.
Conversion retains the frame's source metadata and simulation timestamp.
Browser timestamps use decimal strings to preserve integer nanoseconds.
Changing selection, world generation, or timeline epoch clears the previous
image. Retired sensors, disconnection, and terminal captures clear it as well.
Data-only catalog entries remain available without image previews.

The embedded page is `/live/<capture-directory>/`. Its relative `observe` route
accepts only `sensor` and `after_sequence`. Neither parameter selects a backend
endpoint.
Only running captures permit observation. Terminal captures return HTTP 410
with `{"state":"ended"}`. Missing associations and unknown captures return
HTTP 404. GET and HEAD are supported; HEAD suppresses the response body.
Responses have explicit lengths and disable caching. There is no HTTP proxy.

At most two live responses execute or write concurrently. Additional requests
receive HTTP 503 immediately. Runtime exchanges and live socket writes have
five-second timeouts. Observation headers are limited to 64 KiB and payloads
to 256 MiB, matching the producer's framing limits. Browser polling maintains
one pending request or image decode, waits 200 ms between reads, and pauses
while hidden. Slow viewers skip intermediate completed images.

Cards poll manifests every two seconds while captures run. Progress updates
preserve the embedded viewer; terminal updates remove it and retain artifacts.
A connection failure removes running embedded viewers until polling reconnects.
Terminal cards retain ended state. Historical captures need no live association,
and standalone report HTML remains self-contained.
