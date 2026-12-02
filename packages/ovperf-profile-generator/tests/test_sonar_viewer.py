# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node checks for behavior preserved by the Sonar viewer cleanup."""

from pathlib import Path
import json
import shutil
import subprocess

import pytest


SOURCE = Path(__file__).parents[1] / "src/ovperf/static/pages/hot-path.js"


_DEFAULT_MANIFEST = '{required_capabilities: ["columnar-entries-v1", "gzip-json-v1", "sample-stack-support-v1"]}'


def _node(body: str, manifest: str = _DEFAULT_MANIFEST) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute Profile viewer JavaScript")
    source = SOURCE.read_text().replace(
        "  setTimeout(initialize, 0);\n}());",
        "  globalThis.viewer = { SupportRows, durationText, clamp, compareBig, "
        "collectorSelection, phaseRowsForEvents, normalizeV3Resource, canonicalBytes, formatRunTimestamp, runTimestampParts, "
        "safeJson, safeInlineAsset, validateCompactPage, validateDetailPage, compactRecords, savedAiAnalysis, scriptIntegrity, state, "
        "setupTimelineInteractions, ui, validateV3Catalog, "
        "setResourceLoader(loader) { loadV3Resource = loader; } };\n}());",
    )
    script = '\n'.join((
        'const assert = require("node:assert/strict");',
        'globalThis.document = {getElementById: () => ({})};',
        f'globalThis.OVPERF_HOT_PATH_MANIFEST = {manifest};', source, body,
    ))
    result = subprocess.run([node], input=script, text=True, capture_output=True, check=False, timeout=15)
    assert result.returncode == 0, result.stderr


def test_pointer_events_without_an_active_drag_are_ignored() -> None:
    _node("""
const element = () => ({listeners: {}, addEventListener(type, listener) { this.listeners[type] = listener; }});
globalThis.window = element();
for (const name of ["timeline", "timelineSurface", "timelineScroll"]) viewer.ui[name] = element();
viewer.setupTimelineInteractions();
for (const detail of [null, {start_ns: "0", end_ns: "10"}]) {
  viewer.state.detail = detail;
  viewer.ui.timelineScroll.listeners.pointerup({});
  viewer.ui.timelineScroll.listeners.pointerup({pointerId: 1});
  assert.equal(viewer.state.drag, null);
}
""")


@pytest.mark.parametrize("method", ["filter", "filterCells"])
def test_support_predicates_receive_only_the_record(method: str) -> None:
    _node("""
const {SupportRows} = viewer;
const compact = {kind: "support_cells", entries: [{id: "lazy", sample_id: "lazy",
  emission_window_id: "w", start_ns: "0", end_ns: "10", frames: [{identity: "f"}]}]};
const extra = {id: "extra", depth: 0};
const owners = [new Set([extra])];
const rows = new SupportRows([{id: "page", compact}], 0n, 10n, () => true, [extra], null, owners);
const calls = [];
function predicate(row, sentinel = "default") {
  calls.push([row.id, sentinel, arguments.length]);
  return sentinel === "default";
}
const filtered = rows.METHOD(predicate);
assert.deepEqual([...filtered].map(row => row.id), ["support:w:lazy:0", "extra"]);
assert.ok(calls.length >= 2);
assert.ok(calls.every(([, sentinel, count]) => sentinel === "default" && count === 1));
assert.equal(filtered.owners, owners);
assert.equal(filtered.length, 2);
""".replace("METHOD", method))


def test_duration_and_exact_order_characterization() -> None:
    _node("""
const {durationText, clamp, compareBig, collectorSelection, state} = viewer;
for (const [value, expected] of [[0n, "0 ns"], [999n, "999 ns"], [1000n, "1 µs"],
  [123000n, "123 µs"], [1234000n, "1.234 ms"], [-1500000000n, "-1.5 s"],
  [9007199254740993000n, "9007199254.74 s"]]) assert.equal(durationText(value), expected);
for (const scale of [1000n, 1000000n, 1000000000n]) {
  for (let fraction = 0n; fraction < 1000n; fraction++) {
    const value = scale + fraction * scale / 1000n;
    const digits = fraction.toString().padStart(3, "0").replace(/0+$/, "");
    const suffix = scale === 1000n ? "µs" : scale === 1000000n ? "ms" : "s";
    assert.equal(durationText(value), "1" + (digits ? "." + digits : "") + " " + suffix);
  }
}
const ids = ["2", "10", "a", "A", "!", "é", "😀", "𐀀", "2"];
assert.deepEqual([...ids].sort(compareBig), [...ids].sort());
state.collectorSeries = ids.map(id => ({id}));
state.collectorChoices = new Map(ids.map(id => [id, true]));
assert.deepEqual(collectorSelection(), [...ids].sort());
assert.equal(clamp(9007199254740993000n, 0n, 9007199254740993001n), 9007199254740993000n);
assert.equal(clamp(-1n, 0n, 10n), 0n);
assert.equal(clamp(11n, 0n, 10n), 10n);
""")


def test_v3_normalization_preserves_bytes_and_rejects_invalid_envelopes() -> None:
    _node("""
(async () => {
const {normalizeV3Resource, safeJson, canonicalBytes} = viewer;
const legacy = value => JSON.stringify(value).replaceAll("<", "\\\\u003c")
  .replaceAll(">", "\\\\u003e").replaceAll("&", "\\\\u0026")
  .replaceAll("\\u2028", "\\\\u2028").replaceAll("\\u2029", "\\\\u2029");
const text = {value: "</script>&\\u2028\\u2029😀\\ud800", id: "10"};
assert.equal(safeJson(text), legacy(text));
assert.equal(canonicalBytes(text), new TextEncoder().encode(legacy(text)).length);
assert.equal(viewer.safeInlineAsset("</SCRIPT> </script> </style>", "script"), "<\\\\/script> <\\\\/script> </style>");
const fields = ["custom", "end_ns", "id", "lane_id", "source_id", "start_ns"];
const page = {schema: "ovperf-hot-path-page-v3", id: "columnar", kind: "events", fields,
  entries: [["<>&", "9007199254740995", "e1", "lane", "src", "9007199254740993"]]};
const bytes = value => new TextEncoder().encode(value).length;
const size = bytes(`globalThis.OVPERF_HOT_PATH_V3(${legacy(page)});\\n`);
const decoded = size - bytes(`,"fields":${legacy(fields)}`)
  + fields.reduce((sum, field) => sum + bytes(`${legacy(field)}:`), 0);
const descriptor = {id: page.id, size_bytes: size, decoded_size_bytes: decoded};
const expanded = await normalizeV3Resource(page, descriptor);
assert.deepEqual(expanded.entries, [Object.fromEntries(fields.map((field, index) => [field, page.entries[0][index]]))]);
assert.equal(Object.hasOwn(expanded, "fields"), false);
await assert.rejects(() => normalizeV3Resource({...page, entries: [[1]]}, descriptor));
await assert.rejects(() => normalizeV3Resource(page, {...descriptor, decoded_size_bytes: decoded - 1}));
const plain = {schema: "ovperf-hot-path-page-v3", id: "gzip", kind: "events", entries: []};
const raw = Buffer.from(JSON.stringify(plain));
const envelope = {encoding: "gzip-json-v1", id: plain.id,
  uncompressed_size_bytes: raw.length, data: require("node:zlib").gzipSync(raw).toString("base64")};
const compressedDescriptor = {id: plain.id, decoded_size_bytes: raw.length + bytes("globalThis.OVPERF_HOT_PATH_V3();\\n")};
assert.deepEqual(await normalizeV3Resource(envelope, compressedDescriptor), plain);
await assert.rejects(() => normalizeV3Resource({...envelope, unknown: true}, compressedDescriptor));
await assert.rejects(() => normalizeV3Resource({...envelope, id: "wrong"}, compressedDescriptor));
await assert.rejects(() => normalizeV3Resource({...envelope, uncompressed_size_bytes: raw.length - 1}, compressedDescriptor));
await assert.rejects(() => normalizeV3Resource({...envelope, data: "!!!!"}, compressedDescriptor));
await assert.rejects(() => normalizeV3Resource(envelope, {...compressedDescriptor, decoded_size_bytes: raw.length}));
})().catch(error => { console.error(error); process.exitCode = 1; });
""")


def test_compact_validation_and_lazy_projection_characterization() -> None:
    _node("""
const {validateCompactPage, compactRecords, SupportRows} = viewer;
const frames = [{identity: "root", complete: true}, {identity: "leaf", complete: false}];
const row = {id: "s", source_id: "s", kind: "periodic-cpu", lane_id: "lane",
  timestamp_ns: "5", stack_ref: 0, custom: "preserved"};
const page = {schema: "ovperf-hot-path-page-v3", layout: "sample-stack-support-v1", kind: "samples",
  id: "samples", frame_table: frames, stack_table: [[0, 1]], frame_count: 2, stack_count: 1,
  entries: [row], logical_sample_count: 1, logical_support_count: 0};
assert.equal(validateCompactPage(page), page);
const sample = [...compactRecords(page)][0];
assert.equal(sample.custom, "preserved");
assert.deepEqual(sample.frames, frames);
assert.equal(Object.hasOwn(sample, "stack_ref"), false);
assert.throws(() => validateCompactPage({...page, logical_sample_count: 2}), /logical count/);
assert.throws(() => validateCompactPage({...page, entries: [{...row, stack_ref: 2}]}), /stack reference/);
assert.throws(() => validateCompactPage({...page, entries: [{...row, timestamp_ns: "05"}]}), /timestamp/);
const cell = {...row, sample_id: "s", emission_window_id: "w", start_ns: "0", end_ns: "10"};
const cells = {...page, kind: "support_cells", entries: [cell], logical_sample_count: 0, logical_support_count: 2};
assert.equal(validateCompactPage(cells), cells);
assert.throws(() => validateCompactPage({...cells, entries: [{...cell, end_ns: "0"}]}), /support cell/);
const extra = {id: "support:w:s:0", depth: 0};
const rows = new SupportRows([{id: "page", compact: cells}], 0n, 10n, () => true, [extra]);
assert.equal(rows.length, 2);
assert.deepEqual([...rows.visibleDepths(1, 1)].map(record => record.id), ["support:w:s:1"]);
const leaf = [...rows.visibleDepths(9, 9, true)];
assert.deepEqual(leaf.map(record => record.id), ["support:w:s:1", "support:w:s:0"]);
assert.deepEqual(leaf[0].prefix, ["root", "leaf"]);
assert.equal(leaf[0].prefix_complete, false);
assert.equal(leaf[0].page_id, "page");
assert.throws(() => [...rows.visibleDepths(0, 1, false, () => false)], /canceled/);
""")


def test_phase_page_selection_uses_exact_code_unit_bounds() -> None:
    _node("""
(async () => {
const {phaseRowsForEvents, setResourceLoader} = viewer;
const ids = ["!", "10", "2", "A", "a", "é", "𐀀", "😀"].sort();
const descriptors = ids.map(id => ({id, first_key: id, last_key: id, count: 1}));
const loaded = [];
setResourceLoader(async descriptor => {
  loaded.push(descriptor.id);
  return {schema: "ovperf-hot-path-page-v3", kind: "phases", entries: [{id: descriptor.id}]};
});
const index = {phaseDirectory: {schema: "ovperf-hot-path-directory-v3", count: ids.length, pages: descriptors}};
const wanted = ["😀", "2", "!", "é", "A", "𐀀"];
assert.deepEqual((await phaseRowsForEvents(index, wanted.map(id => ({id})))).map(row => row.id), [...wanted].sort());
assert.deepEqual(loaded, [...wanted].sort());
loaded.length = 0;
assert.deepEqual(await phaseRowsForEvents(index, [{id: "2"}], () => false), []);
assert.deepEqual(loaded, []);
})().catch(error => { console.error(error); process.exitCode = 1; });
""")


def test_saved_analysis_request_equality_is_locale_independent() -> None:
    _node("""
const {savedAiAnalysis} = viewer;
const sha = "a".repeat(64);
const request = {ai_prompt_revision: "revision", scope: {"é": 1, "A": 2, "10": 3, "2": 4, "😀": 5}};
const saved = {source_sha256: sha, request_sha256: sha, capture: "capture", prompt_revision: "revision",
  analysis_request: {scope: Object.fromEntries(Object.entries(request.scope).reverse()), ai_prompt_revision: "revision"},
  state: "ready", conclusion: "Conclusion", evidence: [{id: "f", label: "fact", window_id: "w",
    unit: "ns", value: "10", interval: {start_ns: "0", end_ns: "10"}}],
  citations: ["f"], observations: [{citation: "f", value: "10", unit: "ns"}],
  hypotheses: ["Hypothesis."], missing_evidence: ["More evidence"]};
const bundle = {source: {sha256: sha, capture: "capture"}, analysis_request: request,
  analysis_request_sha256: sha, ai_analysis: saved};
assert.equal(savedAiAnalysis(bundle), saved);
saved.analysis_request.scope["A"] = 9;
assert.equal(savedAiAnalysis(bundle), null);
""")


def test_detail_validation_rejects_falsy_intervals() -> None:
    _node("""
const descriptor = {id: "undefined", lane_id: "lane", start_ns: "0", end_ns: "10",
  event_count: 1, sample_count: 0, support_band_count: 0, record_count: 1};
for (const record of [false, 0, "", null]) {
  const page = {schema: "ovperf-hot-path-window-page-v2", id: "undefined", window_id: "w", lane_id: "lane",
    start_ns: "0", end_ns: "10", events: [record], samples: [], support_bands: []};
  assert.throws(() => viewer.validateDetailPage(page, descriptor, "w"));
}
""")


def test_binary_code_points_preserve_all_byte_values() -> None:
    _node("""
for (let byte = 0; byte < 256; byte++) {
  const character = String.fromCharCode(byte);
  assert.equal(character.charCodeAt(0), character.codePointAt(0));
  const sha = byte.toString(16).padStart(2, "0").repeat(32);
  assert.equal(viewer.scriptIntegrity(sha), "sha256-" + Buffer.alloc(32, byte).toString("base64"));
}
""")


def test_timestamp_parser_preserves_legacy_format_and_rejection() -> None:
    _node(r"""
const formatter = new Intl.DateTimeFormat(undefined, {year: "numeric", month: "short", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", timeZoneName: "short"});
function legacy(value) {
  const parts = /^(\d{4}-\d{2}-\d{2})(?:[ Tt](\d{2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?(?:([Zz])|([+-])(\d{2})(?::?(\d{2}))?)?$/.exec(String(value || "").trim());
  if (!parts) return value;
  const [, day, hour, minute, second, fraction, zulu, sign, hours = "00", minutes = "00"] = parts;
  if (day.startsWith("0000") || (zulu && !hour) || Number(hours) > 23 || Number(minutes) > 59) return value;
  const utc = `${day}T${hour || "00"}:${minute || "00"}:${second || "00"}.${(fraction || ".0").slice(1, 4).padEnd(3, "0")}Z`;
  const date = new Date(utc);
  if (Number.isNaN(date.getTime()) || date.toISOString() !== utc) return value;
  const offset = (Number(hours) * 60 + Number(minutes)) * 60000;
  date.setTime(date.getTime() - (sign === "-" ? -offset : offset));
  return formatter.format(date);
}
for (const day of ["2026-10-29", "2024-02-29", "2024-02-30", "0000-01-01", "2026-1-29"]) {
  for (const separator of ["", " ", "T", "t", "x"]) {
    for (const time of ["", "00:00", "23:59:59", "24:00", "12:34:56.12345", "12:34:56."]) {
      for (const zone of ["", "Z", "z", "+12", "-01:30", "+2359", "+24:00", "+00:60", "+123"]) {
        const value = day + separator + time + zone;
        assert.equal(viewer.formatRunTimestamp(value), legacy(value), value);
      }
    }
  }
}
for (const value of [null, undefined, false, 0, "", " malformed ", "\n2026-10-29T12:34:56Z\n"]) {
  assert.equal(viewer.formatRunTimestamp(value), legacy(value));
}
""")


def test_timestamp_parts_preserve_long_fractions_and_suffix_boundaries() -> None:
    shared = SOURCE.parents[5] / "ovperf-service-dashboard/src/ovperf/static/pages/shared/formatting.js"
    if not shared.is_file():
        pytest.skip("compares with the service package's formatting module, which is not installed")
    _node("const sharedSource = " + json.dumps(shared.read_text()) + ";\n" + r"""
const shared = new Function(sharedSource.replace(/^export /gm, "") + "; return {formatTimestamp};")();
const legacy = /^(\d{4}-\d{2}-\d{2})(?:[ Tt](\d{2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?(?:([Zz])|([+-])(\d{2})(?::?(\d{2}))?)?$/;
function check(value) {
  assert.deepEqual(viewer.runTimestampParts(value), legacy.exec(value.trim())?.slice(1) || null);
  assert.equal(viewer.formatRunTimestamp(value), shared.formatTimestamp(value));
}
for (const separator of [" ", "T", "t"]) {
  for (const time of ["", "00:00", "23:59:59", "12:34:56.12345", "24:00", "12:60", "12:34:60",
    "12:34:", "12:34:5", "12:34:567", "12:34.", "12:34:56.", "12:34:56..1"]) {
    for (const zone of ["", "Z", "z", "+00", "-00", "+2359", "-23:59", "+24:00", "+00:60",
      "+12:3", "+123", "+1", "+00Z"]) check("2024-02-29" + separator + time + zone);
  }
}
for (const zone of ["", "Z", "z", "+12", "-01:30", "+2359", "+24:00", "+00:60"]) check("2024-02-29" + zone);
for (const ending of ["\r", "\n", "\r\n", "\u2028", "\u2029"]) {
  check(ending + "2024-02-29T12:34:56.123+12:30" + ending);
  for (const boundary of ["2024-02-29", "2024-02-29T12:34", "2024-02-29T12:34:56.123"]) {
    check(boundary + ending + "Z");
    check(boundary + ending + "+12:30");
  }
}
for (const length of [1_000, 10_000, 100_000, 1_000_000]) {
  const fraction = "1234567890".repeat(length / 10);
  for (const suffix of ["", "Z", "+23:59", "+24:00", "+00:60", "!", "0!", ".1", "\nZ", "\u2028Z"]) {
    check("2024-02-29T12:34:56." + fraction + suffix);
  }
}
""")


def test_capability_errors_name_only_the_unsupported_or_missing_entries() -> None:
    _node(r"""
assert.throws(() => viewer.validateV3Catalog(), /^Error: Unsupported v3 required capabilities: \["future-x-v1"\]$/);
""", manifest='{required_capabilities: ["paged-catalog-v1", "indexed-records-v3", "future-x-v1"]}')
    _node(r"""
assert.throws(() => viewer.validateV3Catalog(), /^Error: Missing v3 required capabilities: \["indexed-records-v3"\]$/);
""", manifest='{required_capabilities: ["paged-catalog-v1"]}')


def test_missing_manifest_message_names_every_supported_schema() -> None:
    source = SOURCE.read_text()
    message = source[source.index("Missing or unsupported manifest.js"):].split('"', 1)[0]
    assert all(f"ovperf-hot-path-v{version}" in message for version in (1, 2, 3))
