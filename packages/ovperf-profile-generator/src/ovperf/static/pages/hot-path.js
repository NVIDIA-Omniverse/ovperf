/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

(function () {
  "use strict";

  const manifest = globalThis.OVPERF_HOT_PATH_MANIFEST;
  const exportAssets = globalThis.OVPERF_HOT_PATH_EXPORT_ASSETS;
  const viewerRelease = globalThis.OVPERF_HOT_PATH_VIEWER_RELEASE;
  const hostedBuildId = document.documentElement?.dataset.ovperfProfileUiBuild || "";
  const hostedResourceQuery = (() => {
    try { return document.currentScript?.src ? new URL(document.currentScript.src).search : ""; }
    catch { return ""; } // Standalone embeds may have no usable script URL.
  })();
  const resourceUrl = (path) => hostedResourceQuery ? `${path}${hostedResourceQuery}` : path;
  const presentationColors = {};
  let presentationReady = false;

  function resolvePresentationColors() {
    const style = getComputedStyle(document.documentElement);
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    if (!context) return;
    // Connected canvas color parsing also resolves currentColor and color-mix.
    canvas.hidden = true;
    canvas.style.color = style.color;
    document.body.append(canvas);
    for (const name of ["background", "text", "muted", "plot-background", "plot-ruler",
      "plot-lane", "plot-lane-collapsed", "plot-border", "plot-text"]) {
      const value = style.getPropertyValue(`--ovperf-ui-${name}`).trim();
      // Invalid canvas assignments leave the previous color unchanged. Two
      // sentinels distinguish rejection from a valid color matching either one.
      context.fillStyle = "#010203";
      context.fillStyle = value;
      const color = context.fillStyle;
      context.fillStyle = "#040506";
      context.fillStyle = value;
      if (context.fillStyle === color) presentationColors[name] = color;
    }
    canvas.remove();
  }

  function canonicalAiRequest(value) {
    return JSON.stringify(value, function (_, item) {
      return item && typeof item === "object" && !Array.isArray(item)
        ? Object.fromEntries(Object.keys(item).sort(compareBig).map((key) => [key, item[key]])) : item;
    });
  }

  function savedAiAnalysis(bundle) {
    const saved = bundle?.ai_analysis;
    const text = (value) => typeof value === "string" && value.trim() && value.length <= 2000;
    try {
      if (!saved || new TextEncoder().encode(JSON.stringify(saved)).length > 65536
        || saved.source_sha256 !== bundle.source?.sha256 || saved.capture !== bundle.source?.capture
        || !/^[0-9a-f]{64}$/.test(saved.source_sha256) || !/^[0-9a-f]{64}$/.test(saved.request_sha256)
        || saved.prompt_revision !== bundle.analysis_request?.ai_prompt_revision
        || saved.request_sha256 !== bundle.analysis_request_sha256) return null;
      if (saved.state === "unavailable") return text(saved.reason) && text(saved.next_step) ? saved : null;
      if (canonicalAiRequest(saved.analysis_request) !== canonicalAiRequest(bundle.analysis_request)) return null;
      if (!["ready", "insufficient_evidence"].includes(saved.state) || !text(saved.conclusion)
        || !Array.isArray(saved.evidence) || saved.evidence.length > 96
        || !Array.isArray(saved.citations) || !Array.isArray(saved.observations)
        || !Array.isArray(saved.hypotheses) || !saved.hypotheses.every(text)
        || !Array.isArray(saved.missing_evidence) || !saved.missing_evidence.length || !saved.missing_evidence.every(text)) return null;
      const facts = new Map(saved.evidence.map((fact) => [fact.id, fact]));
      if (facts.size !== saved.evidence.length || !saved.evidence.every((fact) =>
        text(fact.id) && text(fact.label) && text(fact.window_id) && ["ns", "samples"].includes(fact.unit)
        && /^\d+$/.test(fact.value) && /^\d+$/.test(fact.interval?.start_ns)
        && /^\d+$/.test(fact.interval?.end_ns) && BigInt(fact.interval.end_ns) > BigInt(fact.interval.start_ns))) return null;
      if (!saved.citations.every((id) => facts.has(id)) || !saved.observations.every((row) =>
        facts.has(row.citation) && facts.get(row.citation).value === row.value && facts.get(row.citation).unit === row.unit)
        || (saved.state === "ready" && (!saved.citations.length || !saved.observations.length))) return null;
      return saved;
    } catch { return null; } // Malformed saved analysis must never be rendered.
  }

  function aiTimeline(hypothesis) {
    const figure = node("figure", null, "ai-timeline");
    figure.append(node("figcaption", "Synthetic timeline — illustrative; placement and widths are schematic"));
    const graphic = svgNode("svg", { viewBox: "0 0 360 64", role: "img",
      "aria-labelledby": "ai-timeline-title", "aria-describedby": "ai-timeline-description" });
    graphic.append(svgNode("title", { id: "ai-timeline-title" }, "Synthetic bottleneck timeline"),
      svgNode("desc", { id: "ai-timeline-description" },
        `${hypothesis ? "Unverified candidate: " + hypothesis : "Cause undetermined."} The hatched band represents unknown or unattributed work in the original saved analysis scope. Placement and widths are schematic, not recorded timing.`));
    const definitions = svgNode("defs");
    const pattern = svgNode("pattern", { id: "ai-unknown-pattern", width: 8, height: 8, patternUnits: "userSpaceOnUse" });
    pattern.append(svgNode("path", { d: "M-2 2L2-2M0 8L8 0M6 10L10 6", class: "ai-unknown-hatch" }));
    definitions.append(pattern);
    // Fixed qualitative geometry: measurements and recorded windows never set positions or widths.
    graphic.append(definitions, svgNode("rect", { x: 1, y: 8, width: 358, height: 48, rx: 6,
      fill: "url(#ai-unknown-pattern)", class: "ai-scope-band" }));
    if (hypothesis) graphic.append(svgNode("rect", { x: 80, y: 16, width: 200, height: 32, rx: 4, class: "ai-candidate" }));
    graphic.append(svgNode("text", { x: 180, y: 37, "text-anchor": "middle", class: "ai-timeline-label" },
      hypothesis ? "Unverified candidate" : "Cause undetermined"));
    figure.append(graphic, node("p", `Hatched band: unknown or unattributed${hypothesis ? " · Outline: unverified candidate" : ""}.`, "scope-note"));
    return figure;
  }

  function renderAiDetails(saved, citedIds, facts, detail) {
    const scope = manifest.analysis_request.scope || {};
    const boundary = manifest.analysis_request.boundary || {};
    detail(`Capture: ${saved.capture} · SHA-256 ${saved.source_sha256}`);
    detail(`Saved analysis scope: process ${scope.process ?? "all selected processes"}; boundary ${boundary.domain ?? "recorded"} / ${boundary.range ?? "recorded windows"}; interval ${scope.start_ns ?? "capture start"}–${scope.end_ns ?? "capture end"} ns. Prompt ${saved.prompt_revision}.`);
    detail(`Analysis request SHA-256: ${saved.request_sha256}`);
    if (saved.state === "unavailable") {
      detail(saved.reason); detail(saved.next_step); return;
    }
    detail("AI interpretation (unverified)", "h3");
    detail(saved.conclusion);
    detail("Measured evidence", "h3");
    for (const id of citedIds) {
      const fact = facts.get(id);
      detail(`${fact.label}: ${fact.value}${fact.denominator ? " / " + fact.denominator : ""} ${fact.unit} · process ${fact.process ?? "unknown"} · ${fact.boundary} · ${fact.phase} · [${fact.interval.start_ns}, ${fact.interval.end_ns}) ns · window ${fact.window_id} · ${id}`);
    }
    detail("Hypotheses — unverified causes", "h3");
    saved.hypotheses.forEach((text) => detail(text));
    detail("Evidence limits and next measurements", "h3");
    saved.missing_evidence.forEach((text) => detail(text));
  }

  function renderAiAnalysis() {
    const box = document.getElementById("ai-analysis-content");
    if (!box) return;
    box.replaceChildren();
    const line = (text, tag = "p", parent = box) => parent.append(node(tag, text));
    const saved = savedAiAnalysis(manifest);
    if (!saved) {
      line(manifest?.ai_analysis ? "Saved AI analysis is malformed or belongs to a different capture or scope."
        : "No saved AI analysis is available for this report.");
      return;
    }
    const facts = new Map((saved.state === "unavailable" ? [] : saved.evidence).map((fact) => [fact.id, fact]));
    const citedIds = new Set(saved.state === "unavailable" ? []
      : [...saved.citations, ...saved.observations.map((row) => row.citation)]);
    const multipleWindows = new Set([...citedIds].map((id) => facts.get(id).window_id)).size > 1;
    let statusLabel = "Saved analysis · Ready (unverified)";
    if (saved.state === "insufficient_evidence") statusLabel = "Insufficient evidence";
    else if (saved.state === "unavailable") statusLabel = "AI analysis unavailable";
    line(statusLabel);
    if (saved.state === "unavailable") { line("Saved analysis scope"); } else {
      // Dots within names or decimals are not sentence breaks; preserve the complete hypothesis.
      const hypothesis = saved.hypotheses.map((text) => text.trim()).find((text) => text.length <= 240
        && /^(?:[^.!?。！？\r\n]|\.(?=\S))+[.!?。！？]$/u.test(text)) || "";
      line(hypothesis ? `Presumption (unverified): ${hypothesis}`
        : "Bottleneck undetermined: the saved evidence does not establish a cause.");
      line(`Saved conclusion (unverified): ${saved.conclusion}`);
      line(`Saved analysis scope${multipleWindows ? " · Evidence spans multiple recorded windows" : ""}`);
      box.append(aiTimeline(hypothesis));
    }
    if (manifest.subset) line("This saved analysis describes the original capture scope; it was not recomputed for this exported selection.");
    const details = node("details");
    details.append(node("summary", "Details"));
    box.append(details);
    const detail = (text, tag = "p") => line(text, tag, details);
    renderAiDetails(saved, citedIds, facts, detail);
  }

  function hostedReleaseError() {
    if (!hostedBuildId) return "";
    if (viewerRelease?.build_id !== hostedBuildId
      || !exportAssets || typeof exportAssets.css !== "string"
      || typeof exportAssets.js !== "string") {
      return `Hosted viewer ${hostedBuildId} bootstrap did not load a matching release.`;
    }
    if (manifest && !viewerRelease.supported_bundle_schemas?.includes(manifest.schema)) {
      return `Hosted viewer ${hostedBuildId} does not support data schema ${manifest.schema || "unknown"}.`;
    }
    return "";
  }
  const byId = (id) => document.getElementById(id);
  const ui = {
    status: byId("status"),
    sampleSource: byId("sample-source"),
    detailMemory: byId("detail-memory-budget"),
    windowSelect: byId("window-select"),
    cohortSelect: byId("cohort-select"),
    alternateBoundaries: byId("alternate-boundaries"),
    groupSearch: byId("group-search"),
    occurrenceSearch: byId("occurrence-search"),
    occurrenceSort: byId("occurrence-sort"),
    previousWindow: byId("previous-window"),
    nextWindow: byId("next-window"),
    occurrencePosition: byId("occurrence-position"),
    summaryView: byId("summary-view"),
    recordedView: byId("recorded-view"),
    virtualSummary: byId("virtual-summary"),
    virtualDescription: byId("virtual-description"),
    virtualLoading: byId("virtual-loading"),
    virtualProgress: byId("virtual-progress"),
    virtualProgressLabel: byId("virtual-progress-label"),
    virtualProgressNote: byId("virtual-progress-note"),
    virtualRetry: byId("virtual-retry"),
    virtualZones: byId("virtual-zones"),
    virtualAllZones: byId("virtual-all-zones"),
    virtualZoneSearch: byId("virtual-zone-search"),
    zoneEvolution: byId("zone-evolution"),
    evolutionWindow: byId("evolution-window"),
    evolutionOpen: byId("evolution-open"),
    threadSelect: byId("thread-select"),
    threadId: byId("thread-id"),
    applyThread: byId("apply-thread"),
    allThreads: byId("all-threads"),
    search: byId("search"),
    panMode: byId("pan-mode"),
    rangeMode: byId("range-mode"),
    zoomIn: byId("zoom-in"),
    zoomOut: byId("zoom-out"),
    openNvtx: byId("open-nvtx"),
    zoom: byId("zoom-selection"),
    resetView: byId("reset-view"),
    resetFilters: byId("reset-filters"),
    rangeStart: byId("range-start"),
    rangeEnd: byId("range-end"),
    applyRange: byId("apply-range"),
    exportHtml: byId("export-html"),
    exportSvg: byId("export-svg"),
    exportPng: byId("export-png"),
    provenance: byId("provenance"),
    filterCounts: byId("filter-counts"),
    warningBox: byId("warning-box"),
    warningList: byId("warning-list"),
    healthSummary: byId("health-summary"),
    diagnosticList: byId("diagnostic-list"),
    overview: byId("window-overview"),
    phaseBudget: byId("phase-budget"),
    aggregateOnly: byId("aggregate-only"),
    tree: byId("nvtx-tree"),
    rankedZones: byId("ranked-zones"),
    details: byId("selection-details"),
    timeline: byId("timeline"),
    timelineLoading: byId("timeline-loading"),
    timelineProgressLabel: byId("timeline-progress-label"),
    timelineScroll: byId("timeline-scroll"),
    timelineStage: byId("timeline-stage"),
    timelineSurface: byId("timeline-surface"),
    timelineCanvas: byId("timeline-canvas"),
    timelineTooltip: byId("timeline-tooltip"),
    laneLabels: byId("lane-labels"),
    timelineCoverage: byId("timeline-coverage"),
    timelineRetry: byId("timeline-retry"),
    allTimelineRanges: byId("all-timeline-ranges"),
    viewport: byId("viewport-label"),
    evidenceList: byId("evidence-list"),
    evidenceCount: byId("evidence-count"),
    evidencePrevious: byId("evidence-previous"),
    evidenceNext: byId("evidence-next"),
    revealSelection: byId("reveal-selection"),
    functions: byId("function-summary"),
    modules: byId("module-summary"),
    functionDenominator: byId("function-denominator"),
    moduleDenominator: byId("module-denominator"),
    stack: byId("full-stack"),
    stackScope: byId("stack-scope"),
    collector: byId("collector-metrics"),
    collectorStatus: byId("collector-status"),
    collectorSearch: byId("collector-search"),
    collectorChoices: byId("collector-choices"),
    collectorGraphs: byId("collector-graphs"),
    collectorDetails: byId("collector-sample-details"),
    collectorRetry: byId("collector-retry"),
    collectorFind: byId("collector-find-scopes"),
    collectorCancel: byId("collector-cancel-discovery"),
    collectorFit: byId("collector-fit-context"),
    collectorDiscoveryStatus: byId("collector-discovery-status"),
    collectorTargets: byId("collector-scope-targets"),
  };
  const state = {
    detail: null,
    windowId: "",
    thread: "",
    sampleKind: manifest?.subset?.sample_kind || (manifest?.capabilities?.python_sampling ? "periodic-python" : "periodic-cpu"),
    sampleKindExplicit: Boolean(manifest?.subset?.sample_kind),
    query: "",
    viewStart: 0n,
    viewEnd: 0n,
    eventId: "",
    sampleId: "",
    gpuId: "",
    gpuSnapshot: null,
    gpuCaller: null,
    gpuDevice: "",
    gpuLane: "",
    gpuActivityPage: 0,
    gpuActivityScope: "",
    selectedSnapshot: null,
    selectionTarget: "",
    rangeStart: null,
    rangeEnd: null,
    interactionMode: "pan",
    drag: null,
    spacePan: false,
    lanes: [],
    laneLayout: [],
    focusedThread: "",
    detailLane: "",
    hitRegions: [],
    inspectorPage: 0,
    inspectorRows: null,
    inspectorToken: "",
    inspectorRequest: 0,
    searchMatches: { events: [], samples: [], bands: [] },
    searchReadyQuery: "",
    searchRequest: 0,
    searchTimer: 0,
    detailIndex: null,
    coverageError: "",
    coverageErrorSource: "",
    viewportRequest: 0,
    analysis: null,
    analysisRequest: 0,
    analysisError: "",
    analysisTimer: 0,
    analysisRefresh: null,
    gpuEvidence: { token: "", pending: false, error: "", analysis: null },
    groups: [],
    groupKey: "",
    cohort: "",
    view: "summary",
    sortMetric: "p95",
    sortDirection: "descending",
    virtualRows: null,
    virtualGroupKey: "",
    zoneKey: "",
    request: 0,
    collectorSeries: [],
    collectorChoices: new Map(),
    collectorData: { records: [], token: "", error: "", pending: false, retry: false },
    collectorDiscovery: null,
  };
  const loaded = new Map();
  const zoneLoaded = new Map();
  const waiting = new Map();
  const windowParts = new Map();
  const indexLoaded = new Map();
  const indexWaiting = new Map();
  const pageWaiting = new Map();
  const identityWaiting = new Map();
  const v3Waiting = new Map();
  const v3ActivePages = new Map();
  let v3CacheGeneration = 0;
  const pageLoadQueue = [];
  const collapseState = new Map();
  const timelineLoadingRows = new Map();
  let detailPages;
  let captureStart = 0n;
  let timelineFrame = 0;
  let timelineHover = null;
  let activePageLoads = 0;
  let v3ReservedBytes = 0;
  const SVG_NS = ["http:", "", "www.w3.org", "2000", "svg"].join("/");
  const MAX_RENDERED_EVENTS = 1_000;
  const MAX_RENDERED_SAMPLES = 1_000;
  const MAX_RENDERED_SUPPORT_BANDS = 1_000;
  const MAX_RENDERED_SUMMARY_ROWS = 1_000;
  const MAX_EXPORTED_ZONE_ROWS = 200;
  const MAX_HTML_EXPORT_RECORDS = 250_000;
  function viewerDetailCacheBytes(bundle) {
    const mib = bundle?.viewer?.detail_cache_mib;
    return ([64, 128, 256, 512, 1024].includes(mib) ? mib : 64) * 1024 * 1024;
  }

  let DETAIL_PAGE_CACHE_BYTES = viewerDetailCacheBytes(manifest);
  const INSPECTOR_PAGE_SIZE = 100;
  const TIMELINE_GUTTER = 190;
  const TIMELINE_RULER = 30;
  const COLLAPSED_LANE_HEIGHT = 44;
  const EXPANDED_LANE_HEIGHT = 126;
  const DETAIL_PAGE_MAX_BYTES = 8 * 1024 * 1024;

  function pumpPageLoads() {
    while (activePageLoads < 4 && pageLoadQueue.length) {
      const queued = pageLoadQueue[0];
      if (!detailPages.makeRoom(queued.bytes, [], null, queued.id)) {
        if (activePageLoads) break;
        pageLoadQueue.shift();
        queued.fail(new Error("Resource and live projections exceed detail memory budget; narrow the selected scope"));
        continue;
      }
      pageLoadQueue.shift();
      if (queued.id) v3ActivePages.set(queued.id, queued);
      v3ReservedBytes += queued.bytes;
      activePageLoads += 1;
      let reserved = queued.bytes;
      const releaseBytes = () => {
        if (v3ActivePages.get(queued.id) === queued) v3ActivePages.delete(queued.id);
        v3ReservedBytes -= reserved; reserved = 0;
      };
      Promise.resolve().then(() => queued.start(releaseBytes)).catch(() => {}).finally(() => {
        releaseBytes();
        activePageLoads -= 1;
        pumpPageLoads();
      });
    }
  }

  function enqueuePageLoad(start, bytes = 0, fail = () => {}, id = null) {
    pageLoadQueue.push({ start, bytes, fail, id });
    pumpPageLoads();
  }

  function viewerErrorMessage(error) {
    return error instanceof Error ? error.message : String(error);
  }

  function reportViewerError(error) {
    setStatus(String(error), true);
  }

  function setStatus(message, error) {
    ui.status.textContent = message;
    ui.status.classList.toggle("error", Boolean(error));
  }

  const runTimestampFormatter = new Intl.DateTimeFormat(undefined, {
    year: "numeric", month: "short", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", timeZoneName: "short",
  });

  function runTimestampParts(value) {
    const date = /^(\d{4}-\d{2}-\d{2})(.*)$/.exec(String(value || "").trim());
    if (!date) return null;
    const [, day, remainder] = date;
    let hour, minute, second, fraction, zone = remainder;
    if (remainder && " Tt".includes(remainder[0])) {
      const time = /^[ Tt](\d{2}):(\d{2})(?::(\d{2})(\.\d+)?)?/.exec(remainder);
      if (!time) return null;
      [, hour, minute, second, fraction] = time;
      zone = remainder.slice(time[0].length);
    }
    const offset = /^(?:([Zz])|([+-])(\d{2})(?::?(\d{2}))?)?$/.exec(zone);
    if (!offset) return null;
    const [, zulu, sign, offsetHours, offsetMinutes] = offset;
    return [day, hour, minute, second, fraction, zulu, sign, offsetHours, offsetMinutes];
  }

  function formatRunTimestamp(value) {
    // This classic-script viewer cannot import the shared ES module.
    // Keep parsing/options in sync with shared/formatting.js; offset-less values are UTC.
    const parts = runTimestampParts(value);
    if (!parts) return value;
    const [day, hour, minute, second, fraction, zulu, sign, offsetHours = "00", offsetMinutes = "00"] = parts;
    if (day.startsWith("0000") || (zulu && !hour) || Number(offsetHours) > 23 || Number(offsetMinutes) > 59) return value;
    const utcText = `${day}T${hour || "00"}:${minute || "00"}:${second || "00"}.${(fraction || ".0").slice(1, 4).padEnd(3, "0")}Z`;
    const date = new Date(utcText);
    if (Number.isNaN(date.getTime()) || date.toISOString() !== utcText) return value;
    const offset = (Number(offsetHours) * 60 + Number(offsetMinutes)) * 60000;
    date.setTime(date.getTime() - (sign === "-" ? -offset : offset));
    return runTimestampFormatter.format(date);
  }

  function setTimelineCoverage(message = state.timelineCoverageMessage || "") {
    state.timelineCoverageMessage = message;
    const paintNotice = state.timelinePaintData?.sampleDensityLanes?.size
      ? " Sampled stacks use overview density within the shared detail budget; NVTX ranges remain exact. Zoom in for exact sampled stacks." : "";
    const budgetNotice = detailPages && compactMemory().minimum + v3ReservedBytes > detailPages.maxBytes
      ? " Live detail exceeds the reduced memory budget; release the selected or pending scope before loading more detail." : "";
    const notes = [...new Set([state.analysisError, state.coverageError])]
      .filter((reason) => reason && !message.includes(reason));
    const retention = retentionText();
    ui.timelineCoverage.textContent = `${message}${paintNotice}${budgetNotice}${notes.map((reason) => " " + reason + ".").join("")}${retention ? " " + retention : ""}`;
    if (state.analysisError || state.coverageError) ui.timelineRetry.hidden = false;
  }

  function setTimelineLoading(loading = false) {
    timelineLoadingRows.forEach(({ panel }) => panel.remove());
    timelineLoadingRows.clear();
    ui.timelineLoading.hidden = !loading;
    ui.timelineScroll.setAttribute("aria-busy", String(loading));
    ui.timelineProgressLabel.parentElement.hidden = false;
  }

  function clearCoverageError(source = "") {
    if (source && state.coverageErrorSource !== source) return;
    state.coverageError = "";
    state.coverageErrorSource = "";
  }

  function big(value) {
    try { return BigInt(String(value ?? "0")); }
    catch { return 0n; } // Display-only values retain the zero fallback.
  }

  // Math.min/max cannot accept BigInt timestamps or exact metrics.
  function minBig(left, right) {
    if (left < right) return left;
    return right;
  }

  function maxBig(left, right) {
    if (left > right) return left;
    return right;
  }

  function clamp(value, low, high) {
    if (value < low) return low;
    if (value > high) return high;
    return value;
  }

  // Timestamps remain BigInt. Only a bounded quotient of subtracted offsets becomes Number.
  function percent(value, start, end) {
    const span = end - start;
    if (span <= 0n) return 0;
    const offset = clamp(value - start, 0n, span);
    return Number(offset * 1_000_000n / span) / 10_000;
  }

  function durationText(value) {
    let valueNs = big(value);
    const sign = valueNs < 0n ? "-" : "";
    if (valueNs < 0n) valueNs = -valueNs;
    const units = [[1_000_000_000n, "s"], [1_000_000n, "ms"], [1_000n, "µs"], [1n, "ns"]];
    const [scale, suffix] = units.find(([candidate]) => valueNs >= candidate) || units[3];
    const whole = valueNs / scale;
    const fraction = scale === 1n ? "" : (valueNs % scale * 1_000n / scale).toString().padStart(3, "0").replace(/0{1,3}$/, "");
    const decimal = fraction ? "." + fraction : "";
    return `${sign}${whole}${decimal} ${suffix}`;
  }

  function compareBig(a, b) {
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
  }

  function supportsManifest(schema) {
    return schema === "ovperf-hot-path-v1" || schema === "ovperf-hot-path-v2" || schema === "ovperf-hot-path-v3";
  }

  function v3Directory(value) {
    if (value?.schema !== "ovperf-hot-path-directory-v3" || !Number.isSafeInteger(value.count)
      || value.count < 0 || (Array.isArray(value.pages) === Array.isArray(value.directory_pages))) {
      throw new Error("Invalid v3 directory");
    }
    return value.pages || value.directory_pages;
  }

  globalThis.OVPERF_HOT_PATH_V3 = (payload) => {
    const pending = v3Waiting.get(String(payload?.id));
    if (pending) pending.payload = payload;
  };

  const COMPACT_LAYOUT = "sample-stack-support-v1";
  const canonicalBytes = (value) => new TextEncoder().encode(safeJson(value)).length;

  function compactFrames(page, row) {
    return Object.hasOwn(row, "frames") ? row.frames : page.stack_table[row.stack_ref].map((i) => page.frame_table[i]);
  }

  function validCompactFrame(value) {
    return value && typeof value === "object" && !Array.isArray(value) && typeof value.identity === "string";
  }

  function compactStackWidths(frames) {
    let prefix = 0, support = 0, complete = true;
    frames.forEach((frame, depth) => {
      prefix += canonicalBytes(frame.identity) + Number(depth > 0);
      complete = complete && (Object.hasOwn(frame, "complete") ? frame.complete : true);
      support = Math.max(support, prefix + canonicalBytes(frame) - 2
        + 3 * (String(depth).length - 1) + canonicalBytes(complete) - 4);
    });
    return [frames.reduce((sum, frame) => sum + canonicalBytes(frame) + 1, 0) - Number(frames.length > 0), support];
  }

  function validateCompactRow(page, row, stackWidths) {
    if (!row || typeof row !== "object" || Array.isArray(row)
      || Object.hasOwn(row, "frames") === Object.hasOwn(row, "stack_ref")
      || Object.hasOwn(row, "stack_ref") && (!Number.isSafeInteger(row.stack_ref) || row.stack_ref < 0 || row.stack_ref >= page.stack_table.length)) {
      throw new Error("Invalid compact stack reference");
    }
    if (["id", "source_id", "kind", "lane_id"].some(key => typeof row[key] !== "string")
      || typeof row.timestamp_ns !== "string" || !/^-?\d+$/.test(row.timestamp_ns)
      || String(BigInt(row.timestamp_ns)) !== row.timestamp_ns) throw new Error("Invalid compact sample identity or timestamp");
    const frames = compactFrames(page, row);
    if (!Array.isArray(frames) || frames.some((value) => !validCompactFrame(value))) throw new Error("Invalid literal stack");
    let widths = stackWidths.get(row.stack_ref);
    if (!widths) {
      widths = compactStackWidths(frames);
      if (Object.hasOwn(row, "stack_ref")) stackWidths.set(row.stack_ref, widths);
    }
    let projected;
    if (page.kind === "support_cells") {
      if (!frames.length || row.sample_id !== row.id || typeof row.emission_window_id !== "string" || !row.emission_window_id
        || typeof row.timestamp_ns !== "string" || !/^-?\d+$/.test(row.timestamp_ns)
        || typeof row.start_ns !== "string" || typeof row.end_ns !== "string"
        || !/^-?\d+$/.test(row.start_ns) || !/^-?\d+$/.test(row.end_ns)
        || String(BigInt(row.start_ns)) !== row.start_ns || String(BigInt(row.end_ns)) !== row.end_ns
        || BigInt(row.start_ns) >= BigInt(row.end_ns)) throw new Error("Invalid support cell");
      projected = canonicalBytes(compactSupportRecord(row, {}, 0, [], true)) + widths[1];
    } else {
      const sample = { ...row };
      delete sample.frames;
      delete sample.stack_ref;
      projected = canonicalBytes({ ...sample, frames: [] }) + widths[0];
    }
    if (projected > DETAIL_PAGE_MAX_BYTES - 128) throw new Error("Projected single-record limit exceeded");
    return page.kind === "support_cells" ? frames.length : 0;
  }

  function validateCompactPage(page, capabilities = manifest?.required_capabilities || []) {
    const tables = [page.entries, page.frame_table, page.stack_table];
    if (page.layout !== COMPACT_LAYOUT || !capabilities.includes(COMPACT_LAYOUT)
      || page.schema !== "ovperf-hot-path-page-v3" || !["samples", "support_cells"].includes(page.kind)
      || Object.hasOwn(page, "fields") || tables.some((table) => !Array.isArray(table))
      || !page.entries.length || tables.reduce((sum, table) => sum + table.length, 0) > 2048
      || canonicalBytes(page) + 32 > DETAIL_PAGE_MAX_BYTES
      || page.frame_count !== page.frame_table.length || page.stack_count !== page.stack_table.length
      || page.frame_table.some((value) => !validCompactFrame(value))
      || page.stack_table.some((stack) => !Array.isArray(stack) || stack.some((i) => !Number.isSafeInteger(i) || i < 0 || i >= page.frame_table.length))) {
      throw new Error("Invalid compact page/dictionary");
    }
    const stackWidths = new Map();
    let logical = 0;
    for (const row of page.entries) logical += validateCompactRow(page, row, stackWidths);
    if (page.logical_sample_count !== (page.kind === "samples" ? page.entries.length : 0)
      || page.logical_support_count !== logical) throw new Error("Compact logical count mismatch");
    return page;
  }

  function compactSupportRecord(row, frame, depth, prefix, complete) {
    const id = `support:${row.emission_window_id}:${row.sample_id}:${depth}`;
    const record = { id, source_id: id, global_tid: row.global_tid, lane_id: row.lane_id, kind: row.kind,
      start_ns: row.start_ns, end_ns: row.end_ns, depth,
      get prefix() { return prefix.slice(0, depth + 1); }, prefix_complete: complete,
      frame, sample_ids: [row.sample_id] };
    supportPrefixes.set(record, prefix);
    return record;
  }

  function* compactRecords(page, wanted = () => true) {
    for (const row of page.entries) {
      if (!wanted(row)) continue;
      const frames = compactFrames(page, row);
      if (page.kind === "samples") {
        const sample = { ...row };
        delete sample.stack_ref;
        yield { ...sample, frames };
      } else {
        const prefix = [];
        let complete = true;
        for (const [depth, frame] of frames.entries()) {
          prefix.push(frame.identity);
          complete = complete && (Object.hasOwn(frame, "complete") ? frame.complete : true);
          yield compactSupportRecord(row, frame, depth, prefix, complete);
        }
      }
    }
  }

  function* compactBatches(records, current = () => true, available = () => Infinity) {
    let batch = [], bytes = 0, memory = 0, capacity = available();
    for (const record of records) {
      if (!current()) throw new Error("Compact projection canceled");
      const size = canonicalBytes(record) + 1;
      if (size > DETAIL_PAGE_MAX_BYTES - 32) throw new Error("Projected single-record limit exceeded");
      const cost = (size - 1) * 4 + 128;
      if (batch.length && (batch.length === 2048 || bytes + size > DETAIL_PAGE_MAX_BYTES - 32 || memory + cost > capacity)) {
        yield batch;
        batch = []; bytes = 0; memory = 0;
        capacity = available();
      }
      if (cost > capacity) throw new Error("Compact projection exceeds detail memory budget; narrow the selected scope");
      batch.push(record); bytes += size; memory += cost;
    }
    if (batch.length) yield batch;
  }

  function parseSupportIdentity(identity, namespace) {
    const prefix = `support:${namespace}:`;
    if (typeof identity !== "string" || !identity.startsWith(prefix)) throw new Error("Support namespace mismatch");
    const value = identity.slice(prefix.length), colon = value.lastIndexOf(":"), sample = value.slice(0, colon), depth = value.slice(colon + 1);
    if (colon < 1 || !/^(0|[1-9]\d*)$/.test(depth) || !Number.isSafeInteger(Number(depth))) throw new Error("Invalid support identity");
    return [sample, Number(depth)];
  }

  const projectionSizes = new WeakMap();
  const projectionOwners = new WeakMap();
  const supportPrefixes = new WeakMap();
  const compactReservations = new Set();
  const compactPageOwner = page => page?.compact || page;
  const compactMemoryBytes = (page) => canonicalBytes(page) * 4
    + ((page.entries?.length || 0) + (page.frame_table?.length || 0) + (page.stack_table?.length || 0)) * 64;
  // Directory counts describe entire subtrees; only a bounded leaf/branch decodes.
  const compactDecodeBytes = page => Number(page.decoded_size_bytes ?? page.size_bytes) * 4
    + (Number(page.record_count ?? Math.min(page.count || 0, 2048)) + Number(page.frame_count || 0) + Number(page.stack_count || 0)) * 64;

  function* compactCellDepths(page, row, first, last, leaf, current) {
    const frames = compactFrames(page.compact, row), prefix = frames.map(frame => frame.identity);
    let complete = true;
    for (const [depth, frame] of frames.entries()) {
      if (!current()) throw new Error("Compact projection canceled");
      complete = complete && (Object.hasOwn(frame, "complete") ? frame.complete : true);
      if (!(depth >= first && depth <= last || leaf && depth === frames.length - 1)) continue;
      const record = compactSupportRecord(row, frame, depth, prefix, complete);
      record.page_id = page.id;
      yield record;
    }
  }

  // Keep cells in live views; reconstruct only the depths a consumer visits.
  class SupportRows {
    constructor(pages, start, end, match = () => true, extra = [], recordMatch = null, owners = []) {
      this.pages = pages.filter(page => page.compact?.kind === "support_cells");
      this.start = start; this.end = end; this.match = match; this.extra = extra;
      this.extraIds = new Set(extra.map(row => row.id));
      this.recordMatch = recordMatch; this.owners = extra.length ? owners : [];
    }
    *cells() {
      for (const page of this.pages) for (const row of page.compact.entries) {
        if (big(row.end_ns) > this.start && big(row.start_ns) < this.end && this.match(row)) yield { page, row };
      }
    }
    get length() {
      if (this.recordMatch) {
        let count = 0;
        this.forEach(() => count++);
        return count;
      }
      let count = this.extra.length;
      for (const { page, row } of this.cells()) {
        const depth = Object.hasOwn(row, "frames") ? row.frames.length : page.compact.stack_table[row.stack_ref].length;
        count += depth;
        for (let i = 0; this.extraIds.size && i < depth; i++) {
          if (this.extraIds.has(`support:${row.emission_window_id}:${row.sample_id}:${i}`)) count--;
        }
      }
      return count;
    }
    *visibleDepths(first = 0, last = Infinity, leaf = false, current = () => true) {
      for (const { page, row } of this.cells()) {
        for (const record of compactCellDepths(page, row, first, last, leaf, current)) {
          if (!this.extraIds.has(record.id) && (!this.recordMatch || this.recordMatch(record))) yield record;
        }
      }
      for (const row of this.extra) {
        if (!current()) throw new Error("Compact projection canceled");
        if (row.depth >= first && row.depth <= last || leaf) yield row;
      }
    }
    [Symbol.iterator]() { return this.visibleDepths(); }
    forEach(fn) { for (const row of this) fn(row); }
    filter(fn) {
      const previous = this.recordMatch;
      return new SupportRows(this.pages, this.start, this.end, this.match, this.extra.filter(row => fn(row)), row => (!previous || previous(row)) && fn(row), this.owners);
    }
    filterCells(fn) {
      const previous = this.match;
      return new SupportRows(this.pages, this.start, this.end, row => previous(row) && fn(row), this.extra.filter(row => fn(row)), this.recordMatch, this.owners);
    }
    withExtra(rows) { return new SupportRows(this.pages, this.start, this.end, this.match, uniqueRecords([...this.extra, ...rows], "support"), this.recordMatch, [...this.owners, rows]); }
  }

  function chargeCompactReservations(cache, active, charged, held, pending, resolved) {
    let reserved = 0;
    for (const reservation of compactReservations) {
      for (const [id, page] of reservation.pages) {
        const value = page.value || cache.entries.get(id)?.value || cache.entries.get(`v3:${id}`)?.value;
        if (!value) {
          pending.set(id, Math.max(pending.get(id) || 0, page.bytes));
          continue;
        }
        resolved.add(id);
        const key = compactPageOwner(value);
        held.add(key);
        if (!charged.has(key)) { reserved += page.bytes; charged.add(key); }
      }
      reservation.rows.forEach(rows => active.add(rows));
    }
    return reserved;
  }

  function compactMemory(extraRows = [], cache = detailPages) {
    const active = new Set([...extraRows, state.detail?.samples, state.detail?.support_bands, state.timelineBands, state.timelineSamples,
      state.analysis?.samples, state.analysis?.bands, state.searchMatches?.samples,
      state.searchMatches?.bands, state.inspectorRows, state.gpuCaller?.samples, state.selectedSnapshot,
      state.timelineProjectionRows, state.detailIndex?.support_lookup,
      ...[...indexLoaded.values()].map(index => index.support_lookup)]);
    let reserved = 0;
    const charged = new Set([...cache.entries.values()].map(entry => compactPageOwner(entry.value)));
    const held = new Set();
    const pending = new Map(), resolved = new Set();
    reserved += chargeCompactReservations(cache, active, charged, held, pending, resolved);
    for (const [id, bytes] of pending) {
      if (resolved.has(id)) { pending.delete(id); continue; }
      // Reservations and decoding share one charge for the same resource.
      reserved += Math.max(0, bytes - (v3ActivePages.get(id)?.bytes || 0));
    }
    for (const rows of active) {
      projectionOwners.get(rows)?.forEach(owner => active.add(owner));
      if (!(rows instanceof SupportRows)) continue;
      rows.owners.forEach(owner => active.add(owner));
      for (const page of rows.pages) {
        const key = compactPageOwner(page);
        held.add(key);
        if (!charged.has(key)) { reserved += compactMemoryBytes(page.compact); charged.add(key); }
      }
    }
    const bytes = reserved + [...active].reduce((sum, rows) => sum + (projectionSizes.get(rows) || 0), 0);
    const cached = [...cache.entries.values()].reduce((sum, entry) => sum + (held.has(compactPageOwner(entry.value)) ? entry.sizeBytes : 0), 0);
    return { bytes, held, pending, minimum: bytes + cached };
  }

  function compactLiveBytes(extraRows = []) {
    return compactMemory(extraRows).bytes;
  }

  function collectSupportForPaint(bands, first, last, leaf) {
    const rows = [], owner = state.timelineProjectionRows;
    const before = projectionSizes.get(owner) || 0;
    let bytes = 0;
    const prefixes = new Set();
    const available = DETAIL_PAGE_CACHE_BYTES - compactMemory([bands]).minimum - v3ReservedBytes;
    for (const row of bands.visibleDepths(first, last, leaf)) {
      const prefix = supportPrefixes.get(row);
      // Paint retains row objects and shared prefix references, not serialized stacks.
      let cost = prefix ? 512 + row.id.length * 2 : 8;
      if (prefix && !prefixes.has(prefix)) {
        prefixes.add(prefix);
        cost += 64 + prefix.length * 8;
      }
      if (bytes + cost > available) return null;
      rows.push(row); bytes += cost;
    }
    if (!detailPages.makeRoom(bytes, [bands])) return null;
    for (const row of rows) owner.push(row);
    projectionSizes.set(owner, before + bytes);
    projectionOwners.set(owner, [...(projectionOwners.get(owner) || []), bands]);
    return rows;
  }

  function reserveCompactPages(descriptors, reservation = null, rows = []) {
    const compact = manifest?.required_capabilities?.includes(COMPACT_LAYOUT);
    const existing = reservation;
    reservation ||= { pages: new Map(), ids: new Set(), rows: [], generation: v3CacheGeneration };
    const added = [], previousRows = reservation.rows.length;
    if (compact) {
      for (const page of descriptors) {
        const id = String(page.resource_id || page.id);
        if (reservation.pages.has(id)) continue;
        reservation.pages.set(id, { bytes: compactDecodeBytes(page),
          value: detailPages.entries.get(id)?.value || detailPages.entries.get(`v3:${id}`)?.value });
        reservation.ids.add(id); added.push(id);
      }
      for (const row of rows) {
        projectionSizes.set(row, compactMemoryBytes(row));
        reservation.rows.push(row);
      }
    }
    compactReservations.add(reservation);
    if (!detailPages.makeRoom()) {
      for (const id of added) { reservation.pages.delete(id); reservation.ids.delete(id); }
      reservation.rows.length = previousRows;
      if (!existing) compactReservations.delete(reservation);
      throw new Error("Complete detail scope exceeds memory budget; narrow the selected scope");
    }
    return reservation;
  }

  function releaseCompactPages(reservation) {
    if (!reservation) return;
    reservation.released = true;
    // A canceled consumer still owns references held by an unfinished decode.
    if ([...v3Waiting.values()].some(pending => pending.reservations.has(reservation))) return;
    compactReservations.delete(reservation);
    detailPages.trim();
    pumpPageLoads();
  }

  async function loadReservedPages(descriptors, windowId, reservation) {
    // Keep ownership until every in-flight load has settled, including failure.
    const results = await Promise.allSettled(descriptors.map(descriptor => loadDetailPage(descriptor, windowId, null, false, reservation)));
    const failure = results.find(result => result.status === "rejected");
    if (failure) throw failure.reason;
    return results.map(result => result.value);
  }

  function projectionBudget(pages, reservation = null) {
    const rows = [];
    return { rows, current: () => true, reservation, get bytes() {
      let bytes = detailPages.bytes + compactLiveBytes(rows) + v3ReservedBytes;
      const seen = new Set();
      for (const page of pages) if (page.compact && !seen.has(page.id)) {
        seen.add(page.id);
        if (!detailPages.entries.has(page.id) && !reservation?.ids.has(page.id)) bytes += compactMemoryBytes(page.compact);
      }
      return bytes;
    } };
  }

  function* pageRecords(page, kind, wanted = () => true) {
    if (page.compact && (kind === "samples" ? page.compact.kind === "samples" : kind === "support_bands" && page.compact.kind === "support_cells")) {
      for (const row of compactRecords(page.compact, wanted)) { row.page_id = page.id; yield row; }
    } else for (const row of page[kind] || []) if (wanted(row)) yield row;
  }

  function retainProjectedBatch(result, batch, compact, match, bytes) {
    for (const row of batch) if (match(row)) {
      result.push(row);
      if (compact) {
        const size = canonicalBytes(row) * 4 + 128;
        bytes += size;
        projectionSizes.set(result, bytes);
      }
    }
    return bytes;
  }

  function collectPageRecords(pages, kind, budget = projectionBudget(pages),
    start = state.viewStart, end = state.viewEnd, match = () => true) {
    const result = [];
    let bytes = 0;
    projectionSizes.set(result, 0);
    budget.rows.push(result);
    budget.reservation?.rows.push(result);
    const wanted = (row) => (start == null || end == null || (kind === "samples"
      ? big(row.timestamp_ns) >= start && big(row.timestamp_ns) < end
      : big(row.end_ns) > start && big(row.start_ns) < end));
    for (const page of pages) {
      for (const batch of compactBatches(pageRecords(page, kind, wanted), budget.current,
        () => page.compact ? DETAIL_PAGE_CACHE_BYTES - budget.bytes : Infinity)) {
        // Account for the live batch before retaining any matching projections.
        const batchBytes = batch.reduce((sum, row) => sum + canonicalBytes(row) * 4 + 128, 0);
        if (page.compact && budget.bytes + batchBytes > DETAIL_PAGE_CACHE_BYTES) throw new Error("Compact projection exceeds detail memory budget; narrow the selected scope");
        bytes = retainProjectedBatch(result, batch, page.compact, match, bytes);
      }
    }
    projectionSizes.set(result, bytes);
    return result;
  }

  function inlineEvolution(row) {
    if (Object.hasOwn(row, "evolution") === Object.hasOwn(row, "evolution_inline")) throw new Error("Ambiguous zone history");
    if (!Object.hasOwn(row, "evolution_inline")) return null;
    const entries = row.evolution_inline;
    if (!manifest?.required_capabilities?.includes("inline-zone-evolution-v1") || !Array.isArray(entries)
      || entries.length < 1 || entries.length > 3 || canonicalBytes(entries) > 16384) throw new Error("Invalid inline history");
    return entries;
  }

  async function inflateV3Resource(payload, descriptor) {
    const size = payload.uncompressed_size_bytes;
    const decodedSize = descriptor.decoded_size_bytes;
    if (payload.encoding !== "gzip-json-v1" || !manifest?.required_capabilities?.includes("gzip-json-v1")
      || Object.keys(payload).sort(compareBig).join(",") !== "data,encoding,id,uncompressed_size_bytes"
      || !Number.isSafeInteger(size) || size <= 0 || size > DETAIL_PAGE_MAX_BYTES
      || !Number.isSafeInteger(decodedSize) || decodedSize <= size || decodedSize > DETAIL_PAGE_MAX_BYTES
      || typeof payload.data !== "string" || payload.data.length > DETAIL_PAGE_MAX_BYTES
      || payload.data.length % 4 !== 0 || /[^A-Za-z0-9+/=]/.test(payload.data)) {
      throw new Error(`Invalid compressed v3 resource ${descriptor.id}`);
    }
    if (typeof DecompressionStream !== "function") throw new Error("Compressed profiles require a browser with DecompressionStream support");
    const binary = atob(payload.data);
    if (btoa(binary) !== payload.data) throw new Error(`Invalid compressed v3 base64 ${descriptor.id}`);
    const compressed = Uint8Array.from(binary, (character) => character.codePointAt(0));
    const reader = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
    const output = new Uint8Array(size);
    let offset = 0;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (offset + value.length > size) throw new Error(`Compressed v3 resource exceeds decoded size ${descriptor.id}`);
        output.set(value, offset);
        offset += value.length;
      }
      if (offset !== size) throw new Error(`Compressed v3 resource size mismatch ${descriptor.id}`);
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
    const expanded = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(output));
    if (!expanded || typeof expanded !== "object" || Array.isArray(expanded)
      || expanded.id !== payload.id || Object.hasOwn(expanded, "encoding")) throw new Error(`Invalid compressed v3 resource identity ${descriptor.id}`);
    return expanded;
  }

  async function normalizeV3Resource(payload, descriptor) {
    if (Object.hasOwn(payload, "encoding")) {
      const size = payload.uncompressed_size_bytes;
      const decodedSize = descriptor.decoded_size_bytes;
      const expanded = await inflateV3Resource(payload, descriptor);
      // Columnar size accounting uses the original JSONP bytes, not gzip bytes.
      const wireSize = size + new TextEncoder().encode("globalThis.OVPERF_HOT_PATH_V3();\n").length;
      if (!Object.hasOwn(expanded, "fields")) {
        if (wireSize !== decodedSize) throw new Error(`Decoded v3 resource size mismatch ${descriptor.id}`);
        return Object.hasOwn(expanded, "layout") ? validateCompactPage(expanded) : expanded;
      }
      payload = expanded;
      descriptor = { ...descriptor, size_bytes: wireSize };
    }
    if (!Object.hasOwn(payload, "fields")) {
      if (descriptor.decoded_size_bytes !== undefined) throw new Error(`Unexpected decoded size for v3 resource ${descriptor.id}`);
      return Object.hasOwn(payload, "layout") ? validateCompactPage(payload) : payload;
    }
    return normalizeV3Columnar(payload, descriptor);
  }

  function normalizeV3Columnar(payload, descriptor) {
    const fields = payload.fields;
    const rows = payload.entries;
    const decodedSize = descriptor.decoded_size_bytes;
    if (!manifest?.required_capabilities?.includes("columnar-entries-v1")
      || payload.schema !== "ovperf-hot-path-page-v3" || !["events", "identities"].includes(payload.kind)
      || !Array.isArray(fields) || !fields.length || fields.some((field) => typeof field !== "string")
      || new Set(fields).size !== fields.length || !Array.isArray(rows) || rows.length > 2048
      || rows.some((row) => !Array.isArray(row) || row.length !== fields.length)
      || !Number.isSafeInteger(decodedSize) || decodedSize <= 0 || decodedSize > DETAIL_PAGE_MAX_BYTES) {
      throw new Error(`Invalid compact v3 resource ${descriptor.id}`);
    }

    const bytes = (value) => new TextEncoder().encode(value).length;
    const expandedSize = descriptor.size_bytes - bytes(`,"fields":${safeJson(fields)}`)
      + rows.length * fields.reduce((sum, field) => sum + bytes(`${safeJson(field)}:`), 0);
    if (expandedSize !== decodedSize) throw new Error(`Compact v3 resource size mismatch for ${descriptor.id}`);
    const normalized = { ...payload, entries: rows.map((row) => Object.fromEntries(fields.map((field, index) => [field, row[index]]))) };
    delete normalized.fields;
    return normalized;
  }

  function scriptIntegrity(sha256) {
    const bytes = String(sha256).match(/../g).map((hex) => String.fromCodePoint(Number.parseInt(hex, 16))).join("");
    return `sha256-${btoa(bytes)}`;
  }

  function admitV3Resource(payload, descriptor, pending, key, id) {
    const required = payload.layout === COMPACT_LAYOUT || [...pending.reservations].some(owner => owner.pages.has(id));
    const decodedMultiplier = manifest?.required_capabilities?.includes(COMPACT_LAYOUT) ? 4 : 1;
    const cached = pending.cacheResult && pending.generation === v3CacheGeneration
      && detailPages.set(key, payload,
        required ? compactMemoryBytes(payload) : (descriptor.decoded_size_bytes ?? descriptor.size_bytes)
          * decodedMultiplier);
    const held = [...compactReservations].some(owner => owner.pages.get(id)?.value === payload);
    if (required && !cached && !held && pending.generation !== v3CacheGeneration) {
      throw new Error("V3 resource load canceled by window change");
    }
    if (required && (!cached && !held || !detailPages.makeRoom())) {
      throw new Error("Decoded resource exceeds detail memory budget; narrow the selected scope");
    }
  }

  function loadV3Resource(descriptor, cacheResult = true, reservation = null) {
    const id = String(descriptor?.resource_id || descriptor?.id);
    const key = `v3:${id}`;
    if (!descriptor || !isSafeResourcePath(descriptor.data_path)
      || !Number.isSafeInteger(descriptor.size_bytes) || descriptor.size_bytes <= 0
      || descriptor.size_bytes > DETAIL_PAGE_MAX_BYTES || !/^[0-9a-f]{64}$/.test(descriptor.sha256 || "")) {
      return Promise.reject(new Error(`Invalid v3 resource descriptor ${id}`));
    }
    const strict = manifest?.required_capabilities?.includes(COMPACT_LAYOUT) && Boolean(reservation || descriptor.record_kind);
    if (reservation) {
      try { reserveCompactPages([descriptor], reservation); }
      catch (error) { return Promise.reject(error); }
    }
    const generation = reservation?.generation ?? v3CacheGeneration;
    cacheResult &&= generation === v3CacheGeneration;
    const cached = detailPages.get(key) || detailPages.get(id)?.compact
      || [...compactReservations].map(owner => owner.pages.get(id)?.value)
        .map(value => value?.compact || value).find(value => ["ovperf-hot-path-page-v3", "ovperf-hot-path-directory-v3"].includes(value?.schema));
    if (cached) {
      if (reservation?.pages.has(id)) {
        reservation.pages.get(id).value = cached;
        reservation.pages.get(id).bytes = compactMemoryBytes(cached);
      }
      return Promise.resolve(cached);
    }
    const existing = v3Waiting.get(id);
    if (existing) {
      existing.cacheResult ||= cacheResult;
      if (cacheResult) existing.generation = v3CacheGeneration;
      if (reservation) existing.reservations.add(reservation);
      return existing.promise;
    }
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    const pending = { payload: null, promise, generation, cacheResult,
      reservations: new Set(reservation ? [reservation] : []) };
    const retire = () => {
      if (v3Waiting.get(id) === pending) v3Waiting.delete(id);
      for (const owner of pending.reservations) if (owner.released) releaseCompactPages(owner);
      pending.reservations.clear();
    };
    v3Waiting.set(id, pending);
    function startResource(releaseBytes, complete) {
    const script = document.createElement("script");
    script.src = resourceUrl(descriptor.data_path);
    // Browsers cannot enforce SRI on local file scripts. HTTP delivery always
    // retains anonymous CORS and the exact published resource digest.
    if (/^https?:/.test(script.src)) {
      script.crossOrigin = "anonymous";
      script.integrity = scriptIntegrity(descriptor.sha256);
    }
    const finish = async (error) => {
      script.remove();
      if (!error && String(pending.payload?.id) === id) {
        try {
          const payload = await normalizeV3Resource(pending.payload, descriptor);
          pending.payload = null;
          for (const owner of pending.reservations) {
            if (owner.pages.has(id)) {
              owner.pages.get(id).value = payload;
              owner.pages.get(id).bytes = compactMemoryBytes(payload);
            }
          }
          // Transfer decoding to its reserved/cache owner before resolving consumers.
          releaseBytes();
          admitV3Resource(payload, descriptor, pending, key, id);
          resolve(payload);
        } catch (validationError) { reject(validationError); }
      } else reject(error || new Error(`V3 resource ${id} did not register matching data`));
      pending.payload = null;
      retire();
      complete();
    };
    script.addEventListener("load", () => finish(null), { once: true });
    script.addEventListener("error", () => finish(new Error(`Unable to load or validate ${descriptor.data_path}`)), { once: true });
    document.head.append(script);
    }
    enqueuePageLoad((releaseBytes) => new Promise(startResource.bind(null, releaseBytes)), strict ? compactDecodeBytes(descriptor) : 0,
    error => { retire(); reject(error); }, id);
    return promise;
  }

  async function findV3Entry(directory, kind, key, depth = 0, reservation = null) {
    if (depth > 16) throw new Error("V3 directory depth exceeded");
    const descriptors = v3Directory(directory);
    const descriptor = descriptors.find((page) => String(page.first_key) <= key && key <= String(page.last_key));
    if (!descriptor) return null;
    const payload = await loadV3Resource(descriptor, true, reservation);
    if (directory.directory_pages) {
      if (payload.schema !== "ovperf-hot-path-directory-v3") throw new Error(`Invalid v3 ${kind} directory page`);
      return findV3Entry(payload.directory, kind, key, depth + 1, reservation);
    }
    if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== kind
      || !Array.isArray(payload.entries) || payload.entries.length !== descriptor.count) throw new Error(`Invalid v3 ${kind} page`);
    const entry = payload.entries.find((candidate) => String(candidate.id) === key);
    if (!entry) return null;
    return reservation ? entry : structuredClone(entry);
  }

  function v3LeafEntries(payload, kind) {
    if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== kind || !Array.isArray(payload.entries)) {
      throw new Error(`Invalid v3 ${kind} page`);
    }
    return payload.entries;
  }

  function appendRows(rows, entries) {
    for (const entry of entries) rows.push(entry);
  }

  function appendOrdinalEntries(rows, entries, first, last) {
    for (const entry of entries) {
      const ordinal = String(entry.ordinal).padStart(20, "0");
      if (ordinal >= first && ordinal <= last) rows.push(structuredClone(entry));
    }
  }

  async function readV3Directory(directory, kind, depth = 0) {
    if (depth > 16) throw new Error("V3 directory depth exceeded");
    const rows = [];
    for (const descriptor of v3Directory(directory)) {
      const payload = await loadV3Resource(descriptor);
      let entries;
      if (directory.directory_pages) {
        if (payload.schema !== "ovperf-hot-path-directory-v3") throw new Error(`Invalid v3 ${kind} directory page`);
        entries = await readV3Directory(payload.directory, kind, depth + 1);
      } else {
        entries = v3LeafEntries(payload, kind);
      }
      if (entries.length !== descriptor.count) throw new Error(`V3 ${kind} page count mismatch`);
      // A directory branch can contain hundreds of thousands of rows. Spreading
      // it into push exceeds browser function-argument limits even when every
      // individual resource page is within its admitted size/count budget.
      for (const entry of entries) rows.push(structuredClone(entry));
      detailPages.delete(`v3:${String(descriptor.resource_id || descriptor.id)}`);
    }
    if (rows.length !== directory.count) throw new Error(`V3 ${kind} directory count mismatch`);
    return rows;
  }

  async function readV3OrdinalRange(directory, kind, first, last, depth = 0) {
    if (depth > 16) throw new Error("V3 directory depth exceeded");
    const rows = [];
    for (const descriptor of v3Directory(directory)) {
      if (String(descriptor.last_key) < first || String(descriptor.first_key) > last) continue;
      const payload = await loadV3Resource(descriptor);
      if (directory.directory_pages) {
        if (payload.schema !== "ovperf-hot-path-directory-v3") throw new Error(`Invalid v3 ${kind} directory page`);
        appendRows(rows, await readV3OrdinalRange(payload.directory, kind, first, last, depth + 1));
      } else {
        const entries = v3LeafEntries(payload, kind);
        if (entries.length !== descriptor.count) throw new Error(`Invalid v3 ${kind} page`);
        appendOrdinalEntries(rows, entries, first, last);
      }
      detailPages.delete(`v3:${String(descriptor.resource_id || descriptor.id)}`);
    }
    return rows;
  }

  async function firstV3DirectoryPage(directory, kind, depth = 0) {
    if (depth > 16) throw new Error("V3 directory depth exceeded");
    const descriptor = v3Directory(directory)[0];
    if (!descriptor) return [];
    const payload = await loadV3Resource(descriptor);
    if (directory.directory_pages) return firstV3DirectoryPage(payload.directory, kind, depth + 1);
    if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== kind
      || !Array.isArray(payload.entries) || payload.entries.length !== descriptor.count) throw new Error(`Invalid v3 ${kind} page`);
    return payload.entries.map((entry) => structuredClone(entry));
  }

  async function v3PageAt(directory, kind, offset, depth = 0) {
    if (depth > 16 || !Number.isSafeInteger(offset) || offset < 0 || offset >= directory.count) {
      throw new Error(`Invalid v3 ${kind} page offset`);
    }
    let start = 0;
    for (const descriptor of v3Directory(directory)) {
      const end = start + descriptor.count;
      if (offset < end) {
        const payload = await loadV3Resource(descriptor);
        if (directory.directory_pages) {
          if (payload.schema !== "ovperf-hot-path-directory-v3") throw new Error(`Invalid v3 ${kind} directory page`);
          const child = await v3PageAt(payload.directory, kind, offset - start, depth + 1);
          return { entries: child.entries, start: start + child.start, next: start + child.next };
        }
        if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== kind
          || !Array.isArray(payload.entries) || payload.entries.length !== descriptor.count) {
          throw new Error(`Invalid v3 ${kind} page`);
        }
        return { entries: payload.entries.map((entry) => structuredClone(entry)), start, next: end };
      }
      start = end;
    }
    throw new Error(`V3 ${kind} page offset is outside the directory`);
  }

  function validateV3Catalog() {
    const supported = new Set(["paged-catalog-v1", "indexed-records-v3", "columnar-entries-v1", "gzip-json-v1", "gpu-activities-v1", "gpu-metrics-v1", "gpu-memory-v1", "python-samples-v1", "collector-metrics-v1", "cuda-api-spans-v1", "representative-context-v1", "inline-zone-evolution-v1", COMPACT_LAYOUT]);
    if (!Array.isArray(manifest.required_capabilities)
      || !["paged-catalog-v1", "indexed-records-v3"].every((value) => manifest.required_capabilities.includes(value))
      || manifest.required_capabilities.some((value) => !supported.has(value))) {
      const required = Array.isArray(manifest.required_capabilities) ? manifest.required_capabilities : [];
      const unsupported = required.filter((value) => !supported.has(value));
      const absent = ["paged-catalog-v1", "indexed-records-v3"].filter((value) => !required.includes(value));
      throw new Error(unsupported.length
        ? `Unsupported v3 required capabilities: ${JSON.stringify(unsupported)}`
        : `Missing v3 required capabilities: ${JSON.stringify(absent)}`);
    }
    const compact = manifest.scope?.representation_policy === "retained-compact-v1";
    const newCapabilities = ["inline-zone-evolution-v1", COMPACT_LAYOUT];
    if (newCapabilities.some(value => manifest.required_capabilities.includes(value)) !== compact
      || compact && (!newCapabilities.every(value => manifest.required_capabilities.includes(value))
        || !manifest.required_capabilities.includes("representative-context-v1")
        || manifest.analysis_request?.representation_policy !== "retained-compact-v1"
        || JSON.stringify(manifest.analysis_request?.representation_capabilities)
          !== JSON.stringify(["representative-context-v1", ...newCapabilities])
        || manifest.analysis_request?.generator_version !== manifest.generator_version)) throw new Error("Inconsistent compact representation identity");
    const catalog = manifest.catalog;
    if (!catalog || catalog.window_count !== catalog.windows?.count || catalog.group_count !== catalog.groups?.count) {
      throw new Error("Invalid v3 catalog counts");
    }
    v3Directory(catalog.windows);
    v3Directory(catalog.groups);
    if (!manifest.default_window_id && catalog.window_count) throw new Error("Missing v3 default window");
    return catalog;
  }

  function validateDefaultV3Group(window, group) {
    if (window && (!group || String(group.representative_window_id) !== String(window.id))) {
      throw new Error("V3 default group is inconsistent");
    }
  }

  function validateRecordedV3Group(window, group) {
    if (!window?.detail_index || String(window.id) !== String(group.representative_window_id)
      || String(window.group_id) !== String(group.id)
      || String(group.representative_window.id) !== String(window.id)) {
      throw new Error("V3 recorded group is inconsistent");
    }
  }

  function validateV3DefaultWindow(window) {
    if (manifest.default_window_id && !window) throw new Error("V3 default window is unavailable");
  }

  async function prepareV3() {
    globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS?.("Loading initial catalog entries…", 0, manifest.default_window_id ? 2 : undefined);
    const catalog = validateV3Catalog();
    let window = manifest.default_window_id
      ? await findV3Entry(catalog.windows, "windows", String(manifest.default_window_id)) : null;
    validateV3DefaultWindow(window);
    globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS?.("Loading initial catalog entries…", window ? 1 : undefined, window ? 2 : undefined);
    await new Promise((resolve) => setTimeout(resolve, 0));
    let group = window ? await findV3Entry(catalog.groups, "groups", String(window.group_id)) : null;
    validateDefaultV3Group(window, group);
    // Older bundles may choose a startup process interval. Compare one bounded
    // page with the canonical default, which can come from anywhere in the catalog.
    const initial = catalog.group_count ? await firstV3DirectoryPage(catalog.groups, "groups") : [];
    state.v3InitialGroups = initial.slice(0, 50);
    if (window && !manifest.required_capabilities.includes("representative-context-v1")) {
      const preferred = preferredOverviewGroup([
        { ...group, representative_window: window },
        ...state.v3InitialGroups.filter((entry) => entry.representative_window?.detail_index
          && String(entry.id) !== String(group.id)),
      ]);
      if (String(preferred.id) !== String(group.id)) {
        group = preferred;
        window = await findV3Entry(catalog.windows, "windows", String(group.representative_window_id));
        validateRecordedV3Group(window, group);
      }
    }
    state.v3Group = group;
    if (group?.coverage?.state === "selected") group.retainedWindows = await readV3Directory(group.windows, "windows");
    manifest.windows = window ? [window] : [];
    globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS?.("Validating initial catalog…", window ? 2 : undefined, window ? 2 : undefined);
  }

  function ingestV3Group(metadata, window = metadata.representative_window) {
    let group = state.groups.find((entry) => entry.v3Id === String(metadata.id));
    if (group) { group.v3Metadata = { ...group.v3Metadata, ...metadata }; return group; }
    if (!window) throw new Error(`V3 group ${metadata.id} lacks a representative window`);
    group = buildWindowGroups([window])[0];
    group.v3Id = String(metadata.id);
    group.window_count = metadata.window_count;
    group.medianTwice = big(metadata.median_twice_ns);
    group.p95 = big(metadata.p95_ns);
    group.v3Directory = metadata.windows;
    group.v3Metadata = metadata;
    if (metadata.retainedWindows) group.windows = metadata.retainedWindows;
    state.groups.push(group);
    return group;
  }

  async function openV3Window(id, notice = "") {
    const request = state.v3WindowRequest = (state.v3WindowRequest || 0) + 1;
    const selection = state.request;
    const current = () => request === state.v3WindowRequest && selection === state.request;
    const window = await findV3Entry(manifest.catalog.windows, "windows", String(id));
    if (!current()) return;
    if (!window) throw new Error(`Recorded window ${id} is unavailable`);
    let group = state.groups.find((entry) => entry.v3Id === String(window.group_id));
    if (!group) {
      const metadata = await findV3Entry(manifest.catalog.groups, "groups", String(window.group_id));
      if (!current()) return;
      if (!metadata) throw new Error(`Recorded group ${window.group_id} is unavailable`);
      group = ingestV3Group(metadata);
    }
    let windows;
    if (group.v3Metadata.coverage?.state === "selected") windows = await readV3Directory(group.v3Directory, "windows");
    else windows = String(group.representative.id) === String(window.id) ? [window] : [group.representative, window];
    if (!current()) return;
    manifest.windows = [window];
    group.windows = windows;
    state.groupKey = group.key;
    state.cohort = cohortKey(window);
    renderCohortOptions();
    ui.cohortSelect.value = state.cohort;
    await selectWindow(String(id), notice);
    loadV3CatalogPage("windows", 0).catch(reportViewerError);
  }

  async function loadV3CatalogPage(kind, offset) {
    const directory = kind === "groups" ? manifest.catalog.groups : selectedGroup()?.v3Directory;
    if (!directory?.count) return;
    state.v3PageRequest ||= {};
    const token = state.v3PageRequest[kind] = (state.v3PageRequest[kind] || 0) + 1;
    state.v3CatalogPages ||= {};
    const groupId = kind === "windows" ? selectedGroup()?.v3Id : "catalog";
    const cached = state.v3CatalogPages[kind];
    const page = cached && cached.groupId === groupId && offset >= cached.start && offset < cached.next
      ? cached : await v3PageAt(directory, kind, offset);
    if (token !== state.v3PageRequest[kind]) return;
    state.v3CatalogPages[kind] = { ...page, groupId, offset };
    const pageSize = 50;
    const end = Math.min(directory.count, offset + pageSize, page.next);
    const visible = page.entries.slice(offset - page.start, end - page.start);
    const panel = byId(kind === "groups" ? "v3-group-page" : "v3-window-page");
    if (!panel) return;
    panel.replaceChildren(node("span", `${kind === "groups" ? "Groups" : "Occurrences"} ${offset + 1}–${end} of ${directory.count} `));
    const previous = node("button", "Previous page");
    previous.type = "button";
    previous.disabled = offset === 0;
    previous.addEventListener("click", () => loadV3CatalogPage(kind, Math.max(0, offset - pageSize)).catch(reportViewerError));
    const next = node("button", "Next page");
    next.type = "button";
    next.disabled = end >= directory.count;
    next.addEventListener("click", () => loadV3CatalogPage(kind, end).catch(reportViewerError));
    panel.append(previous, next);
    const list = node("div", null, "controls");
    visible.forEach((entry) => {
      if (kind === "groups" && !ui.alternateBoundaries.checked
        && isAlternateBoundary(entry.representative_window)) return;
      const button = node("button", kind === "groups"
        ? `${entry.label || entry.id} · ${entry.window_count} occurrences`
        : `${entry.label || entry.id} · ${durationText(big(entry.end_ns) - big(entry.start_ns))}`);
      button.type = "button";
      button.addEventListener("click", () => openV3Window(String(kind === "groups" ? entry.representative_window_id : entry.id))
        .catch(reportViewerError));
      list.append(button);
    });
    const disclosure = node("details");
    disclosure.append(node("summary", "Show current page entries"), list);
    panel.append(disclosure);
    if (kind === "groups") {
      const active = selectedGroup();
      state.groups = active ? [active] : [];
      visible.forEach((metadata) => ingestV3Group(metadata));
      renderCohortOptions();
      renderOverview();
    }
  }

  function setupV3CatalogBrowsing() {
    if (!manifest.catalog || byId("v3-group-page")) return;
    const controls = document.querySelector(".overview-controls");
    const groups = node("section", null, "secondary-detail");
    groups.id = "v3-group-page";
    const windows = node("section", null, "secondary-detail");
    windows.id = "v3-window-page";
    controls.append(groups, windows);
    loadV3CatalogPage("groups", 0).catch(reportViewerError);
    loadV3CatalogPage("windows", 0).catch(reportViewerError);
  }

  async function renderV3ScopeNavigation(summary) {
    if (manifest.schema !== "ovperf-hot-path-v3" || !manifest.catalog) return;
    let panel = byId("v3-scope-navigation");
    if (!panel) {
      panel = node("section", null, "secondary-detail");
      panel.id = "v3-scope-navigation";
      byId("occurrence-panel").prepend(panel);
    }
    panel.replaceChildren(node("h3", "Recorded scope"));
    const breadcrumb = node("p", `${summary.parent_scope_id ? "Parent " + summary.parent_scope_id + " › " : ""}${summary.label || summary.id} · ${summary.kind || "window"}`, "scope-note");
    panel.append(breadcrumb);
    if (summary.parent_scope_id) {
      const back = node("button", "Open recorded parent scope");
      back.type = "button";
      back.addEventListener("click", () => openV3Window(String(summary.parent_scope_id)).catch(reportViewerError));
      panel.append(back);
    }
    if (!summary.child_scopes?.count) return;
    panel.append(node("p", `${summary.child_scopes.count} recorded child scopes. Children are linked only by recorded ownership; time overlap alone is not a relationship.`, "scope-note"));
    const children = await firstV3DirectoryPage(summary.child_scopes, "windows");
    if (state.windowId !== String(summary.id)) return;
    const list = node("div", null, "controls");
    children.forEach((child) => {
      const button = node("button", `${child.label || child.id} · ${durationText(big(child.end_ns) - big(child.start_ns))}`);
      button.type = "button";
      button.addEventListener("click", () => openV3Window(String(child.id)).catch(reportViewerError));
      list.append(button);
    });
    panel.append(list);
    if (children.length < summary.child_scopes.count) panel.append(node("p", `Showing ${children.length}/${summary.child_scopes.count} child scopes; use Open window ID for a specific child.`, "scope-note"));
  }

  function panViewport(start, end, delta, windowStart, windowEnd) {
    const span = end - start;
    if (span >= windowEnd - windowStart) return { start: windowStart, end: windowEnd };
    let nextStart = start + delta;
    let nextEnd = end + delta;
    if (nextStart < windowStart) {
      nextStart = windowStart;
      nextEnd = windowStart + span;
    }
    if (nextEnd > windowEnd) {
      nextEnd = windowEnd;
      nextStart = windowEnd - span;
    }
    return { start: nextStart, end: nextEnd };
  }

  function scaleViewport(start, end, windowStart, windowEnd, anchor, numerator, denominator) {
    const windowSpan = windowEnd - windowStart;
    const span = end - start;
    if (windowSpan <= 0n || span <= 0n || numerator <= 0n || denominator <= 0n) {
      return { start, end };
    }
    const scaledSpan = numerator > denominator
      ? (span * numerator + denominator - 1n) / denominator
      : span * numerator / denominator;
    const nextSpan = clamp(scaledSpan, 1n, windowSpan);
    const boundedAnchor = clamp(anchor, start, end);
    const nextStart = boundedAnchor - (boundedAnchor - start) * nextSpan / span;
    return panViewport(nextStart, nextStart + nextSpan, 0n, windowStart, windowEnd);
  }

  function selectViewportPages(index, start, end, expandedLanes) {
    const selected = [];
    const prefetch = [];
    const pages = Array.isArray(index?.pages) ? index.pages : [];
    const distance = (page) => big(page.end_ns) <= start ? start - big(page.end_ns) : big(page.start_ns) - end;
    expandedLanes.forEach((laneId) => {
      const lanePages = pages.filter((page) => String(page.lane_id) === String(laneId));
      const visible = lanePages.filter((page) => big(page.end_ns) > start && big(page.start_ns) < end);
      visible.forEach((page) => selected.push(String(page.id)));
      const adjacent = lanePages.filter((page) => !visible.includes(page)).sort((left, right) => {
        return compareBig(distance(left), distance(right)) || lanePages.indexOf(left) - lanePages.indexOf(right);
      })[0];
      if (adjacent) prefetch.push(String(adjacent.id));
    });
    return [...new Set([...selected, ...prefetch])];
  }

  function planViewportPages(index, start, end, expandedLanes, maxBytes = DETAIL_PAGE_CACHE_BYTES, preferredLane = "") {
    const bytesFor = page => page.frame_count === undefined ? Number(page.decoded_size_bytes ?? page.size_bytes ?? 0)
      : Number(page.decoded_size_bytes ?? page.size_bytes ?? 0) * 4
        + (page.record_count + page.frame_count + page.stack_count) * 64
        + Number(page.logical_record_count || 0) * 512;
    let ids = selectViewportPages(index, start, end, expandedLanes);
    // Prefetch must never displace detail in the visible interval.
    const planned = new Set(ids);
    const plannedBytes = (index.pages || []).reduce((sum, page) => sum + (planned.has(String(page.id))
      ? bytesFor(page) : 0), 0);
    if (plannedBytes > maxBytes) {
      const visible = new Set((index.pages || []).filter((page) => big(page.end_ns) > start
        && big(page.start_ns) < end).map((page) => String(page.id)));
      ids = ids.filter((id) => visible.has(id));
    }
    const selected = new Set(ids);
    const sizes = new Map();
    const lanePages = new Map();
    const eventCounts = new Map();
    const sampleCounts = new Map();
    for (const page of index.pages || []) {
      if (!selected.has(String(page.id))) continue;
      const lane = String(page.lane_id);
      sizes.set(lane, (sizes.get(lane) || 0) + bytesFor(page));
      if (!lanePages.has(lane)) lanePages.set(lane, []);
      lanePages.get(lane).push(page);
      if (page.record_kind === "events") eventCounts.set(lane,
        (eventCounts.get(lane) || 0) + Number(page.logical_record_count ?? page.record_count ?? 0));
      if (page.frame_count !== undefined && ["samples", "support_cells"].includes(page.record_kind)) sampleCounts.set(lane,
        (sampleCounts.get(lane) || 0) + Number(page.logical_record_count ?? page.record_count ?? 0));
    }
    let bytes = [...sizes.values()].reduce((sum, size) => sum + size, 0);
    const densityLanes = new Set();
    // These overview bins already cover the retained scope. Do not download
    // gigabytes of exact stacks only to draw the same zoomed-out density strip.
    // Missing overview data keeps the existing exact-page loading behavior.
    const candidates = (index.lanes || []).filter((lane) => expandedLanes.has(String(lane.id))
      && Number.isInteger(lane.overview?.bin_count) && lane.overview.bin_count > 0
      && [lane.overview.event_counts, lane.overview.sample_counts].every((counts) =>
        Array.isArray(counts) && counts.length === lane.overview.bin_count)
      && big(lane.overview.end_ns) > big(lane.overview.start_ns))
      .sort((a, b) => Number(String(a.id) === String(preferredLane))
        - Number(String(b.id) === String(preferredLane))
        || (sizes.get(String(b.id)) || 0) - (sizes.get(String(a.id)) || 0));
    // Do not download more NVTX than the canvas can paint exactly just because
    // the user chose a larger memory budget. Narrowing time admits exact pages.
    function aggregateLargeNvtxLanes() {
      for (const lane of candidates) {
        const id = String(lane.id);
        if ((eventCounts.get(id) || 0) > MAX_HTML_EXPORT_RECORDS) {
          densityLanes.add(id);
          bytes -= sizes.get(id) || 0;
        }
      }
    }
    aggregateLargeNvtxLanes();
    const sampleDensityLanes = new Set();
    const sampleDensityPages = new Set();
    // A sampled stack/support page can be much larger than all visible NVTX.
    // Keep complete intersecting NVTX before aggregating a whole thread. Only
    // separate v3 kinds qualify; mixed legacy pages remain indivisible.
    function aggregateSampledLanes() {
      for (const lane of candidates) {
        const id = String(lane.id);
        if (bytes <= maxBytes && (sampleCounts.get(id) || 0) <= MAX_HTML_EXPORT_RECORDS) continue;
        if (densityLanes.has(id)) continue;
        const pages = lanePages.get(id) || [];
        if (!eventCounts.get(id) && !pages.some((page) => page.record_kind === "events")) {
          if ((sampleCounts.get(id) || 0) > MAX_HTML_EXPORT_RECORDS) {
            densityLanes.add(id); bytes -= sizes.get(id) || 0;
          }
          continue;
        }
        const sampled = pages.filter((page) => ["samples", "support_bands", "support_cells"].includes(page.record_kind));
        if (!sampled.length) continue;
        const sampledBytes = sampled.reduce((sum, page) => sum + bytesFor(page), 0);
        sampled.forEach((page) => sampleDensityPages.add(String(page.id)));
        sampleDensityLanes.add(id);
        bytes -= sampledBytes;
        sizes.set(id, (sizes.get(id) || 0) - sampledBytes);
      }
    }
    aggregateSampledLanes();
    function aggregateBudgetLanes() {
      for (const lane of candidates) {
        if (bytes <= maxBytes) break;
        const id = String(lane.id);
        if (densityLanes.has(id) || !sizes.get(id)) continue;
        densityLanes.add(id);
        sampleDensityLanes.delete(id);
        bytes -= sizes.get(id);
      }
    }
    aggregateBudgetLanes();
    const densityPages = new Set((index.pages || [])
      .filter((page) => densityLanes.has(String(page.lane_id))).map((page) => String(page.id)));
    return { pageIds: ids.filter((id) => !densityPages.has(id) && !sampleDensityPages.has(id)),
      densityLanes, sampleDensityLanes };
  }

  class DetailPageCache {
    constructor(maxBytes = DETAIL_PAGE_CACHE_BYTES) {
      this.maxBytes = maxBytes;
      this.bytes = 0;
      this.entries = new Map();
    }

    get(id) {
      const entry = this.entries.get(id);
      if (!entry) return undefined;
      this.entries.delete(id);
      this.entries.set(id, entry);
      return entry.value;
    }

    set(id, value, sizeBytes = 0) {
      if (sizeBytes > this.maxBytes) return false;
      const previous = this.entries.get(id);
      this.delete(id);
      this.entries.set(id, { value, sizeBytes });
      this.bytes += sizeBytes;
      if (!this.makeRoom(0, [], value)) {
        this.delete(id);
        if (previous) { this.entries.set(id, previous); this.bytes += previous.sizeBytes; }
        return false;
      }
      return true;
    }

    makeRoom(extraBytes = 0, extraRows = [], protect = null, resourceId = null, trim = false) {
      const memory = compactMemory(extraRows, this);
      extraBytes = Math.max(0, extraBytes - (memory.pending.get(resourceId) || 0));
      let minimum = memory.minimum + extraBytes + v3ReservedBytes;
      for (const entry of this.entries.values()) {
        if (entry.value === protect && !memory.held.has(compactPageOwner(protect))) minimum += entry.sizeBytes;
      }
      // Refusing an impossible request must not destroy valid cached evidence.
      if (!trim && minimum > this.maxBytes) return false;
      let total = this.bytes + memory.bytes + extraBytes + v3ReservedBytes;
      for (const [id, entry] of this.entries) {
        if (total <= this.maxBytes) break;
        if (memory.held.has(compactPageOwner(entry.value)) || entry.value === protect) continue;
        total -= entry.sizeBytes;
        this.delete(id);
      }
      return total <= this.maxBytes;
    }

    trim() {
      return this.makeRoom(0, [], null, null, true);
    }

    resize(maxBytes) {
      this.maxBytes = maxBytes;
      this.trim();
    }

    delete(id) {
      const entry = this.entries.get(id);
      if (!entry) return false;
      this.bytes -= entry.sizeBytes;
      return this.entries.delete(id);
    }

    clear() {
      this.entries.clear();
      this.bytes = 0;
    }
  }

  detailPages = new DetailPageCache();

  function transitionWindow(id) {
    cancelCollectorDiscovery(true);
    state.gpuId = "";
    state.gpuSnapshot = null;
    state.gpuCaller = null;
    state.collectorData = { records: [], token: "", error: "", pending: false, retry: false };
    state.gpuEvidence = { token: "", pending: false, error: "", analysis: null };
    hideTimelineTooltip();
    state.hitRegions = [];
    const previous = state.windowId;
    if (previous && previous !== id) {
      ++v3CacheGeneration;
      detailPages.clear();
      if (manifest?.schema === "ovperf-hot-path-v3") indexLoaded.clear();
      if (manifest?.schema === "ovperf-hot-path-v1") loaded.delete(previous);
    }
    state.windowId = id;
    state.timelineEvents = null;
    state.timelinePaintData = null;
    state.timelineProjectionRows = null;
    state.timelineDensityLanes = new Set();
    state.timelineSampleDensityLanes = new Set();
    state.timelineSamples = null;
    state.timelineBands = null;
  }

  function windowDuration(window) {
    return big(window.end_ns) - big(window.start_ns);
  }

  function windowOrder(a, b) {
    return compareBig(big(a.start_ns), big(b.start_ns)) || String(a.id).localeCompare(String(b.id), undefined, { numeric: true });
  }

  function cohortKey(window) {
    return JSON.stringify([window.cohort || "unclassified", Boolean(window.cohort_inferred)]);
  }

  function windowGroupKey(window) {
    if (window.group_id) return String(window.group_id);
    return JSON.stringify([window.label || "", window.mode || "", window.cohort || "unclassified", Boolean(window.cohort_inferred), String(window.process ?? ""), String(window.global_tid ?? ""), window.domain ?? null, window.domain_identity ?? null]);
  }

  function windowKind(window) {
    if (["frame", "iteration", "test", "interval"].includes(window.kind)) return window.kind;
    const label = String(window.label || "").toLocaleLowerCase();
    const mode = String(window.mode || "");
    if (mode.startsWith("delmia-") || (window.boundary_rule === "joint-control-marker"
      && ["joint-control-iteration", "joint-control-total", "joint-control-total-fallback"].includes(mode))) return "iteration";
    if (mode.startsWith("render-")) return "frame";
    if (window.mode === "test-range") return "test";
    if (label === "iteration" || label.endsWith(".iteration")) return "iteration";
    if (["first_frame", "fps_frame", "present"].includes(label.split(".").at(-1))) return "frame";
    if (/(?:^|[/\\])[^/\\]+\.py::/.test(label)) return "test";
    return "interval";
  }

  function kindTerms(window) {
    const singular = windowKind(window);
    return { singular, plural: singular === "test" ? "tests" : `${singular}s` };
  }

  function canSummarizeGroup(group) {
    if (!group || !Array.isArray(group.windows) || !group.windows.length) return false;
    if (manifest?.schema === "ovperf-hot-path-v3" && group.v3Metadata) {
      return group.window_count >= 2 && Boolean(group.v3Metadata.zone_rankings?.p95);
    }
    const kind = windowKind(group.windows[0]);
    const hasZoneEvidence = (window) => Number.isInteger(window.zone_count)
      ? window.zone_count > 0
      : Boolean(window.zone_data);
    return group.windows.length >= 2
      && ["frame", "iteration"].includes(kind)
      && group.windows.every((window) => Boolean(window.zone_data))
      && group.windows.some(hasZoneEvidence);
  }

  function recordedGpuEvidence(window) {
    return Number(window?.evidence_counts?.gpu_activities || 0) > 0
      || Number(window?.evidence_counts?.cuda_api || 0) > 0;
  }

  function initialViewForGroup(group) {
    if (!group || !Array.isArray(group.windows) || !group.windows.length) return "information";
    if ((Number(group.representative?.sample_count) > 0 || recordedGpuEvidence(group.representative))
      && hasRecordedDetail(group.representative)) return "recorded";
    return canSummarizeGroup(group) ? "summary" : "recorded";
  }

  function windowContextParts(window) {
    return [
      window.test && `test ${window.test}`,
      window.workload && `workload ${window.workload}`,
      window.invocation && `invocation ${window.invocation}`,
      window.worker && `worker ${window.worker}`,
      window.cache_pass && `cache ${window.cache_pass}`,
      `ownership ${window.ownership_source || "unknown"}`,
    ].filter(Boolean);
  }

  function windowContextText(window) {
    return [
      window.label,
      windowKind(window),
      window.mode,
      window.cohort,
      `process ${window.process ?? "unknown"}`,
      `thread ${window.global_tid ?? "unknown"}`,
      window.domain,
      ...windowContextParts(window),
    ].filter(Boolean).join(" · ");
  }

  function sampleFirst(detail) {
    return Boolean(detail && !(detail.events || []).length && (detail.samples || []).length);
  }

  function hasRecordedDetail(window) {
    const embedded = globalThis.OVPERF_HOT_PATH_EMBEDDED;
    const embeddedDetail = Boolean(embedded && Object.hasOwn(embedded, String(window.id)));
    if (manifest?.schema === "ovperf-hot-path-v3") return embeddedDetail || Boolean(window.detail_index);
    if (manifest?.schema === "ovperf-hot-path-v2") return embeddedDetail || Boolean(window.detail_index);
    return manifest?.subset?.kind === "virtual-group"
      ? embeddedDetail : window.detail_available !== false || embeddedDetail;
  }

  function isObservedInterval(window) {
    return window.boundary_rule === "process-interval-fallback" && window.boundary_source === "observed";
  }

  function compareOverviewGroups(left, right) {
    const a = left.representative || left.representative_window || left.windows[0];
    const b = right.representative || right.representative_window || right.windows[0];
    const measured = (window) => window.cohort === "measured" && !window.cohort_inferred;
    const repeated = (window) => ["frame", "iteration"].includes(windowKind(window));
    const nested = (window) => ["delmia-total", "joint-control-total"].includes(window.mode);
    return Number(measured(b)) - Number(measured(a))
      || Number(repeated(b)) - Number(repeated(a))
      || Number(a.boundary_rule === "process-interval-fallback") - Number(b.boundary_rule === "process-interval-fallback")
      || Number(nested(a)) - Number(nested(b))
      || Number(right.coverage?.original_window_count ?? right.v3Metadata?.coverage?.original_window_count ?? right.window_count ?? right.windows?.length ?? 0) - Number(left.coverage?.original_window_count ?? left.v3Metadata?.coverage?.original_window_count ?? left.window_count ?? left.windows?.length ?? 0)
      || compareBig(big(a.start_ns), big(b.start_ns))
      || compareBig(big(a.ordinal), big(b.ordinal))
      || String(left.v3Id ?? left.id ?? left.key).localeCompare(String(right.v3Id ?? right.id ?? right.key));
  }

  function preferredOverviewGroup(groups) {
    return groups.reduce((best, group) => !best || compareOverviewGroups(group, best) < 0 ? group : best, undefined);
  }

  function boundaryDisplay(window) {
    const label = String(window.label || window.id || "");
    if (isObservedInterval(window)) return { label, boundary: "Observed interval (inferred)", prefix: "" };
    const joint = /^ovphysx\.joint_control\.(ovstage|direct)\.(tiles1x1000|tiles300x1000)\.(r[1-3])\.(warmup|measured)\.(i(?:0|[1-9]\d*))\.(iteration|total)$/.exec(label);
    const jointMode = joint && (joint[6] === "iteration"
      ? window.mode === "joint-control-iteration"
      : ["joint-control-total", "joint-control-total-fallback"].includes(window.mode));
    if (jointMode && window.boundary_rule === "joint-control-marker") {
      const jointTotalLabel = window.mode === "joint-control-total-fallback" ? "Total (fallback)" : "Total";
      return {
        label: [{ ovstage: "OVStage", direct: "Direct" }[joint[1]], ...joint.slice(2, 6)].join(" · "),
        boundary: joint[6] === "iteration" ? "Iteration" : jointTotalLabel,
        prefix: `ovphysx.joint_control.${joint[1]}.`,
      };
    }
    const match = /^ovphysx\.delmia\.(ovstage|tensor|step_only)\.(iteration|total)$/.exec(label);
    if (!match) {
      const terms = kindTerms(window);
      return { label, boundary: `${terms.singular[0].toUpperCase()}${terms.singular.slice(1)}`, prefix: "" };
    }
    const totalLabel = window.mode === "delmia-total-fallback" ? "Total (fallback)" : "Total";
    return {
      label: { ovstage: "OVStage", tensor: "Tensor", step_only: "Step-only" }[match[1]],
      boundary: match[2] === "iteration" ? "Iteration" : totalLabel,
      prefix: `ovphysx.delmia.${match[1]}.`,
    };
  }

  function buildWindowGroups(windows, includeAlternates = false) {
    const boundaryKey = (window, parent = window) => JSON.stringify([
      window.boundary_source, window.label, window.mode, window.start_ns, window.end_ns,
      String(parent.process ?? ""), String(parent.global_tid ?? ""), cohortKey(parent), window.domain ?? null, window.domain_identity ?? null,
    ]);
    const alternateKeys = new Set();
    windows.filter((window) => window.mode === "delmia-iteration"
      || (window.mode === "joint-control-iteration" && window.boundary_rule === "joint-control-marker")).forEach((window) => {
      const totalMode = window.mode === "delmia-iteration" ? "delmia-total" : "joint-control-total";
      (Array.isArray(window.subwindows) ? window.subwindows : []).filter((subwindow) => subwindow.mode === totalMode
        && (totalMode === "delmia-total" || subwindow.boundary_rule === "joint-control-marker")
        && subwindow.boundary_source && big(subwindow.start_ns) >= big(window.start_ns)
        && big(subwindow.end_ns) <= big(window.end_ns)).forEach((subwindow) => alternateKeys.add(boundaryKey(subwindow, window)));
    });
    const groups = new Map();
    windows.forEach((window) => {
      if (!includeAlternates && alternateKeys.has(boundaryKey(window))) return;
      const key = windowGroupKey(window);
      if (!groups.has(key)) groups.set(key, { key, windows: [] });
      groups.get(key).windows.push(window);
    });
    return [...groups.values()].map((group) => {
      group.windows.sort(windowOrder);
      const ordered = group.windows.slice().sort((a, b) => compareBig(windowDuration(a), windowDuration(b)) || windowOrder(a, b));
      const middle = Math.floor(ordered.length / 2);
      // Twice the median preserves the half-nanosecond of an even population.
      group.medianTwice = windowDuration(ordered[middle]) + windowDuration(ordered[Math.floor((ordered.length - 1) / 2)]);
      group.p95 = windowDuration(ordered[Math.ceil(ordered.length * .95) - 1]);
      const distance = (window) => {
        const delta = windowDuration(window) * 2n - group.medianTwice;
        return delta < 0n ? -delta : delta;
      };
      const recorded = group.windows.filter(hasRecordedDetail);
      group.representative = (recorded.length ? recorded : group.windows)
        .reduce((nearest, window) => distance(window) < distance(nearest) ? window : nearest);
      return group;
    });
  }

  function medianDurationText(twice) {
    return twice < 2_000n && twice % 2n ? `${twice / 2n}.5 ns` : durationText(twice / 2n);
  }

  function selectedGroup() {
    return state.groups.find((group) => group.key === state.groupKey);
  }

  function isAlternateBoundary(window) {
    return window?.mode === "delmia-total" && window.boundary_rule === "delmia-total-alternate"
      || window?.mode === "joint-control-total" && window.boundary_rule === "joint-control-marker";
  }

  function visibleGroups() {
    const query = ui.groupSearch.value.trim().toLocaleLowerCase();
    return state.groups.filter((group) => (!state.cohort || cohortKey(group.windows[0]) === state.cohort)
      && (!group.v3Metadata || ui.alternateBoundaries.checked || !isAlternateBoundary(group.representative))
      && (!query || windowContextText(group.windows[0]).toLocaleLowerCase().includes(query)));
  }

  function renderCohortOptions() {
    const cohorts = [...new Set([...manifest.windows, ...state.groups.flatMap((group) => group.windows)].map(cohortKey))];
    const all = node("option", "All cohorts (kept separate)"); all.value = "";
    ui.cohortSelect.replaceChildren(all, ...cohorts.map((key) => {
      const [cohort, inferred] = JSON.parse(key);
      const option = node("option", `${cohort}${inferred ? " (inferred)" : ""}`);
      option.value = key; return option;
    }));
    if (state.cohort && !cohorts.includes(state.cohort)) state.cohort = "";
    ui.cohortSelect.value = state.cohort;
  }

  function occurrenceLabel(window, index) {
    return `#${index + 1} · ${durationText(windowDuration(window))} · +${durationText(big(window.start_ns) - captureStart)} · ${window.id}`;
  }

  function occurrenceOptions() {
    const group = selectedGroup();
    const query = ui.occurrenceSearch.value.trim().toLocaleLowerCase();
    const options = (group ? group.windows : []).map((window, index) => ({ window, label: occurrenceLabel(window, index) }))
      .filter(({ window }) => hasRecordedDetail(window))
      .filter(({ label }) => !query || label.toLocaleLowerCase().includes(query));
    if (ui.occurrenceSort.value === "duration") options.sort((a, b) => compareBig(windowDuration(b.window), windowDuration(a.window)) || windowOrder(a.window, b.window));
    return options;
  }

  function renderOccurrenceOptions() {
    const group = selectedGroup();
    const options = occurrenceOptions();
    ui.windowSelect.replaceChildren(...options.map(({ window, label }) => {
      const option = node("option", label);
      option.value = String(window.id);
      return option;
    }));
    ui.windowSelect.value = state.windowId;
    ui.windowSelect.disabled = options.length === 0;
    const index = options.findIndex(({ window }) => String(window.id) === state.windowId);
    const ordinal = group ? group.windows.findIndex((window) => String(window.id) === state.windowId) : -1;
    const window = group?.windows[ordinal];
    const display = window && boundaryDisplay(window);
    const retained = group ? group.windows.filter(hasRecordedDetail).length : 0;
    let retention = "";
    if (retentionText(group)) retention = ` · ${retentionText(group)}`;
    else if (manifest?.schema !== "ovperf-hot-path-v3" && group && retained < group.windows.length) {
      retention = ` · ${retained}/${group.windows.length} recorded details retained`;
    }
    const position = manifest?.schema === "ovperf-hot-path-v3" ? Number(window?.ordinal || ordinal + 1) : ordinal + 1;
    const positionText = retentionText(group) ? `original occurrence ${position}` : `occurrence ${position} of ${group?.window_count || group?.windows.length}`;
    const medianLabel = window && String(group.representative.id) === String(window.id) ? " · nearest median" : "";
    const searchLabel = ui.occurrenceSearch.value ? " · " + options.length + " search matches" : "";
    ui.occurrencePosition.textContent = window ? `${display.label} · ${display.boundary} · ${positionText} · ${durationText(windowDuration(window))}${medianLabel}${retention}${searchLabel}` : "Choose a group to inspect an occurrence.";
    ui.occurrencePosition.title = window ? String(window.label || window.id) : "";
    ui.previousWindow.disabled = index <= 0;
    ui.nextWindow.disabled = index < 0 || index === options.length - 1;
  }

  function selectGroup(group, requestedView = "") {
    state.v3WindowRequest = (state.v3WindowRequest || 0) + 1;
    state.groupKey = group.key;
    if (group.v3Metadata && !isAlternateBoundary(group.representative)) state.v3PrimaryGroup = group;
    ui.occurrenceSearch.value = "";
    const representativeId = String(group.representative.id);
    state.view = requestedView || (group.v3Metadata?.coverage?.state === "selected" ? "recorded" : initialViewForGroup(group));
    if (state.view === "recorded") selectWindow(representativeId);
    else {
      transitionWindow(representativeId);
      selectVirtualGroup(group);
    }
  }

  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text !== undefined && text !== null) element.textContent = String(text);
    if (className) element.className = className;
    return element;
  }

  function costBar(percentage, className = "") {
    const bar = node("span", null, `cost-bar ${className}`);
    bar.setAttribute("aria-hidden", "true");
    const fill = node("i");
    fill.style.width = `${Math.max(0, Math.min(100, percentage))}%`;
    bar.append(fill);
    return bar;
  }

  function svgNode(tag, attributes, text) {
    const element = document.createElementNS(SVG_NS, tag);
    Object.entries(attributes || {}).forEach(([name, value]) => element.setAttribute(name, String(value)));
    if (text !== undefined) element.textContent = String(text);
    return element;
  }

  function addDefinition(list, term, value) {
    list.append(node("dt", term), node("dd", value ?? "Unavailable"));
  }

  function lastPathComponent(value) {
    const parts = value.split(/[\\/]/);
    for (let index = parts.length - 1; index >= 0; index--) {
      if (parts[index]) return parts[index];
    }
    return undefined;
  }

  function frameLabel(frame) {
    if (!frame) return "[Unknown stack]";
    if (frame.label) return String(frame.label);
    if (frame.symbol) return String(frame.symbol);
    const moduleName = frame.module ? lastPathComponent(String(frame.module)) : "[Unknown module]";
    return frame.ip ? `${moduleName} · ${frame.ip}` : moduleName;
  }

  function moduleBasename(value) {
    return lastPathComponent(String(value || "")) || "[Unknown module]";
  }

  function diagnosticText(item) {
    if (item === null || item === undefined) return "Unknown warning";
    if (typeof item === "string") return item;
    return item.text || item.message || item.label || JSON.stringify(item);
  }

  function isWarning(item) {
    if (!item || typeof item !== "object" || item.severity === undefined) return true;
    return Number(item.severity) >= 2 || /^(warn(?:ing)?|error|fatal)$/i.test(String(item.severity));
  }

  function contextBounds(window) {
    return window.context || window;
  }

  function retentionText(group = selectedGroup()) {
    const coverage = group?.v3Metadata?.coverage || manifest?.subset?.retention_coverage || state.detail?.retention_coverage;
    if (!coverage) return "";
    if (coverage.state === "selected") return `${coverage.original_window_count - coverage.discarded_window_count} of ${coverage.original_window_count} iterations retained; zone statistics cover these retained iterations. Boundary count, median and P95 cover the original population. Phase coverage uses retained context; the highlighted NVTX branch uses the focal occurrence. Other iteration detail was discarded; native capture is required to regenerate it.`;
    if (coverage.state === "contextual") return "Nested evidence covers retained context intersections only.";
    if (coverage.state === "not_applicable") return "Median-neighbor retention not applicable: no eligible primary iteration/frame series in this ownership scope.";
    return "";
  }

  function sourceText() {
    const source = manifest?.source || {};
    const capture = source.capture || source.path || source.name || "unknown capture";
    const hash = source.sha256 ? ` (sha256 ${source.sha256})` : "";
    const policy = manifest?.scope?.window_retention;
    return `${capture}${hash}${policy ? " · " + policy : ""}${retentionText() ? " · " + retentionText() : ""}`;
  }

  function appendRetentionMetadata(svg) {
    if (manifest?.scope?.window_retention !== "median-neighbors-v1") return;
    svg.append(svgNode("metadata", {}, JSON.stringify({
      policy: manifest.scope.window_retention,
      coverage: selectedGroup()?.v3Metadata?.coverage || manifest.subset?.retention_coverage || state.detail?.retention_coverage,
      focal_window_id: state.detail?.id,
      start_ns: String(state.viewStart), end_ns: String(state.viewEnd),
    })));
  }

  function processText(detail) {
    const id = String(detail.process || "");
    const process = (manifest.processes || []).find((item) => String(item.global_pid || "") === id);
    return process?.name ? `${process.name} (${id})` : id || "unknown process";
  }

  function selectedWindowSummary() {
    return (manifest.windows || []).find((window) => String(window.id) === state.windowId) || {};
  }

  function allWarnings() {
    if (!manifest) return [];
    const detail = state.detail || selectedGroup()?.windows?.[0] || {};
    const warnings = [...[state.coverageError, state.analysisError].filter(Boolean),
      ...(manifest.diagnostics || []).filter(isWarning), ...(detail.warnings || [])].map(diagnosticText);
    if (detail.cohort_inferred) warnings.push("Cohort membership is inferred; it is not part of default measured statistics.");
    if (detail.mode === "render-present") warnings.push("Present-derived intervals are frame boundaries, not measured GPU execution time.");
    if (manifest.capabilities?.cpu_sampling === false) warnings.push("Native CPU sampling was not collected; native sampled views are unavailable.");
    if (manifest.capabilities?.cpu_sampling === true && manifest.capabilities.cpu_stacks === false) {
      warnings.push("Periodic CPU samples were collected, but sampled stacks are unavailable.");
    }
    const exclusions = manifest.exclusions || {};
    Object.entries(exclusions).forEach(([name, count]) => {
      if (big(count) > 0n) warnings.push(`${String(name).replaceAll("_", " ")}: ${count} excluded`);
    });
    return [...new Set(warnings.filter(Boolean))];
  }

  function isSafeResourcePath(path) {
    if (typeof path !== "string" || !path || /[%?#]/.test(path) || path.startsWith("/") || path.startsWith("\\") || /^[a-z][a-z0-9+.-]*:/i.test(path)) return false;
    const parts = path.replaceAll("\\", "/").split("/");
    if (parts.some((part) => !part || part === "." || part === "..")) return false;
    return !manifest.resources || manifest.resources.includes(path);
  }

  function registerWindow(detail) {
    if (detail?.id === undefined) return;
    const id = String(detail.id);
    if (id.startsWith("zones:")) zoneLoaded.set(id, detail);
    else if (id === state.windowId) loaded.set(id, detail);
    windowParts.delete(id);
    const callbacks = waiting.get(id) || [];
    waiting.delete(id);
    callbacks.forEach(({ resolve }) => resolve(detail));
  }

  function appendWindowPart(detail, path, records) {
    if (!Array.isArray(path) || !path.length || !Array.isArray(records)) return false;
    let target = detail;
    for (let index = 0; index < path.length; index += 1) {
      const key = String(path[index]);
      if (!key || key === "__proto__" || key === "constructor" || key === "prototype") return false;
      if (!Object.hasOwn(target, key)) return false;
      if (index === path.length - 1) {
        if (!Array.isArray(target[key])) return false;
        records.forEach((record) => target[key].push(record));
      } else {
        target = target[key];
        if (!target || typeof target !== "object" || Array.isArray(target)) return false;
      }
    }
    return true;
  }

  globalThis.OVPERF_HOT_PATH_WINDOW = registerWindow;

  globalThis.OVPERF_HOT_PATH_WINDOW_PART = function (part) {
    if (part?.id === undefined) return;
    const id = String(part.id);
    const pending = windowParts.get(id);
    if (!pending || pending.error) return;
    const partIndex = Number(part.part_index);
    const partCount = Number(part.part_count);
    if (!Number.isSafeInteger(partIndex) || partIndex < 0 || partIndex >= pending.partCount || partCount !== pending.partCount) {
      pending.error = `Invalid sidecar part metadata for window ${id}`;
      return;
    }
    if (pending.parts[partIndex]) {
      pending.error = `Duplicate sidecar part ${partIndex} for window ${id}`;
      return;
    }
    if (partIndex === 0) {
      if (!part.detail || typeof part.detail !== "object" || Array.isArray(part.detail) || String(part.detail.id) !== id) {
        pending.error = `Invalid sidecar detail header for window ${id}`;
        return;
      }
    } else if (!Array.isArray(part.path) || !Array.isArray(part.records)) {
      pending.error = `Invalid sidecar records for window ${id} part ${partIndex}`;
      return;
    }
    pending.parts[partIndex] = part;
    if (!pending.parts.every(Boolean)) return;

    const detail = pending.parts[0].detail;
    for (const recordPart of pending.parts.slice(1)) {
      if (!appendWindowPart(detail, recordPart.path, recordPart.records)) {
        pending.error = `Invalid sidecar record path for window ${id}`;
        return;
      }
    }
    registerWindow(detail);
  };

  function beginWindowLoad(summary, id, cache, paths, partCount, resolve, reject) {
    const first = !waiting.has(id);
    waiting.set(id, [...(waiting.get(id) || []), { resolve, reject }]);
    if (!first) return;
    if (Array.isArray(summary.data_paths)) {
      windowParts.set(id, { partCount, parts: new Array(partCount).fill(null), error: "" });
    }
    let pathIndex = 0;
    const fail = (message) => {
      const error = new Error(message);
      const callbacks = waiting.get(id) || [];
      waiting.delete(id);
      windowParts.delete(id);
      callbacks.forEach((callback) => callback.reject(error));
    };
    const loadNext = () => {
      const path = paths[pathIndex];
      setStatus(`Loading legacy recorded detail · ${pathIndex + 1}/${paths.length} parts…`);
      const script = document.createElement("script");
      script.src = resourceUrl(path);
      script.dataset.windowId = id;
      script.dataset.partIndex = String(pathIndex);
      script.addEventListener("load", () => {
        script.remove();
        if (cache.has(id)) return;
        pathIndex += 1;
        if (pathIndex < paths.length) {
          loadNext();
          return;
        }
        const pending = windowParts.get(id);
        fail(pending?.error
          ? pending.error
          : `Window sidecars for ${id} did not register complete data`);
      });
      script.addEventListener("error", () => {
        script.remove();
        fail(`Unable to load ${path}`);
      });
      document.head.append(script);
    };
    loadNext();
  }

  function loadWindow(summary) {
    const id = String(summary.id);
    const cache = id.startsWith("zones:") ? zoneLoaded : loaded;
    const embedded = globalThis.OVPERF_HOT_PATH_EMBEDDED;
    if (embedded && Object.hasOwn(embedded, id)) {
      cache.set(id, embedded[id]);
      return Promise.resolve(embedded[id]);
    }
    if (cache.has(id)) return Promise.resolve(cache.get(id));
    const paths = Array.isArray(summary.data_paths) ? summary.data_paths : [summary.data_path];
    const partCount = Number(summary.part_count || paths.length);
    if (!paths.length || partCount !== paths.length || !Number.isSafeInteger(partCount) || partCount < 1 || new Set(paths).size !== paths.length || paths.some((path) => !isSafeResourcePath(path))) {
      return Promise.reject(new Error("Unsafe, unlisted, or inconsistent window sidecar paths"));
    }
    return new Promise(beginWindowLoad.bind(null, summary, id, cache, paths, partCount));
  }

  function validateDetailIndex(index, summary) {
    if (index?.schema !== "ovperf-hot-path-window-index-v2" || String(index.window_id) !== String(summary.id)) {
      throw new Error(`Invalid detail index for window ${summary.id}`);
    }
    if (!Array.isArray(index.lanes) || !Array.isArray(index.pages) || !Array.isArray(index.identity_shards)
      || !index.header || typeof index.header !== "object") {
      throw new Error(`Incomplete detail index for window ${summary.id}`);
    }
    const descriptor = summary.detail_index || {};
    const descriptorCounts = ["page_count", "lane_count", "identity_shard_count", "record_count"]
      .map((name) => descriptor[name]);
    if (String(descriptor.id) !== String(summary.id)
      || big(index.start_ns) !== big(summary.start_ns) || big(index.end_ns) !== big(summary.end_ns)
      || big(index.end_ns) <= big(index.start_ns)
      || descriptorCounts.some((count) => !Number.isSafeInteger(count) || count < 0)
      || !Number.isSafeInteger(index.record_count) || index.record_count < 0
      || descriptor.record_count !== index.record_count
      || descriptor.page_count !== index.pages.length
      || descriptor.lane_count !== index.lanes.length
      || descriptor.identity_shard_count !== index.identity_shards.length) {
      throw new Error(`Detail index identity, bounds, or count mismatch for ${summary.id}`);
    }
    const laneCounts = new Map();
    index.lanes.forEach((lane) => {
      const id = String(lane.id);
      if (!lane.id || laneCounts.has(id) || !Number.isSafeInteger(lane.event_count) || lane.event_count < 0
        || !Number.isSafeInteger(lane.sample_count) || lane.sample_count < 0) {
        throw new Error(`Invalid detail lane descriptor for window ${summary.id}`);
      }
      const collectorCount = lane.collector_metric_count ?? 0;
      if (!Number.isSafeInteger(collectorCount) || collectorCount < 0) throw new Error(`Invalid collector lane count for ${id}`);
      laneCounts.set(id, [lane.event_count, lane.sample_count, 0, 0, collectorCount, 0]);
    });
    const pageIds = new Set();
    index.pages.forEach((page) => {
      const size = Number(page.size_bytes);
      const collectorCount = page.collector_metric_count ?? 0;
      const counts = [page.event_count, page.sample_count, page.support_band_count, page.record_count, collectorCount];
      if (!page.id || pageIds.has(String(page.id)) || !laneCounts.has(String(page.lane_id))
        || !isSafeResourcePath(page.data_path) || !Number.isSafeInteger(size) || size <= 0 || size > DETAIL_PAGE_MAX_BYTES
        || big(page.end_ns) <= big(page.start_ns)
        || counts.some((count) => !Number.isSafeInteger(count) || count < 0)
        || page.record_count !== page.event_count + page.sample_count + page.support_band_count + collectorCount) {
        throw new Error(`Invalid detail page descriptor for window ${summary.id}`);
      }
      pageIds.add(String(page.id));
      const lane = laneCounts.get(String(page.lane_id));
      lane[2] += page.event_count;
      lane[3] += page.sample_count;
      lane[5] += collectorCount;
    });
    if ([...laneCounts.values()].some((counts) => counts[0] !== counts[2] || counts[1] !== counts[3] || counts[4] !== counts[5])
      || [...laneCounts.values()].reduce((total, counts) => total + counts[2] + counts[3] + counts[5], 0) !== index.record_count) {
      throw new Error(`Detail index record count mismatch for ${summary.id}`);
    }
    const shardIds = new Set();
    const shardPrefixes = new Set();
    index.identity_shards.forEach((shard) => {
      const size = Number(shard.size_bytes);
      const count = Number(shard.entry_count);
      if (!shard.id || shardIds.has(String(shard.id)) || !/^[0-9a-f]{2}$/.test(String(shard.prefix))
        || shardPrefixes.has(String(shard.prefix)) || !Number.isSafeInteger(count) || count < 0
        || !Number.isSafeInteger(size) || size < 0 || size > DETAIL_PAGE_MAX_BYTES
        || !isSafeResourcePath(shard.data_path)) throw new Error(`Invalid identity shard descriptor for window ${summary.id}`);
      shardIds.add(String(shard.id));
      shardPrefixes.add(String(shard.prefix));
    });
    validateCollectorCatalog(index);
    return index;
  }

  function validateCollectorCatalog(index) {
    const series = index.collector_series ?? [];
    const lanes = index.lanes.filter((lane) => lane.kind === "collector_metrics");
    const pages = index.pages.filter(collectorPage);
    const ids = new Set();
    if (!Array.isArray(series) || series.some((item) => {
      if (typeof item.id !== "string" || !item.id || item.id !== item.series_id || item.id !== item.lane_id
        || ids.has(item.id) || typeof item.metric_name !== "string"
        || !lanes.some((lane) => String(lane.id) === item.id) || !pages.some((page) => String(page.lane_id) === item.id)) return true;
      ids.add(item.id); return false;
    }) || lanes.some((lane) => !ids.has(String(lane.id))) || pages.some((page) => !ids.has(String(page.lane_id)))) {
      throw new Error("Invalid collector catalog: series, lanes and pages must agree");
    }
  }

  function validateV3SupportLookup(lookup, pages, namespace) {
    if (!namespace || lookup?.emission_window_id !== namespace) throw new Error("Support namespace mismatch");
    const cells = pages.filter(page => page.record_kind === "support_cells");
    if (lookup?.layout !== COMPACT_LAYOUT || typeof lookup.emission_window_id !== "string" || !lookup.emission_window_id
      || !Number.isSafeInteger(lookup.cell_count) || !Number.isSafeInteger(lookup.logical_band_count)
      || cells.reduce((sum, page) => sum + page.record_count, 0) !== lookup.cell_count
      || cells.reduce((sum, page) => sum + page.logical_record_count, 0) !== lookup.logical_band_count
      || lookup.cells?.count !== lookup.cell_count || lookup.locators?.count !== lookup.cell_count
      || pages.some(page => page.record_kind === "support_bands")) throw new Error("Invalid support lookup counts");
    v3Directory(lookup.cells); v3Directory(lookup.locators);
    return cells;
  }

  function validateV3DetailBounds(index, summary, descriptor, id) {
    const bounds = contextBounds(summary);
    if (index.schema !== "ovperf-hot-path-window-index-v3" || String(index.window_id) !== id
      || index.coverage !== "retained" || index.record_count !== descriptor.record_count
      || big(index.start_ns) !== big(bounds.start_ns) || big(index.end_ns) !== big(bounds.end_ns)
      || big(bounds.start_ns) > big(summary.start_ns) || big(bounds.end_ns) < big(summary.end_ns)
      || summary.context && !manifest?.required_capabilities?.includes("representative-context-v1")) {
      throw new Error(`Invalid v3 detail index for ${id}`);
    }
  }

  async function loadV3DetailIndex(summary) {
    const id = String(summary.id);
    if (indexLoaded.has(id)) return indexLoaded.get(id);
    const descriptor = summary.detail_index;
    if (descriptor?.id !== id) throw new Error(`Missing v3 detail index for ${id}`);
    const generation = v3CacheGeneration;
    const index = structuredClone(await loadV3Resource(descriptor));
    detailPages.delete(`v3:${String(descriptor.resource_id || descriptor.id)}`);
    const reservation = reserveCompactPages([], null, index.support_lookup ? [index.support_lookup] : []);
    reservation.generation = generation;
    try {
      validateV3DetailBounds(index, summary, descriptor, id);
      const [lanes, pages] = await Promise.all([
        readV3Directory(index.lanes, "lanes"), readV3Directory(index.pages, "pages"),
      ]);
      if (pages.reduce((sum, page) => sum + (page.logical_record_count ?? page.record_count), 0) !== index.record_count) {
        throw new Error(`V3 detail record count mismatch for ${id}`);
      }
      index.collector_series = index.collector_series ? await readV3Directory(index.collector_series, "collector_series") : [];
      index.identityDirectory = index.identities;
      index.lanes = lanes;
      index.pages = pages;
      if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
        const lookup = index.support_lookup;
        const owner = summary.context
          ? await findV3Entry(manifest.catalog.groups, "groups", String(summary.context.group_id)) : null;
        const namespace = summary.context ? owner?.representative_window_id : id;
        const cells = validateV3SupportLookup(lookup, pages, namespace);
        await validateSupportDirectory(lookup.cells, cells, reservation);
      } else if (index.support_lookup) throw new Error("Undeclared support lookup");
      validateCollectorCatalog(index);
      if (index.header?.phase_budget?.phases?.schema === "ovperf-hot-path-directory-v3") {
        index.phaseDirectory = index.header.phase_budget.phases;
        index.header.phase_budget.phases = [];
      }
      if (index.header?.hot_path?.schema === "ovperf-hot-path-directory-v3") {
        index.header.hot_path = (await readV3Directory(index.header.hot_path, "hot_path")).map((row) => String(row.id));
      }
      if (generation === v3CacheGeneration) indexLoaded.set(id, index);
      return index;
    } finally { releaseCompactPages(reservation); }
  }

  function appendPhasePage(rows, payload, descriptor, wanted) {
    if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== "phases"
      || !Array.isArray(payload.entries) || payload.entries.length !== descriptor.count) {
      throw new Error("Invalid v3 phase page");
    }
    for (const row of payload.entries) {
      if (wanted.has(String(row.id))) rows.push(structuredClone(row));
    }
  }

  async function phaseRowsForEvents(index, events, current = () => true) {
    if (!index.phaseDirectory) return index.header?.phase_budget?.phases || [];
    const keys = [...new Set(events.map((event) => String(event.id)))].sort(compareBig);
    const wanted = new Set(keys);
    const rows = [];
    function intersects(descriptor) {
      let left = 0, right = keys.length;
      while (left < right) {
        const middle = (left + right) >>> 1;
        if (keys[middle] < String(descriptor.first_key)) left = middle + 1;
        else right = middle;
      }
      return left < keys.length && keys[left] <= String(descriptor.last_key);
    }
    async function visit(directory, depth = 0) {
      if (depth > 16) throw new Error("V3 phase directory depth exceeded");
      const descriptors = v3Directory(directory);
      if (descriptors.reduce((sum, descriptor) => sum + descriptor.count, 0) !== directory.count) {
        throw new Error("Invalid v3 phase directory count");
      }
      for (const descriptor of descriptors) {
        if (!current()) return;
        if (!intersects(descriptor)) continue;
        const payload = await loadV3Resource(descriptor);
        try {
          if (!current()) return;
          if (directory.directory_pages) {
            if (payload.schema !== "ovperf-hot-path-directory-v3" || payload.directory?.count !== descriptor.count) {
              throw new Error("Invalid v3 phase directory page");
            }
            await visit(payload.directory, depth + 1);
          } else {
            appendPhasePage(rows, payload, descriptor, wanted);
          }
        } finally {
          detailPages.delete(`v3:${String(descriptor.resource_id || descriptor.id)}`);
        }
      }
    }
    if (keys.length) await visit(index.phaseDirectory);
    return rows;
  }

  globalThis.OVPERF_HOT_PATH_INDEX = function (index) {
    if (index?.window_id === undefined) return;
    const id = String(index.window_id);
    const pending = indexWaiting.get(id);
    if (pending) pending.payload = index;
  };

  globalThis.OVPERF_HOT_PATH_PAGE = function (page) {
    if (page?.id === undefined) return;
    const pending = pageWaiting.get(String(page.id));
    if (pending) pending.payload = page;
  };

  globalThis.OVPERF_HOT_PATH_IDENTITIES = function (payload) {
    if (payload?.window_id === undefined || payload.prefix === undefined) return;
    const pending = identityWaiting.get(`${payload.window_id}:${payload.prefix}`);
    if (pending) pending.payload = payload;
  };

  function beginDetailIndexLoad(summary, id, descriptor, resolve, reject) {
    const existing = indexWaiting.get(id);
    if (existing) {
      existing.callbacks.push({ resolve, reject });
      return;
    }
    const pending = { payload: null, callbacks: [{ resolve, reject }] };
    indexWaiting.set(id, pending);
    const script = document.createElement("script");
    script.src = resourceUrl(descriptor.data_path);
    const finish = (error) => {
      script.remove();
      indexWaiting.delete(id);
      if (!error) {
        try {
          const index = validateDetailIndex(pending.payload, summary);
          indexLoaded.set(id, index);
          pending.callbacks.forEach((callback) => callback.resolve(index));
          return;
        } catch (validationError) {
          error = validationError;
        }
      }
      pending.callbacks.forEach((callback) => callback.reject(error));
    };
    script.addEventListener("load", () => finish(pending.payload ? null : new Error(`Detail index ${descriptor.data_path} did not register data`)));
    script.addEventListener("error", () => finish(new Error(`Unable to load ${descriptor.data_path}`)));
    document.head.append(script);
  }

  function loadDetailIndex(summary) {
    const id = String(summary.id);
    if (indexLoaded.has(id)) return Promise.resolve(indexLoaded.get(id));
    const descriptor = summary.detail_index;
    if (!descriptor || !isSafeResourcePath(descriptor.data_path)) return Promise.reject(new Error(`Missing or unsafe detail index for window ${id}`));
    return new Promise(beginDetailIndexLoad.bind(null, summary, id, descriptor));
  }

  function validateDetailPage(page, descriptor, windowId) {
    const events = Array.isArray(page?.events) ? page.events : null;
    const samples = Array.isArray(page?.samples) ? page.samples : null;
    const bands = Array.isArray(page?.support_bands) ? page.support_bands : null;
    const collector = page?.collector_metrics ?? [];
    const exactNs = (value) => {
      if (value === null || value === undefined || value === ""
        || (typeof value === "number" && !Number.isSafeInteger(value))) return null;
      try { return BigInt(value); }
      catch { return null; } // The enclosing page validator rejects invalid timestamps.
    };
    const descriptorStart = exactNs(descriptor.start_ns);
    const descriptorEnd = exactNs(descriptor.end_ns);
    const intervalWithinPage = (record) => {
      const start = exactNs(record?.start_ns);
      const end = exactNs(record?.end_ns);
      return start !== null && end !== null && descriptorStart !== null && descriptorEnd !== null
        && end > start && start >= descriptorStart && end <= descriptorEnd;
    };
    const sampleWithinPage = (sample) => {
      const timestamp = exactNs(sample ? sample.timestamp_ns : sample);
      return timestamp !== null && descriptorStart !== null && descriptorEnd !== null
        && timestamp >= descriptorStart && timestamp <= descriptorEnd;
    };
    const currentIndex = state.detailIndex && String(state.detailIndex.window_id) === String(windowId)
      ? state.detailIndex : null;
    const knownPageIds = currentIndex ? new Set(currentIndex.pages.map((item) => String(item.id))) : null;
    if (!page || descriptorStart === null || descriptorEnd === null || descriptorEnd <= descriptorStart
      || page.schema !== "ovperf-hot-path-window-page-v2" || String(page.id) !== String(descriptor.id)
      || String(page.window_id) !== String(windowId) || String(page.lane_id) !== String(descriptor.lane_id)
      || exactNs(page.start_ns) !== descriptorStart || exactNs(page.end_ns) !== descriptorEnd
      || !events || !samples || !bands
      || !Array.isArray(collector)
      || events.length !== descriptor.event_count
      || samples.length !== descriptor.sample_count
      || bands.length !== descriptor.support_band_count
      || collector.length !== (descriptor.collector_metric_count ?? 0)
      || events.length + samples.length + bands.length + collector.length !== descriptor.record_count
      || [...events, ...samples, ...bands].some((record) => String(record.page_id) !== String(descriptor.id))
      || events.some((event) => !intervalWithinPage(event))
      || bands.some((band) => !intervalWithinPage(band))
      || samples.some((sample) => !sampleWithinPage(sample))
      || collector.some((sample) => !validCollectorRecord(sample, descriptor)
        || String(sample.page_id) !== String(descriptor.id) || String(sample.lane_id) !== String(descriptor.lane_id))
      || (knownPageIds && events.some((event) => event.parent_page_id !== null
        && event.parent_page_id !== undefined && !knownPageIds.has(String(event.parent_page_id))))) {
      throw new Error(`Invalid detail page ${descriptor.id}`);
    }
    return page;
  }

  function validCollectorRecord(record, descriptor) {
    const series = state.detailIndex?.collector_series?.find((item) => item.id === record.series_id);
    const fields = ["metric_name", "unit", "unit_source", "measurement_scope", "global_pid", "source_ref", "type_ref", "field_ref", "domain", "device", "utilization_source", "sampling_interval_ns"];
    return (!series || fields.every((field) => JSON.stringify(series[field]) === JSON.stringify(record[field])))
      && typeof record.timestamp_ns === "string" && /^-?\d+$/.test(record.timestamp_ns)
      && Number.isFinite(record.value) && typeof record.id === "string" && typeof record.source_id === "string"
      && typeof record.series_id === "string" && record.series_id === String(descriptor.lane_id)
      && big(record.timestamp_ns) >= big(descriptor.start_ns) && big(record.timestamp_ns) < big(descriptor.end_ns);
  }

  function populateV3DetailRecords(page, payload, descriptor, windowId) {
    const kind = descriptor.record_kind;
    if (payload.layout === COMPACT_LAYOUT) {
      if (descriptor.logical_record_count !== payload.logical_sample_count + payload.logical_support_count
        || ["frame_count", "stack_count", "logical_sample_count", "logical_support_count"].some(key => descriptor[key] !== payload[key])) throw new Error("Compact descriptor count mismatch");
      if (kind === "support_cells") {
        const index = indexLoaded.get(String(windowId)) || state.detailIndex;
        const namespace = String(index?.window_id) === String(windowId) && index.support_lookup?.emission_window_id;
        if (!namespace || payload.entries.some(row => row.emission_window_id !== namespace)) throw new Error("Support namespace mismatch");
      }
      page.compact = payload;
    } else {
      if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT) && ["samples", "support_bands"].includes(kind)) {
        throw new Error("Incorrect compact evidence representation");
      }
      if (!Object.hasOwn(page, kind)) throw new Error(`Unsupported v3 record kind ${kind}`);
      page[kind] = payload.entries.map((record) => ({ ...record, page_id: page.id }));
    }
  }

  function loadLegacyDetailPageScript(descriptor, windowId, pending, complete) {
    const id = String(descriptor.id);
    const script = document.createElement("script");
    script.src = resourceUrl(descriptor.data_path);
    const finish = (error) => {
      script.remove();
      pageWaiting.delete(id);
      if (!error) {
        try {
          const page = validateDetailPage(pending.payload, descriptor, windowId);
          const currentConsumer = pending.callbacks.some((callback) => callback.cacheResult
            && (callback.requestToken === null || callback.requestToken === state.viewportRequest));
          if (state.windowId === String(windowId) && currentConsumer) detailPages.set(id, page, Number(descriptor.size_bytes) || 0);
          pending.callbacks.forEach((callback) => callback.resolve(page));
          complete();
          return;
        } catch (validationError) {
          error = validationError;
        }
      }
      pending.callbacks.forEach((callback) => callback.reject(error));
      complete();
    };
    script.addEventListener("load", () => finish(pending.payload ? null : new Error(`Detail page ${descriptor.data_path} did not register data`)));
    script.addEventListener("error", () => finish(new Error(`Unable to load ${descriptor.data_path}`)));
    document.head.append(script);
  }

  function loadDetailPage(descriptor, windowId, requestToken = null, cacheResult = true, reservation = null) {
    const id = String(descriptor.id);
    const cached = reservation?.pages.get(id)?.value || detailPages.get(id);
    if (cached && !cached.compact && cached.schema !== "ovperf-hot-path-page-v3") {
      if (reservation?.pages.has(id)) reservation.pages.get(id).value = cached;
      return Promise.resolve(manifest?.schema === "ovperf-hot-path-v3" && !cacheResult
        ? structuredClone(cached) : cached);
    }
    if (manifest?.schema === "ovperf-hot-path-v3") {
      return loadV3Resource(descriptor, cacheResult, reservation).then((payload) => {
        const kind = descriptor.record_kind;
        if (payload.schema !== "ovperf-hot-path-page-v3" || payload.kind !== kind
          || !Array.isArray(payload.entries) || payload.entries.length !== descriptor.record_count
          || (kind === "collector_metrics" && payload.entries.some((record) => !validCollectorRecord(record, descriptor)))
          || payload.entries.some((record) => !record.id || !record.source_id || String(record.lane_id) !== String(descriptor.lane_id))) {
          throw new Error(`Invalid v3 detail page ${id}`);
        }
        const page = { id, window_id: String(windowId), lane_id: descriptor.lane_id,
          events: [], samples: [], support_bands: [], gpu_activities: [], gpu_metrics: [], gpu_memory: [], cuda_api: [], collector_metrics: [] };
        populateV3DetailRecords(page, payload, descriptor, windowId);
        if (reservation?.pages.has(id)) reservation.pages.get(id).value = page;
        detailPages.delete(`v3:${id}`);
        if (cacheResult && state.windowId === String(windowId)
          && (requestToken === null || requestToken === state.viewportRequest)) {
          const cached = detailPages.set(id, page, page.compact ? compactMemoryBytes(payload) : descriptor.decoded_size_bytes ?? descriptor.size_bytes);
          if (page.compact && !cached && !compactReservations.has(reservation)) {
            throw new Error("Viewport detail exceeds memory budget; narrow the selected scope");
          }
        }
        return page;
      });
    }
    if (!isSafeResourcePath(descriptor.data_path)) return Promise.reject(new Error(`Unsafe detail page path for ${id}`));
    return new Promise((resolve, reject) => {
      const existing = pageWaiting.get(id);
      if (existing) {
        existing.callbacks.push({ resolve, reject, requestToken, cacheResult });
        return;
      }
      const pending = { payload: null, callbacks: [{ resolve, reject, requestToken, cacheResult }] };
      pageWaiting.set(id, pending);
      enqueuePageLoad(() => new Promise(loadLegacyDetailPageScript.bind(null, descriptor, windowId, pending)));
    });
  }

  function identityPrefix(identity) {
    let hash = 0x811c9dc5;
    const bytes = new TextEncoder().encode(String(identity));
    bytes.forEach((byte) => {
      hash ^= byte;
      hash = Math.imul(hash, 0x01000193) >>> 0;
    });
    return hash.toString(16).padStart(8, "0").slice(0, 2);
  }

  function validateIdentityShard(payload, descriptor, index, windowId) {
    const entries = Array.isArray(payload?.entries) ? payload.entries : null;
    const pageIds = new Set(index.pages.map((page) => String(page.id)));
    if (payload?.schema !== "ovperf-hot-path-window-identities-v2"
      || String(payload.id) !== String(descriptor.id) || String(payload.window_id) !== String(windowId)
      || String(payload.prefix) !== String(descriptor.prefix)
      || entries?.length !== Number(descriptor.entry_count)
      || entries.some((entry) => !Array.isArray(entry) || entry.length !== 3 || typeof entry[0] !== "string"
        || identityPrefix(entry[0]) !== String(descriptor.prefix) || !pageIds.has(String(entry[1]))
        || !["event", "sample", "collector_metric"].includes(String(entry[2])))) {
      throw new Error(`Invalid identity shard ${descriptor.id}`);
    }
    const identities = new Set(entries.map((entry) => `${entry[2]}:${entry[0]}`));
    if (identities.size !== entries.length) throw new Error(`Duplicate identity in shard ${descriptor.id}`);
    return payload;
  }

  function loadIdentityShardScript(descriptor, index, windowId, pending, complete) {
    const cacheKey = `identity:${windowId}:${descriptor.id}`;
    const waitingKey = `${windowId}:${descriptor.prefix}`;
    const script = document.createElement("script");
    script.src = resourceUrl(descriptor.data_path);
    const finish = (error) => {
      script.remove();
      identityWaiting.delete(waitingKey);
      if (!error) {
        try {
          const payload = validateIdentityShard(pending.payload, descriptor, index, windowId);
          if (state.windowId === String(windowId)) detailPages.set(cacheKey, payload, Number(descriptor.size_bytes) || 0);
          pending.callbacks.forEach((callback) => callback.resolve(payload));
          complete();
          return;
        } catch (validationError) {
          error = validationError;
        }
      }
      pending.callbacks.forEach((callback) => callback.reject(error));
      complete();
    };
    script.addEventListener("load", () => finish(pending.payload ? null : new Error(`Identity shard ${descriptor.data_path} did not register data`)));
    script.addEventListener("error", () => finish(new Error(`Unable to load ${descriptor.data_path}`)));
    document.head.append(script);
  }

  function loadIdentityShard(descriptor, index, windowId) {
    const cacheKey = `identity:${windowId}:${descriptor.id}`;
    const cached = detailPages.get(cacheKey);
    if (cached) return Promise.resolve(cached);
    if (!isSafeResourcePath(descriptor.data_path)) return Promise.reject(new Error(`Unsafe identity shard path for ${descriptor.id}`));
    const waitingKey = `${windowId}:${descriptor.prefix}`;
    return new Promise((resolve, reject) => {
      const existing = identityWaiting.get(waitingKey);
      if (existing) {
        existing.callbacks.push({ resolve, reject });
        return;
      }
      const pending = { payload: null, callbacks: [{ resolve, reject }] };
      identityWaiting.set(waitingKey, pending);
      enqueuePageLoad(() => new Promise(loadIdentityShardScript.bind(null, descriptor, index, windowId, pending)));
    });
  }

  async function validateSupportDirectory(root, pages, reservation = null) {
    const ownReservation = !reservation;
    reservation ||= reserveCompactPages([], null, [root]);
    const registered = new Map(pages.map(page => [page.id, page]));
    async function visit(directory, depth = 0) {
      const descriptors = v3Directory(directory);
      if (depth > 16 || descriptors.length > 128) throw new Error("Invalid support directory bounds");
      let count = 0;
      for (const descriptor of descriptors) {
        let children;
        if (directory.directory_pages) {
          const payload = await loadV3Resource(descriptor, false, reservation);
          try {
            if (payload.schema !== "ovperf-hot-path-directory-v3") throw new Error("Invalid support directory schema");
            children = await visit(payload.directory, depth + 1);
          } finally {
            detailPages.delete(`v3:${descriptor.id}`);
            reservation.pages.delete(String(descriptor.id)); reservation.ids.delete(String(descriptor.id));
          }
        } else {
          const expected = registered.get(descriptor.id);
          if (!expected || Object.keys(expected).length !== Object.keys(descriptor).length
            || Object.keys(expected).some(key => expected[key] !== descriptor[key])) throw new Error("Unregistered or repeated support descriptor");
          registered.delete(descriptor.id);
          children = expected.record_count;
        }
        if (descriptor.count !== children) throw new Error("Invalid support directory child count");
        count += children;
      }
      if (directory.count !== count) throw new Error("Invalid support directory count");
      return count;
    }
    try {
      await visit(root);
      if (registered.size) throw new Error("Missing support directory pages");
    } finally { if (ownReservation) releaseCompactPages(reservation); }
  }

  async function findSupportRecord(identity, index, windowId) {
    const lookup = index.support_lookup;
    if (lookup?.layout !== COMPACT_LAYOUT) return null;
    const [sampleId, depth] = parseSupportIdentity(identity, lookup.emission_window_id);
    const reservation = reserveCompactPages([], null, [lookup]);
    try {
      const locator = await findV3Entry(lookup.locators, "support-locators", sampleId, 0, reservation);
      if (!locator) return null;
      if (locator.id !== sampleId || locator.sample_id !== sampleId || !Number.isSafeInteger(locator.row) || locator.row < 0
        || !Number.isSafeInteger(locator.depth_count) || depth >= locator.depth_count) throw new Error("Invalid support locator/depth");
      const descriptor = index.pages.find(page => page.id === locator.page_id && page.record_kind === "support_cells");
      if (!descriptor) throw new Error("Unregistered support page");
      reserveCompactPages([descriptor], reservation);
      const page = await loadDetailPage(descriptor, windowId, null, false, reservation);
      const cell = page.compact?.entries[locator.row];
      if (cell?.sample_id !== sampleId || cell.emission_window_id !== lookup.emission_window_id
        || compactFrames(page.compact, cell).length !== locator.depth_count) throw new Error("Support locator/cell mismatch");
      const frames = compactFrames(page.compact, cell).slice(0, depth + 1);
      const row = { ...compactSupportRecord(cell, frames[depth], depth, frames.map(frame => frame.identity),
        frames.reduce((complete, frame) => complete && (Object.hasOwn(frame, "complete") ? frame.complete : true), true)), page_id: page.id };
      const size = canonicalBytes(row);
      if (row.id !== identity) throw new Error("Support identity alias");
      if (size > DETAIL_PAGE_MAX_BYTES - 32 || projectionBudget([page], reservation).bytes + size * 4 + 128 > DETAIL_PAGE_CACHE_BYTES) {
        throw new Error("Support lookup exceeds detail memory budget");
      }
      projectionSizes.set(row, size * 4 + 128);
      return row;
    } finally { releaseCompactPages(reservation); }
  }

  async function findIdentityEntry(identity, recordType, index, windowId) {
    if (manifest?.schema === "ovperf-hot-path-v3") {
      if (["support", "support_band"].includes(recordType)) {
        const record = await findSupportRecord(identity, index, windowId);
        return record ? { identity: record.id, pageId: record.page_id, recordType, record } : null;
      }
      const namespace = recordType === "event" ? "nvtx" : "sample";
      const id = identity.includes(":") ? identity : `${namespace}:${identity}`;
      const entry = await findV3Entry(index.identityDirectory, "identities", id);
      return entry?.kind === `${recordType}s` ? { identity: entry.id, pageId: entry.page_id, recordType } : null;
    }
    const prefix = identityPrefix(identity);
    const descriptor = index.identity_shards.find((shard) => String(shard.prefix) === prefix);
    if (!descriptor) return null;
    const payload = await loadIdentityShard(descriptor, index, windowId);
    const entry = payload.entries.find((candidate) => String(candidate[0]) === String(identity) && String(candidate[2]) === recordType);
    return entry ? { identity: String(entry[0]), pageId: String(entry[1]), recordType: String(entry[2]) } : null;
  }

  function detailFromIndex(index) {
    return {
      ...index.header,
      id: String(index.window_id),
      start_ns: String(index.evidence_start_ns ?? index.start_ns ?? index.header.start_ns),
      end_ns: String(index.evidence_end_ns ?? index.end_ns ?? index.header.end_ns),
      events: [],
      samples: [],
      support_bands: [],
      gpu_activities: [],
      gpu_metrics: [],
      gpu_memory: [],
      cuda_api: [],
      collector_metrics: [],
    };
  }

  /** @returns {Array<object> | SupportRows} Lazy rows retain their owner and memory budget. */
  function uniqueRecords(records, kind) {
    if (records instanceof SupportRows) return records;
    const result = [...new Map(records.map((record, index) => [String(record.id ?? [kind, record.page_id, record.start_ns, record.end_ns, record.timestamp_ns, record.depth, record.label, index].join(":")), record])).values()];
    if (projectionSizes.has(records)) projectionSizes.set(result, projectionSizes.get(records));
    return result;
  }

  const detailRecordSnapshots = new WeakMap();

  function refreshDetailRecords() {
    if (!state.detail || !state.detailIndex) return;
    const pages = [...detailPages.entries.values()].map((entry) => entry.value)
      .filter((page) => String(page.window_id) === state.windowId);
    const previous = detailRecordSnapshots.get(state.detail);
    const compact = pages.some(page => page.compact);
    if ((!compact || previous?.start === state.viewStart && previous?.end === state.viewEnd) && previous?.count === pages.length
        && pages.every((page) => previous.pages.has(page))) return;
    if (compact) {
      releaseViewportProjections();
    }
    const budget = compact ? projectionBudget(pages) : null;
    const detach = (records) => manifest?.schema === "ovperf-hot-path-v3" ? records.map((record) => structuredClone(record)) : records;
    state.detail.events = uniqueRecords(detach(pages.flatMap((page) => page.events || [])), "event");
    try {
    state.detail.samples = uniqueRecords(budget ? collectPageRecords(pages, "samples", budget) : detach(pages.flatMap(page => page.samples || [])), "sample");
    state.detail.support_bands = budget ? new SupportRows(pages.filter(page => page.compact?.entries.some(row =>
      big(row.end_ns) > state.viewStart && big(row.start_ns) < state.viewEnd)), state.viewStart, state.viewEnd)
      : uniqueRecords(detach(pages.flatMap(page => page.support_bands || [])), "support");
    } catch (error) {
      state.detail.samples = []; state.detail.support_bands = [];
      for (const page of pages) if (page.compact) state.timelineSampleDensityLanes.add(String(page.lane_id));
      setTimelineCoverage(String(error.message || error));
    }
    state.detail.cuda_api = uniqueRecords(detach(pages.flatMap((page) => page.cuda_api || [])), "cuda_api");
    state.detail.gpu_activities = uniqueRecords(detach(pages.flatMap((page) => page.gpu_activities || [])), "gpu_activity");
    state.detail.gpu_metrics = uniqueRecords(detach(pages.flatMap((page) => page.gpu_metrics || [])), "gpu_metric");
    state.detail.gpu_memory = uniqueRecords(detach(pages.flatMap((page) => page.gpu_memory || [])), "gpu_memory");
    setupLanes(state.detailIndex);
    detailRecordSnapshots.set(state.detail, { start: state.viewStart, end: state.viewEnd, count: pages.length, pages: new WeakSet(pages) });
  }

  function prepareCompactViewport(windowId, viewStart, viewEnd) {
    if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
      if (state.analysis?.token !== analysisScopeToken(windowId, state.thread, viewStart, viewEnd)) {
        state.analysis = null;
        renderPendingAnalysis();
      }
      releaseViewportProjections();
    }
  }

  function viewportCoverageText(plan, descriptors) {
    if (plan.densityLanes.size) return "Overview ready · some threads use aggregated detail. Expand a thread to prioritize its exact ranges; zoom in if that thread exceeds the detail budget.";
    if (plan.sampleDensityLanes.size) return "NVTX detail ready · sampled stacks use overview density within the shared detail budget; zoom in for exact sampled stacks.";
    return `Viewport detail ready · ${descriptors.length}/${state.detailIndex.pages.length} indexed pages in scope or prefetch.`;
  }

  async function refreshViewportPages() {
    if (!state.detailIndex || !state.detail) return;
    const request = ++state.viewportRequest;
    const windowId = state.windowId;
    const viewStart = state.viewStart;
    const viewEnd = state.viewEnd;
    const current = () => request === state.viewportRequest && String(state.detail?.id) === windowId
      && state.windowId === windowId && state.viewStart === viewStart && state.viewEnd === viewEnd;
    prepareCompactViewport(windowId, viewStart, viewEnd);
    const retrying = state.coverageErrorSource === "page";
    const expanded = new Set(state.lanes.filter((lane) => laneVisible(lane) && !lane.collapsed).map((lane) => lane.id));
    const plan = planViewportPages(state.detailIndex, state.viewStart, state.viewEnd, expanded, DETAIL_PAGE_CACHE_BYTES, state.detailLane);
    state.timelineDensityLanes = plan.densityLanes;
    state.timelineSampleDensityLanes = plan.sampleDensityLanes;
    const ids = plan.pageIds;
    layoutLanes();
    const pageById = new Map(state.detailIndex.pages.map((page) => [String(page.id), page]));
    const descriptors = ids.map((id) => pageById.get(id)).filter(Boolean);
    const missing = descriptors.filter((descriptor) => !detailPages.get(String(descriptor.id)));
    let next = 0;
    let paint = 0;
    let nextPaintAt = 0;
    let failure = null;
    setTimelineLoading(Boolean(missing.length));
    ui.timelineProgressLabel.parentElement.hidden = true;
    missing.forEach((descriptor) => {
      const laneId = String(descriptor.lane_id);
      let row = timelineLoadingRows.get(laneId);
      if (row) { row.bar.max += 1; } else {
        const panel = node("div", null, "timeline-loading-row timeline-loading-panel");
        panel.dataset.laneId = laneId;
        const label = node("span");
        label.setAttribute("aria-hidden", "true");
        const bar = node("progress");
        bar.value = 0;
        bar.setAttribute("aria-label", `Loading ${state.lanes.find((lane) => lane.id === laneId)?.label || laneId}`);
        panel.append(label, bar);
        ui.timelineLoading.append(panel);
        row = { panel, label, bar };
        timelineLoadingRows.set(laneId, row);
      }
    });
    clearCoverageError("page");
    ui.timelineRetry.hidden = !state.analysisError && !state.coverageError;
    const pageSuffix = missing.length === 1 ? "" : "s";
    setTimelineCoverage(missing.length ? `Loading ${missing.length} viewport detail page${pageSuffix}…` : "Viewport detail is available.");
    scheduleTimelinePaint();
    try {
      await Promise.all(Array.from({ length: Math.min(4, missing.length) }, async () => {
        while (next < missing.length && current() && !failure) {
          const descriptor = missing[next++];
          try { await loadDetailPage(descriptor, windowId, request); }
          catch (error) { failure ||= error; return; }
          if (!current()) return;
          timelineLoadingRows.get(String(descriptor.lane_id)).bar.value += 1;
          scheduleTimelinePaint();
          // ponytail: batch full-cache rebuilds; merge pages incrementally if dense loads still stall.
          if (!paint) paint = setTimeout(() => {
            paint = 0;
            if (!current()) return;
            const started = performance.now();
            refreshDetailRecords();
            renderLoadedTimeline(false);
            const elapsed = performance.now() - started;
            nextPaintAt = performance.now() + Math.max(1000, elapsed * 2);
          }, Math.max(0, nextPaintAt - performance.now()));
        }
      }));
      if (!current()) return;
      if (failure) throw failure;
      refreshDetailRecords();
      setTimelineCoverage(viewportCoverageText(plan, descriptors));
      renderLoadedTimeline();
      setTimelineLoading();
      if (state.inspectorToken !== inspectorPageToken(state.inspectorPage)) await loadInspectorPage(state.inspectorPage);
      if (retrying && current()) {
        scheduleViewportAnalysis(0);
        await state.analysisRefresh.start();
      }
    } catch (error) {
      if (!current()) return;
      ++state.analysisRequest;
      clearTimeout(state.analysisTimer);
      state.analysisTimer = 0;
      state.coverageError = viewerErrorMessage(error);
      state.coverageErrorSource = "page";
      setTimelineCoverage(`${state.coverageError}. Valid loaded evidence remains available.`);
      ui.timelineRetry.hidden = false;
      refreshDetailRecords();
      renderLoadedTimeline();
    } finally {
      if (paint) clearTimeout(paint);
      if (current()) setTimelineLoading();
    }
  }

  function collectorSelection() {
    return state.collectorSeries.filter((series) => state.collectorChoices.get(String(series.id))).map((series) => String(series.id)).sort(compareBig);
  }

  function collectorPage(page) {
    return page.record_kind === "collector_metrics" || Number(page.collector_metric_count) > 0;
  }

  function selectedCollectorPage(page, selection = collectorSelection(), series = state.collectorSeries) {
    return series.some((item) => selection.includes(String(item.id)) && String(item.lane_id) === String(page.lane_id));
  }

  function collectorContext(series) {
    const device = series.device;
    const deviceUuid = device?.uuid ? " · " + device.uuid : "";
    const devicePci = device?.pci_bus_id ? " · PCI " + device.pci_bus_id : "";
    const utilizationSource = series.utilization_source === "NVML" ? "NVML" : "collector utilization; source unknown or mixed";
    return `${series.measurement_scope || "unknown scope"} · source ${series.source_ref ?? "unknown"}`
      + ` · emitting process ${series.global_pid ?? "unknown"} · domain ${series.domain ?? "unknown"}`
      + (device ? ` · device index ${device.index ?? "unknown"} · NVML index ${device.nvml_index ?? "unknown"}${deviceUuid}${devicePci}` : "")
      + (/gpu\..*utilization_ratio$/.test(series.metric_name || "")
        ? ` · ${utilizationSource}` : "");
  }

  function collectorUtilization(series) {
    return /^(cpu\.(process|system|cgroup)\.utilization_ratio|gpu\.\d+\.(nvml_)?utilization_ratio)$/.test(series.metric_name || "");
  }

  function collectorExtractionText() {
    const status = manifest.capabilities?.collector_metrics;
    const boundary = (scope, key) => Object.hasOwn(scope, key) ? scope[key] ?? "unbounded" : "unknown";
    const request = manifest.scope;
    const requestProcess = request && Object.hasOwn(request, "process") ? JSON.stringify(request.process) : "unknown";
    const requestText = request && ["process", "start_ns", "end_ns"].some((key) => Object.hasOwn(request, key))
      ? ` Recorded request: process ${requestProcess}; time [${boundary(request, "start_ns")}, ${boundary(request, "end_ns")}) ns.` : "";
    if (!status) return `Bundle extraction: collector metrics not included; extraction coverage unknown.${requestText}`;
    const scope = status.extraction_scope;
    let restriction = "process/time restrictions unknown";
    if (scope) {
      let processes = "unknown";
      if (scope.selected_global_pids === null) processes = "explicitly unrestricted";
      else if (Array.isArray(scope.selected_global_pids)) processes = scope.selected_global_pids.join(", ");
      restriction = `process selection ${processes}; time [${boundary(scope, "start_ns")}, ${boundary(scope, "end_ns")}) ns`;
    }
    return `Bundle extraction: ${status.state || "unknown"}${Number.isSafeInteger(status.count) ? " · " + status.count + " extracted samples" : ""}${status.reason ? " · " + status.reason : ""}${status.rejected ? " · " + status.rejected + " rejected samples or metadata entries" : ""}. ${restriction}; native-capture coverage is not established.${requestText}`;
  }

  function collectorHasPointsOutsideView() {
    return state.collectorSeries.some((series) => state.collectorChoices.get(String(series.id)) && (state.detailIndex
      ? state.detailIndex.pages.some((page) => collectorPage(page) && String(page.lane_id) === String(series.lane_id)
        && (big(page.start_ns) < state.viewStart || big(page.end_ns) > state.viewEnd))
      : (state.detail.collector_metrics || []).some((record) => record.series_id === series.id && !inView(record.timestamp_ns))));
  }

  function collectorAvailabilityText() {
    const count = state.detailIndex
      ? state.detailIndex.pages.filter(collectorPage).reduce((sum, page) => sum + (page.collector_metric_count ?? page.record_count), 0)
      : (state.detail.collector_metrics || []).length;
    const selected = state.collectorSeries.filter((series) => state.collectorChoices.get(String(series.id)));
    const points = selected.reduce((sum, series) => sum + collectorRecords(series).length, 0);
    const notice = collectorNotice();
    const outside = collectorHasPointsOutsideView();
    const retained = count ? `${count} collector measurements; ${state.collectorSeries.length} series`
      : "no collector measurements";
    let visible = notice;
    if (!visible) {
      if (selected.length === 0) visible = "no enabled series";
      else if (points) visible = `${points} measured points in enabled series`;
      else visible = `no measured points in enabled series${outside ? "; enabled series have points in the already retained context. Fit context reveals retained time only" : ""}`;
    }
    return `${collectorExtractionText()} Selected retained scope: ${retained}`
      + `${state.collectorSeries.some((series) => collectorUtilization(series) && series.metric_name.startsWith("cpu.")) ? "" : " · CPU utilization unavailable"}`
      + `${state.collectorSeries.some((series) => collectorUtilization(series) && series.metric_name.startsWith("gpu.")) ? "" : " · GPU utilization unavailable"}`
      + `. Visible interval: ${visible}.`
      + (manifest.subset ? " Broader collector context is outside this exported subset." : "");
  }

  function cancelCollectorDiscovery(clear = false) {
    const discovery = state.collectorDiscovery;
    if (discovery?.pending) {
      discovery.pending = false;
      discovery.canceled = true;
      ui.collectorDiscoveryStatus.textContent = `Discovery canceled · ${discovery.checked} scopes checked; coverage incomplete.`;
    }
    ui.collectorCancel.hidden = true;
    if (clear) {
      state.collectorDiscovery = null;
      ui.collectorDiscoveryStatus.textContent = "";
      ui.collectorTargets.replaceChildren();
    }
  }

  function collectorHasPotentialCoverage(window) {
    const hint = window.collector_coverage;
    if (hint !== undefined) {
      if (hint?.window_id !== String(window.id) || !Number.isSafeInteger(hint.metric_count) || hint.metric_count < 0
        || !Array.isArray(hint.default_families) || hint.default_families.some((family) => !["cpu", "gpu"].includes(family))
        || new Set(hint.default_families).size !== hint.default_families.length
        || hint.default_families.join() !== [...hint.default_families].sort(compareBig).join()
        || hint.metric_count === 0 && hint.default_families.length) throw new Error("Invalid retained collector coverage hint");
      if (hint.metric_count === 0 || !hint.default_families.length) return false;
    }
    return true;
  }

  async function collectorCandidate(window) {
    if (!hasRecordedDetail(window)) return null;
    if (!collectorHasPotentialCoverage(window)) return null;
    let index, detail;
    const embedded = globalThis.OVPERF_HOT_PATH_EMBEDDED;
    if (embedded && Object.hasOwn(embedded, String(window.id))) detail = embedded[String(window.id)];
    else if (manifest.schema === "ovperf-hot-path-v3") index = await loadV3DetailIndex(window);
    else if (manifest.schema === "ovperf-hot-path-v2") index = await loadDetailIndex(window);
    else {
      const paths = window.data_paths || [window.data_path];
      if (paths.length * DETAIL_PAGE_MAX_BYTES > DETAIL_PAGE_CACHE_BYTES || Number(window.sample_count || 0) > MAX_HTML_EXPORT_RECORDS) {
        throw new Error("Legacy detail exceeds discovery admission limit");
      }
      detail = await loadWindow(window);
      const count = ["events", "samples", "support_bands", "collector_metrics", "gpu_activities", "gpu_metrics", "gpu_memory", "cuda_api"]
        .reduce((sum, kind) => sum + (detail[kind] || []).length, 0);
      if (count > MAX_HTML_EXPORT_RECORDS) throw new Error("Legacy detail exceeds discovery record limit");
    }
    const series = (index?.collector_series || detail?.collector_series
      || [...new Map((detail?.collector_metrics || []).map((record) => [record.series_id, { ...record, id: record.series_id }])).values()])
      .filter(collectorUtilization);
    if (!series.length) return null;
    const focal = index ? index.pages.some((page) => collectorPage(page) && series.some((item) => String(item.lane_id) === String(page.lane_id))
      && big(page.end_ns) > big(window.start_ns) && big(page.start_ns) < big(window.end_ns))
      : (detail.collector_metrics || []).some((record) => series.some((item) => item.id === record.series_id)
        && big(record.timestamp_ns) >= big(window.start_ns) && big(record.timestamp_ns) < big(window.end_ns));
    return { window, series, focal };
  }

  function appendCollectorCandidate(candidate, discovery) {
    const { window, series, focal } = candidate;
    const bounds = contextBounds(window);
    const families = [...new Set(series.map((item) => item.metric_name.startsWith("cpu.") ? "CPU" : "GPU"))];
    const label = `${window.label || window.id} · ${window.cohort || "unclassified"}${window.cohort_inferred ? " (inferred)" : ""} · process ${window.process ?? "unknown"}`
      + ` · retained [${bounds.start_ns}, ${bounds.end_ns}) ns`
      + (window.context ? ` · focal [${window.start_ns}, ${window.end_ns}) ns` : "")
      + ` · ${families.join("/")} utilization`
      + ` · ${series.map((item) => item.metric_name + " · " + collectorContext(item)).join("; ")}`
      + (focal ? " · retained-context evidence; focal points are established when loaded"
        : " · retained-context evidence outside the focal interval; use Fit context after opening");
    const row = node("li"), button = node("button", label); button.type = "button";
    button.addEventListener("click", () => {
      if (state.collectorDiscovery !== discovery) return;
      ui.groupSearch.value = "";
      ui.occurrenceSearch.value = "";
      if (isAlternateBoundary(window)) ui.alternateBoundaries.checked = true;
      if (manifest.schema === "ovperf-hot-path-v3" && manifest.catalog) {
        openV3Window(String(window.id)).catch(reportViewerError);
      } else {
        if (isAlternateBoundary(window)) state.groups = buildWindowGroups(manifest.windows, true);
        state.cohort = cohortKey(window);
        renderCohortOptions();
        selectWindow(String(window.id));
      }
    });
    row.append(button); ui.collectorTargets.append(row);
  }

  function collectorDiscoveryText(discovery) {
    if (discovery.failureCount) return `Discovery incomplete · ${discovery.checked} scopes checked · ${discovery.found} retained targets · ${discovery.failureCount} limits or resource failures. ${discovery.failures.join("; ")}. Retry Find collector scopes to search again; native-capture absence cannot be established.`;
    if (discovery.found) return `Discovery complete · ${discovery.checked} scopes checked · ${discovery.found} retained targets. Choose a scope explicitly; temporal containment does not establish workload attribution.`;
    const extraction = manifest.capabilities?.collector_metrics?.count ? "Bundle extraction contains collector evidence without a usable retained utilization target." : "Extraction is absent, unsupported, empty or unknown as described above.";
    return `Discovery complete · ${discovery.checked} scopes checked · no usable collector context is retained in this bundle. ${extraction} This does not establish native-capture absence.`;
  }

  function requireDiscoveryAdmission(discovery) {
    if (discovery.checked >= MAX_HTML_EXPORT_RECORDS || discovery.found >= MAX_RENDERED_SUMMARY_ROWS) throw new Error("Discovery admission limit reached");
  }

  async function discoverCollectorScopes() {
    cancelCollectorDiscovery(true);
    const discovery = { pending: true, canceled: false, checked: 0, found: 0, failureCount: 0, failures: [] };
    state.collectorDiscovery = discovery;
    const windowId = state.windowId;
    const current = () => state.collectorDiscovery === discovery && discovery.pending && state.windowId === windowId && !virtualMode();
    ui.collectorCancel.hidden = false;
    const progress = () => { ui.collectorDiscoveryStatus.textContent = `Discovering retained scopes across cohorts · ${discovery.checked} checked · ${discovery.found} targets${discovery.failureCount ? " · " + discovery.failureCount + " unavailable; coverage incomplete" : ""}…`; };
    const fail = (message) => { ++discovery.failureCount; if (discovery.failures.length < 3) discovery.failures.push(message); };
    progress();
    async function check(window) {
      if (!current()) return;
      try {
        const candidate = await collectorCandidate(window);
        if (!current()) return;
        if (candidate) { ++discovery.found; appendCollectorCandidate(candidate, discovery); }
      } catch (error) {
        if (!current()) return;
        fail(`${window.label || window.id}: ${viewerErrorMessage(error)}`);
      } finally {
        if (String(window.id) !== state.windowId) { indexLoaded.delete(String(window.id)); loaded.delete(String(window.id)); }
      }
      ++discovery.checked; progress();
    }
    async function visitCatalog() {
      const directory = manifest.catalog.windows;
      for (let offset = 0; offset < directory.count && current();) {
        const page = await v3PageAt(directory, "windows", offset);
        if (!current()) return;
        for (const window of page.entries) {
          if (!current()) return;
          requireDiscoveryAdmission(discovery);
          await check(window);
        }
        if (page.next <= offset) throw new Error("Collector catalog made no progress");
        offset = page.next;
      }
    }
    try {
      if (manifest.schema === "ovperf-hot-path-v3" && manifest.catalog) {
        await visitCatalog();
      } else for (const window of manifest.windows || []) {
        if (!current()) return;
        requireDiscoveryAdmission(discovery);
        await check(window);
      }
    } catch (error) {
      if (!current()) return;
      fail(viewerErrorMessage(error));
    }
    if (!current()) return;
    discovery.pending = false;
    ui.collectorCancel.hidden = true;
    ui.collectorDiscoveryStatus.textContent = collectorDiscoveryText(discovery);
  }

  function selectCollectorDefaults(series, defaults) {
    const cpu = ["process", "system", "cgroup"].map((scope) => series.filter((item) => item.metric_name === `cpu.${scope}.utilization_ratio`)).find((items) => items.length) || [];
    cpu.forEach((item) => defaults.add(String(item.id)));
    const devices = new Set(series.map((item) => /^gpu\.(\d+)\./.exec(item.metric_name || "")?.[1]).filter((item) => item !== undefined));
    devices.forEach((device) => {
      const preferred = series.filter((item) => item.metric_name === `gpu.${device}.nvml_utilization_ratio`);
      (preferred.length ? preferred : series.filter((item) => item.metric_name === `gpu.${device}.utilization_ratio`)).forEach((item) => defaults.add(String(item.id)));
    });
  }

  function setupCollector(index, detail) {
    state.collectorSeries = index?.collector_series || detail.collector_series
      || [...new Map((detail.collector_metrics || []).map((record) => [record.series_id, { ...record, id: record.series_id }])).values()];
    const defaults = new Set();
    const groups = new Map();
    state.collectorSeries.forEach((series) => {
      const key = JSON.stringify([series.source_ref, series.global_pid, series.domain]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(series);
    });
    groups.forEach((series) => selectCollectorDefaults(series, defaults));
    const exported = manifest.subset?.collector_series;
    state.collectorSeries.forEach((series) => {
      const id = String(series.id);
      if (!state.collectorChoices.has(id)) state.collectorChoices.set(id, exported ? exported.includes(id) : defaults.has(id));
    });
    ui.collectorChoices.replaceChildren(...state.collectorSeries.map((series) => {
      const label = node("label");
      const input = node("input"); input.type = "checkbox"; input.checked = state.collectorChoices.get(String(series.id));
      input.addEventListener("change", () => {
        state.collectorChoices.set(String(series.id), input.checked);
        ui.collectorDetails.replaceChildren();
        refreshCollectorMetrics();
        renderCollector();
      });
      label.append(input, document.createTextNode(`${series.metric_name || series.label} · ${series.unit || "unknown unit"} · ${collectorContext(series)}`));
      return label;
    }));
    filterCollectorChoices();
  }

  function filterCollectorChoices() {
    const query = ui.collectorSearch.value.trim().toLocaleLowerCase();
    [...ui.collectorChoices.children].forEach((label) => { label.hidden = !label.textContent.toLocaleLowerCase().includes(query); });
  }

  function collectorRatio(series) {
    return series.unit === "ratio" || (series.metric_name || "").endsWith("_ratio");
  }

  function collectorValue(series, value) {
    return `${Number((value * (collectorRatio(series) ? 100 : 1)).toPrecision(6))}${collectorRatio(series) ? "%" : " " + (series.unit || "unknown unit")}`;
  }

  function collectorSampleText(series, sample) {
    return `${sample.timestamp_ns} ns · ${collectorValue(series, sample.value)} · raw ${sample.value} ${series.unit || "unknown unit"} (${series.unit_source || "unit source unknown"})`
      + ` · ${collectorContext(series)} · sample ${sample.source_id} · sampling interval ${sample.sampling_interval_ns ?? series.sampling_interval_ns ?? "unknown"}`
      + ((sample.sampling_interval_ns ?? series.sampling_interval_ns) ? " ns" : "");
  }

  function inspectCollector(series, records, position = 0) {
    const label = node("label", `Sample number (1–${records.length}) `);
    const input = node("input"); input.type = "number"; input.min = "1"; input.max = String(records.length); input.value = String(position + 1);
    const value = node("span");
    const show = () => { const sample = records[Number(input.value) - 1]; value.textContent = sample ? collectorSampleText(series, sample) : "Choose a recorded sample number."; };
    input.addEventListener("input", show);
    label.append(input); ui.collectorDetails.replaceChildren(label, document.createTextNode(" · "), value); show();
  }

  function collectorPoints(records, width) {
    const buckets = new Map();
    const span = state.viewEnd - state.viewStart;
    records.forEach((record, index) => {
      const bucket = Number((big(record.timestamp_ns) - state.viewStart) * BigInt(Math.max(1, Math.floor(width))) / (span || 1n));
      const existing = buckets.get(bucket);
      if (existing) {
        existing[1] = index;
        if (record.value < records[existing[2]].value) existing[2] = index;
        if (record.value > records[existing[3]].value) existing[3] = index;
      } else { buckets.set(bucket, [index, index, index, index]); }
    });
    return [...new Set([...buckets.values()].flat())].sort((a, b) => a - b).map((index) => records[index]);
  }

  function collectorPlot(series, records, metrics, interactive = false, notice = "") {
    const points = collectorPoints(records, metrics.plotWidth);
    let low = collectorRatio(series) ? 0 : Infinity;
    let high = collectorRatio(series) ? 1 : -Infinity;
    records.forEach((record) => { low = Math.min(low, record.value); high = Math.max(high, record.value); });
    if (!Number.isFinite(low)) low = 0;
    if (!Number.isFinite(high) || high === low) high = low + 1;
    const svg = svgNode("svg", { width: metrics.width, height: 44, viewBox: `0 0 ${metrics.width} 44`, role: "img", "aria-label": `${series.metric_name || series.label}; ${points.length}/${records.length} points` });
    svg.append(svgNode("text", { x: 6, y: 12, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 9 }, collectorValue(series, high)),
      svgNode("text", { x: 6, y: 31, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 9 }, collectorValue(series, low)),
      svgNode("line", { x1: metrics.plotLeft, x2: metrics.plotLeft + metrics.plotWidth, y1: 30, y2: 30, stroke: (presentationColors["plot-border"] || "#2b3644") }));
    if (collectorRatio(series)) [0, 1].filter((value) => value > low && value < high).forEach((value) => {
      const y = 30 - (value - low) / (high - low) * 24;
      svg.append(svgNode("line", { x1: metrics.plotLeft, x2: metrics.plotLeft + metrics.plotWidth, y1: y, y2: y, stroke: presentationColors["plot-border"] || "#536577", "stroke-dasharray": "3 3" }),
        svgNode("text", { x: metrics.plotLeft - 5, y: y + 4, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 10, "text-anchor": "end" }, collectorValue(series, value)));
    });
    if (state.rangeStart !== null && state.rangeEnd !== null && state.rangeEnd > state.viewStart && state.rangeStart < state.viewEnd) {
      const x = canvasXForTime(clamp(state.rangeStart, state.viewStart, state.viewEnd), metrics);
      svg.append(svgNode("rect", { class: "collector-selection", x, y: 4, width: canvasXForTime(clamp(state.rangeEnd, state.viewStart, state.viewEnd), metrics) - x, height: 29, fill: "#76b900", opacity: .15 }));
    }
    if (points.length > 1) svg.append(svgNode("polyline", { class: "collector-line", fill: "none", stroke: "#b9ef5f", "stroke-width": 1.5,
      points: points.map((record) => `${canvasXForTime(record.timestamp_ns, metrics)},${30 - (record.value - low) / (high - low) * 24}`).join(" ") }));
    points.forEach((record) => {
      const point = svgNode("circle", { cx: canvasXForTime(record.timestamp_ns, metrics), cy: 30 - (record.value - low) / (high - low) * 24, r: 1.75, fill: "#b9ef5f", "data-timestamp-ns": record.timestamp_ns });
      point.append(svgNode("title", {}, collectorSampleText(series, record)));
      if (interactive) point.addEventListener("click", () => inspectCollector(series, records, records.indexOf(record)));
      svg.append(point);
    });
    svg.append(svgNode("text", { x: metrics.plotLeft, y: 42, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 9 },
      notice || (records.length ? `${points.length}/${records.length} points · first/last/min/max per pixel; lines connect samples` : "No samples in this interval")));
    return svg;
  }

  function collectorRecords(series) {
    return (state.detailIndex ? state.collectorData.records : state.detail.collector_metrics || []).filter((record) => record.series_id === series.id && inView(record.timestamp_ns))
      .sort((a, b) => compareBig(big(a.timestamp_ns), big(b.timestamp_ns)));
  }

  function collectorScopeToken() {
    return JSON.stringify([state.windowId, String(state.viewStart), String(state.viewEnd), collectorSelection()]);
  }

  function collectorNotice() {
    if (!state.detailIndex) return "";
    if (state.collectorData.error) return `Failed to load metrics: ${state.collectorData.error}`;
    return state.collectorData.pending || state.collectorData.token !== collectorScopeToken()
      ? "Loading complete metric samples… Showing cached observations." : "";
  }

  async function refreshCollectorMetrics() {
    if (!state.detailIndex || !state.detail || virtualMode()) return;
    const token = collectorScopeToken(), windowId = state.windowId;
    if (state.collectorData.token === token && !state.collectorData.error) return;
    const load = { ...state.collectorData, token, pending: true, error: "", retry: false };
    state.collectorData = load;
    const current = () => state.collectorData === load && token === collectorScopeToken() && !virtualMode();
    const descriptors = state.detailIndex.pages.filter((page) => collectorPage(page) && selectedCollectorPage(page)
      && big(page.end_ns) > state.viewStart && big(page.start_ns) < state.viewEnd);
    const count = descriptors.reduce((sum, page) => sum + page.record_count, 0);
    if (count > MAX_HTML_EXPORT_RECORDS) {
      load.pending = false;
      load.error = `Selected metrics require ${count.toLocaleString()} records; narrow time or metric selection below ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} records`;
      renderCollector(); return;
    }
    renderCollector();
    const pages = [];
    try {
      for (let offset = 0; offset < descriptors.length; offset += 4) {
        pages.push(...await Promise.all(descriptors.slice(offset, offset + 4).map((page) => loadDetailPage(page, windowId))));
        if (!current()) return;
      }
      load.records = uniqueRecords(pages.flatMap((page) => page.collector_metrics || []), "collector_metric");
    } catch (error) {
      if (!current()) return;
      load.error = viewerErrorMessage(error);
      load.retry = true;
    }
    if (!current()) return;
    load.pending = false;
    renderCollector();
  }

  function renderCollector() {
    if (!ui.collector || !state.detail || virtualMode()) return;
    const selected = new Set(collectorSelection());
    const metrics = timelineMetrics();
    const notice = collectorNotice();
    ui.collectorStatus.textContent = collectorAvailabilityText();
    const empty = !state.collectorSeries.some(collectorUtilization)
      || !state.collectorSeries.filter((series) => selected.has(String(series.id))).some((series) => collectorRecords(series).length);
    ui.collectorFind.hidden = Boolean(manifest.subset) || !empty;
    ui.collectorFit.hidden = !empty || Boolean(notice) || !collectorHasPointsOutsideView();
    ui.collectorRetry.hidden = !state.collectorData.retry;
    ui.collectorGraphs.replaceChildren(...state.collectorSeries.filter((series) => selected.has(String(series.id))).map((series) => {
      const row = node("div", "", "collector-row"); row.dataset.seriesId = series.id;
      const label = node("p", `${series.metric_name || series.label} · ${collectorContext(series)}`);
      label.title = label.textContent; row.append(label);
      const records = collectorRecords(series);
      row.append(collectorPlot(series, records, metrics, true, notice));
      const button = node("button", "Sample details"); button.type = "button"; button.disabled = !records.length;
      button.addEventListener("click", () => inspectCollector(series, records)); row.append(button);
      return row;
    }));
  }

  function analysisScopeToken(windowId = state.windowId, thread = state.thread, start = state.viewStart, end = state.viewEnd) {
    return JSON.stringify([windowId, thread, String(start), String(end)]);
  }

  function currentAnalysisScope() {
    if (!state.detail) return null;
    if (!state.detailIndex) return {
      token: analysisScopeToken(),
      start: state.viewStart,
      end: state.viewEnd,
      thread: state.thread,
      events: state.detail.events || [],
      samples: state.detail.samples || [],
      bands: state.detail.support_bands || [],
      cudaApi: (state.detail.cuda_api || []).filter((record) => !state.thread || String(record.global_tid) === state.thread),
      gpuActivities: state.detail.gpu_activities || [],
      gpuMetrics: state.detail.gpu_metrics || [],
      gpuMemory: state.detail.gpu_memory || [],
    };
    return state.analysis?.token === analysisScopeToken() ? state.analysis : null;
  }

  function gpuEvidencePage(page) {
    return page.record_kind?.startsWith("gpu_") || page.record_kind === "cuda_api";
  }

  function currentGpuScope() {
    if (!state.detail) return null;
    if (!state.detailIndex) return currentAnalysisScope();
    const load = state.gpuEvidence;
    return load.token === analysisScopeToken() && !load.pending && !load.error ? load.analysis : null;
  }

  function timelineGpuActivities() {
    return currentGpuScope()?.gpuActivities || state.detail?.gpu_activities || [];
  }

  async function refreshGpuEvidence(force = false) {
    if (manifest?.schema !== "ovperf-hot-path-v3" || !state.detailIndex || !state.detail || virtualMode()) return;
    const token = analysisScopeToken(), windowId = state.windowId;
    if (!force && state.gpuEvidence.token === token && !state.gpuEvidence.error) return;
    const index = state.detailIndex, thread = state.thread, start = state.viewStart, end = state.viewEnd;
    const load = { token, pending: true, error: "", analysis: null };
    state.gpuEvidence = load;
    const current = () => state.gpuEvidence === load && state.detailIndex === index
      && token === analysisScopeToken() && Boolean(state.detail) && !virtualMode();
    const laneIds = inspectorLaneIds();
    const descriptors = index.pages.filter((page) => gpuEvidencePage(page)
      && (page.record_kind !== "cuda_api" || laneIds.has(String(page.lane_id)))
      && big(page.end_ns) > start && big(page.start_ns) < end);
    const count = descriptors.reduce((sum, page) => sum + Number(page.logical_record_count ?? page.record_count ?? 0), 0);
    const bytes = descriptors.reduce((sum, page) => sum + Number(page.decoded_size_bytes ?? page.size_bytes ?? 0), 0);
    // CPU admission still accounts for these same pages. This is independent
    // completion of a bounded evidence subset, not an additional cache budget.
    if (count > MAX_HTML_EXPORT_RECORDS || bytes > DETAIL_PAGE_CACHE_BYTES) {
      load.pending = false;
      load.error = count > MAX_HTML_EXPORT_RECORDS
        ? `Complete GPU evidence requires ${count.toLocaleString()} indexed records; narrow time or thread scope below ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} records`
        : `Complete GPU evidence requires ${Math.ceil(bytes / 1024 ** 2).toLocaleString()} MiB of detail; narrow time or thread scope below ${DETAIL_PAGE_CACHE_BYTES / 1024 ** 2} MiB`;
      renderGpu(); return;
    }
    renderGpu();
    const pages = [];
    try {
      for (let offset = 0; offset < descriptors.length; offset += 4) {
        pages.push(...await Promise.all(descriptors.slice(offset, offset + 4)
          .map((page) => loadDetailPage(page, windowId, null, false))));
        if (!current()) return;
      }
      const interval = (record) => big(record.end_ns) > start && big(record.start_ns) < end;
      const instant = (record) => big(record.timestamp_ns) >= start && big(record.timestamp_ns) < end;
      load.analysis = { token, start, end, thread,
        gpuActivities: uniqueRecords(pages.flatMap((page) => page.gpu_activities || []).filter(interval), "gpu_activity"),
        gpuMetrics: uniqueRecords(pages.flatMap((page) => page.gpu_metrics || []).filter(instant), "gpu_metric"),
        gpuMemory: uniqueRecords(pages.flatMap((page) => page.gpu_memory || []).filter(instant), "gpu_memory"),
        cudaApi: uniqueRecords(pages.flatMap((page) => page.cuda_api || [])
          .filter((record) => interval(record) && (!thread || String(record.global_tid) === thread)), "cuda_api"),
      };
    } catch (error) {
      if (!current()) return;
      load.error = viewerErrorMessage(error);
    }
    if (!current()) return;
    load.pending = false;
    refreshDetailRecords();
    renderLoadedTimeline();
    renderGpu();
  }

  function labelPreviousAnalysis(status) {
    if (!state.analysis) return;
    [ui.filterCounts, ui.functionDenominator, ui.moduleDenominator].forEach((element) => {
      const complete = element.dataset.completeAnalysisText || element.textContent;
      element.dataset.completeAnalysisText = complete;
      const label = `${complete} · previous [${state.analysis.start}, ${state.analysis.end}) ns; ${status}`;
      if (element.textContent !== label) element.textContent = label;
    });
  }




  async function refreshViewportAnalysis(request) {
    if (!state.detailIndex || !state.detail || request !== state.analysisRequest) return;
    const windowId = state.windowId;
    const thread = state.thread;
    const viewStart = state.viewStart;
    const viewEnd = state.viewEnd;
    const token = analysisScopeToken(windowId, thread, viewStart, viewEnd);
    const laneIds = inspectorLaneIds();
    const descriptors = state.detailIndex.pages.filter((page) => !collectorPage(page) && (page.record_kind?.startsWith("gpu_") || laneIds.has(String(page.lane_id)))
      && big(page.end_ns) > viewStart && big(page.start_ns) < viewEnd);
    const recordCount = descriptors.reduce((sum, page) => sum + Number(page.logical_record_count ?? page.record_count ?? 0), 0);
    state.analysisError = "";
    ui.timelineRetry.hidden = true;
    const decodedBytes = descriptors.reduce((sum, page) => sum + Number(page.decoded_size_bytes ?? page.size_bytes ?? 0), 0);
    if (!admitViewportAnalysis(recordCount, decodedBytes)) return;
    let reservation;
    try {
    const pages = [];
    const cpuDescriptors = descriptors.filter((page) => !gpuEvidencePage(page));
    try {
      prepareCompactAnalysis();
      reservation = reserveCompactPages(cpuDescriptors);
      for (let offset = 0; offset < cpuDescriptors.length; offset += 4) {
        const previous = state.analysis
          ? ` Previous complete statistics remain for [${state.analysis.start}, ${state.analysis.end}) ns.`
          : " No partial denominator is shown.";
        setTimelineCoverage(`Updating complete viewport statistics · ${Math.min(offset, cpuDescriptors.length)}/${cpuDescriptors.length} CPU pages validated…${previous}`);
        pages.push(...await loadReservedPages(cpuDescriptors.slice(offset, offset + 4), windowId, reservation));
        if (request !== state.analysisRequest || state.windowId !== windowId || state.thread !== thread
          || state.viewStart !== viewStart || state.viewEnd !== viewEnd) return;
      }
      const phases = await phaseRowsForEvents(state.detailIndex, pages.flatMap((page) => page.events || []),
        () => request === state.analysisRequest && state.windowId === windowId && state.thread === thread
          && state.viewStart === viewStart && state.viewEnd === viewEnd);
      if (request !== state.analysisRequest || state.windowId !== windowId || state.thread !== thread
        || state.viewStart !== viewStart || state.viewEnd !== viewEnd) return;
      if (state.detail.phase_budget) state.detail.phase_budget.phases = phases;
    } catch (error) {
      if (request !== state.analysisRequest) return;
      state.analysisError = viewerErrorMessage(error);
      reportViewportAnalysisFailure();
      return;
    }
    if (request !== state.analysisRequest) return;
    try {
    state.analysis = buildViewportAnalysis(pages, reservation, request, thread, viewStart, viewEnd, token);
    } catch (error) {
      state.analysisError = String(error.message || error);
      setTimelineCoverage(state.analysisError);
      ui.timelineRetry.hidden = false;
      return;
    }
    state.analysisError = "";
    ui.timelineRetry.hidden = true;
    renderAll();
    setTimelineCoverage(`Complete viewport statistics ready · ${cpuDescriptors.length} CPU pages validated across ${thread ? "thread " + thread : "all analytical lanes"}.`);
    } finally { releaseCompactPages(reservation); }
  }

  function admitViewportAnalysis(recordCount, decodedBytes) {
    if (recordCount > MAX_HTML_EXPORT_RECORDS || decodedBytes > DETAIL_PAGE_CACHE_BYTES) {
      state.analysisError = recordCount > MAX_HTML_EXPORT_RECORDS ? `Complete viewport statistics require ${recordCount.toLocaleString()} indexed records; narrow time or analytical thread scope below ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} records`
        : `Complete viewport statistics require ${Math.ceil(decodedBytes / 1024 ** 2).toLocaleString()} MiB of detail; narrow time or analytical thread scope below ${DETAIL_PAGE_CACHE_BYTES / 1024 ** 2} MiB`;
      setTimelineCoverage(`${state.analysisError}. ${state.analysis
        ? "Previous complete statistics remain unchanged." : "No complete statistics are currently available."}`);
      if (state.analysis) labelPreviousAnalysis("update requires a narrower scope");
      if (!state.analysis) renderPendingAnalysis();
      renderCollector();
      ui.timelineRetry.hidden = false;
      return false;
    }
    return true;
  }

  function reportViewportAnalysisFailure() {
    setTimelineCoverage(`Complete viewport statistics failed: ${state.analysisError}. ${state.analysis
      ? "Previous complete statistics remain unchanged." : "No complete statistics are currently available."}`);
    if (state.analysis) labelPreviousAnalysis("update failed");
    if (!state.analysis) renderPendingAnalysis();
    renderCollector();
    ui.timelineRetry.hidden = false;
  }

  function buildViewportAnalysis(pages, reservation, request, thread, viewStart, viewEnd, token) {
    const matchesThread = (record) => !thread || eventLane(record) === thread;
    const budget = projectionBudget(pages, reservation);
    budget.current = () => request === state.analysisRequest;
    return {
      token,
      start: viewStart,
      end: viewEnd,
      thread,
      events: uniqueRecords(pages.flatMap((page) => page.events || [])
        .filter((event) => big(event.end_ns) > viewStart && big(event.start_ns) < viewEnd && matchesThread(event)), "event"),
      samples: uniqueRecords(collectPageRecords(pages, "samples", budget, viewStart, viewEnd, matchesThread), "sample"),
      bands: pages.some(page => page.compact) ? new SupportRows(pages, viewStart, viewEnd, matchesThread)
        : uniqueRecords(collectPageRecords(pages, "support_bands", budget, viewStart, viewEnd, matchesThread), "support"),
    };
  }

  function prepareCompactAnalysis() {
    if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
      state.analysis = null;
      renderPendingAnalysis();
    }
  }

  function scheduleAnalysisRefresh(request, refresh, delay) {
    let completion;
    const start = () => {
      if (completion) return completion;
      if (request !== state.analysisRequest) return Promise.resolve();
      clearTimeout(state.analysisTimer);
      state.analysisTimer = 0;
      completion = refresh();
      return completion;
    };
    state.analysisRefresh = { request, start };
    state.analysisTimer = setTimeout(start, delay);
  }

  function scheduleViewportAnalysis(delay = 150) {
    const collector = refreshCollectorMetrics();
    const gpu = refreshGpuEvidence();
    clearTimeout(state.analysisTimer);
    const request = ++state.analysisRequest;
    if (!state.detailIndex) return request;
    state.analysisError = "";
    scheduleAnalysisRefresh(request, () => Promise.all([
      refreshViewportAnalysis(request), collector, gpu,
    ]), delay);
    return request;
  }

  function scheduleIndexedSearch(delay = 150) {
    clearTimeout(state.searchTimer);
    const request = ++state.searchRequest;
    ++state.inspectorRequest;
    clearCoverageError("search");
    clearCoverageError("inspector");
    ui.timelineRetry.hidden = !state.analysisError && !state.coverageError;
    state.searchMatches = { events: [], samples: [], bands: [] };
    state.searchReadyQuery = "";
    state.inspectorPage = 0;
    if (!state.query || !state.detailIndex) {
      if (state.detailIndex) setTimelineCoverage("Search cleared · indexed evidence remains available.");
      if (state.detailIndex) return loadInspectorPage(0);
      return;
    }
    setTimelineCoverage("Search scope changed · waiting for input to settle…");
    if (delay === 0) {
      state.searchTimer = 0;
      return loadIndexedSearch(state.query, request);
    }
    state.searchTimer = setTimeout(() => loadIndexedSearch(state.query, request), delay);
  }

  async function loadIndexedSearch(query, request) {
    if (!state.detailIndex || !query || request !== state.searchRequest) return;
    const windowId = state.windowId;
    const viewStart = state.viewStart;
    const viewEnd = state.viewEnd;
    const laneIds = inspectorLaneIds();
    const descriptors = state.detailIndex.pages.filter((page) => laneIds.has(String(page.lane_id))
      && big(page.end_ns) > viewStart && big(page.start_ns) < viewEnd);
    const recordCount = descriptors.reduce((sum, page) => sum + Number(page.logical_record_count ?? page.record_count ?? 0), 0);
    if (recordCount > MAX_HTML_EXPORT_RECORDS) {
      setTimelineCoverage(`Search scope contains ${recordCount.toLocaleString()} indexed records; narrow time or analytical thread scope below ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} records.`);
      ui.timelineRetry.hidden = false;
      return;
    }
    const matches = { events: [], samples: [], bands: [] };
    let reservation;
    let budget;
    try {
      reservation = reserveCompactPages(descriptors);
      budget = projectionBudget([], reservation);
      budget.current = () => request === state.searchRequest;
      for (let offset = 0; offset < descriptors.length; offset += 4) {
        setTimelineCoverage(`Searching complete indexed scope · ${Math.min(offset, descriptors.length)}/${descriptors.length} pages validated…`);
        const pages = await loadReservedPages(descriptors.slice(offset, offset + 4), windowId, reservation);
        if (request !== state.searchRequest || state.windowId !== windowId || state.query !== query
          || state.viewStart !== viewStart || state.viewEnd !== viewEnd) return;


        pages.forEach((page) => {
          matches.events.push(...(page.events || []).filter((event) => big(event.end_ns) > viewStart && big(event.start_ns) < viewEnd && eventQueryMatches(event, query)));
          for (const row of collectPageRecords([page], "samples", budget, viewStart, viewEnd, row => sampleQueryMatches(row, query))) matches.samples.push(row);
          for (const row of collectPageRecords([page], "support_bands", budget, viewStart, viewEnd, row => supportBandQueryMatches(row, query))) matches.bands.push(row);
        });

      }
    } catch (error) {
      if (request !== state.searchRequest) return;
      const reason = viewerErrorMessage(error);
      if (state.coverageErrorSource !== "page") {
        state.coverageError = reason;
        state.coverageErrorSource = "search";
      }
      setTimelineCoverage(`Indexed search failed: ${reason}. Valid loaded evidence remains available.`);
      ui.timelineRetry.hidden = false;
      return;
    } finally { releaseCompactPages(reservation); }
    if (request !== state.searchRequest) return;
    clearCoverageError("search");
    clearCoverageError("inspector");
    if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
      projectionSizes.set(matches.samples, matches.samples.reduce((sum,row)=>sum+canonicalBytes(row)*4+128,0));
      projectionSizes.set(matches.bands, matches.bands.reduce((sum,row)=>sum+canonicalBytes(row)*4+128,0));
    }
    state.searchMatches = {
      events: uniqueRecords(matches.events, "event"),
      samples: uniqueRecords(matches.samples, "sample"),
      bands: uniqueRecords(matches.bands, "support"),
    };
    state.searchReadyQuery = query;
    state.inspectorRows = null;
    state.inspectorToken = "";
    ui.timelineRetry.hidden = true;
    renderAll();
    const count = state.searchMatches.events.length + state.searchMatches.samples.length + state.searchMatches.bands.length;
    setTimelineCoverage(`Search complete across ${descriptors.length} indexed pages · ${count} matching evidence records; statistical denominators unchanged.`);
  }

  function zoneStatistics(values) {
    const sorted = values.filter((value) => value !== null).slice().sort(compareBig);
    if (!sorted.length) return null;
    const n = sorted.length;
    return {
      medianTwice: sorted[Math.floor((n - 1) / 2)] + sorted[Math.floor(n / 2)],
      p95: sorted[Math.ceil(n * 95 / 100) - 1],
      p99: sorted[Math.ceil(n * 99 / 100) - 1],
      sum: sorted.reduce((sum, value) => sum + value, 0n),
      observed: n,
    };
  }

  function gpuRankings(activities, start, end, device, lane) {
    const rows = new Map();
    activities.forEach((record) => {
      if ((device && String(record.device_id) !== device) || (lane && String(record.lane_id) !== lane)) return;
      const left = clamp(big(record.start_ns), start, end);
      const right = clamp(big(record.end_ns), start, end);
      if (right <= left) return;
      const key = JSON.stringify([record.api, record.activity_kind, record.device_id,
        record.process, record.context_id, record.lane_id, record.label,
        record.activity_kind === "cuda_graph" ? record.graph_id : null,
        record.activity_kind === "cuda_graph" ? record.graph_exec_id : null]);
      const row = rows.get(key) || { key, label: record.label || record.activity_kind,
        deviceId: String(record.device_id ?? "unknown"), laneId: String(record.lane_id),
        count: 0, sumNs: 0n, longestNs: 0n, record, records: [] };
      const duration = right - left;
      row.count += 1;
      row.sumNs += duration;
      row.records.push(record);
      if (duration > row.longestNs) { row.longestNs = duration; row.record = record; }
      rows.set(key, row);
    });
    return [...rows.values()].sort((a, b) => compareBig(b.sumNs, a.sumNs) || a.label.localeCompare(b.label));
  }

  function ensureGpuUI() {
    if (manifest?.schema !== "ovperf-hot-path-v3" || ui.gpuPanel) return;
    const panel = node("section", null, "secondary-detail");
    panel.id = "gpu-evidence";
    panel.append(node("h3", "Recorded GPU evidence"), node("p", "Device execution is recorded activity; overlapping durations are not utilization or a causal critical path.", "scope-note"));
    const controls = node("div", null, "controls");
    const deviceLabel = node("label", "Device");
    const device = node("select"); device.id = "gpu-device";
    deviceLabel.append(device);
    const laneLabel = node("label", "Stream or queue");
    const lane = node("select"); lane.id = "gpu-lane";
    laneLabel.append(lane);
    controls.append(deviceLabel, laneLabel);
    const status = node("p", "Waiting for complete scoped GPU evidence.", "scope-note");
    status.id = "gpu-scope-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    const retry = node("button", "Retry GPU evidence"); retry.type = "button"; retry.id = "gpu-retry"; retry.hidden = true;
    retry.addEventListener("click", () => refreshGpuEvidence(true));
    const timeline = node("div"); timeline.id = "gpu-activity-timeline";
    const ranking = node("div", null, "table-wrap"); ranking.id = "gpu-rankings";
    const metrics = node("div"); metrics.id = "gpu-metrics";
    const memory = node("div"); memory.id = "gpu-memory";
    const hostCalls = node("div"); hostCalls.id = "cuda-host-calls";
    const selection = node("dl", null, "details"); selection.id = "gpu-selection";
    const caller = node("div"); caller.id = "gpu-caller-context";
    panel.append(controls, status, retry, timeline, ranking, node("h3", "Recorded metric samples"), metrics,
      node("h3", "Memory changes"), memory, node("h3", "CUDA host API calls"), hostCalls,
      node("h3", "Selected GPU source record"), selection,
      node("h3", "Host launch and nearby sampled stacks"), caller);
    byId("recorded-detail").append(panel);
    ui.gpuPanel = { panel, device, lane, status, retry, timeline, ranking, metrics, memory, hostCalls, selection, caller };
    device.addEventListener("change", () => { state.gpuDevice = device.value; state.gpuLane = ""; renderGpu(); scheduleTimelinePaint(); });
    lane.addEventListener("change", () => { state.gpuLane = lane.value; renderGpu(); scheduleTimelinePaint(); });
  }

  function selectGpu(record) {
    state.gpuId = String(record.id);
    state.gpuSnapshot = { ...record, window_id: state.windowId };
    state.gpuCaller = { windowId: state.windowId, id: state.gpuId, status: "Loading nearby host-thread samples…", samples: [] };
    renderGpu();
    loadGpuCaller(record, state.gpuCaller);
  }

  function focusGpuHost(thread, start, end) {
    if (!state.detail || thread === null || thread === undefined) return;
    const left = maxBig(start, big(state.detail.start_ns));
    const right = minBig(end, big(state.detail.end_ns));
    if (left >= right) {
      setStatus("Recorded host API span is outside this retained window; no host interval can be opened.", true);
      return;
    }
    const identity = String(thread);
    const visualLane = state.lanes.some((lane) => lane.kind === "thread" && String(lane.global_tid ?? lane.id) === identity);
    if (![...ui.threadSelect.options].some((option) => option.value === identity)) {
      const option = node("option", `Recorded host thread ${identity}`); option.value = identity;
      ui.threadSelect.append(option);
    }
    state.focusedThread = identity;
    ui.threadSelect.value = identity;
    ui.threadSelect.dispatchEvent(new Event("change"));
    ui.timelineScroll.scrollTop = 0;
    layoutLanes();
    setViewport({ start: left, end: right });
    if (!visualLane) setStatus("Recorded host thread selected; no visual CPU/sample lane was retained for it.", true);
  }

  function gpuCallerRange(host) {
    const radius = 5_000_000n;
    const start = big(host.start_ns), end = big(host.end_ns);
    const left = maxBig(start - radius, big(state.detail.start_ns));
    const right = minBig(end + radius, big(state.detail.end_ns));
    if (left >= right) throw new Error("Host API and its 5 ms neighborhood are outside the retained window.");
    return { start, end, left, right };
  }

  function nearestGpuCallerSamples(pages, host, range, reservation) {
    const { start, end, left, right } = range;
    const candidates = uniqueRecords(collectPageRecords(pages, "samples", projectionBudget(pages, reservation), left, right), "sample")
      .filter((sample) => String(sample.global_tid) === String(host.global_tid)
        && ["periodic-cpu", "periodic-python"].includes(sample.kind)
        && big(sample.timestamp_ns) >= left && big(sample.timestamp_ns) < right);
    const distance = (sample) => {
      const time = big(sample.timestamp_ns);
      if (time < start) return start - time;
      if (time >= end) return time - end;
      return 0n;
    };
    candidates.sort((a, b) => compareBig(distance(a), distance(b))
      || compareBig(big(a.timestamp_ns), big(b.timestamp_ns)) || String(a.id).localeCompare(String(b.id)));
    if (reservation) reservation.rows = [];
    const samples = ["periodic-cpu", "periodic-python"].map((kind) => candidates.find((sample) => sample.kind === kind)).filter(Boolean);
    if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) projectionSizes.set(samples,
      samples.reduce((sum, row) => sum + canonicalBytes(row) * 4 + 128, 0));
    return samples;
  }

  function gpuCallerInitialPages() {
    return state.detailIndex ? [] : [{ samples: state.detail.samples || [] }];
  }

  async function loadGpuCallerPages(descriptors, context, current, reservation) {
    const pages = gpuCallerInitialPages();
    for (const descriptor of descriptors) {
      if (!current()) return null;
      pages.push(await loadDetailPage(descriptor, context.windowId, null, false, reservation));
    }
    if (!current()) return null;
    return pages;
  }

  async function loadGpuCaller(record, context) {
    const host = record.association?.state === "matched" ? record.association.host : null;
    const request = state.request;
    const current = () => state.request === request && state.gpuCaller === context && state.windowId === context.windowId
      && state.gpuId === context.id;
    let reservation;
    try {
      if (host?.global_tid === null || host?.global_tid === undefined) {
        context.status = "No unambiguous recorded host association; no sampled caller is inferred.";
      } else if (state.detail) {
        // This is auxiliary context, independent of the GPU viewport/statistics scope.
        const range = gpuCallerRange(host);
        const { left, right } = range;
        context.start = left; context.end = right;
        const descriptors = (state.detailIndex?.pages || []).filter((page) => page.record_kind === "samples"
          && String(page.lane_id) === String(host.global_tid)
          && big(page.end_ns) >= left && big(page.start_ns) < right)
          .sort((a, b) => compareBig(big(a.start_ns), big(b.start_ns)) || String(a.id).localeCompare(String(b.id)));
        const bytes = descriptors.reduce((sum, page) => sum + Number(page.decoded_size_bytes ?? page.size_bytes), 0);
        if (descriptors.length > 8 || !Number.isFinite(bytes) || bytes > 16 * 1024 * 1024) {
          context.status = "Nearby sample lookup exceeds the 8-page / 16 MiB decoded limit; no partial nearest stack is shown.";
        } else {
          reservation = reserveCompactPages(descriptors);
          const pages = await loadGpuCallerPages(descriptors, context, current, reservation);
          if (!pages || !current()) return;
          context.samples = nearestGpuCallerSamples(pages, host, range, reservation);
          context.status = `Retained host-thread samples searched in [${left}, ${right}) ns (up to 5 ms around the API). `
            + (context.samples.length ? "Nearest observation per sample kind; these are not API backtraces or proven launch callers."
              : "No nearby periodic samples retained; no call stack is inferred.");
        }
      } else {
        context.status = "Host-thread sample index unavailable in this retained window.";
      }
    } catch (error) {
      context.samples = [];
      context.status = `Nearby samples unavailable: ${viewerErrorMessage(error)}`;
    } finally { releaseCompactPages(reservation); }
    if (current()) renderGpuCaller();
  }

  function renderGpuCaller() {
    if (!ui.gpuPanel) return;
    const panel = ui.gpuPanel.caller;
    panel.replaceChildren();
    const context = state.gpuCaller;
    if (!state.gpuId || context?.id !== state.gpuId || context.windowId !== state.windowId) {
      panel.append(node("p", "Select a GPU activity to inspect recorded host context."));
      return;
    }
    panel.append(node("p", context.status, "scope-note"));
    for (const sample of context.samples) {
      const host = state.gpuSnapshot?.association?.host;
      const delta = big(sample.timestamp_ns) - big(host.start_ns);
      panel.append(node("p", `${sample.kind === "periodic-python" ? "Python" : "Native CPU"} sample ${sample.source_id || sample.id} · thread ${sample.global_tid} · ${sample.timestamp_ns} ns · ${delta >= 0n ? "+" : ""}${delta} ns from host API start`));
      const frames = node("ol", null, "full-stack");
      if (!sample.frames?.length) frames.append(node("li", sample.stack_diagnostic || "No frames recorded."));
      (sample.frames || []).forEach((frame) => {
        const item = node("li");
        item.append(node("strong", frameLabel(frame)), node("span", frameSourceLocation(frame) || frame.module || ""));
        frames.append(item);
      });
      panel.append(frames);
      const inspect = node("button", "Inspect sampled stack on host thread"); inspect.type = "button";
      inspect.addEventListener("click", () => {
        focusGpuHost(sample.global_tid, context.start, context.end);
        selectSample(String(sample.id), true, sample);
      });
      panel.append(inspect);
    }
  }

  function gpuMetricPoint(record, yBase, minimum, maximum) {
    const x = Number((big(record.timestamp_ns) - state.viewStart) * 1000n / (state.viewEnd - state.viewStart || 1n));
    const value = Number(record.value);
    const y = Number.isFinite(value) && maximum > minimum ? yBase + 95 - (value - minimum) / (maximum - minimum) * 65 : yBase + 60;
    const point = svgNode("circle", { cx: x, cy: y, r: 4, fill: "#e1ad3d", tabindex: 0, role: "button", "aria-label": `${record.label}: ${record.value} ${record.unit} at ${record.timestamp_ns} ns` });
    point.append(svgNode("title", {}, `${record.label}: ${record.value} ${record.unit}; ${record.ownership}; timestamp ${record.timestamp_ns} ns; interval ${record.sampling_interval_ns ?? "unknown"} ns; observed spacing ${record.observed_spacing_ns ?? "unknown"} ns`));
    point.addEventListener("click", () => selectGpu(record));
    point.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectGpu(record); } });
    return point;
  }

  function renderGpuTimeline(timeline, activities, activityQuery, analysis) {
    timeline.replaceChildren();
    const matchingActivities = activityQuery ? activities.filter((record) =>
      `${record.label || ""} ${record.activity_kind || ""} ${record.api || ""} ${record.device_id ?? ""} ${record.lane_id ?? ""} ${record.source_id ?? ""}`
        .toLowerCase().includes(activityQuery)) : activities;
    const activityScope = JSON.stringify([analysis.token, state.gpuDevice, state.gpuLane, activityQuery]);
    if (activityScope !== state.gpuActivityScope) { state.gpuActivityScope = activityScope; state.gpuActivityPage = 0; }
    const pageCount = Math.max(1, Math.ceil(matchingActivities.length / 1000));
    state.gpuActivityPage = Math.min(state.gpuActivityPage, pageCount - 1);
    const first = state.gpuActivityPage * 1000;
    const visibleActivities = matchingActivities.slice(first, first + 1000);
    const svg = svgNode("svg", { viewBox: `0 0 1000 ${Math.max(50, visibleActivities.length * 22 + 30)}`, role: "img", "aria-label": "Recorded GPU activities in the selected time range" });
    visibleActivities.forEach((record, index) => {
      const left = clamp(big(record.start_ns), state.viewStart, state.viewEnd);
      const right = clamp(big(record.end_ns), state.viewStart, state.viewEnd);
      const x = Number((left - state.viewStart) * 1000n / (state.viewEnd - state.viewStart || 1n));
      const width = Math.max(1, Number((right - left) * 1000n / (state.viewEnd - state.viewStart || 1n)));
      const bar = svgNode("rect", { x, y: index * 22 + 5, width, height: 16, fill: record.api === "vulkan" ? "#7ab8ed" : "#b9ef5f", tabindex: 0, role: "button", "aria-label": `${record.label || record.activity_kind}, device ${record.device_id}, ${durationText(right - left)}` });
      bar.addEventListener("click", () => selectGpu(record));
      bar.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectGpu(record); } });
      svg.append(bar);
    });
    timeline.append(svg);
    timeline.append(node("p", `${matchingActivities.length ? (first + 1) + "–" + (first + visibleActivities.length) : "0"}/${matchingActivities.length} matching activity bars shown; ${activities.length} in the selected device, lane, and time scope.`, "scope-note"));
    if (pageCount > 1) {
      const pager = node("div", null, "pager");
      const previous = node("button", "Previous GPU activities"); previous.type = "button";
      previous.disabled = state.gpuActivityPage === 0;
      previous.addEventListener("click", () => { state.gpuActivityPage--; renderGpu(); });
      const next = node("button", "Next GPU activities"); next.type = "button";
      next.disabled = state.gpuActivityPage + 1 === pageCount;
      next.addEventListener("click", () => { state.gpuActivityPage++; renderGpu(); });
      pager.append(previous, node("span", ` Page ${state.gpuActivityPage + 1} of ${pageCount} `), next);
      timeline.append(pager);
    }
  }

  function renderGpuRanking(ranking, rows) {
    ranking.replaceChildren();
    const table = node("table");
    const head = node("tr");
    ["Activity / device / lane", "Count", "Summed clipped duration", "Longest clipped occurrence"].forEach((value) => { const cell = node("th", value); cell.scope = "col"; head.append(cell); });
    const body = node("tbody");
    const query = String(state.query || "").trim().toLowerCase();
    const matchingRows = query ? rows.filter((row) => `${row.label} ${row.deviceId} ${row.laneId} ${row.record.source_id || ""}`.toLowerCase().includes(query)) : rows;
    matchingRows.slice(0, MAX_RENDERED_SUMMARY_ROWS).forEach((row) => {
      const tr = node("tr");
      const cell = node("td");
      const button = node("button", `${row.label} · device ${row.deviceId} · ${row.laneId}`);
      button.type = "button";
      button.addEventListener("click", () => selectGpu(row.record));
      cell.append(button);
      tr.append(cell, node("td", row.count), node("td", durationText(row.sumNs)), node("td", durationText(row.longestNs)));
      body.append(tr);
    });
    table.append(head, body);
    ranking.append(table);
    if (matchingRows.length > MAX_RENDERED_SUMMARY_ROWS) ranking.append(node("p", `Showing ${MAX_RENDERED_SUMMARY_ROWS}/${matchingRows.length} matching GPU ranking rows; narrow device, time, or search scope.`, "scope-note"));
  }

  function renderGpuMetrics(metrics, analysis) {
    metrics.replaceChildren();
    const samples = (analysis.gpuMetrics || []).filter((record) => (!state.gpuDevice || String(record.device_id) === state.gpuDevice)
      && (!state.gpuLane || String(record.lane_id) === state.gpuLane));
    if (samples.length) {
      const series = new Map();
      samples.forEach((record) => {
        const key = JSON.stringify([record.label, record.unit, record.device_id, record.ownership]);
        if (!series.has(key)) series.set(key, []);
        series.get(key).push(record);
      });
      const chart = svgNode("svg", { viewBox: `0 0 1000 ${Math.max(130, series.size * 110)}`, role: "img", "aria-label": "Recorded GPU metric points by series; gaps are not interpolated" });
      let plotted = 0;
      [...series.values()].forEach((records, seriesIndex) => {
        let minimum = Infinity;
        let maximum = -Infinity;
        records.forEach((record) => {
          const value = Number(record.value);
          if (!Number.isFinite(value)) return;
          if (value < minimum) minimum = value;
          if (value > maximum) maximum = value;
        });
        const yBase = seriesIndex * 110;
        const shown = Math.min(records.length, Math.max(0, 1000 - plotted));
        chart.append(svgNode("text", { x: 5, y: yBase + 15, fill: presentationColors["plot-text"] || "#edf3f8", "font-size": 12 }, `${records[0].label || "metric"} (${records[0].unit || "unknown unit"}) · ${records[0].ownership || "unknown ownership"} · ${shown}/${records.length} points shown`));
        records.slice(0, shown).forEach((record) => {
          chart.append(gpuMetricPoint(record, yBase, minimum, maximum));
        });
        plotted += shown;
      });
      metrics.append(node("p", `${plotted}/${samples.length} measured points plotted · no interpolation or zero filling · device-wide samples remain separate from process activity.`, "scope-note"), chart);
    } else { metrics.append(node("p", "No recorded GPU metric samples in this scope; counters and utilization are unavailable.", "scope-note")); }
    return samples;
  }

  function renderGpuMemory(memory, analysis) {
    memory.replaceChildren();
    const changes = (analysis.gpuMemory || []).filter((record) => (!state.gpuDevice || String(record.device_id) === state.gpuDevice)
      && (!state.gpuLane || String(record.lane_id) === state.gpuLane));
    if (changes.length) {
      memory.append(node("p", `${Math.min(changes.length, 1000)}/${changes.length} recorded GPU memory changes shown; baseline remains unknown unless recorded.`, "scope-note"));
      changes.slice(0, 1000).forEach((record) => {
      const button = node("button", `${record.timestamp_ns} ns · device ${record.device_id ?? "unknown"} · ${record.operation || "memory change"} · ${record.delta_bytes ?? "unknown"} B change · baseline ${record.baseline || "unknown"} · ${record.ownership || "unknown ownership"}`);
      button.type = "button";
      button.addEventListener("click", () => selectGpu(record));
      memory.append(button);
      });
    } else { memory.append(node("p", "No recorded GPU memory changes in this scope.", "scope-note")); }
    return changes;
  }

  function renderGpuHostCalls(hostCalls, analysis, activityQuery) {
    hostCalls.replaceChildren();
    const hostPolicies = ["cuda_api_runtime", "cuda_api_driver"].map((key) => {
      const policy = manifest.capabilities?.gpu?.[key];
      return `${key.endsWith("runtime") ? "Runtime" : "Driver"}: ${policy?.state || "not exported by this bundle"}${policy?.min_duration_ns ? "; synchronization calls and API calls ≥" + policy.min_duration_ns + " ns; " + (policy.omitted_short_calls || 0) + " short calls omitted in extraction scope" : ""}${policy?.reason ? "; " + policy.reason : ""}`;
    });
    hostCalls.append(node("p", hostPolicies.join(". "), "scope-note"));
    hostCalls.append(node("p", "Host API elapsed time can include waiting for earlier asynchronous work. It is not GPU execution time or a proven cause. Nested Runtime/Driver calls can overlap; do not add their durations. Zoom to a call and inspect sampled Python/native stacks on its thread; these are statistical samples, not an API backtrace.", "scope-note"));
    const clippedHostDuration = (record) => clamp(big(record.end_ns), state.viewStart, state.viewEnd)
      - clamp(big(record.start_ns), state.viewStart, state.viewEnd);
    const calls = (analysis.cudaApi || []).filter((record) => big(record.end_ns) > state.viewStart && big(record.start_ns) < state.viewEnd)
      .filter((record) => !activityQuery || [record.label, record.source_id, record.global_tid].some((value) => String(value || "").toLowerCase().includes(activityQuery)))
      .slice().sort((a, b) => compareBig(clippedHostDuration(b), clippedHostDuration(a)) || String(a.id).localeCompare(String(b.id)));
    hostCalls.append(node("p", `${Math.min(calls.length, MAX_RENDERED_SUMMARY_ROWS)}/${calls.length} matching host calls shown in selected time/thread scope; GPU device/stream filters do not filter host calls.`, "scope-note"));
    calls.slice(0, MAX_RENDERED_SUMMARY_ROWS).forEach((record) => {
      const left = clamp(big(record.start_ns), state.viewStart, state.viewEnd);
      const right = clamp(big(record.end_ns), state.viewStart, state.viewEnd);
      const line = node("p");
      line.append(node("span", `${record.label} · ${durationText(right - left)} clipped host time · thread ${record.global_tid} · ${record.source_id} · recorded [${record.original_start_ns || record.start_ns}, ${record.original_end_ns || record.end_ns}) ns · correlation ${record.correlation_id ?? "unknown"} · API backtrace ${record.api_backtrace}`));
      const zoom = node("button", "Inspect call interval"); zoom.type = "button";
      zoom.addEventListener("click", () => {
        ui.threadSelect.value = String(record.global_tid);
        ui.threadSelect.dispatchEvent(new Event("change"));
        setViewport({ start: left, end: right });
      });
      line.append(zoom); hostCalls.append(line);
    });
  }

  function renderGpuHostAssociation(selection, selected) {
    if (selected.association?.state === "matched" && selected.association.host) {
      const host = selected.association.host;
      const hostStart = big(host.start_ns), hostEnd = big(host.end_ns);
      const windowStart = big(state.detail.start_ns), windowEnd = big(state.detail.end_ns);
      const retained = hostEnd > windowStart && hostStart < windowEnd;
      const complete = hostStart >= windowStart && hostEnd <= windowEnd;
      const retainedLabel = complete ? "Zoom to recorded host API span" : "Zoom to retained host API overlap";
      const button = node("button", retained ? retainedLabel : "Host API span outside retained window");
      button.type = "button";
      button.disabled = !retained;
      if (!retained) addDefinition(selection, "Host interval availability", "Recorded association retained; host API interval is outside this window.");
      button.addEventListener("click", () => focusGpuHost(host.global_tid, big(host.start_ns), big(host.end_ns)));
      selection.append(button);
    }
  }

  function renderGpuSelection(selection, activities, samples, changes) {
    selection.replaceChildren();
    const visibleSelected = [...activities, ...samples, ...changes].find((record) => String(record.id) === state.gpuId
      && ((record.start_ns === undefined) ? (big(record.timestamp_ns) >= state.viewStart && big(record.timestamp_ns) < state.viewEnd) : (big(record.end_ns) > state.viewStart && big(record.start_ns) < state.viewEnd)));
    const selected = visibleSelected
      || (state.gpuId && state.gpuSnapshot?.window_id === state.windowId
        && String(state.gpuSnapshot.id) === state.gpuId ? state.gpuSnapshot : null);
    if (selected) {
      [
        ["Source", selected.source_id || selected.source_table || "unknown"],
        ["Selection scope", visibleSelected ? "Selected source record is in the current viewport, device and lane scope."
          : "Selected source record is outside the current viewport, device or lane scope; rankings exclude it."],
        ["Recorded endpoints", `[${selected.start_ns}, ${selected.end_ns}) ns`],
        ["Device / process / context", `${selected.device_id ?? "unknown"} / ${selected.process ?? "unknown"} / ${selected.context_id ?? "unknown"}`],
        ["Stream / queue", selected.stream_id ?? selected.queue_id ?? "unknown"],
        ...(selected.activity_kind === "cuda_graph" ? [["Graph / executable", `${selected.graph_id} / ${selected.graph_exec_id}`], ["Graph node detail", selected.node_detail]] : []),
        ["Association", selected.association?.state === "matched" && selected.association.host
          ? `Recorded host API ${selected.association.host.name || selected.association.host.label || "API"} (${selected.association.host.source_id}) on thread ${selected.association.host.global_tid ?? "unknown"} [${selected.association.host.start_ns}, ${selected.association.host.end_ns}) ns`
          : `${selected.association?.state || "unknown"}; no causal host link is inferred`],
      ].forEach(([term, value]) => addDefinition(selection, term, value));
      renderGpuHostAssociation(selection, selected);
    } else addDefinition(selection, "Selection", "Choose a recorded activity from the timeline or ranking.");
  }

  function renderGpu() {
    ensureGpuUI();
    if (!ui.gpuPanel) return;
    renderGpuCaller();
    const { device, lane, status, retry, timeline, ranking, metrics, memory, hostCalls, selection } = ui.gpuPanel;
    const analysis = currentGpuScope();
    const error = state.gpuEvidence.token === analysisScopeToken() ? state.gpuEvidence.error : "";
    retry.hidden = !error;
    if (!analysis) {
      [timeline, ranking, metrics, memory, hostCalls, selection].forEach((element) => element.replaceChildren());
      const evidenceStatus = error ? `GPU evidence unavailable: ${error}. No partial ranking is shown.`
        : "Loading complete viewport GPU evidence; no partial ranking is shown.";
      status.textContent = state.detail ? evidenceStatus : "No recorded GPU detail retained for this occurrence.";
      return;
    }
    const gpuRecords = analysis ? [...(analysis.gpuActivities || []), ...(analysis.gpuMetrics || []), ...(analysis.gpuMemory || [])] : [];
    const available = new Set(gpuRecords.filter((row) => row.device_id !== null && row.device_id !== undefined).map((row) => String(row.device_id)));
    const devices = ["", ...[...available].sort(compareBig)];
    if (!devices.includes(state.gpuDevice)) state.gpuDevice = "";
    device.replaceChildren(...devices.map((value) => { const option = node("option", value || "All devices"); option.value = value; return option; }));
    device.value = state.gpuDevice;
    const lanes = ["", ...new Set(gpuRecords.filter((row) => !state.gpuDevice || String(row.device_id) === state.gpuDevice)
      .map((row) => String(row.lane_id)))];
    lane.replaceChildren(...lanes.map((value) => { const option = node("option", value || "All streams and queues"); option.value = value; return option; }));
    if (!lanes.includes(state.gpuLane)) state.gpuLane = "";
    lane.value = state.gpuLane;
    const activities = (analysis.gpuActivities || []).filter((record) =>
      (!state.gpuDevice || String(record.device_id) === state.gpuDevice)
      && (!state.gpuLane || String(record.lane_id) === state.gpuLane));
    const rows = gpuRankings(activities, state.viewStart, state.viewEnd, "", "");
    const deviceScope = state.gpuDevice ? `device ${state.gpuDevice}` : "all devices";
    status.textContent = `${activities.length} recorded GPU activities in [${state.viewStart}, ${state.viewEnd}) ns across ${deviceScope}${state.gpuLane ? ", lane " + state.gpuLane : ""}; sums may overlap. ${manifest.capabilities?.gpu ? "" : "GPU collection unavailable or unsupported."}`;
    const activityQuery = String(state.query || "").trim().toLowerCase();
    renderGpuTimeline(timeline, activities, activityQuery, analysis);
    renderGpuRanking(ranking, rows);
    const samples = renderGpuMetrics(metrics, analysis);
    const changes = renderGpuMemory(memory, analysis);
    renderGpuHostCalls(hostCalls, analysis, activityQuery);
    renderGpuSelection(selection, activities, samples, changes);
  }

  function summaryPayloads(detail) {
    return Array.isArray(detail.summaries) ? detail.summaries : [detail];
  }

  function metricName() {
    return { median: "Median", p95: "P95", p99: "P99", sum: "Sum" }[state.sortMetric];
  }

  function selectedZone() {
    return (state.virtualRows || []).find((row) => row.key === state.zoneKey);
  }

  function visibleVirtualRows() {
    if (!state.virtualRows) return [];
    if (manifest.schema === "ovperf-hot-path-v3") return v3VisibleZoneRows();
    const query = ui.virtualZoneSearch.value.trim().toLocaleLowerCase();
    const hasPhases = state.virtualRows.some((row) => row.phase);
    const rows = state.virtualRows.filter((row) => query
      ? `${row.label} ${row.domain} ${row.global_tid}`.toLocaleLowerCase().includes(query)
      : ui.virtualAllZones.checked || !hasPhases || row.phase);
    const value = (row) => state.sortMetric === "median" ? row.stats.medianTwice : row.stats[state.sortMetric];
    const direction = state.sortDirection === "ascending" ? 1 : -1;
    return rows.sort((a, b) => direction * compareBig(value(a), value(b)) || String(a.label).localeCompare(String(b.label)) || a.key.localeCompare(b.key));
  }

  function zoneColors() {
    const colors = new Map();
    (state.virtualRows || []).forEach((row) => {
      let hash = 2_166_136_261;
      for (const character of row.key) hash = Math.imul(hash ^ character.codePointAt(0), 16_777_619);
      hash >>>= 0;
      colors.set(row.key, `hsl(${hash % 360} ${64 + (hash >>> 9) % 17}% ${54 + (hash >>> 17) % 9}%)`);
    });
    return colors;
  }

  function zoneLegendLabel(row) {
    return `${row.label || "[Unlabeled range]"} · ${row.domain ?? "default domain"} (${row.domain_identity ?? "unknown identity"}) · thread ${row.global_tid ?? "unknown"}`;
  }

  function virtualMode() {
    return state.view === "summary";
  }

  function renderMode() {
    const virtual = virtualMode();
    if (virtual) hideTimelineTooltip();
    const group = selectedGroup();
    const terms = kindTerms(group?.windows[0] || {});
    ui.recordedView.textContent = `Recorded ${terms.singular}`;
    ui.summaryView.setAttribute("aria-pressed", String(virtual));
    ui.recordedView.setAttribute("aria-pressed", String(!virtual));
    ui.virtualSummary.hidden = !virtual;
    ["recorded-controls", "recorded-detail", "recorded-navigation"].forEach((id) => { byId(id).hidden = virtual; });
    if (virtual) ["aggregate-panel", "samples-panel", "stack-panel"].forEach((id) => { byId(id).hidden = true; });
  }

  function virtualTableHead(disabled = false) {
    const header = node("tr");
    const zone = node("th", "Zone");
    zone.scope = "col";
    header.append(zone);
    [["median", "Median"], ["p95", "P95"], ["p99", "P99"], ["sum", "Sum"]].forEach(([metric, label]) => {
      const cell = node("th");
      cell.scope = "col";
      if (metric === state.sortMetric) cell.setAttribute("aria-sort", state.sortDirection);
      const active = metric === state.sortMetric;
      const button = node("button", label, "sort-button");
      button.type = "button";
      button.disabled = disabled;
      button.dataset.sortMetric = metric;
      button.dataset.sortDirection = active ? state.sortDirection : "none";
      button.setAttribute("aria-label", `Rank by ${label}${active ? ", currently " + state.sortDirection : ""}`);
      button.addEventListener("click", () => {
        if (state.sortMetric === metric) {
          state.sortDirection = state.sortDirection === "descending" ? "ascending" : "descending";
        } else {
          state.sortMetric = metric;
          state.sortDirection = "descending";
        }
        renderVirtual();
      });
      cell.append(button);
      header.append(cell);
    });
    ["Observed", "Clipped calls"].forEach((label) => {
      const cell = node("th", label);
      cell.scope = "col";
      header.append(cell);
    });
    const head = node("thead");
    head.append(header);
    return head;
  }

  function updateVirtualProgress(group, completed) {
    const label = boundaryDisplay(group.windows[0]).label;
    const terms = kindTerms(group.windows[0]);
    const message = `Loading ${label} statistics · ${completed}/${group.windows.length} ${terms.plural}`;
    ui.virtualProgress.max = group.windows.length;
    ui.virtualProgress.value = completed;
    ui.virtualProgress.textContent = `${Math.round(completed * 100 / group.windows.length)}%`;
    ui.virtualProgressLabel.textContent = message;
    setStatus(message);
  }

  function renderVirtualShell(group, completed = 0, error = "") {
    const display = boundaryDisplay(group.windows[0]);
    const terms = kindTerms(group.windows[0]);
    renderMode();
    renderOverview();
    renderOccurrenceOptions();
    renderCaptureHealth();
    ui.occurrencePosition.textContent = `${display.label} · ${terms.singular} summary`;
    ui.virtualZones.setAttribute("aria-busy", String(!error));
    ui.virtualLoading.hidden = false;
    ui.virtualLoading.classList.toggle("error", Boolean(error));
    ui.virtualRetry.hidden = !error;
    ui.virtualProgressNote.textContent = error
      ? `No partial values are shown. Retry this group or open a recorded ${terms.singular}.`
      : "Statistics appear when the complete group is ready.";
    ui.virtualDescription.textContent = error
      ? `Zone summaries could not be loaded completely. No partial statistics are shown; the recorded ${terms.singular} remains available.`
      : `Preparing statistics for all ${group.windows.length} ${group.windows[0].cohort || "unclassified"} ${terms.plural}. Values appear when the complete group is ready.`;
    const table = node("table");
    table.append(virtualTableHead(true));
    const body = node("tbody");
    for (let index = 0; index < 6; index += 1) {
      const row = node("tr", null, "skeleton-row");
      row.setAttribute("aria-hidden", "true");
      for (let column = 0; column < 7; column += 1) {
        const cell = node("td");
        cell.append(node("span", null, "skeleton-line"));
        row.append(cell);
      }
      body.append(row);
    }
    table.append(body);
    ui.virtualZones.replaceChildren(table);
    ui.zoneEvolution.replaceChildren(node("div", `${terms.singular[0].toUpperCase()}${terms.singular.slice(1)} chart will appear when all summaries are ready.`, "zone-evolution-placeholder"));
    byId("zone-evolution-title").textContent = `${terms.singular[0].toUpperCase()}${terms.singular.slice(1)} evolution`;
    ui.evolutionWindow.replaceChildren();
    ui.evolutionWindow.disabled = true;
    ui.evolutionOpen.disabled = true;
    ui.virtualZoneSearch.disabled = true;
    ui.virtualAllZones.disabled = true;
    updateVirtualProgress(group, completed);
    if (error) {
      ui.virtualProgressLabel.textContent = `${display.label} statistics unavailable · ${completed}/${group.windows.length} ${terms.plural} validated`;
      setStatus(error, true);
    }
    updateControls();
  }

  async function loadV3ZonePage(offset = 0) {
    const group = selectedGroup();
    const directory = group?.v3Metadata?.zone_rankings?.[state.sortMetric];
    if (!directory) throw new Error("V3 group zone ranking is unavailable");
    const request = state.v3ZoneRequest = (state.v3ZoneRequest || 0) + 1;
    const pageOffset = offset < 0 ? directory.count - 1 : offset;
    const page = directory.count ? await v3PageAt(directory, "zone-summary", pageOffset)
      : { entries: [], start: 0, next: 0 };
    if (request !== state.v3ZoneRequest || selectedGroup() !== group) return;
    state.v3ZonePage = { ...page, groupKey: group.key, metric: state.sortMetric };
    state.virtualRows = page.entries;
    state.virtualGroupKey = group.key;
    renderV3Virtual();
  }

  function selectV3VirtualGroup(group) {
    state.v3WindowRequest = (state.v3WindowRequest || 0) + 1;
    ++state.request;
    state.view = "summary";
    state.detail = null;
    state.timelinePaintData = null;
    state.timelineProjectionRows = null;
    state.hitRegions = [];
    state.timelineSamples = null; state.timelineBands = null;
    state.timelineDensityLanes = new Set();
    state.timelineSampleDensityLanes = new Set();
    state.virtualRows = null;
    state.v3ZonePage = null;
    state.v3Evolution = null;
    state.v3ChartPage = null;
    state.v3ChartKey = "";
    renderMode();
    renderOverview();
    ui.virtualZones.replaceChildren(node("p", "Loading complete recorded group zone rankings…", "scope-note"));
    ui.zoneEvolution.replaceChildren();
    loadV3ZonePage(state.sortDirection === "ascending" ? -1 : 0)
      .catch((error) => setStatus(`Group zone ranking unavailable: ${viewerErrorMessage(error)}`, true));
  }

  async function loadV3Evolution(row, offset = 0) {
    const group = selectedGroup();
    const inline = inlineEvolution(row);
    const request = state.v3EvolutionRequest = (state.v3EvolutionRequest || 0) + 1;
    let page;
    if (inline) page = { entries: inline, start: 0, next: inline.length };
    else page = row.evolution.count ? await v3PageAt(row.evolution, "zone-evolution", offset)
      : { entries: [], start: 0, next: 0 };
    if (request !== state.v3EvolutionRequest || group !== selectedGroup() || state.zoneKey !== row.key) return;
    state.v3Evolution = { ...page, row };
    renderV3Evolution();
  }

  function v3VisibleZoneRows() {
    const page = state.v3ZonePage;
    if (!page) return [];
    const query = ui.virtualZoneSearch.value.trim().toLowerCase();
    const hasPhases = page.entries.some((row) => row.phase);
    return (state.sortDirection === "ascending" ? page.entries.slice().reverse() : page.entries)
      .filter((row) => !query || `${row.label} ${row.domain} ${row.global_tid}`.toLowerCase().includes(query))
      .filter((row) => ui.virtualAllZones.checked || !hasPhases || row.phase);
  }

  async function loadV3ChartPage(offset = 0) {
    const group = selectedGroup();
    if (!group?.v3Directory?.count) return;
    const request = state.v3ChartRequest = (state.v3ChartRequest || 0) + 1;
    const windows = [];
    let next = offset;
    while (next < group.v3Directory.count && windows.length < 50) {
      const page = await v3PageAt(group.v3Directory, "windows", next);
      const end = Math.min(page.next, next + 50 - windows.length);
      windows.push(...page.entries.slice(next - page.start, end - page.start));
      next = end;
      if (request !== state.v3ChartRequest) return;
    }
    windows.sort((a, b) => a.ordinal - b.ordinal);
    const first = String(windows[0].ordinal).padStart(20, "0");
    const last = String(windows.at(-1).ordinal).padStart(20, "0");
    const rows = v3VisibleZoneRows();
    const chartRows = await Promise.all(rows.map(async (row) => {
      const evolution = inlineEvolution(row)?.filter((entry) => { const key = String(entry.ordinal).padStart(20, "0"); return first <= key && key <= last; })
        ?? await readV3OrdinalRange(row.evolution, "zone-evolution", first, last);
      const byWindow = new Map(evolution.map((entry) => [String(entry.window_id), big(entry.inclusive_ns)]));
      return { ...row, values: windows.map((window) => byWindow.get(String(window.id)) ?? null),
        clipped: row.clipped_count,
        stats: { medianTwice: big(row.median_twice_ns), p95: big(row.p95_ns), p99: big(row.p99_ns),
          sum: big(row.sum_ns), observed: row.observed_count } };
    }));
    if (request !== state.v3ChartRequest || group !== selectedGroup() || state.view !== "summary") return;
    state.v3ChartPage = { windows, rows: chartRows, start: offset, next, groupKey: group.key };
    renderV3Chart();
  }

  function renderV3Chart() {
    const page = state.v3ChartPage;
    const group = selectedGroup();
    if (!page || page.groupKey !== group?.key) return;
    const terms = kindTerms(group.windows[0]);
    ui.zoneEvolution.replaceChildren(node("p", `Chronological ${terms.singular} columns ${page.start + 1}–${page.next} of ${group.window_count}; ${page.rows.length} displayed zones. Missing observations are explicit gaps, never zero-filled. This is a bounded visible page.`, "scope-note"));
    if (page.rows.length) {
      ui.zoneEvolution.append(evolutionLegend(page.rows, zoneColors()),
        evolutionSvg(false, page.rows, { ...group, windows: page.windows }));
    }
    const previous = node("button", "Previous chronology page"); previous.type = "button"; previous.disabled = page.start === 0;
    previous.addEventListener("click", () => loadV3ChartPage(Math.max(0, page.start - 50)).catch(reportViewerError));
    const following = node("button", "Next chronology page"); following.type = "button"; following.disabled = page.next >= group.window_count;
    following.addEventListener("click", () => loadV3ChartPage(page.next).catch(reportViewerError));
    ui.zoneEvolution.append(previous, following);
    ui.evolutionWindow.replaceChildren();
    page.windows.filter((window) => hasRecordedDetail(window)).forEach((window) => {
      const option = node("option", `#${window.ordinal} · ${window.id}`); option.value = String(window.id);
      ui.evolutionWindow.append(option);
    });
    ui.evolutionWindow.disabled = !ui.evolutionWindow.options.length;
    ui.evolutionOpen.disabled = ui.evolutionWindow.disabled;
    const sparse = node("section"); sparse.id = "v3-sparse-evolution";
    ui.zoneEvolution.append(sparse);
    if (state.v3Evolution?.row?.key === state.zoneKey) renderV3Evolution();
  }

  function renderV3Evolution() {
    const entry = state.v3Evolution;
    const group = selectedGroup();
    if (!entry || !group) return;
    const { row, entries, start, next } = entry;
    const sparse = byId("v3-sparse-evolution");
    if (!sparse) return;
    sparse.replaceChildren(node("p", `${row.label || row.key}: ${row.observed_count}/${group.window_count} observed occurrences; ${row.missing_count} missing, never filled as zero. Evolution entries ${start + (entries.length ? 1 : 0)}–${next} of ${row.evolution_inline?.length ?? row.evolution.count}.`, "scope-note"));
    const table = node("table");
    const head = node("tr");
    ["Occurrence", "Recorded inclusive duration", "Boundary"].forEach((label) => head.append(node("th", label)));
    table.append(head);
    entries.forEach((value) => {
      const tr = node("tr");
      const button = node("button", `#${value.ordinal} · ${value.window_id}`);
      button.type = "button";
      button.addEventListener("click", () => openV3Window(String(value.window_id)).catch(reportViewerError));
      const cell = node("td"); cell.append(button);
      tr.append(cell, node("td", durationText(value.inclusive_ns)), node("td", `[${value.start_ns}, ${value.end_ns}) ns`));
      table.append(tr);
    });
    sparse.append(table);
    const previous = node("button", "Previous evolution page"); previous.type = "button"; previous.disabled = start === 0;
    previous.addEventListener("click", () => loadV3Evolution(row, start - 1).catch(reportViewerError));
    const following = node("button", "Next evolution page"); following.type = "button"; following.disabled = next >= (row.evolution_inline?.length ?? row.evolution.count);
    following.addEventListener("click", () => loadV3Evolution(row, next).catch(reportViewerError));
    sparse.append(previous, following);
  }

  function renderV3Virtual() {
    const group = selectedGroup();
    const page = state.v3ZonePage;
    if (!group || !page || page.groupKey !== group.key) return;
    renderMode();
    renderOverview();
    ui.virtualLoading.hidden = true;
    ui.virtualZones.setAttribute("aria-busy", "false");
    ui.virtualZoneSearch.disabled = false;
    ui.virtualAllZones.disabled = false;
    const directory = group.v3Metadata.zone_rankings[state.sortMetric];
    const rows = v3VisibleZoneRows();
    if (!rows.some((row) => row.key === state.zoneKey)) state.zoneKey = rows[0]?.key || "";
    ui.occurrencePosition.textContent = `${boundaryDisplay(group.windows[0]).label} · ${group.window_count} recorded occurrences · ${retentionText(group)}`;
    ui.virtualDescription.textContent = `Exact ${metricName()} ranking from all ${group.window_count} ${group.v3Metadata?.coverage ? "retained" : "recorded"} occurrences. ${retentionText(group)} Showing one bounded page; observed and missing counts remain explicit. Search filters this page only. Inclusive zones can overlap.`;
    ui.virtualZones.replaceChildren(node("p", `Zone ranking entries ${page.start + (page.entries.length ? 1 : 0)}–${page.next} of ${directory.count}; ${rows.length} shown after page filters.`, "scope-note"));
    const table = node("table");
    const head = node("tr");
    ["Recorded zone", "Median", "P95", "P99", "Sum", "Observed / total", "Clipped calls"].forEach((label, index) => {
      const th = node("th");
      if (index >= 1 && index <= 4) {
        const metric = ["median", "p95", "p99", "sum"][index - 1];
        const button = node("button", label); button.type = "button";
        button.addEventListener("click", () => {
          state.sortDirection = state.sortMetric === metric && state.sortDirection === "descending" ? "ascending" : "descending";
          state.sortMetric = metric;
          loadV3ZonePage(state.sortDirection === "ascending" ? -1 : 0).catch(reportViewerError);
        });
        th.append(button);
      } else th.textContent = label;
      head.append(th);
    });
    table.append(head);
    rows.forEach((row) => {
      const tr = node("tr");
      const cell = node("td");
      const button = node("button", row.label || row.key); button.type = "button";
      button.addEventListener("click", () => {
        state.zoneKey = row.key;
        loadV3Evolution(row).catch(reportViewerError);
      });
      cell.append(button);
      tr.append(cell, node("td", medianDurationText(big(row.median_twice_ns))), node("td", durationText(row.p95_ns)),
        node("td", durationText(row.p99_ns)), node("td", durationText(row.sum_ns)),
        node("td", `${row.observed_count}/${group.window_count}`), node("td", row.clipped_count));
      table.append(tr);
    });
    ui.virtualZones.append(table);
    const previous = node("button", "Previous zone page"); previous.type = "button";
    const next = node("button", "Next zone page"); next.type = "button";
    const ascending = state.sortDirection === "ascending";
    previous.disabled = ascending ? page.next >= directory.count : page.start === 0;
    next.disabled = ascending ? page.start === 0 : page.next >= directory.count;
    previous.addEventListener("click", () => loadV3ZonePage(ascending ? page.next : page.start - 1).catch(reportViewerError));
    next.addEventListener("click", () => loadV3ZonePage(ascending ? page.start - 1 : page.next).catch(reportViewerError));
    ui.virtualZones.append(previous, next);
    const chartKey = JSON.stringify([group.key, page.start, state.sortMetric, state.sortDirection,
      ui.virtualZoneSearch.value, ui.virtualAllZones.checked]);
    if (state.v3ChartKey !== chartKey) {
      state.v3ChartKey = chartKey;
      state.v3ChartPage = null;
      ui.zoneEvolution.replaceChildren(node("p", "Loading bounded chronological columns for every displayed zone…", "scope-note"));
      loadV3ChartPage(0).catch((error) => setStatus(`Chronological chart unavailable: ${viewerErrorMessage(error)}`, true));
    } else if (state.v3ChartPage) renderV3Chart();
    ui.provenance.replaceChildren();
    addDefinition(ui.provenance, "Capture", sourceText());
    addDefinition(ui.provenance, "Estimator", "Exact observed-only median and nearest-rank percentiles; missing occurrences excluded, never zero-filled.");
    addDefinition(ui.provenance, "Denominator", `${group.window_count} recorded group occurrences; each zone shows observed and missing separately.`);
    ui.filterCounts.textContent = `${rows.length} visible rows from one of ${directory.count} producer-computed complete-group zone rankings; page filters do not change statistics.`;
    renderCaptureHealth();
    updateControls();
    setStatus(`Complete-group ${metricName()} zone rankings ready · page ${page.start + 1}–${page.next} of ${directory.count}.`);
  }

  function isV3VirtualSubset() {
    return manifest.subset?.kind === "virtual-group" && manifest.subset?.source_schema === "ovperf-hot-path-v3";
  }

  function canRenderVirtualGroup(group) {
    return canSummarizeGroup(group) || isV3VirtualSubset();
  }

  function validateZoneSummary(summary, windowId) {
    const keys = new Set();
    summary.zones.forEach((zone) => {
      const unknownV3Clipping = manifest.subset?.source_schema === "ovperf-hot-path-v3" && zone.clipped_count === null;
      if (typeof zone.key !== "string" || keys.has(zone.key) || !/^\d+$/.test(String(zone.inclusive_ns))
        || (!unknownV3Clipping && (!Number.isSafeInteger(zone.clipped_count) || zone.clipped_count < 0))) throw new Error(`Invalid zone values for ${windowId}`);
      keys.add(zone.key);
    });
  }

  async function selectVirtualGroup(group) {
    setTimelineLoading();
    if (manifest.schema === "ovperf-hot-path-v3") {
      selectV3VirtualGroup(group);
      return;
    }
    const request = ++state.request;
    state.view = "summary";
    state.detail = null;
    state.timelinePaintData = null;
    state.timelineProjectionRows = null;
    state.hitRegions = [];
    state.timelineSamples = null; state.timelineBands = null;
    state.timelineDensityLanes = new Set();
    state.timelineSampleDensityLanes = new Set();
    renderMode();
    if (!canRenderVirtualGroup(group)) {
      state.view = "recorded";
      selectWindow(state.windowId, "Summary requires at least two comparable frame or iteration windows with zone data.");
      return;
    }
    if (state.virtualRows && state.virtualGroupKey === group.key) {
      renderVirtual();
      return;
    }
    state.virtualRows = null;
    state.virtualGroupKey = "";
    renderVirtualShell(group);
    const batches = [];
    const byId = new Map();
    let descriptorError = "";
    group.windows.forEach((window, index) => {
      const descriptor = window.zone_data;
      const id = String(descriptor.id);
      let batch = byId.get(id);
      const signature = JSON.stringify([descriptor.data_path, descriptor.data_paths, descriptor.part_count]);
      if (!batch) {
        batch = { descriptor, signature, windows: [] };
        byId.set(id, batch);
        batches.push(batch);
      } else if (batch.signature !== signature) {
        descriptorError = `Inconsistent zone summary descriptor ${id}`;
      }
      batch.windows.push({ window, index });
    });
    const rows = new Map();
    const details = new Array(group.windows.length);
    let nextBatch = 0;
    let completed = 0;
    let failedBatchId = "";
    try {
      if (descriptorError) throw new Error(descriptorError);
      // Only compact summary batches are fetched. Four workers bound concurrent loads.
      await Promise.all(Array.from({ length: Math.min(4, batches.length) }, async () => {
        while (nextBatch < batches.length && request === state.request) {
          const batch = batches[nextBatch++];
          const batchId = String(batch.descriptor.id);
          failedBatchId = batchId;
          try {
            const detail = await loadWindow(batch.descriptor);
            if (request !== state.request) return;
            if (String(detail.id) !== batchId) throw new Error(`Invalid zone summary batch ${batchId}`);
            const summaries = summaryPayloads(detail);
            const expected = new Map(batch.windows.map((entry) => [String(entry.window.id), entry]));
            const found = new Set();
            if (summaries.length !== expected.size) throw new Error(`Incomplete zone summary batch ${batchId}`);
            summaries.forEach((summary) => {
              const windowId = String(summary.window_id);
              const entry = expected.get(windowId);
              if (!entry || found.has(windowId) || !Array.isArray(summary.zones)) throw new Error(`Invalid zone summary batch ${batchId}`);
              found.add(windowId);
              validateZoneSummary(summary, windowId);
              details[entry.index] = summary;
            });
            completed += batch.windows.length;
            updateVirtualProgress(group, completed);
          } catch (error) {
            if (error && typeof error === "object") error.zoneBatchId = batchId;
            throw error;
          }
        }
      }));
      if (request !== state.request) return;
      details.forEach((detail, index) => {
        detail.zones.forEach((zone) => {
          let row = rows.get(zone.key);
          if (!row) {
            row = { ...zone, values: new Array(group.windows.length).fill(null), clipped: 0, phase: false };
            rows.set(zone.key, row);
          }
          row.values[index] = big(zone.inclusive_ns);
          row.clipped += zone.clipped_count ?? 0;
          row.phase ||= Boolean(zone.phase);
        });
      });
      const preserved = manifest.subset?.source_schema === "ovperf-hot-path-v3" ? manifest.subset.zone_stats : null;
      state.virtualRows = [...rows.values()].map((row) => {
        const computed = zoneStatistics(row.values);
        if (!preserved) return { ...row, stats: computed };
        const exact = Object.hasOwn(preserved, row.key) ? preserved[row.key] : null;
        if (!exact || computed.observed !== exact.observed || computed.sum !== big(exact.sum_ns)) {
          throw new Error(`Incomplete exact v3 zone summary ${row.key}`);
        }
        return { ...row, clipped: exact.clipped_count,
          stats: { medianTwice: big(exact.median_twice_ns), p95: big(exact.p95_ns),
            p99: big(exact.p99_ns), sum: big(exact.sum_ns), observed: exact.observed } };
      });
      state.virtualGroupKey = group.key;
      renderVirtual();
    } catch (error) {
      if (request !== state.request) return;
      ++state.request;
      failedBatchId = error && typeof error === "object" && error.zoneBatchId || failedBatchId;
      if (failedBatchId) zoneLoaded.delete(failedBatchId);
      state.virtualRows = null;
      state.virtualGroupKey = "";
      renderVirtualShell(group, completed, viewerErrorMessage(error));
    }
  }

  function renderVirtual() {
    const group = selectedGroup();
    if (manifest.schema === "ovperf-hot-path-v3") { renderV3Virtual(); return; }
    if (!group || !state.virtualRows) return;
    renderMode();
    renderOverview();
    ui.virtualZones.setAttribute("aria-busy", "false");
    ui.virtualLoading.hidden = true;
    ui.virtualZoneSearch.disabled = false;
    ui.virtualAllZones.disabled = false;
    const rows = visibleVirtualRows();
    if (!rows.some((row) => row.key === state.zoneKey)) state.zoneKey = rows.length ? rows[0].key : "";
    const renderedRows = rows.slice(0, MAX_RENDERED_SUMMARY_ROWS);
    const metricValue = (row) => state.sortMetric === "median" ? row.stats.medianTwice : row.stats[state.sortMetric];
    const maxMetric = rows.reduce((maximum, row) => maxBig(metricValue(row), maximum), 0n);
    const selected = rows.find((row) => row.key === state.zoneKey);
    if (selected && !renderedRows.includes(selected)) renderedRows[renderedRows.length - 1] = selected;
    const display = boundaryDisplay(group.windows[0]);
    const terms = kindTerms(group.windows[0]);
    ui.occurrencePosition.textContent = `${display.label} · ${terms.singular} summary`;
    ui.virtualDescription.textContent = `All statistics in one table for ${group.windows.length} ${group.windows[0].cohort || "unclassified"} ${terms.plural}. Select a column to rank zones; the chart stays chronological. Observed counts preserve missing data. Inclusive zones can overlap and must not be added into a single ${terms.singular} total.`;
    if (manifest.subset?.source_schema === "ovperf-hot-path-v3") ui.virtualDescription.textContent += " Clipped-call counts are exact group totals; per-occurrence clipped counts were not retained by the source.";
    ui.virtualZones.replaceChildren();
    if (rows.length) {
      const table = node("table");
      const head = virtualTableHead();
      const body = node("tbody");
      renderedRows.forEach((row) => {
        const tr = node("tr");
        tr.dataset.zoneKey = row.key;
        tr.classList.toggle("selected", row.key === state.zoneKey);
        const label = node("td");
        const prefix = display.prefix;
        const fullLabel = String(row.label || "[Unlabeled range]");
        const button = node("button", prefix && fullLabel.startsWith(prefix) ? fullLabel.slice(prefix.length).replaceAll("_", " ") : fullLabel, "virtual-zone-select");
        button.type = "button";
        button.setAttribute("aria-pressed", String(row.key === state.zoneKey));
        button.title = `${fullLabel}; domain ${row.domain ?? "unknown"} (${row.domain_identity ?? "unknown identity"}); thread ${row.global_tid ?? "unknown"}; ${row.nesting ?? "unknown nesting"}; event type ${row.event_type ?? "unknown"}`;
        button.addEventListener("click", () => { state.zoneKey = row.key; renderVirtual(); });
        label.append(button, node("span", `Thread ${row.global_tid ?? "unknown"} · ${row.domain ?? "default domain"}`, "group-context"));
        tr.append(label);
        ["median", "p95", "p99", "sum"].forEach((metric) => {
          const cell = node("td", metric === "median" ? medianDurationText(row.stats.medianTwice) : durationText(row.stats[metric]), "metric");
          cell.dataset.metric = metric;
          const halfNanosecond = row.stats.medianTwice % 2n ? ".5" : "";
          cell.title = metric === "median" ? `${row.stats.medianTwice / 2n}${halfNanosecond} ns` : `${row.stats[metric]} ns`;
          if (metric === state.sortMetric) {
            cell.classList.add("active-metric");
            cell.append(costBar(maxMetric ? Number(metricValue(row) * 10_000n / maxMetric) / 100 : 0));
            cell.title += "; bar relative to the largest matching zone statistic, not CPU utilization";
          }
          tr.append(cell);
        });
        tr.append(node("td", `${row.stats.observed}/${group.windows.length}`), node("td", row.clipped));
        body.append(tr);
      });
      table.append(head, body);
      ui.virtualZones.append(table);
      if (rows.length > MAX_RENDERED_SUMMARY_ROWS) ui.virtualZones.append(node("p", `Showing ${MAX_RENDERED_SUMMARY_ROWS}/${rows.length} zones in the table and chart. Search to find any zone; statistics and HTML exports retain all zones.`, "muted"));
    } else { ui.virtualZones.append(node("p", "No recorded zones match this selection.", "empty")); }
    renderEvolution(renderedRows);
    ui.provenance.replaceChildren();
    addDefinition(ui.provenance, "Capture", sourceText());
    addDefinition(ui.provenance, "Scope", `${group.windows[0].label}; ${group.windows[0].cohort || "unclassified"}; process ${group.windows[0].process ?? "unknown"}; thread ${group.windows[0].global_tid ?? "unknown"}`);
    addDefinition(ui.provenance, "Summary ranking", `${metricName()} ${state.sortDirection}; independent per-zone statistics over ${group.windows.length} ${terms.plural}, not a recorded chronology`);
    addDefinition(ui.provenance, "Estimator", `Median: arithmetic middle; P95/P99: nearest rank of observed per-${terms.singular} inclusive zone sums. Missing zones excluded, never imputed as zero.`);
    if (viewerRelease?.build_id) addDefinition(ui.provenance, "Viewer build", viewerRelease.build_id);
    const batchCount = new Set(group.windows.map((window) => String(window.zone_data.id))).size;
    ui.filterCounts.textContent = `${renderedRows.length}/${state.virtualRows.length} zone groups rendered${rows.length === renderedRows.length ? "" : "; " + rows.length + " match the display filters"}; ${group.windows.length} complete summaries loaded from ${batchCount} resource${batchCount === 1 ? "" : "s"}. Search changes displayed zones only.`;
    renderCaptureHealth();
    updateControls();
    setStatus(`Ready · ${group.windows.length} ${group.windows[0].cohort || "recorded"} ${terms.plural} · ${metricName()} ranking`);
  }

  function evolutionLegend(rows, colors) {
    const terms = kindTerms(selectedGroup().windows[0]);
    const legend = node("div", null, "legend zone-evolution-legend");
    legend.setAttribute("aria-label", "Zone color legend");
    rows.forEach((row) => {
      const color = colors.get(row.key);
      const item = node("button", null, "zone-legend-item");
      item.type = "button";
      item.dataset.zoneKey = row.key;
      item.dataset.color = color;
      item.setAttribute("aria-pressed", String(row.key === state.zoneKey));
      item.setAttribute("aria-label", zoneLegendLabel(row));
      item.title = zoneLegendLabel(row);
      const swatch = node("i", null, "zone-swatch");
      swatch.style.backgroundColor = color;
      item.append(swatch, node("span", row.label || "[Unlabeled range]"));
      item.addEventListener("click", () => { state.zoneKey = row.key; renderVirtual(); });
      legend.append(item);
    });
    const gap = node("span", `Bars below the baseline mark one or more zones not recorded in that ${terms.singular}; a selected missing zone uses its legend color.`, "zone-gap-legend");
    gap.prepend(node("i", null, "zone-gap-swatch"));
    legend.append(gap);
    return legend;
  }

  function evolutionSvg(exporting = false, rows = visibleVirtualRows(), group = selectedGroup()) {
    const terms = kindTerms(group.windows[0]);
    const colors = zoneColors();
    const width = 1200;
    const legendRows = exporting ? Math.max(1, Math.ceil(rows.length / 2)) : 0;
    const top = exporting ? 225 + legendRows * 36 : 40;
    const height = exporting ? top + 300 : 340;
    const bottom = height - 55;
    const left = 90;
    const span = width - left - 25;
    const n = group.windows.length;
    const totals = new Array(n).fill(0n);
    rows.forEach((row) => row.values.forEach((value, index) => { if (value !== null) totals[index] += value; }));
    const max = totals.reduce((maximum, total) => maxBig(maximum, total), 0n);
    const svg = svgNode("svg", { xmlns: SVG_NS, width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `All displayed zones: stacked per-${terms.singular} inclusive totals in chronological order` });
    svg.append(svgNode("title", {}, `All displayed zones · ${terms.singular} evolution`));
    appendRetentionMetadata(svg);
    svg.append(svgNode("desc", {}, `Source: ${sourceText()}. Group: ${group.key}. Summary ranked by ${metricName()}. ${rows.length} exact zone identities across chronological ${terms.plural} 1–${n}. Colors are stable by exact zone identity. Inclusive ranges can overlap: stack height is a categorical display, not elapsed time, a phase budget, or CPU cost. Missing observations use explicit gap bars and are never zero-filled. Warnings: ${allWarnings().join("; ") || "none"}`));
    svg.append(svgNode("rect", { width, height, fill: (presentationColors["background"] || "#0a0d12") }));
    const text = (x, y, value, size = 13) => {
      const limit = Math.max(12, Math.floor((width - x - 25) / (size * .65)));
      const label = String(value);
      const element = svgNode("text", { x, y, fill: (presentationColors["plot-text"] || "#ced9e6"), "font-family": "system-ui, sans-serif", "font-size": size }, label.length > limit ? `${label.slice(0, limit - 1)}…` : label);
      if (label.length > limit) element.append(svgNode("title", {}, label));
      return element;
    };
    if (exporting) {
      svg.append(text(25, 30, `Summary · ${metricName()} ranking · stacked zone evolution`, 20));
      svg.append(text(25, 55, `Source: ${sourceText()} · Viewer: ${viewerRelease?.build_id || "bundled snapshot"}`));
      svg.append(text(25, 80, `${group.windows[0].label} · ${group.windows[0].cohort || "unclassified"} · ${n} ${terms.plural} · ${rows.length} displayed exact zone identities`));
      svg.append(text(25, 105, "Each color is one exact zone identity. Colors remain stable across statistic, selection, search, and sorting."));
      svg.append(text(25, 130, "Inclusive ranges can overlap: stack height is not elapsed time, a phase budget, or CPU cost."));
      svg.append(text(25, 155, `Warnings: ${allWarnings().slice(0, 2).join("; ") || "none"}`));
      svg.append(text(25, 180, "Bars below the baseline mark missing observations, never zero-filled values."));
      const legend = svgNode("g", { "aria-label": "Zone color legend" });
      rows.forEach((row, index) => {
        const column = index % 2;
        const line = Math.floor(index / 2);
        const x = 25 + column * 585;
        const y = 210 + line * 36;
        const medianNs = `${row.stats.medianTwice / 2n}${row.stats.medianTwice % 2n ? ".5" : ""}`;
        const statistics = `Median ${medianDurationText(row.stats.medianTwice)} · P95 ${durationText(row.stats.p95)} · P99 ${durationText(row.stats.p99)} · Sum ${durationText(row.stats.sum)}`;
        const item = svgNode("g", {
          "data-zone-key": row.key, "data-color": colors.get(row.key),
          "data-median-ns": medianNs, "data-p95-ns": row.stats.p95,
          "data-p99-ns": row.stats.p99, "data-sum-ns": row.stats.sum,
        });
        item.append(svgNode("title", {}, `${zoneLegendLabel(row)} · ${statistics} · observed ${row.stats.observed}/${n}`));
        item.append(svgNode("rect", { x, y: y - 10, width: 12, height: 12, fill: colors.get(row.key) }));
        const label = `${row.stats.observed}/${n} · ${row.label || "[Unlabeled range]"}`;
        item.append(svgNode("text", { x: x + 18, y, fill: (presentationColors["plot-text"] || "#ced9e6"), "font-family": "system-ui, sans-serif", "font-size": 12 }, label.length > 68 ? `${label.slice(0, 67)}…` : label));
        item.append(svgNode("text", { x: x + 18, y: y + 15, fill: (presentationColors["muted"] || "#9fb0c3"), "font-family": "system-ui, sans-serif", "font-size": 10 }, statistics));
        legend.append(item);
      });
      svg.append(legend);
    }
    svg.append(text(8, top + 4, `scale ${durationText(max)}`));
    svg.append(text(55, bottom + 4, "0"));
    svg.append(svgNode("line", { x1: left, y1: bottom, x2: width - 25, y2: bottom, stroke: presentationColors["plot-border"] || "#718096" }));
    const scaled = (value) => max ? Number(value * 1_000_000n / max) / 1_000_000 * (bottom - top) : 0;
    const bases = new Array(n).fill(0n);
    rows.forEach((row) => {
      let path = "";
      const missing = [];
      row.values.forEach((value, index) => {
        if (value === null) { missing.push(index); return; }
        const x = left + index * span / n;
        const w = Math.max(.25, span / n - Math.min(2, span / n * .15));
        const yBottom = bottom - scaled(bases[index]);
        bases[index] += value;
        const yTop = bottom - scaled(bases[index]);
        const height = value === 0n ? 1 : Math.max(1, yBottom - yTop);
        path += `M${x},${value === 0n ? yBottom - 1 : yTop}h${w}v${height}h-${w}z`;
      });
      const color = colors.get(row.key);
      const series = svgNode("path", {
        d: path, fill: color, stroke: row.key === state.zoneKey ? "#edf3f8" : "none", "stroke-width": row.key === state.zoneKey ? 1 : 0,
        "data-zone-series": true, "data-zone-key": row.key, "data-color": color, "data-observed-count": row.stats.observed,
      });
      series.append(svgNode("title", {}, `${zoneLegendLabel(row)} · observed ${row.stats.observed}/${n} · ${missing.length} explicit gaps`));
      svg.append(series);
    });
    group.windows.forEach((window, index) => {
      const x = left + index * span / n;
      const w = Math.max(.25, span / n - Math.min(2, span / n * .15));
      const observed = rows.filter((row) => row.values[index] !== null);
      const missing = rows.filter((row) => row.values[index] === null);
      const details = observed.slice(0, 12).map((row) => `${row.label || "[Unlabeled range]"}: ${durationText(row.values[index])}`);
      if (observed.length < rows.length) details.push(`${rows.length - observed.length} not recorded (gap${rows.length - observed.length === 1 ? "" : "s"})`);
      if (observed.length > 12) details.push(`${observed.length - 12} more observed zones`);
      if (missing.length) {
        const selectedMissing = missing.find((row) => row.key === state.zoneKey);
        const gap = svgNode("rect", {
          x, y: bottom + 6, width: w, height: 6,
          fill: selectedMissing ? colors.get(selectedMissing.key) : "#718096",
          "data-zone-gap": true, "data-window-id": window.id,
          "data-missing-zone-count": missing.length,
          "data-selected-zone-missing": Boolean(selectedMissing),
        });
        const missingLabels = missing.slice(0, 12).map(zoneLegendLabel);
        if (missing.length > 12) missingLabels.push(`${missing.length - 12} more zones`);
        gap.append(svgNode("title", {}, `${missing.length} not recorded (gap${missing.length === 1 ? "" : "s"}): ${missingLabels.join("; ")}; gaps are not zeroes`));
        svg.append(gap);
      }
      const column = svgNode("rect", {
        x, y: top, width: w, height: bottom - top + 18, fill: "#fff", "fill-opacity": 0,
        "data-iteration-column": true, "data-window-id": window.id, "data-ordinal": index + 1,
        "data-observed-zone-count": observed.length, "data-gap-count": rows.length - observed.length,
      });
      column.append(svgNode("title", {}, `${terms.singular[0].toUpperCase()}${terms.singular.slice(1)} ${index + 1} · ${window.id} · ${details.join("; ")}`));
      if (!exporting && manifest.subset?.kind !== "virtual-group" && hasRecordedDetail(window)) {
        column.dataset.clickable = "true";
        column.setAttribute("aria-hidden", "true");
        column.addEventListener("click", () => manifest.schema === "ovperf-hot-path-v3"
          ? openV3Window(String(window.id)).catch(reportViewerError)
          : selectWindow(String(window.id)));
      }
      svg.append(column);
    });
    svg.append(text(left, height - 15, "1"), text(width - 45, height - 15, String(n)), text(width / 2 - 105, height - 15, `Chronological ${terms.singular}`));
    return svg;
  }

  function renderEvolution(rows = visibleVirtualRows()) {
    const row = selectedZone();
    const group = selectedGroup();
    const terms = kindTerms(group.windows[0]);
    const recorded = group.windows
      .map((window, index) => ({ window, index }))
      .filter(({ window }) => hasRecordedDetail(window));
    ui.zoneEvolution.replaceChildren();
    ui.evolutionWindow.replaceChildren();
    ui.evolutionWindow.disabled = !row || !recorded.length;
    ui.evolutionOpen.disabled = !row || !recorded.length || manifest.subset?.kind === "virtual-group";
    if (!row || !rows.length) { byId("zone-evolution-title").textContent = `${terms.singular[0].toUpperCase()}${terms.singular.slice(1)} evolution`; return; }
    byId("zone-evolution-title").textContent = `All displayed zones · ${terms.singular} evolution`;
    ui.zoneEvolution.append(evolutionLegend(rows, zoneColors()), evolutionSvg(false, rows));
    recorded.forEach(({ window, index }) => {
      const value = row.values[index];
      const observed = rows.filter((candidate) => candidate.values[index] !== null).length;
      const option = node("option", `#${index + 1} · selected zone ${value === null ? "not recorded (gap)" : durationText(value) + " (" + value + " ns)"} · ${observed}/${rows.length} displayed zones observed · ${window.id}`);
      option.value = String(window.id);
      ui.evolutionWindow.append(option);
    });
    ui.evolutionWindow.value = state.windowId;
    if (!ui.evolutionWindow.value && recorded.length) ui.evolutionWindow.selectedIndex = 0;
    if (recorded.length < group.windows.length) ui.zoneEvolution.append(node("p", `Recorded NVTX detail is retained for ${recorded.length} representative ${recorded.length === 1 ? terms.singular : terms.plural}; compact summaries cover all ${group.windows.length}.`, "muted"));
    if (manifest.subset?.kind === "virtual-group") ui.zoneEvolution.append(node("p", "This export contains compact summaries; retained representative detail is available in the original report.", "muted"));
  }

  function eventDepth(event, map) {
    let depth = 0;
    let parent = event.parent_id;
    const seen = new Set([String(event.id)]);
    while (parent !== null && parent !== undefined && map.has(String(parent)) && !seen.has(String(parent)) && depth < 24) {
      seen.add(String(parent));
      depth += 1;
      parent = map.get(String(parent)).parent_id;
    }
    return depth;
  }

  function inView(timestamp) {
    const value = big(timestamp);
    return value >= state.viewStart && value < state.viewEnd;
  }

  const intervalBounds = new WeakMap();
  const sampleTimes = new WeakMap();

  function sampleInView(sample) {
    let value = sampleTimes.get(sample);
    if (value === undefined) {
      value = big(sample.timestamp_ns);
      sampleTimes.set(sample, value);
    }
    return value >= state.viewStart && value < state.viewEnd;
  }

  function overlapsView(item) {
    let bounds = intervalBounds.get(item);
    if (!bounds) {
      bounds = [big(item.start_ns), big(item.end_ns)];
      intervalBounds.set(item, bounds);
    }
    return bounds[1] > state.viewStart && bounds[0] < state.viewEnd;
  }

  function eventLane(event) {
    const start = String(event.global_tid ?? "unknown");
    const end = String(event.end_global_tid ?? start);
    if (event.nesting !== "async" || end === start) return start;
    const domain = String(event.domain_identity ?? event.domain ?? "unknown");
    const range = String(event.range_id ?? event.source_id ?? event.id ?? "unknown");
    return `async:${domain}:${range}:${start}→${end}`;
  }

  function recordLaneId(record) {
    return String(record.lane_id ?? eventLane(record));
  }

  function laneStateKey(laneId) {
    const source = manifest?.source || {};
    return JSON.stringify([source.sha256 || source.capture || "capture", state.detail?.process || "", laneId]);
  }

  function setupLanes(index = null) {
    if (!state.detail) { state.lanes = []; return; }
    const bands = state.detail.support_bands || [];
    const records = [...(state.detail.events || []), ...(state.detail.samples || []),
      ...(bands instanceof SupportRows ? [...bands.cells()].map(cell => cell.row) : bands)];
    const indexed = index && Array.isArray(index.lanes) ? index.lanes.filter((lane) => !state.collectorSeries.some((series) => series.lane_id === lane.id)) : [];
    const lanes = new Map(indexed.map((lane) => [String(lane.id), {
      ...lane,
      id: String(lane.id),
      label: lane.label || (lane.kind === "async" ? `Async range ${lane.id}` : `Thread ${lane.global_tid ?? lane.id}`),
      event_count: Number(lane.event_count) || 0,
      sample_count: Number(lane.sample_count) || 0,
    }]));
    records.forEach((record) => {
      const id = recordLaneId(record);
      const threadType = id === String(state.detail.global_tid) ? "Boundary thread" : "Thread";
      if (!lanes.has(id)) lanes.set(id, {
        id,
        label: id.startsWith("async:") ? `Async range ${id.slice(6)}` : `${threadType} ${id}`,
        order: lanes.size,
        kind: id.startsWith("async:") ? "async" : "thread",
        global_tid: record.global_tid,
        event_count: 0,
        sample_count: 0,
      });
    });
    if (!indexed.length) {
      (state.detail.events || []).forEach((record) => { lanes.get(recordLaneId(record)).event_count += 1; });
      (state.detail.samples || []).forEach((record) => { lanes.get(recordLaneId(record)).sample_count += 1; });
    }
    if (!index) {
      // Standalone subsets embed records without a detail index. Rebuild their
      // recorded GPU lanes so the main timeline keeps the same CUDA evidence.
      for (const kind of ["gpu_activities", "gpu_metrics", "gpu_memory"]) {
        (state.detail[kind] || []).forEach((record) => {
          if (record.lane_id === undefined || record.lane_id === null) return;
          const id = String(record.lane_id);
          if (!lanes.has(id)) lanes.set(id, {
            id, kind, order: lanes.size,
            label: record.lane_label || `GPU ${record.device_id ?? record.device_source_id ?? "unknown"} ${id}`,
            device_id: record.device_id, device_source_id: record.device_source_id,
            process: record.process, api: record.api, context_id: record.context_id,
            stream_id: record.stream_id, queue_id: record.queue_id,
            event_count: 0, sample_count: 0,
          });
          const lane = lanes.get(id);
          lane[`${kind}_count`] = Number(lane[`${kind}_count`] || 0) + 1;
        });
      }
    }
    const expandedLane = index?.lanes?.find((lane) => lane.expanded && lane.event_count > 0)
      || index?.lanes?.find((lane) => lane.event_count > 0)
      || index?.lanes?.find((lane) => lane.expanded);
    const boundary = String(expandedLane?.id ?? state.detail.global_tid ?? lanes.keys().next().value ?? "");
    const gpu = [...lanes.values()].find((lane) => Number(lane.gpu_activities_count) > 0)?.id;
    // Keep one real CUDA lane and the NVTX boundary near each other; expanding
    // every stream would hide the CPU context and eagerly load unrelated pages.
    const priority = (lane) => {
      if (lane.id === boundary) return 0;
      if (lane.id === gpu) return 1;
      return lane.event_count > 0 ? 2 : 3;
    };
    state.lanes = [...lanes.values()].sort((left, right) => priority(left) - priority(right)
      || Number(left.order || 0) - Number(right.order || 0) || left.id.localeCompare(right.id, undefined, { numeric: true })).map((lane) => {
      const key = laneStateKey(lane.id);
      const collapsed = collapseState.has(key) ? collapseState.get(key) : lane.id !== boundary && lane.id !== gpu;
      collapseState.set(key, collapsed);
      return { ...lane, collapsed };
    });
    layoutLanes();
  }

  function layoutLanes() {
    const lanes = new Map(state.lanes.map((lane) => [lane.id, lane]));
    const events = state.timelineEvents || state.detail?.events || [];
    const eventMap = state.timelinePaintData?.layoutEventMap || new Map(events.map((event) => [String(event.id), event]));
    uniqueRecords([...events, ...state.lanes.flatMap((lane) => lane.overview?.prominent_events || [])], "event").forEach((event) => {
      const lane = lanes.get(recordLaneId(event));
      if (lane) lane.eventRows = Math.max(lane.eventRows || 0, 1 + (Number.isInteger(event.depth) ? event.depth : eventDepth(event, eventMap)));
    });
    const bands = state.timelineBands || state.detail?.support_bands || [];
    if (bands instanceof SupportRows) for (const {page, row} of bands.cells()) {
      const lane = lanes.get(recordLaneId(row));
      const depth = Object.hasOwn(row, "frames") ? row.frames.length : page.compact.stack_table[row.stack_ref].length;
      if (lane) lane.stackRows = Math.max(lane.stackRows || 0, depth);
    }
    (bands instanceof SupportRows ? bands.extra : bands).forEach((band) => {
      const lane = lanes.get(recordLaneId(band));
      if (lane) lane.stackRows = Math.max(lane.stackRows || 0, 1 + (Number(band.depth) || 0));
    });
    let top = TIMELINE_RULER;
    state.laneLayout = state.lanes.filter(laneVisible).map((lane) => {
      const sampleTop = 12 + (lane.eventRows || 0) * 18;
      const stackTop = sampleTop + 24;
      let height = COLLAPSED_LANE_HEIGHT;
      if (!lane.collapsed) height = (state.timelineDensityLanes?.has(lane.id) || state.timelineSampleDensityLanes?.has(lane.id))
        ? Math.max(EXPANDED_LANE_HEIGHT, sampleTop + 40) : Math.max(EXPANDED_LANE_HEIGHT, stackTop + (lane.stackRows || 0) * 18 + 8);
      const item = { lane, top, height, sampleTop, stackTop, bottom: top + height };
      top += height;
      return item;
    });
    if (ui.timelineStage && ui.timelineScroll) ui.timelineStage.style.height = `${Math.max(top, ui.timelineScroll.clientHeight || 0)}px`;
  }

  function setLaneCollapsed(laneId, collapsed) {
    const lane = state.lanes.find((candidate) => candidate.id === laneId);
    if (!lane) return;
    lane.collapsed = collapsed;
    if (!collapsed) state.detailLane = lane.id;
    else if (state.detailLane === lane.id) state.detailLane = "";
    collapseState.set(laneStateKey(lane.id), collapsed);
    layoutLanes();
    renderSelection();
    renderInspector();
    scheduleTimelinePaint();
    if (state.detailIndex && (!collapsed || timelineLoadingRows.size || state.timelineDensityLanes?.size)) refreshViewportPages();
  }

  function laneVisible(lane) {
    return !state.focusedThread || lane.id === state.focusedThread
      || String(lane.global_tid) === state.focusedThread
      || Number(lane.gpu_activities_count || 0) > 0 || String(lane.kind || "").startsWith("gpu_");
  }

  function applyThreadId() {
    const value = ui.threadId.value.trim();
    const threads = [...new Set(state.lanes.filter((lane) => lane.kind === "thread")
      .map((lane) => String(lane.global_tid ?? lane.id)))];
    // Prefer exact global identity; a short TID must resolve unambiguously.
    let matches;
    if (threads.includes(value)) matches = [value];
    else matches = /^\d+$/.test(value) ? threads.filter((thread) => localThreadId(thread) === String(BigInt(value))) : [];
    if (value && matches.length !== 1) {
      ui.threadId.setCustomValidity(matches.length > 1
        ? "This TID belongs to multiple threads. Enter the full global thread ID."
        : "Thread not found in this window. Enter a recorded TID or global thread ID.");
      ui.threadId.reportValidity();
      return;
    }
    ui.threadId.setCustomValidity("");
    state.focusedThread = value ? matches[0] : "";
    ui.threadSelect.value = state.focusedThread;
    ui.threadSelect.dispatchEvent(new Event("change"));
    layoutLanes();
    if (state.focusedThread) revealThreadLane(state.focusedThread);
    else ui.timelineScroll.scrollTop = 0;
    scheduleTimelinePaint();
    if (state.detailIndex) refreshViewportPages();
  }

  function showAllNvtxThreads() {
    if (ui.allTimelineRanges.checked) {
      state.focusedThread = "";
      state.detailLane = "";
      ui.threadId.value = "";
      ui.threadId.setCustomValidity("");
      state.lanes.filter((lane) => lane.event_count > 0).forEach((lane) => {
        lane.collapsed = false;
        collapseState.set(laneStateKey(lane.id), false);
      });
      ui.threadSelect.value = "";
      ui.threadSelect.dispatchEvent(new Event("change"));
      const first = state.lanes.find((lane) => lane.event_count > 0);
      if (first) scrollToLane(first.id);
    }
    renderAll();
    if (state.detailIndex) refreshViewportPages();
  }

  function localThreadId(globalTid) {
    const value = String(globalTid ?? "");
    return /^\d+$/.test(value) ? String(BigInt(value) % (1n << 24n)) : null;
  }

  function scrollToLane(laneId, offset = 7) {
    const layout = state.laneLayout.find((item) => item.lane.id === laneId);
    if (!layout) return;
    ui.timelineScroll.scrollTop = ui.timelineStage.offsetTop
      + Math.max(0, layout.top + offset - TIMELINE_RULER - 8);
    scheduleTimelinePaint();
  }

  function revealThreadLane(thread) {
    if (!thread) return;
    const lane = state.lanes.find((item) => item.id === thread)
      || state.lanes.find((item) => item.kind === "thread" && String(item.global_tid) === thread);
    if (!lane) return;
    setLaneCollapsed(lane.id, false);
    scrollToLane(lane.id);
  }

  function threadMatches(item) {
    return !state.thread || eventLane(item) === state.thread;
  }

  function queryMatches(text, query = state.query) {
    return Boolean(query) && String(text || "").toLocaleLowerCase().includes(query);
  }

  function eventQueryMatches(event, query = state.query) {
    return Boolean(query) && queryMatches([
      event.label,
      event.id,
      event.source_id,
      event.domain,
    ].filter(Boolean).join(" "), query);
  }

  function sampleQueryMatches(sample, query = state.query) {
    return matchesSampleSource(sample) && Boolean(query) && queryMatches([
      sample.id,
      sample.source_id,
      ...(sample.frames || []).flatMap((frame) => [
        frameLabel(frame),
        frame.symbol, frame.file, frame.line, frameSourceLocation(frame),
        frame.module,
        frame.module_identity,
        frame.ip,
      ]),
    ].filter(Boolean).join(" "), query);
  }

  function supportBandQueryMatches(band, query = state.query) {
    const frame = band.frame || {};
    return matchesSampleSource(band) && Boolean(query) && queryMatches([
      band.label,
      frameLabel(frame),
      frame.symbol, frame.file, frame.line, frameSourceLocation(frame),
      frame.module,
      frame.module_identity,
      frame.ip,
    ].filter(Boolean).join(" "), query);
  }

  function summaryRowQueryMatches(row) {
    return Boolean(state.query) && queryMatches(`${row.key || ""} ${row.label || ""} ${row.detail || ""}`);
  }

  function takeRecords(buckets, limit) {
    const result = [];
    for (const bucket of buckets) {
      for (const record of bucket) {
        if (result.length === limit) return result;
        result.push(record);
      }
    }
    return result;
  }

  function eventsForDom(events) {
    if (events.length <= MAX_RENDERED_EVENTS) return events;
    const selected = [];
    const matches = [];
    const hot = [];
    const ordinary = [];
    const hotIds = new Set((state.detail.hot_path || []).map(String));
    events.forEach((event) => {
      if (String(event.id) === state.eventId) selected.push(event);
      else if (eventQueryMatches(event)) matches.push(event);
      else if (hotIds.has(String(event.id))) hot.push(event);
      else ordinary.push(event);
    });
    return takeRecords([selected, matches, hot, ordinary], MAX_RENDERED_EVENTS);
  }

  function samplesForDom(samples) {
    if (samples.length <= MAX_RENDERED_SAMPLES) return samples;
    const selected = [];
    const matches = [];
    const ordinary = [];
    samples.forEach((sample) => {
      if (String(sample.id) === state.sampleId) selected.push(sample);
      else if (sampleQueryMatches(sample)) matches.push(sample);
      else ordinary.push(sample);
    });
    return takeRecords([selected, matches, ordinary], MAX_RENDERED_SAMPLES);
  }

  function supportBandsForDom(bands) {
    if (Array.isArray(bands) && bands.length <= MAX_RENDERED_SUPPORT_BANDS) return bands;
    const selected = [];
    const matches = [];
    const ordinary = [];
    bands.forEach((band) => {
      let bucket = selected;
      if (!state.sampleId || !(band.sample_ids || []).some((id) => String(id) === state.sampleId)) {
        bucket = supportBandQueryMatches(band) ? matches : ordinary;
      }
      if (bucket.length < MAX_RENDERED_SUPPORT_BANDS) bucket.push(band);
    });
    return takeRecords([selected, matches, ordinary], MAX_RENDERED_SUPPORT_BANDS);
  }

  function summaryRowsForDom(rows) {
    if (rows.length <= MAX_RENDERED_SUMMARY_ROWS) return rows;
    const matches = [];
    const ordinary = [];
    rows.forEach((row) => (summaryRowQueryMatches(row) ? matches : ordinary).push(row));
    return takeRecords([matches, ordinary], MAX_RENDERED_SUMMARY_ROWS);
  }

  function visibleEvents(records = currentAnalysisScope()?.events || []) {
    return records.filter((event) => overlapsView(event) && threadMatches(event));
  }

  function visibleSamples(records = currentAnalysisScope()?.samples || []) {
    return records.filter((sample) => matchesSampleSource(sample) && sampleInView(sample) && threadMatches(sample));
  }

  function matchesSampleSource(record) {
    return (record.kind || "periodic-cpu") === state.sampleKind;
  }

  function sampleSourceLabel() {
    return state.sampleKind === "periodic-python" ? "Python" : "native CPU";
  }

  function visibleSupportBands(records = currentAnalysisScope()?.bands || []) {
    return (records instanceof SupportRows ? records.filterCells.bind(records) : records.filter.bind(records))((band) =>
      matchesSampleSource(band) && overlapsView(band) && (!state.thread || String(band.global_tid ?? "unknown") === state.thread)
    );
  }

  function renderOverview() {
    ui.overview.replaceChildren();
    const groups = visibleGroups();
    if (!groups.length) {
      ui.overview.append(node("p", "No groups match these filters.", "empty"));
      return;
    }
    const primary = groups.filter((group) => !group.windows.every(isObservedInterval));
    const observed = groups.filter((group) => group.windows.every(isObservedInterval));
    for (const [rows, fallback] of [[primary, false], [observed, true]]) {
      if (!rows.length) continue;
      const table = node("table");
      const header = node("tr");
      [fallback ? "Observed interval" : "Boundary", "Occurrences", "Median elapsed", "P95 elapsed"].forEach((label) => {
        const cell = node("th", label);
        cell.scope = "col";
        header.append(cell);
      });
      const head = node("thead");
      head.append(header);
      const body = node("tbody");
      rows.forEach((group) => {
        const window = group.windows[0];
        const display = boundaryDisplay(window);
        const terms = kindTerms(window);
        const selected = group.key === state.groupKey;
        const row = node("tr", null, "window-group");
        row.dataset.groupKey = group.key;
        row.classList.toggle("selected", selected);
        const name = node("td");
        const button = node("button", display.label, "group-select");
        button.type = "button";
        button.setAttribute("aria-current", String(selected));
        let action = "inspect the observed interval nearest the median";
        if (!fallback) action = virtualMode() ? "summarize recorded " + terms.plural : "inspect the recorded occurrence nearest the median";
        button.title = `${windowContextText(window)}; ${action}; domain identity ${window.domain_identity ?? "unknown"}`;
        button.addEventListener("click", () => selectGroup(group));
        const context = node("span", `${display.boundary} · ${window.cohort || "unclassified"}${window.cohort_inferred ? " (inferred)" : ""} · ${windowContextParts(window).join(" · ")}`, "group-context");
        const gpuCount = Number(group.representative.evidence_counts?.gpu_activities || 0);
        const cudaCount = Number(group.representative.evidence_counts?.cuda_api || 0);
        if (gpuCount || cudaCount) context.append(node("span", ` · ${gpuCount ? gpuCount + " GPU activities" : cudaCount + " CUDA host calls"} in recorded occurrence`));
        // Identical names on different threads/processes must remain visibly distinct.
        if (groups.some((other) => other !== group && other.windows[0].label === window.label)) context.append(document.createTextNode(` · process ${window.process ?? "unknown"} / thread ${window.global_tid ?? "unknown"} · domain ${window.domain ?? "unknown"} (${window.domain_identity ?? "unknown identity"})`));
        name.append(button, context);
        const median = node("td", medianDurationText(group.medianTwice), "metric");
        const originalCount = group.v3Metadata?.coverage?.original_window_count;
        median.title = `${group.medianTwice / 2n}${group.medianTwice % 2n ? ".5" : ""} ns; median of ${originalCount ?? (group.window_count || group.windows.length)} ${fallback ? "observed interval" : "boundary"} durations`;
        const p95 = node("td", durationText(group.p95), "metric");
        p95.title = `Nearest-rank 95th percentile${originalCount ? " of " + originalCount + " original boundary durations" : ""}`;
        row.append(name, node("td", originalCount ?? (group.window_count || group.windows.length), "metric"), median, p95);
        body.append(row);
      });
      table.append(head, body);
      if (fallback) {
        const details = node("details");
        details.open = !primary.length || Boolean(ui.groupSearch.value.trim())
          || rows.some((group) => group.key === state.groupKey);
        details.append(node("summary", `Other observed process activity (${rows.length} groups)`), table);
        ui.overview.append(details);
      } else ui.overview.append(table);
    }
  }

  function renderProvenance() {
    const detail = state.detail;
    const summary = selectedWindowSummary();
    ui.provenance.replaceChildren();
    addDefinition(ui.provenance, "Capture", sourceText());
    addDefinition(ui.provenance, "Boundary", `${detail.label || detail.id} (${detail.mode || "time window"})`);
    addDefinition(ui.provenance, "Cohort", `${detail.cohort || "unclassified"}${detail.cohort_inferred ? " (inferred)" : ""}`);
    addDefinition(ui.provenance, "Invocation", detail.invocation || "unknown");
    addDefinition(ui.provenance, "Test / workload", `${detail.test || "unknown"} / ${detail.workload || "unknown"}`);
    addDefinition(ui.provenance, "Worker / cache pass", `${detail.worker || "unknown"} / ${detail.cache_pass || "unknown"}`);
    addDefinition(ui.provenance, "Ownership / boundary rule", `${detail.ownership_source || "unknown"} / ${detail.boundary_rule || "unknown"}`);
    addDefinition(ui.provenance, "Process / boundary thread", `${processText(detail)} / ${detail.global_tid || "all threads"}`);
    addDefinition(ui.provenance, "Viewer detail cache", `${DETAIL_PAGE_CACHE_BYTES / 1024 ** 2} MiB decoded pages`);
    addDefinition(ui.provenance, "Active thread filter", state.thread ? `thread ${state.thread}` : "all threads");
    addDefinition(ui.provenance, "Source", detail.boundary_source || summary.boundary_source || "explicit time interval");
    addDefinition(ui.provenance, "Exact interval", `[${detail.start_ns}, ${detail.end_ns}) ns`);
    const extraction = manifest.scope || {};
    addDefinition(
      ui.provenance,
      "Extraction scope",
      `${extraction.process ? "process " + extraction.process + "; " : ""}${extraction.start_ns || extraction.end_ns ? "[" + (extraction.start_ns || "start") + ", " + (extraction.end_ns || "end") + ") ns; " : ""}limits ${extraction.max_events ?? "unlimited"} events / ${extraction.max_samples || "unknown"} samples`,
    );
    const sampling = manifest.sampling || {};
    addDefinition(ui.provenance, "CPU sampling", manifest.capabilities?.cpu_sampling === false ? "not collected" : `${sampling.period || "unknown"} ${sampling.unit || "period units"}`);
    if (viewerRelease?.build_id) addDefinition(ui.provenance, "Viewer build", viewerRelease.build_id);
    renderCaptureHealth();
  }

  function renderCaptureHealth() {
    const detail = state.detail || {};
    const warnings = allWarnings();
    ui.warningList.replaceChildren(...warnings.map((warning) => node("li", warning)));
    ui.diagnosticList.replaceChildren(...[...new Set((manifest.diagnostics || []).map(diagnosticText))].map((message) => node("li", message)));
    const diagnostics = (manifest.diagnostics || []).filter(isWarning);
    const health = [];
    if (diagnostics.some((item) => /NVTX/i.test(diagnosticText(item)))) health.push("NVTX collection warnings");
    const otherWarnings = new Set(diagnostics.filter((item) => !/NVTX/i.test(diagnosticText(item))).map(diagnosticText));
    if (otherWarnings.size) health.push(`${otherWarnings.size} other capture warnings`);
    if (manifest.capabilities?.cpu_sampling === false) health.push("CPU samples unavailable");
    else if (manifest.capabilities?.cpu_stacks === false) health.push("CPU stacks unavailable");
    const excluded = Object.values(manifest.exclusions || {}).reduce((sum, value) => sum + big(value), 0n);
    if (excluded) health.push(`${excluded} records excluded`);
    if ((detail.warnings || []).length || detail.cohort_inferred || detail.mode === "render-present") health.push("Selected scope has evidence limits");
    ui.healthSummary.textContent = `${health.join(" · ") || "Capture details"} · Details`;
    ui.warningBox.classList.toggle("has-warnings", warnings.length > 0);
  }

  function renderWarningsAndCounts(scope, rendered, summary) {
    const { events, samples, bands } = scope;
    const analysis = currentAnalysisScope() || { events: [], samples: [] };
    const indexed = state.detailIndex ? inspectorDescriptors() : null;
    const totalEvents = indexed ? indexed.reduce((sum, page) => sum + Number(page.event_count || 0), 0) : analysis.events.length;
    const totalSamples = indexed ? indexed.reduce((sum, page) => sum + Number(page.sample_count || 0), 0) : analysis.samples.length;
    let matches = 0;
    if (state.query) matches = state.searchReadyQuery === state.query
      ? state.searchMatches.events.length + state.searchMatches.samples.length + state.searchMatches.bands.length
      : events.filter(row => eventQueryMatches(row)).length + samples.filter(row => sampleQueryMatches(row)).length + bands.filter(row => supportBandQueryMatches(row)).length;
    const limited = rendered.events.length < events.length
      || rendered.samples.length < samples.length
      || rendered.bands.length < bands.length
      || rendered.functions.length < summary.functions.length
      || rendered.modules.length < summary.modules.length;
    const counts = [`${events.length}/${totalEvents} recorded NVTX ranges in this thread/viewport`];
    if (totalSamples) counts.push(`${samples.length} eligible ${sampleSourceLabel()} samples in this thread/viewport`);
    if (state.query) counts.push(`${matches} highlighted search matches; sample denominators unchanged`);
    if (limited) counts.push(`Display limit: ${rendered.events.length}/${events.length} ranges, ${rendered.samples.length}/${samples.length} samples, ${rendered.bands.length}/${bands.length} support bands, ${rendered.functions.length}/${summary.functions.length} functions, ${rendered.modules.length}/${summary.modules.length} modules. All records remain available to search, summarize and export`);
    ui.filterCounts.textContent = counts.join(" · ");
    ui.filterCounts.dataset.completeAnalysisText = ui.filterCounts.textContent;
    if (limited) ui.healthSummary.textContent += " · Display limited";
  }

  function recordedPhases(events) {
    const budgetIds = new Set((state.detail.phase_budget?.phases || []).map((phase) => String(phase.id)));
    const totals = new Set((Array.isArray(state.detail.subwindows) ? state.detail.subwindows : []).filter((window) => window.mode === "delmia-total"
      || (window.mode === "joint-control-total" && window.boundary_rule === "joint-control-marker")).map((window) => String(window.boundary_source)));
    return events.filter((event) => budgetIds.has(String(event.id))).flatMap((event) => {
      if (!totals.has(String(event.id))) return [event];
      const children = events.filter((child) => String(child.parent_id) === String(event.id)
        && child.domain_identity === event.domain_identity && child.domain === event.domain
        && eventLane(child) === eventLane(event));
      return children.length ? children : [event];
    });
  }

  function compactTimelineEvents(events) {
    const phases = recordedPhases(events);
    const phaseLanes = new Set(phases.map(recordLaneId));
    // Phase budgets cover only some lanes; keep the other lanes' recorded ranges.
    return [...phases, ...events.filter((event) => !phaseLanes.has(recordLaneId(event)))];
  }

  function renderRankedZones(events) {
    ui.rankedZones.replaceChildren();
    const candidates = recordedPhases(events);
    const rows = new Map();
    (candidates.length ? candidates : events.filter((event) => String(event.id) !== String(state.detail.boundary_source))).forEach((event) => {
      const key = JSON.stringify([event.label, event.domain_identity, event.domain, eventLane(event)]);
      const row = rows.get(key) || { event, count: 0, inclusive: 0n, self: 0n, matched: false };
      const start = clamp(big(event.start_ns), state.viewStart, state.viewEnd);
      const end = clamp(big(event.end_ns), state.viewStart, state.viewEnd);
      row.count += 1;
      row.inclusive += end - start;
      if (row.self === null || event.self_ns === null || event.self_ns === undefined || start !== big(event.start_ns) || end !== big(event.end_ns)) row.self = null;
      else row.self += big(event.self_ns);
      row.matched ||= eventQueryMatches(event);
      if (String(event.id) === state.eventId) row.event = event;
      rows.set(key, row);
    });
    if (!rows.size) {
      ui.rankedZones.append(node("p", "No recorded zones in this thread/viewport.", "empty"));
      return;
    }
    const ordered = [...rows.values()].sort((a, b) => compareBig(b.inclusive, a.inclusive));
    ui.rankedZones.append(node("p", `${candidates.length ? "Recorded phases" : "Recorded zones"} in this occurrence · inclusive costs can overlap; uninstrumented gaps remain outside these rows.`, "muted"));
    const table = node("table");
    const head = node("thead");
    const header = node("tr");
    ["Zone", "Calls", "Inclusive", "Instrumented self", "Elapsed / viewport"].forEach((label) => {
      const cell = node("th", label);
      cell.scope = "col";
      header.append(cell);
    });
    head.append(header);
    const body = node("tbody");
    ordered.slice(0, MAX_RENDERED_SUMMARY_ROWS).forEach((row) => {
      const tr = node("tr");
      tr.classList.toggle("search-match", row.matched);
      const label = node("td");
      const fullLabel = String(row.event.label || "[Unlabeled range]");
      const prefix = boundaryDisplay(state.detail).prefix;
      const button = node("button", prefix && fullLabel.startsWith(prefix) ? fullLabel.slice(prefix.length).replaceAll("_", " ") : fullLabel);
      button.type = "button";
      button.title = `${fullLabel}; inspect a recorded call; domain ${row.event.domain || "unknown"}, thread ${eventLane(row.event)}`;
      button.addEventListener("click", () => selectEvent(String(row.event.id), true, row.event));
      label.append(button);
      const elapsedPercent = Number(row.inclusive * 10_000n / (state.viewEnd - state.viewStart || 1n)) / 100;
      const share = node("td", `${elapsedPercent.toFixed(1)}%`, "percent");
      share.title = "Inclusive elapsed time / selected viewport duration. Ranges can overlap; this is not CPU utilization.";
      share.append(costBar(elapsedPercent));
      tr.append(label, node("td", row.count), node("td", durationText(row.inclusive)), node("td", row.self === null ? "Unknown" : durationText(row.self)), share);
      body.append(tr);
    });
    table.append(head, body);
    ui.rankedZones.append(table);
    if (ordered.length > MAX_RENDERED_SUMMARY_ROWS) ui.rankedZones.append(node("p", `Showing ${MAX_RENDERED_SUMMARY_ROWS}/${ordered.length} zone groups; use the timeline or raw hierarchy for individual ranges.`, "muted"));
  }

  function renderTree(events) {
    ui.tree.replaceChildren();
    ui.tree.classList.toggle("empty", events.length === 0);
    if (!events.length) {
      ui.tree.textContent = "No recorded NVTX intervals in the selected scope.";
      return;
    }
    const map = new Map((state.detail.events || []).map((event) => [String(event.id), event]));
    const hot = new Set((state.detail.hot_path || []).map(String));
    const sorted = events.slice().sort((a, b) => {
      const startOrder = compareBig(big(a.start_ns), big(b.start_ns));
      return startOrder || String(a.source_id).localeCompare(String(b.source_id), undefined, { numeric: true });
    });
    sorted.forEach((event) => {
      const button = node("button", null, "tree-row");
      button.type = "button";
      const depth = Number.isInteger(event.depth) ? event.depth : eventDepth(event, map);
      button.style.paddingInlineStart = `${.65 + depth * 1.15}rem`;
      button.classList.toggle("hot-path", hot.has(String(event.id)));
      button.classList.toggle("selected", String(event.id) === state.eventId);
      button.classList.toggle("search-match", eventQueryMatches(event));
      button.setAttribute("aria-pressed", String(String(event.id) === state.eventId));
      button.append(
        node("span", event.label || "[Unlabeled range]", "label"),
        node("span", `inclusive ${durationText(big(event.end_ns) - big(event.start_ns))}`, "metric"),
        node("span", event.self_ns === null || event.self_ns === undefined ? "self unknown" : `self ${durationText(event.self_ns)}`, "metric"),
      );
      button.addEventListener("click", () => selectEvent(String(event.id), true, event));
      ui.tree.append(button);
    });
    [...hot].filter((id) => id.startsWith("unattributed:")).forEach((id) => {
      const parent = map.get(id.slice("unattributed:".length));
      const row = node("div", null, "tree-row residual");
      let depth = 0;
      if (parent) depth = Number.isInteger(parent.depth) ? parent.depth : eventDepth(parent, map);
      row.style.paddingInlineStart = `${1.8 + depth * 1.15}rem`;
      row.append(
        node("span", `Unattributed/detail unavailable${parent ? " after " + parent.label : ""}`, "label"),
        node("span", parent?.self_ns !== null && parent?.self_ns !== undefined ? durationText(parent.self_ns) : "unknown", "metric"),
        node("span", "NVTX residual", "metric"),
      );
      ui.tree.append(row);
    });
  }

  function trackPosition(startValue, endValue) {
    const start = clamp(big(startValue), state.viewStart, state.viewEnd);
    const end = clamp(big(endValue), state.viewStart, state.viewEnd);
    const left = percent(start, state.viewStart, state.viewEnd);
    return { left, width: Math.max(.18, percent(end, state.viewStart, state.viewEnd) - left) };
  }

  function buildTimelinePageGroups(records, pageBounds) {
    if (records.bands instanceof SupportRows) return null;
    const groups = new Map();
    for (const kind of ["events", "samples", "bands", "gpu"]) {
      for (const record of records[kind]) {
        const id = String(record.page_id || "");
        const bounds = pageBounds.get(id);
        if (!bounds) return null;
        if (!groups.has(id)) groups.set(id, { ...bounds, events: [], samples: [], bands: [], gpu: [] });
        groups.get(id)[kind].push(record);
      }
    }
    return [...groups.values()];
  }

  function timelinePageRecords(groups, start, end) {
    const records = { events: [], samples: [], bands: [], gpu: [] };
    groups.forEach((group) => {
      if (group.end <= start || group.start >= end) return;
      for (const kind of ["events", "samples", "bands", "gpu"]) records[kind].push(...group[kind]);
    });
    return records;
  }

  function renderTimeline(events, samples, bands) {
    const previousDensity = state.timelinePaintData?.sampleDensityLanes;
    if (state.timelinePaintData?.sampleDensityOwner === state.timelineSampleDensityLanes) {
      for (const id of previousDensity || []) state.timelineSampleDensityLanes.delete(id);
    }
    state.timelineProjectionRows = null;
    state.timelineEvents = events;
    state.timelineSamples = samples;
    state.timelineBands = bands;
    const lanes = new Map();
    const add = (records, kind, laneId) => records.forEach((record) => {
      const id = laneId(record);
      if (!lanes.has(id)) lanes.set(id, { events: [], samples: [], bands: [], gpu: [] });
      lanes.get(id)[kind].push(record);
    });
    add(events, "events", recordLaneId);
    add(samples, "samples", recordLaneId);
    if (bands instanceof SupportRows) {
      const ids = new Set([...bands.pages.map(page => String(page.lane_id ?? page.compact.entries[0].lane_id)), ...bands.extra.map(recordLaneId)]);
      for (const id of ids) {
        if (!lanes.has(id)) lanes.set(id, { events: [], samples: [], bands: [], gpu: [] });
        lanes.get(id).bands = bands.filterCells(row => recordLaneId(row) === id);
      }
    } else add(bands, "bands", recordLaneId);
    add(timelineGpuActivities(), "gpu", (record) => String(record.lane_id));
    const pageBounds = state.detailIndex && new Map(state.detailIndex.pages.map((page) =>
      [String(page.id), { start: big(page.start_ns), end: big(page.end_ns) }]));
    const pageLanes = pageBounds && new Map([...lanes].map(([id, records]) =>
      [id, buildTimelinePageGroups(records, pageBounds)]));
    state.timelinePaintData = {
      lanes,
      pageLanes,
      layoutEventMap: new Map(events.map((event) => [String(event.id), event])),
      eventMap: new Map((state.detail.events || []).map((event) => [String(event.id), event])),
      hot: new Set((state.detail.hot_path || []).map(String)),
      leafDepths: new Map([...(state.detail.samples || []), ...samples]
        .map((sample) => [String(sample.id), (sample.frames || []).length - 1])),
    };
    detailPages.trim();
    if (previousDensity?.size) setTimelineCoverage();
    layoutLanes();
    const empty = state.lanes.length === 0;
    ui.timeline.classList.toggle("empty", empty);
    ui.timeline.setAttribute("aria-label", empty
      ? "Recorded timeline. This retained occurrence contains no NVTX intervals, CPU samples, or support bands."
      : "Recorded timeline. Use the gesture and keyboard help above for navigation controls.");
    scheduleTimelinePaint();
  }

  function scheduleTimelinePaint() {
    state.hitRegions = [];
    if (!ui.timelineCanvas || !state.detail || timelineFrame) return;
    const schedule = globalThis.requestAnimationFrame || ((callback) => setTimeout(callback, 0));
    timelineFrame = schedule(() => {
      timelineFrame = 0;
      drawTimeline();
      renderCollector();
    });
  }

  function timelineMetrics() {
    const width = Math.max(1, ui.timelineSurface.clientWidth || ui.timeline.clientWidth || 1);
    const height = Math.max(1, ui.timelineSurface.clientHeight || ui.timelineScroll.clientHeight || 1);
    const plotLeft = Math.min(TIMELINE_GUTTER, Math.max(80, width * .4));
    return { width, height, plotLeft, plotWidth: Math.max(1, width - plotLeft - 8) };
  }

  function timeForCanvasX(clientX) {
    const rect = ui.timelineCanvas.getBoundingClientRect();
    const metrics = timelineMetrics();
    const x = clamp(Math.round(clientX - rect.left - metrics.plotLeft), 0, Math.round(metrics.plotWidth));
    return state.viewStart + (state.viewEnd - state.viewStart) * BigInt(x) / BigInt(Math.max(1, Math.round(metrics.plotWidth)));
  }

  function canvasXForTime(value, metrics) {
    return metrics.plotLeft + percent(big(value), state.viewStart, state.viewEnd) / 100 * metrics.plotWidth;
  }

  function laneOverviewValues(lane) {
    const overview = lane.overview || {};
    const sourceCounts = overview.sample_counts_by_source?.[state.sampleKind]
      || (state.sampleKind === "periodic-cpu" ? overview.sample_counts : []) || [];
    const count = Number(overview.bin_count) || Math.max((overview.event_counts || []).length, (overview.sample_counts || []).length);
    if (!count) return [];
    const start = big(overview.start_ns ?? state.detail.start_ns);
    const end = big(overview.end_ns ?? state.detail.end_ns);
    const span = end - start;
    return Array.from({ length: count }, (_, index) => ({
      start: start + span * BigInt(index) / BigInt(count),
      end: start + span * BigInt(index + 1) / BigInt(count),
      events: Number((overview.event_counts || [])[index]) || 0,
      samples: Number(sourceCounts[index]) || 0,
      coverage: big((overview.event_coverage_ns || [])[index] || 0),
    }));
  }

  function drawLaneDensity(context, lane, y, height, metrics, events, samples) {
    const bins = laneOverviewValues(lane);
    if (bins.length) {
      const maxEvents = Math.max(1, ...bins.map((bin) => bin.events));
      const maxSamples = Math.max(1, ...bins.map((bin) => bin.samples));
      bins.filter((bin) => bin.end > state.viewStart && bin.start < state.viewEnd).forEach((bin) => {
        const left = canvasXForTime(bin.start, metrics);
        const right = canvasXForTime(bin.end, metrics);
        if (bin.events || bin.coverage) {
          context.fillStyle = `rgba(79,145,217,${.22 + .68 * bin.events / maxEvents})`;
          context.fillRect(left, y + 10, Math.max(1, right - left), Math.max(4, height * .38));
        }
        if (bin.samples) {
          context.fillStyle = `rgba(225,173,61,${.25 + .7 * bin.samples / maxSamples})`;
          context.fillRect(left, y + height * .63, Math.max(1, right - left), Math.max(3, height * .2));
        }
      });
      return;
    }
    context.fillStyle = "rgba(79,145,217,.62)";
    events.forEach((event) => {
      const left = canvasXForTime(event.start_ns, metrics);
      const right = canvasXForTime(event.end_ns, metrics);
      context.fillRect(left, y + 9, Math.max(1, right - left), Math.max(5, height * .38));
    });
    context.fillStyle = "rgba(225,173,61,.76)";
    samples.forEach((sample) => context.fillRect(canvasXForTime(sample.timestamp_ns, metrics), y + height * .64, 2, Math.max(3, height * .18)));
  }

  function timelineLabelRuns(items, maxGap = 0n) {
    const runs = [];
    items.slice().sort((a, b) => a.top - b.top || compareBig(a.start, b.start) || compareBig(a.end, b.end)).forEach((item) => {
      const previous = runs.at(-1);
      if (previous && previous.top === item.top && previous.key === item.key
        && previous.end <= item.start && item.start - previous.end <= maxGap
        && previous.joinable !== false && item.joinable !== false
        && (!previous.band && !item.band || previous.band && item.band
          && previous.band.frame?.identity === item.band.frame?.identity
          && previous.band.frame?.module_identity === item.band.frame?.module_identity
          && JSON.stringify(previous.band.prefix) === JSON.stringify(item.band.prefix))) {
        previous.end = item.end;
        previous.priority = Math.max(previous.priority || 0, item.priority || 0);
      } else runs.push({ ...item });
    });
    return runs;
  }

  function fitTimelineLabel(context, label, width) {
    if (context.measureText(label).width <= width) return label;
    const ellipsis = "…";
    if (context.measureText(ellipsis).width > width) return "";
    const characters = Array.from(label);
    let low = 0, high = characters.length;
    while (low < high) {
      const middle = Math.ceil((low + high) / 2);
      if (context.measureText(characters.slice(0, middle).join("") + ellipsis).width <= width) low = middle;
      else high = middle - 1;
    }
    return characters.slice(0, low).join("") + ellipsis;
  }

  function drawTimelineLabels(context, items, metrics) {
    context.font = "11px system-ui, sans-serif";
    // Share only text across visually adjacent cells. Their gaps, outlines and
    // hit targets remain separate; zooming exposes the gaps at their exact times.
    const labelGap = (state.viewEnd - state.viewStart) * 4n / BigInt(Math.ceil(metrics.plotWidth));
    // Different NVTX domains can occupy the same depth row. Reserve measured
    // text space, rather than painting their labels over one another. Prefer
    // selected/highlighted evidence, then the more specific (shorter) interval.
    const occupied = new Map();
    timelineLabelRuns(items, labelGap).sort((a, b) =>
      (b.priority || 0) - (a.priority || 0)
      || compareBig(a.end - a.start, b.end - b.start)
      || compareBig(a.start, b.start) || a.key.localeCompare(b.key)
    ).forEach((item) => {
      const left = Math.max(metrics.plotLeft, canvasXForTime(item.start, metrics));
      const right = Math.min(metrics.plotLeft + metrics.plotWidth, canvasXForTime(item.end, metrics));
      if (right - left < 14 || item.top + 15 < TIMELINE_RULER || item.top > metrics.height) return;
      const text = fitTimelineLabel(context, item.label, right - left - 5);
      if (!text) return;
      const textStart = left + 3;
      const textEnd = textStart + context.measureText(text).width;
      const row = occupied.get(item.top) || [];
      if (row.some(([start, end]) => textStart < end + 4 && textEnd + 4 > start)) return;
      row.push([textStart, textEnd]);
      occupied.set(item.top, row);
      context.save();
      context.beginPath();
      context.rect(left + 2, item.top, right - left - 4, 15);
      context.clip();
      // Keep record dividers visible above/below text, including across a shared label.
      context.lineWidth = 3;
      context.strokeStyle = presentationColors["plot-lane"] || "#121b25";
      context.strokeText(text, left + 3, item.top + 8);
      context.fillStyle = "#fff";
      context.fillText(text, left + 3, item.top + 8);
      context.restore();
    });
  }

  function visibleGpuActivities(records) {
    return records.filter((record) => (!state.gpuDevice || String(record.device_id) === state.gpuDevice)
      && (!state.gpuLane || String(record.lane_id) === state.gpuLane)
      && big(record.end_ns) > state.viewStart && big(record.start_ns) < state.viewEnd);
  }

  function gpuDensityBin(time, start, end) {
    return Number((clamp(big(time), start, end - 1n) - start) * 128n / (end - start || 1n));
  }

  function drawNvtxRanges(context, events, y, eventMap, hot, metrics, labels) {
    events.forEach((event) => {
      const left = canvasXForTime(event.start_ns, metrics);
      const right = canvasXForTime(event.end_ns, metrics);
      const depth = Number.isInteger(event.depth) ? event.depth : eventDepth(event, eventMap);
      const top = y + 7 + depth * 18;
      if (top + 15 < TIMELINE_RULER || top > metrics.height) return;
      const width = Math.max(2, right - left);
      context.fillStyle = hot.has(String(event.id)) ? "#456d15" : "#255f96";
      context.fillRect(left, top, width, 15);
      let stroke = "#b9ef5f";
      if (String(event.id) !== state.eventId) stroke = eventQueryMatches(event) ? "#ff78bc" : "#86b6e8";
      context.strokeStyle = stroke;
      context.lineWidth = String(event.id) === state.eventId || eventQueryMatches(event) ? 2 : 1;
      context.strokeRect(left, top, width, 15);
      let priority = 2;
      if (String(event.id) !== state.eventId) priority = eventQueryMatches(event) ? 1 : 0;
      labels.push({ start: big(event.start_ns), end: big(event.end_ns), top,
        key: JSON.stringify([event.label, event.domain_identity, event.domain, event.parent_id, event.nesting, event.event_type]),
        label: event.label || "[Unlabeled range]",
        priority });
      state.hitRegions.push({ type: "event", id: String(event.id), record: event, x: left, y: top, width, height: 15 });
    });
  }

  function drawTimelineRuler(context, metrics) {
    for (let tick = 0; tick <= 10; tick += 1) {
      const x = metrics.plotLeft + metrics.plotWidth * tick / 10;
      context.beginPath();
      context.moveTo(x, TIMELINE_RULER - 6);
      context.lineTo(x, metrics.height);
      context.stroke();
      // Keep the origin at the retained window start: panning must move the
      // time labels along with the activity overview and exact detail lanes.
      const offset = state.viewStart - big(state.detail.start_ns);
      if (tick < 10) context.fillText(durationText(offset + (state.viewEnd - state.viewStart) * BigInt(tick) / 10n), x + 3, 12);
    }
  }

  function timelineDepthBand(layout, scrollTop, metrics) {
      const y = layout.top - scrollTop;
      return [Math.ceil((TIMELINE_RULER - y - layout.stackTop - 15) / 18),
        Math.floor((metrics.height - y - layout.stackTop) / 18),
        y + layout.sampleTop + 16 >= TIMELINE_RULER && y + layout.sampleTop <= metrics.height];
  }

  function timelineSupportProjection(bands, lane, depths) {
    if (!(bands instanceof SupportRows)) return bands;
    if (state.timelinePaintData.supportProjections.has(lane.id)) return state.timelinePaintData.supportProjections.get(lane.id);
    return collectSupportForPaint(bands, ...depths);
  }

  function timelineLaneData(layout, records, metrics, depths) {
    const { lane } = layout;
    const events = (records?.events || []).filter(overlapsView);
    const visibleSamples = (records?.samples || []).filter(sampleInView);
    let sampleDensity = state.timelinePaintData.pendingSamples && lane.sample_count > 0
      || state.timelineSampleDensityLanes?.has(lane.id)
      || visibleSamples.length > metrics.plotWidth * 4;
    let samples = sampleDensity ? [] : visibleSamples;
    const laneBands = records?.bands || [];
    let bands = [];
    if (!sampleDensity) bands = laneBands instanceof SupportRows ? laneBands.filterCells(overlapsView) : laneBands.filter(overlapsView);
    const density = lane.collapsed || state.timelineDensityLanes?.has(lane.id)
      || events.length > Math.min(MAX_HTML_EXPORT_RECORDS, metrics.plotWidth * 4 * Math.max(1, lane.eventRows || 1));
    let visibleBands = density ? [] : timelineSupportProjection(bands, lane, depths);
    if (bands instanceof SupportRows && !density) state.timelinePaintData.supportProjections.set(lane.id, visibleBands);
    if (visibleBands === null) {
      sampleDensity = true; samples = []; visibleBands = [];
      state.timelineSampleDensityLanes.add(lane.id);
      state.timelinePaintData.sampleDensityLanes.add(lane.id);
    }
    return { events, visibleSamples, sampleDensity, samples, visibleBands, density };
  }

  function drawDenseTimelineLane(context, layout, y, metrics, data) {
    const { lane } = layout;
    const { events, samples } = data;
    const { eventMap, hot } = state.timelinePaintData;
    drawLaneDensity(context, lane, y, layout.height, metrics, events, samples);
    if (!lane.collapsed) {
      // Exact large ranges remain selectable above the complete density summary.
      const prominent = uniqueRecords([...(lane.overview?.prominent_events || []), ...events], "event")
        .filter((event) => overlapsView(event) && canvasXForTime(event.end_ns, metrics) - canvasXForTime(event.start_ns, metrics) >= 3);
      const labels = [];
      state.hitRegions.push({ type: "nvtx-overview", laneId: lane.id,
        x: metrics.plotLeft, y, width: metrics.plotWidth, height: layout.height });
      drawNvtxRanges(context, prominent, y, eventMap, hot, metrics, labels);
      drawTimelineLabels(context, labels, metrics);
    }
    if (!lane.collapsed) {
      context.fillStyle = (presentationColors["plot-text"] || "#9aabbc");
      context.fillText(lane.event_count > 0
        ? "NVTX overview · large ranges shown; zoom for smaller zones"
        : "Sample overview · zoom in for individual stacks", metrics.plotLeft + 6, y + layout.height - 9);
    }
  }

  function drawTimelineSupport(context, layout, y, metrics, visibleBands, labels) {
    const { leafDepths } = state.timelinePaintData;
    for (const band of visibleBands) {
      const left = canvasXForTime(band.start_ns, metrics);
      const right = canvasXForTime(band.end_ns, metrics);
      const top = y + layout.stackTop + (Number(band.depth) || 0) * 18;
      // Leaf names share the sample row even when unwind depths differ.
      // Reuse only known leaf support cells for text; keep all stack cells
      // and sample ticks distinct, with their original geometry and identity.
      if (band.sample_ids?.length && band.sample_ids.every((id) => leafDepths.get(String(id)) === Number(band.depth))) {
        labels.push({ start: big(band.start_ns), end: big(band.end_ns), top: y + layout.sampleTop,
          key: JSON.stringify([band.frame?.identity, band.frame?.module_identity ?? band.frame?.module, frameLabel(band.frame)]),
          label: frameLabel(band.frame) });
        state.hitRegions.push({ type: "band", record: band, x: left, y: y + layout.sampleTop, width: Math.max(1, right - left), height: 16 });
      }
      if (top + 15 < TIMELINE_RULER || top > metrics.height) continue;
      context.fillStyle = "rgba(118,87,172,.72)";
      context.fillRect(left, top, Math.max(1, right - left), 15);
      context.strokeStyle = supportBandQueryMatches(band) ? "#ff78bc" : "#967abe";
      context.lineWidth = 1;
      context.strokeRect(left, top, Math.max(1, right - left), 15);
      state.hitRegions.push({ type: "band", record: band, x: left, y: top, width: Math.max(1, right - left), height: 15 });
      labels.push({ start: big(band.start_ns), end: big(band.end_ns), top,
        key: frameLabel(band.frame), band,
        label: frameLabel(band.frame), joinable: band.prefix_complete === true });
    }
  }

  function drawTimelineSampleDensity(context, layout, y, metrics, visibleSamples) {
    const { lane } = layout;
    const bins = laneOverviewValues(lane);
    const peak = Math.max(1, ...bins.map((bin) => bin.samples));
    bins.filter((bin) => bin.end > state.viewStart && bin.start < state.viewEnd).forEach((bin) => {
      if (!bin.samples) return;
      const left = canvasXForTime(bin.start, metrics);
      const right = canvasXForTime(bin.end, metrics);
      context.fillStyle = `rgba(225,173,61,${.25 + .7 * bin.samples / peak})`;
      context.fillRect(left, y + layout.sampleTop, Math.max(1, right - left), 12);
    });
    // Legacy whole-window detail can be dense without indexed overviews.
    if (!bins.length) {
      context.fillStyle = "rgba(225,173,61,.76)";
      visibleSamples.forEach((sample) => context.fillRect(
        canvasXForTime(sample.timestamp_ns, metrics), y + layout.sampleTop, 2, 12));
    }
    context.fillStyle = (presentationColors["plot-text"] || "#9aabbc");
    context.fillText("Sampled stacks aggregated · NVTX ranges exact", metrics.plotLeft + 6, y + layout.sampleTop + 28);
  }

  function drawTimelineSamples(context, layout, y, metrics, samples) {
    samples.forEach((sample) => {
      const x = canvasXForTime(sample.timestamp_ns, metrics);
      const top = y + layout.sampleTop;
      let color = "#b9ef5f";
      if (String(sample.id) !== state.sampleId) color = sampleQueryMatches(sample) ? "#ff78bc" : "#e1ad3d";
      context.fillStyle = color;
      context.fillRect(x - 1, top, 3, 16);
      state.hitRegions.push({ type: "sample", id: String(sample.id), record: sample, x: x - 4, y: top - 2, width: 9, height: 20 });
    });
  }

  function drawExactTimelineLane(context, layout, y, metrics, data) {
    const { eventMap, hot } = state.timelinePaintData;
    const labels = [];
    drawTimelineSupport(context, layout, y, metrics, data.visibleBands, labels);
    drawNvtxRanges(context, data.events, y, eventMap, hot, metrics, labels);
    if (data.sampleDensity) drawTimelineSampleDensity(context, layout, y, metrics, data.visibleSamples);
    drawTimelineSamples(context, layout, y, metrics, data.samples);
    drawTimelineLabels(context, labels, metrics);
  }

  function drawTimelineGpu(context, y, metrics, records) {
    const gpu = visibleGpuActivities(records?.gpu || []);
    if (gpu.length > 1000) {
      // Difference bins count every crossing interval without drawing an arbitrary first-N subset.
      const bins = new Int32Array(129);
      gpu.forEach((record) => {
        const left = gpuDensityBin(record.start_ns, state.viewStart, state.viewEnd);
        const right = Math.max(left, gpuDensityBin(big(record.end_ns) - 1n, state.viewStart, state.viewEnd));
        bins[left]++;
        bins[right + 1]--;
      });
      let count = 0;
      let peak = 1;
      const totals = Array.from({ length: 128 }, (_, index) => { count += bins[index]; peak = Math.max(peak, count); return count; });
      context.fillStyle = "#7ab8ed";
      totals.forEach((total, index) => {
        if (total) context.fillRect(metrics.plotLeft + index * metrics.plotWidth / 128, y + 26 - 16 * total / peak,
          Math.max(1, metrics.plotWidth / 128), Math.max(1, 16 * total / peak));
      });
      context.fillStyle = presentationColors["plot-text"] || "#edf3f8";
      context.fillText(`GPU density · ${gpu.length} visible activities · complete records in scoped HTML export`, metrics.plotLeft + 6, y + 35);
    } else gpu.forEach((record) => {
      const left = canvasXForTime(clamp(big(record.start_ns), state.viewStart, state.viewEnd), metrics);
      const right = canvasXForTime(clamp(big(record.end_ns), state.viewStart, state.viewEnd), metrics);
      let color = "#ff78bc";
      if (String(record.id) !== state.gpuId) color = record.api === "vulkan" ? "#7ab8ed" : "#b9ef5f";
      context.fillStyle = color;
      context.fillRect(left, y + 10, Math.max(2, right - left), 16);
      state.hitRegions.push({ type: "gpu", id: String(record.id), record, x: left, y: y + 10, width: Math.max(2, right - left), height: 16 });
    });
  }

  function updateTimelineLaneLabel(layout, y, updateLabels, selectedLane) {
    const { lane } = layout;
    const labelTop = `${Math.max(TIMELINE_RULER, y + 2)}px`;
    if (updateLabels) {
      const button = node("button", null, "lane-label");
      button.type = "button";
      button.style.top = labelTop;
      button.style.maxHeight = `${Math.max(30, layout.height - 4)}px`;
      button.dataset.laneId = lane.id;
      button.setAttribute("aria-expanded", String(!lane.collapsed));
      const gpuCount = Number(lane.gpu_activities_count || 0);
      button.setAttribute("aria-label", `${lane.collapsed ? "Expand" : "Collapse"} ${lane.label}; ${lane.event_count} recorded NVTX ranges, ${lane.sample_count} recorded samples across sources, ${gpuCount} GPU activities`);
      const tid = lane.kind === "thread" ? localThreadId(lane.global_tid ?? lane.id) : null;
      const threadLabel = tid === null ? "" : `TID ${tid} · `;
      if (tid !== null) button.title = `${lane.label} · TID ${tid} · global thread ${lane.global_tid ?? lane.id}`;
      button.append(node("span", lane.label, "lane-name"), node("span", `${threadLabel}${lane.event_count} NVTX · ${lane.sample_count} samples · ${gpuCount} GPU`, "lane-counts"));
      button.classList.toggle("selected", Boolean(selectedLane && recordLaneId(selectedLane) === lane.id));
      button.addEventListener("click", () => setLaneCollapsed(lane.id, !lane.collapsed));
      state.timelinePaintData.labelButtons.set(lane.id, button);
      ui.laneLabels.append(button);
    } else {
      const button = state.timelinePaintData.labelButtons.get(lane.id);
      if (button && button.style.top !== labelTop) button.style.top = labelTop;
    }
  }

  function drawTimeline() {
    if (!state.detail || !state.timelinePaintData || !ui.timelineCanvas?.getContext) return;
    const metrics = timelineMetrics();
    const dpr = Math.max(1, globalThis.devicePixelRatio || 1);
    const canvas = ui.timelineCanvas;
    if (canvas.width !== Math.round(metrics.width * dpr) || canvas.height !== Math.round(metrics.height * dpr)) {
      canvas.width = Math.round(metrics.width * dpr);
      canvas.height = Math.round(metrics.height * dpr);
    }
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, metrics.width, metrics.height);
    context.fillStyle = (presentationColors["plot-background"] || "#0c1219");
    context.fillRect(0, 0, metrics.width, metrics.height);
    context.fillStyle = (presentationColors["plot-ruler"] || "#171f2a");
    context.fillRect(0, 0, metrics.width, TIMELINE_RULER);
    context.strokeStyle = (presentationColors["plot-border"] || "#2b3644");
    context.fillStyle = (presentationColors["plot-text"] || "#9aabbc");
    context.font = "11px system-ui, sans-serif";
    context.textBaseline = "middle";
    if (!state.lanes.length) {
      context.fillStyle = (presentationColors["plot-text"] || "#9aabbc");
      context.font = "13px system-ui, sans-serif";
      context.fillText("No recorded NVTX intervals, CPU samples, or support bands in this retained occurrence.", 18, Math.max(55, metrics.height / 2));
    }
    drawTimelineRuler(context, metrics);
    const scrollTop = Math.max(0, ui.timelineScroll.scrollTop - ui.timelineStage.offsetTop);
    const { lanes } = state.timelinePaintData;
    state.hitRegions = [];
    const visibleLayouts = state.laneLayout.filter((layout) => layout.bottom >= scrollTop + TIMELINE_RULER
      && layout.top <= scrollTop + metrics.height);
    const previousPaintDensity = state.timelinePaintData.sampleDensityLanes || new Set();
    if (state.timelinePaintData.sampleDensityOwner === state.timelineSampleDensityLanes) {
      for (const id of previousPaintDensity) state.timelineSampleDensityLanes.delete(id);
    }
    state.timelinePaintData.sampleDensityLanes = new Set();
    state.timelinePaintData.sampleDensityOwner = state.timelineSampleDensityLanes;
    const depthBand = layout => timelineDepthBand(layout, scrollTop, metrics);
    const supportToken = JSON.stringify([String(state.viewStart), String(state.viewEnd), metrics.width, metrics.height,
      DETAIL_PAGE_CACHE_BYTES, [...(state.timelineDensityLanes || [])], [...(state.timelineSampleDensityLanes || [])],
      visibleLayouts.map(layout => [layout.lane.id, layout.lane.collapsed, ...depthBand(layout)])]);
    const minimum = compactMemory().minimum + v3ReservedBytes;
    if (state.timelinePaintData.supportToken !== supportToken || !state.timelineProjectionRows
      || minimum < state.timelinePaintData.supportMinimum) {
      state.timelinePaintData.supportToken = supportToken;
      state.timelinePaintData.supportProjections = new Map();
      state.timelineProjectionRows = [];
      detailPages.trim();
    }
    timelineLoadingRows.forEach(({ panel, label, bar }, laneId) => {
      const layout = visibleLayouts.find(({ lane }) => lane.id === laneId && !lane.collapsed);
      panel.hidden = !layout || bar.value === bar.max;
      if (panel.hidden) return;
      const top = Math.max(TIMELINE_RULER, layout.top - scrollTop) + 4;
      const height = Math.min(metrics.height, layout.bottom - scrollTop) - top - 4;
      panel.hidden = height < 40;
      panel.style.top = `${top + canvas.getBoundingClientRect().top - ui.timeline.getBoundingClientRect().top}px`;
      panel.style.maxHeight = `${Math.max(0, height)}px`;
      panel.style.width = `${Math.max(0, Math.min(288, metrics.plotWidth - 16))}px`;
      const text = `Loading ${layout.lane.label} · ${bar.value}/${bar.max} pages`;
      if (label.textContent !== text) label.textContent = text;
      bar.setAttribute("aria-valuetext", `${bar.value} of ${bar.max} pages loaded`);
    });
    const labelToken = JSON.stringify([state.eventId, state.sampleId,
      visibleLayouts.map(({ lane, top, height }) => [lane.id, lane.collapsed, top, height])]);
    const updateLabels = state.timelinePaintData.labelToken !== labelToken;
    if (updateLabels) {
      state.timelinePaintData.labelToken = labelToken;
      state.timelinePaintData.labelButtons = new Map();
      ui.laneLabels.replaceChildren();
    }
    const selectedLane = updateLabels && selectedRecord();
    visibleLayouts.forEach((layout) => {
      const { lane } = layout;
      const y = layout.top - scrollTop;
      if (y + layout.height < TIMELINE_RULER || y > metrics.height) return;
      const indexedPages = state.timelinePaintData.pageLanes?.get(lane.id);
      const records = indexedPages ? timelinePageRecords(indexedPages, state.viewStart, state.viewEnd) : lanes.get(lane.id);
      const data = timelineLaneData(layout, records, metrics, depthBand(layout));
      context.save();
      context.beginPath();
      context.rect(0, TIMELINE_RULER, metrics.width, Math.max(0, metrics.height - TIMELINE_RULER));
      context.clip();
      context.fillStyle = lane.collapsed ? (presentationColors["plot-lane-collapsed"] || "#101720") : (presentationColors["plot-lane"] || "#121b25");
      context.fillRect(0, y, metrics.width, layout.height - 1);
      context.strokeStyle = (presentationColors["plot-border"] || "#2b3644");
      context.beginPath();
      context.moveTo(0, y + layout.height - .5);
      context.lineTo(metrics.width, y + layout.height - .5);
      context.stroke();
      context.save();
      context.beginPath();
      context.rect(metrics.plotLeft, Math.max(TIMELINE_RULER, y), metrics.plotWidth, Math.max(0, Math.min(metrics.height, y + layout.height) - Math.max(TIMELINE_RULER, y)));
      context.clip();
      if (data.density) drawDenseTimelineLane(context, layout, y, metrics, data);
      else drawExactTimelineLane(context, layout, y, metrics, data);
      drawTimelineGpu(context, y, metrics, records);
      context.restore();
      context.restore();
      updateTimelineLaneLabel(layout, y, updateLabels, selectedLane);
    });
    // Snapshot after charging paint itself, so only external releases trigger a retry.
    state.timelinePaintData.supportMinimum = compactMemory().minimum + v3ReservedBytes;
    if (Boolean(previousPaintDensity.size) !== Boolean(state.timelinePaintData.sampleDensityLanes.size)) setTimelineCoverage();
    if (state.rangeStart !== null && state.rangeEnd !== null) {
      const left = canvasXForTime(state.rangeStart, metrics);
      const right = canvasXForTime(state.rangeEnd, metrics);
      context.fillStyle = "rgba(185,239,95,.14)";
      context.fillRect(left, TIMELINE_RULER, Math.max(1, right - left), metrics.height - TIMELINE_RULER);
      context.strokeStyle = "#b9ef5f";
      context.strokeRect(left, TIMELINE_RULER, Math.max(1, right - left), metrics.height - TIMELINE_RULER);
    }
    ui.timeline.dataset.mode = state.interactionMode;
    ui.timeline.dataset.dragging = String(Boolean(state.drag?.moved));
    if (timelineHover) showTimelineTooltip(timelineHover);
  }

  function renderPhaseBudget() {
    ui.phaseBudget.replaceChildren();
    if (!state.detail.phase_budget) {
      addDefinition(ui.phaseBudget, "Status", "Phase budget is unavailable for this selected scope.");
      return;
    }
    const clipped = visibleEvents().map((event) => ({
      ...event,
      start_ns: String(clamp(big(event.start_ns), state.viewStart, state.viewEnd)),
      end_ns: String(clamp(big(event.end_ns), state.viewStart, state.viewEnd)),
    }));
    const budget = subsetPhaseBudget(
      clipped,
      state.detail.phase_budget,
      state.viewStart,
      state.viewEnd,
    );
    if (!budget) {
      addDefinition(ui.phaseBudget, "Status", "Phase budget is unavailable for this selected scope.");
      return;
    }
    addDefinition(ui.phaseBudget, "Boundary", durationText(budget.boundary_ns));
    addDefinition(ui.phaseBudget, "Recorded union", durationText(budget.recorded_union_ns));
    addDefinition(ui.phaseBudget, "Uncovered", durationText(budget.uncovered_ns));
  }

  function renderAggregateOnly() {
    const rows = state.detail.aggregate_only || [];
    byId("aggregate-panel").hidden = rows.length === 0;
    ui.aggregateOnly.replaceChildren();
    ui.aggregateOnly.classList.toggle("empty", rows.length === 0);
    if (!rows.length) {
      ui.aggregateOnly.textContent = "No aggregate-only summaries in this selected scope.";
      return;
    }
    ui.aggregateOnly.append(node("p", "No timeline placement or exact self time is available for these scoped inclusive summaries."));
    const table = node("table");
    const head = node("thead");
    const headRow = node("tr");
    ["Summary", "Inclusive sum", "Count", "Scope"].forEach((label) => {
      const cell = node("th", label);
      cell.scope = "col";
      headRow.append(cell);
    });
    head.append(headRow);
    const body = node("tbody");
    rows.forEach((row) => {
      const tr = node("tr");
      tr.append(
        node("td", row.label || "[Unlabeled summary]"),
        node("td", durationText(row.inclusive_ns)),
        node("td", row.count ?? "Unavailable"),
        node("td", row.scope || state.detail.id),
      );
      body.append(tr);
    });
    table.append(head, body);
    ui.aggregateOnly.append(table);
  }

  function identity(frame) {
    return String(frame.identity || [frame.symbol, frame.module_identity || frame.module, frame.ip].join("\u0000"));
  }

  function summarize(samples) {
    const functions = new Map();
    const modules = new Map();
    let unknown = 0;
    samples.forEach((sample) => {
      const frames = sample.frames || [];
      const leaf = frames.at(-1);
      if (!leaf) unknown += 1;
      const seenFunctions = new Set();
      const seenModules = new Set();
      frames.forEach((frame) => {
        const key = identity(frame);
        if (!seenFunctions.has(key)) {
          seenFunctions.add(key);
          const row = functions.get(key) || {
            key,
            label: frameLabel(frame),
            detail: [
              frame.module ? `module: ${frame.module}` : "No recorded module",
              frame.module_identity && `identity: ${frame.module_identity}`,
              frame.ip && `raw runtime IP: ${frame.ip}`,
            ].filter(Boolean).join("; "),
            inclusive: 0,
            self: 0,
          };
          row.inclusive += 1;
          functions.set(key, row);
        }
        const moduleKey = String(frame.module_identity || frame.module || "[Unknown module]");
        const row = modules.get(moduleKey) || {
          key: moduleKey,
          label: frame.module ? moduleBasename(frame.module) : "[Unknown module]",
          inclusive: 0,
          self: 0,
          paths: new Set(),
          ips: new Set(),
        };
        if (frame.module) row.paths.add(String(frame.module));
        if (frame.ip) row.ips.add(String(frame.ip));
        if (!seenModules.has(moduleKey)) {
          seenModules.add(moduleKey);
          row.inclusive += 1;
        }
        modules.set(moduleKey, row);
      });
      if (leaf) {
        const functionRow = functions.get(identity(leaf));
        if (functionRow) functionRow.self += 1;
        const moduleRow = modules.get(String(leaf.module_identity || leaf.module || "[Unknown module]"));
        if (moduleRow) moduleRow.self += 1;
      }
    });
    if (unknown) functions.set("[Unknown leaf]", { key: "[Unknown leaf]", label: "[Unknown leaf]", detail: "Eligible samples without a recorded leaf", inclusive: unknown, self: unknown });
    if (unknown) {
      const row = modules.get("[Unknown module]") || { key: "[Unknown module]", label: "[Unknown module]", inclusive: 0, self: 0, paths: new Set(), ips: new Set() };
      row.inclusive += unknown;
      row.self += unknown;
      modules.set(row.key, row);
    }
    const order = (a, b) => b.self - a.self || b.inclusive - a.inclusive || a.label.localeCompare(b.label);
    const moduleRows = [...modules.values()].map((row) => ({
      ...row,
      detail: [
        row.key === "[Unknown module]" ? "No recorded module identity" : `identity: ${row.key}`,
        row.paths.size ? `recorded modules: ${[...row.paths].join(", ")}` : null,
        row.ips.size ? `raw runtime IPs: ${[...row.ips].join(", ")}` : "no recorded raw runtime IP",
      ].filter(Boolean).join("; "),
    }));
    moduleRows.sort(order);
    return { functions: [...functions.values()].sort(order), modules: moduleRows, denominator: samples.length, missingStacks: unknown,
      unresolvedStacks: samples.filter((s) => !(s.frames || []).length || s.frames.some((f) => f.unresolved || f.complete === false)).length };
  }

  function renderSummaryTable(container, rows, denominator, kind) {
    container.replaceChildren();
    container.classList.toggle("empty", rows.length === 0);
    if (!rows.length) {
      const unavailable = state.sampleKind === "periodic-python" ? !manifest.capabilities?.python_sampling : manifest.capabilities?.cpu_sampling === false;
      container.textContent = unavailable ? `${sampleSourceLabel()} sampling is unavailable.` : `No eligible ${sampleSourceLabel()} samples are in this selected interval/thread.`;
      return;
    }
    const table = node("table");
    const caption = node("caption", `${kind} summary for ${denominator} eligible samples`);
    caption.className = "visually-hidden";
    const head = node("thead");
    const headRow = node("tr");
    [kind, "Inclusive samples", "Self samples", "Inclusive %", "Self sample %"].forEach((label) => {
      const cell = node("th", label);
      cell.scope = "col";
      headRow.append(cell);
    });
    head.append(headRow);
    const body = node("tbody");
    rows.forEach((row) => {
      const tr = node("tr");
      tr.classList.toggle("search-match", summaryRowQueryMatches(row));
      const first = node("td");
      const button = node("button", row.label);
      button.type = "button";
      button.title = row.detail;
      button.addEventListener("click", () => {
        state.query = row.label.toLocaleLowerCase();
        ui.search.value = row.label;
        scheduleIndexedSearch();
        renderAll();
      });
      first.append(button);
      const pct = denominator ? `${(row.inclusive * 100 / denominator).toFixed(1)}%` : "0%";
      const selfPercent = denominator ? row.self * 100 / denominator : 0;
      const share = node("td", `${selfPercent.toFixed(1)}%`, "percent");
      share.append(costBar(selfPercent, "sample-cost"));
      tr.append(first, node("td", row.inclusive), node("td", row.self), node("td", pct, "percent"), share);
      body.append(tr);
    });
    table.append(caption, head, body);
    container.append(table);
  }

  function renderSummaries(summary, functions, modules) {
    const denominator = `${summary.denominator} eligible ${sampleSourceLabel()} sample${summary.denominator === 1 ? "" : "s"} · ${summary.missingStacks} missing stacks · ${summary.unresolvedStacks} unresolved stacks`;
    ui.functionDenominator.textContent = denominator;
    ui.moduleDenominator.textContent = denominator;
    ui.functionDenominator.dataset.completeAnalysisText = denominator;
    ui.moduleDenominator.dataset.completeAnalysisText = denominator;
    renderSummaryTable(ui.functions, functions, summary.denominator, "Function / unresolved location");
    renderSummaryTable(ui.modules, modules, summary.denominator, "Module identity");
  }

  function selectedRecord() {
    if (!state.detail) return state.selectedSnapshot;
    if (!state.eventId && !state.sampleId) return state.selectedSnapshot;
    return (state.eventId && (state.detail.events || []).find((item) => String(item.id) === state.eventId))
      || (state.sampleId && (state.detail.samples || []).find((item) => String(item.id) === state.sampleId))
      || state.selectedSnapshot;
  }

  function recordTimestamp(record) {
    return big(record.timestamp_ns ?? record.start_ns);
  }

  function compareInspectorRecords(left, right) {
    return compareBig(recordTimestamp(left), recordTimestamp(right))
      || left._type.localeCompare(right._type)
      || String(left.source_id || left.id).localeCompare(String(right.source_id || right.id), undefined, { numeric: true });
  }

  function inspectorRecords() {
    if (!state.detail) return [];
    return [
      ...(state.detail.events || []).map((record) => ({ ...record, _type: "event" })),
      ...(state.detail.samples || []).map((record) => ({ ...record, _type: "sample" })),
    ].filter(threadMatches).sort(compareInspectorRecords);
  }

  function inspectorLaneIds() {
    return new Set(state.lanes.filter((lane) => !state.thread
      || String(lane.global_tid ?? lane.id) === state.thread || lane.id === state.thread).map((lane) => lane.id));
  }

  function inspectorDescriptors() {
    if (!state.detailIndex) return [];
    const laneIds = inspectorLaneIds();
    return state.detailIndex.pages.filter((page) => laneIds.has(String(page.lane_id)));
  }

  function inspectorTotal(records) {
    if (!state.detailIndex) return records.length;
    return inspectorDescriptors()
      .reduce((sum, page) => sum + Number(page.event_count || 0) + Number(page.sample_count || 0), 0);
  }

  function inspectorPageToken(pageNumber) {
    return JSON.stringify([state.windowId, state.thread, pageNumber]);
  }

  function inspectorRecordRow(record) {
    const row = node("tr");
    const labelCell = node("td");
    const select = node("button");
    select.type = "button";
    let recordType = "NVTX interval";
    if (record._type !== "event") recordType = record.kind === "periodic-python" ? "Python sample" : "native CPU sample";
    const label = record._type === "event" ? record.label || "[Unlabeled range]" : (record.frames || []).map(frameLabel).at(-1) || recordType;
    select.append(node("span", label), node("span", `${recordType} · source ${record.source_id || record.id}`, "evidence-source"));
    select.setAttribute("aria-label", `Select ${recordType} ${label}, source ${record.source_id || record.id}`);
    select.addEventListener("click", () => record._type === "event" ? selectEvent(String(record.id), true, record) : selectSample(String(record.id), true, record));
    labelCell.append(select);
    const reveal = node("button", "Reveal");
    reveal.type = "button";
    reveal.addEventListener("click", () => {
      if (record._type === "event") selectEvent(String(record.id), false, record);
      else if (!selectSample(String(record.id), false, record)) return;
      revealSelected().catch(error => setStatus(viewerErrorMessage(error), true));
    });
    row.classList.toggle("selected", String(record.id) === state.eventId || String(record.id) === state.sampleId);
    row.append(labelCell, node("td", record._type === "event" ? `[${record.start_ns}, ${record.end_ns})` : `${record.timestamp_ns} ns`), node("td", recordLaneId(record)), node("td"));
    row.lastChild.append(reveal);
    return row;
  }

  function inspectorPageRows(searchRecords, loadedRecords, start) {
    if (searchRecords) return searchRecords.slice(start, start + INSPECTOR_PAGE_SIZE);
    if (state.detailIndex) return state.inspectorToken === inspectorPageToken(state.inspectorPage) ? state.inspectorRows || [] : [];
    return loadedRecords.slice(start, start + INSPECTOR_PAGE_SIZE);
  }

  function renderInspector() {
    if (!ui.evidenceList) return;
    const loadedRecords = state.detailIndex ? [] : inspectorRecords();
    const searchRecords = state.query && state.searchReadyQuery === state.query
      ? [...state.searchMatches.events.map((record) => ({ ...record, _type: "event" })), ...state.searchMatches.samples.map((record) => ({ ...record, _type: "sample" }))].sort(compareInspectorRecords)
      : null;
    const total = searchRecords ? searchRecords.length : inspectorTotal(loadedRecords);
    const pages = Math.max(1, Math.ceil(total / INSPECTOR_PAGE_SIZE));
    state.inspectorPage = clamp(state.inspectorPage, 0, pages - 1);
    const start = state.inspectorPage * INSPECTOR_PAGE_SIZE;
    const rows = inspectorPageRows(searchRecords, loadedRecords, start);
    ui.evidenceList.replaceChildren();
    if (rows.length) {
      const table = node("table");
      const head = node("thead");
      const header = node("tr");
      ["Evidence", "Time", "Lane", "Action"].forEach((label) => { const cell = node("th", label); cell.scope = "col"; header.append(cell); });
      head.append(header);
      const body = node("tbody");
      rows.forEach((record) => {
        const row = inspectorRecordRow(record);
        body.append(row);
      });
      table.append(head, body);
      ui.evidenceList.append(table);
    } else { ui.evidenceList.append(node("p", state.detailIndex && total ? "Loading this indexed evidence page…" : "No exact records in the selected analytical thread scope.", "empty")); }
    const loadedEnd = Math.min(start + rows.length, total);
    ui.evidenceCount.textContent = `${rows.length ? (start + 1) + "–" + loadedEnd : "0"} of ${total}${searchRecords ? " search matches" : ""}`;
    ui.evidencePrevious.disabled = state.inspectorPage === 0;
    ui.evidenceNext.disabled = state.inspectorPage >= pages - 1;
  }

  function inspectorSlice(page, start, end, budget) {
    if (page.compact?.kind === "samples") {
      const entries = page.compact.entries.slice().sort((left, right) => compareInspectorRecords(
        { ...left, _type: "sample" }, { ...right, _type: "sample" })).slice(start, end);
      return collectPageRecords([{ ...page, compact: { ...page.compact, entries } }], "samples", budget, null, null)
        .map(record => ({ ...record, _type: "sample" }));
    }
    return [...(page.events || []).map(record => ({ ...record, _type: "event" })),
      ...(page.samples || []).map(record => ({ ...record, _type: "sample" }))]
      .sort(compareInspectorRecords).slice(start, end);
  }

  async function loadInspectorPage(pageNumber) {
    const loadedRecords = state.detailIndex ? [] : inspectorRecords();
    const total = state.query && state.searchReadyQuery === state.query
      ? state.searchMatches.events.length + state.searchMatches.samples.length
      : inspectorTotal(loadedRecords);
    const pageCount = Math.max(1, Math.ceil(total / INSPECTOR_PAGE_SIZE));
    state.inspectorPage = clamp(pageNumber, 0, pageCount - 1);
    if (state.query && state.searchReadyQuery === state.query) { renderInspector(); return; }
    if (!state.detailIndex) { renderInspector(); return; }
    const request = ++state.inspectorRequest;
    const windowId = state.windowId;
    const token = inspectorPageToken(state.inspectorPage);
    const start = state.inspectorPage * INSPECTOR_PAGE_SIZE;
    const end = Math.min(total, start + INSPECTOR_PAGE_SIZE);
    let cursor = 0;
    const slices = [];
    inspectorDescriptors().forEach((descriptor) => {
      const count = Number(descriptor.event_count || 0) + Number(descriptor.sample_count || 0);
      const descriptorEnd = cursor + count;
      if (descriptorEnd > start && cursor < end) slices.push({ descriptor, start: Math.max(0, start - cursor), end: Math.min(count, end - cursor) });
      cursor = descriptorEnd;
    });
    state.inspectorRows = null;
    state.inspectorToken = "";
    renderInspector();
    let reservation;
    try {
      reservation = reserveCompactPages(slices.map(slice => slice.descriptor));
      ui.evidenceCount.textContent = `Loading indexed evidence page ${state.inspectorPage + 1}/${pageCount}…`;
      const pages = await loadReservedPages(slices.map(slice => slice.descriptor), windowId, reservation);
      if (request !== state.inspectorRequest || state.windowId !== windowId || token !== inspectorPageToken(state.inspectorPage)) return;
      const budget = projectionBudget(pages, reservation);
      const rows = slices.flatMap((slice, index) => inspectorSlice(pages[index], slice.start, slice.end, budget));
      projectionSizes.set(rows, reservation.rows.reduce((sum, records) => sum + (projectionSizes.get(records) || 0), 0));
      state.inspectorRows = rows;
      state.inspectorToken = token;
      if (state.coverageErrorSource === "inspector") {
        clearCoverageError("inspector");
        ui.timelineRetry.hidden = !state.analysisError;
        setTimelineCoverage(`Indexed evidence page ${state.inspectorPage + 1}/${pageCount} ready.`);
      }
    } catch (error) {
      if (request !== state.inspectorRequest) return;
      const reason = viewerErrorMessage(error);
      if (state.coverageErrorSource !== "page") {
        state.coverageError = reason;
        state.coverageErrorSource = "inspector";
      }
      setTimelineCoverage(reason);
      ui.timelineRetry.hidden = false;
    } finally { releaseCompactPages(reservation); }
    renderInspector();
    scheduleTimelinePaint();
  }

  function renderEventSelection(event) {
    addDefinition(ui.details, "Type", "Recorded NVTX occurrence");
    addDefinition(ui.details, "Label", event.label || "[Unlabeled range]");
    addDefinition(ui.details, "Source identity", event.source_id);
    addDefinition(ui.details, "Start/end thread / domain", `${event.global_tid || "unknown"} / ${event.end_global_tid || event.global_tid || "unknown"} / ${event.domain || "missing"}`);
    addDefinition(ui.details, "Selected interval", `[${event.start_ns}, ${event.end_ns}) ns`);
    addDefinition(ui.details, "Original interval", `[${event.original_start_ns || event.start_ns}, ${event.original_end_ns || event.end_ns}) ns`);
    addDefinition(ui.details, "Inclusive", durationText(big(event.end_ns) - big(event.start_ns)));
    addDefinition(ui.details, "Instrumented self", event.self_ns === null || event.self_ns === undefined ? "withheld" : durationText(event.self_ns));
    addDefinition(ui.details, "Nesting", event.nesting || "recorded");
    addDefinition(ui.details, "Flags", [event.clipped && "clipped", event.event_type && `event type ${event.event_type}`, event.range_id && `range ${event.range_id}`].filter(Boolean).join(", ") || "none");
    const lane = state.lanes.find((item) => item.id === recordLaneId(event));
    const visible = overlapsView(event) && lane && !lane.collapsed;
    const hiddenVisibility = lane?.collapsed ? "selected lane is collapsed; use Reveal" : "offscreen; use Reveal";
    addDefinition(ui.details, "Timeline visibility", visible ? "visible" : hiddenVisibility);
    if (state.rangeStart !== null && state.rangeEnd !== null) {
      addDefinition(ui.details, "Selected time range", `[${state.rangeStart}, ${state.rangeEnd}) ns (${durationText(state.rangeEnd - state.rangeStart)})`);
    }
  }

  function renderSampleSelection(sample) {
    const frames = sample.frames || [];
    addDefinition(ui.details, "Type", sample.kind === "periodic-python" ? "Python backtrace sample" : "Periodic native CPU execution sample");
    if (sample.source_event_id) addDefinition(ui.details, "Recorded NVTX event ID", sample.source_event_id);
    addDefinition(ui.details, "Source identity", sample.source_id || sample.id);
    addDefinition(ui.details, "Thread", sample.global_tid || "unknown");
    addDefinition(ui.details, "Exact timestamp", `${sample.timestamp_ns} ns`);
    addDefinition(ui.details, "Relative timestamp", durationText(big(sample.timestamp_ns) - big(state.detail.start_ns)));
    addDefinition(ui.details, "Recorded leaf", frameLabel(frames.at(-1)));
    addDefinition(ui.details, "Stack depth", frames.length);
    const lane = state.lanes.find((item) => item.id === recordLaneId(sample));
    const visible = sampleInView(sample) && lane && !lane.collapsed;
    const hiddenVisibility = lane?.collapsed ? "selected lane is collapsed; use Reveal" : "offscreen; use Reveal";
    addDefinition(ui.details, "Timeline visibility", visible ? "visible" : hiddenVisibility);
    if (state.rangeStart !== null && state.rangeEnd !== null) {
      addDefinition(ui.details, "Selected time range", `[${state.rangeStart}, ${state.rangeEnd}) ns (${durationText(state.rangeEnd - state.rangeStart)})`);
    }
  }

  function renderSelection() {
    const unselected = !state.eventId && !state.sampleId && state.rangeStart === null && state.rangeEnd === null;
    if (unselected && ui.details.dataset.unselectedWindow === state.windowId) return;
    ui.details.dataset.unselectedWindow = unselected ? state.windowId : "";
    ui.details.replaceChildren();
    const selected = selectedRecord();
    const event = state.eventId && selected;
    const sample = state.sampleId && selected;
    ui.revealSelection.disabled = !selected;
    if (event) {
      renderEventSelection(event);
      return;
    }
    if (sample) {
      renderSampleSelection(sample);
      return;
    }
    if (state.rangeStart !== null && state.rangeEnd !== null) {
      addDefinition(ui.details, "Type", "Selected time range");
      addDefinition(ui.details, "Exact interval", `[${state.rangeStart}, ${state.rangeEnd}) ns`);
      addDefinition(ui.details, "Duration", durationText(state.rangeEnd - state.rangeStart));
      return;
    }
    addDefinition(ui.details, "Scope", "Selected window");
    addDefinition(ui.details, "Hint", "Choose an NVTX range or periodic CPU sample. All linked views preserve its source identity.");
  }

  function frameSourceLocation(frame) {
    if (frame.language === "python") return frame.file ? `${frame.file}:${frame.line || "?"}` : "";
    if (typeof frame.file !== "string" || !frame.file || frame.file.length > 4096
      || /[\\\x00-\x1f\x7f:]/.test(frame.file)
      || frame.file.split("/").some((part) => !part || part === "." || part === "..")
      || !Number.isSafeInteger(frame.line) || frame.line <= 0) return "";
    return `${frame.file}:${frame.line}`;
  }

  function frameSourceLink(frame) {
    if (frame.language === "python" || frame.unresolved || frame.special || !frameSourceLocation(frame)
      || typeof frame.source_build_id !== "string" || !/^(?:[0-9a-f]{2}){1,64}$/.test(frame.source_build_id)) return null;
    const revision = manifest.source_modules?.[frame.source_build_id]?.revision;
    if (typeof revision !== "string" || !/^[0-9a-f]{40}$/.test(revision)) return null;
    try {
      return { revision, url: `https://github.com/NVIDIA-Omniverse/kit/blob/${revision}/${frame.file.split("/").map(encodeURIComponent).join("/")}#L${frame.line}` };
    } catch {
      // Unencodable paths omit the link without interrupting the inspector.
      return null;
    }
  }

  function renderStack() {
    ui.stack.replaceChildren();
    const sample = state.sampleId ? selectedRecord() : null;
    if (!sample) {
      ui.stackScope.textContent = "Select a sample tick to inspect its recorded stack.";
      return;
    }
    ui.stackScope.textContent = `${sample.kind === "periodic-python" ? "Python" : "Native CPU"} sample ${sample.source_id || sample.id} · thread ${sample.global_tid || "unknown"} · ${sample.timestamp_ns} ns`;
    const frames = sample.frames || [];
    if (sample.stack_diagnostic) ui.stack.append(node("li", sample.stack_diagnostic));
    if (!frames.length) {
      const item = node("li");
      item.append(node("strong", "[Unknown stack]"), node("span", "Eligible sample retained in the denominator; no frames were recorded."));
      ui.stack.append(item);
      return;
    }
    frames.forEach((frame) => {
      const item = node("li");
      const details = [
        frameSourceLocation(frame) && `source: ${frameSourceLocation(frame)}`,
        frame.module && `module: ${frame.module}`,
        frame.module_identity && `identity: ${frame.module_identity}`,
        frame.ip && `raw runtime IP: ${frame.ip}`,
        frame.unresolved && "unresolved",
        frame.special && "special unwind entry",
        frame.complete === false && (frame.language === "python" ? "incomplete Python frame or ancestry" : "incomplete ancestry"),
      ].filter(Boolean).join(" · ");
      item.append(node("strong", frameLabel(frame)), node("span", details || "No additional frame metadata"));
      const source = frameSourceLink(frame);
      if (source) {
        const link = node("a", `View ${frameSourceLocation(frame)} in Kit (${source.revision.slice(0, 12)})`);
        link.href = source.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.append(link);
      }
      item.classList.toggle("search-match", queryMatches(`${frameLabel(frame)} ${details}`));
      ui.stack.append(item);
    });
  }

  function renderThreadOptions() {
    const current = state.thread;
    const threads = [...new Set([
      ...(state.detail.events || []).map(eventLane),
      ...(state.detail.samples || []).map((item) => String(item.global_tid ?? "unknown")),
      ...(state.detail.cuda_api || []).map((item) => String(item.global_tid)),
      ...(state.detailIndex?.lanes || []).filter((lane) => lane.kind !== "collector_metrics").map((lane) => String(lane.kind === "async" ? lane.id : lane.global_tid ?? lane.id)),
    ])].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    ui.threadSelect.replaceChildren();
    const all = node("option", "All threads");
    all.value = "";
    ui.threadSelect.append(all);
    threads.forEach((thread) => {
      const threadType = thread === String(state.detail.global_tid) ? "Boundary thread" : "Thread";
      const option = node("option", thread.startsWith("async:") ? `Async range ${thread.slice(6)}` : `${threadType} ${thread}`);
      const tid = localThreadId(thread);
      const lane = state.lanes.find((item) => item.id === thread && item.kind === "thread");
      if (tid !== null) option.textContent += ` · TID ${tid}${lane ? " · " + lane.label : ""}`;
      option.value = thread;
      ui.threadSelect.append(option);
    });
    state.thread = threads.includes(current) ? current : "";
    ui.threadSelect.value = state.thread;
  }

  function updateControls() {
    const ready = Boolean(state.detail);
    const virtualReady = virtualMode() && Boolean(state.virtualRows);
    const group = selectedGroup();
    const disabled = (control, value) => { if (control.disabled !== value) control.disabled = value; };
    [ui.threadSelect, ui.search, ui.resetView, ui.resetFilters, ui.zoomIn, ui.zoomOut, ui.rangeStart, ui.rangeEnd, ui.applyRange, ui.threadId, ui.applyThread, ui.allThreads].forEach((control) => disabled(control, !ready));
    [ui.exportSvg, ui.exportPng].forEach((control) => disabled(control, virtualMode() ? !selectedZone() || !virtualReady : !ready));
    disabled(ui.windowSelect, ui.windowSelect.options.length === 0);
    disabled(ui.cohortSelect, false);
    disabled(ui.summaryView, !canSummarizeGroup(group) && !(manifest.subset?.kind === "virtual-group"
      && manifest.subset?.source_schema === "ovperf-hot-path-v3"));
    disabled(ui.exportHtml, !(virtualMode() ? virtualReady : ready)
      || !exportAssets || typeof exportAssets.css !== "string" || typeof exportAssets.js !== "string");
    disabled(ui.zoom, !ready || (!selectedRecord() && state.rangeStart === null));
    disabled(ui.revealSelection, !ready || !selectedRecord());
    disabled(ui.openNvtx, !ready || !state.lanes.some((lane) => lane.event_count > 0));
    const panPressed = String(state.interactionMode === "pan");
    const rangePressed = String(state.interactionMode === "range");
    if (ui.panMode.getAttribute("aria-pressed") !== panPressed) ui.panMode.setAttribute("aria-pressed", panPressed);
    if (ui.rangeMode.getAttribute("aria-pressed") !== rangePressed) ui.rangeMode.setAttribute("aria-pressed", rangePressed);
  }

  function clearWindow() {
    cancelCollectorDiscovery(true);
    setTimelineLoading();
    state.v3WindowRequest = (state.v3WindowRequest || 0) + 1;
    ++state.request;
    ++state.viewportRequest;
    ++state.inspectorRequest;
    ++state.searchRequest;
    ++state.analysisRequest;
    clearTimeout(state.analysisTimer);
    clearTimeout(state.searchTimer);
    state.virtualRows = null;
    state.virtualGroupKey = "";
    state.detail = null;
    transitionWindow("");
    state.groupKey = "";
    state.eventId = "";
    state.sampleId = "";
    state.gpuId = "";
    state.selectedSnapshot = null;
    state.selectionTarget = "";
    state.inspectorRows = null;
    state.inspectorToken = "";
    state.searchMatches = { events: [], samples: [], bands: [] };
    state.searchReadyQuery = "";
    state.analysis = null;
    state.analysisError = "";
    clearCoverageError();
    ui.timelineRetry.hidden = true;
    state.rangeStart = null;
    state.rangeEnd = null;
    ui.rangeStart.value = "";
    ui.rangeEnd.value = "";
    state.lanes = [];
    state.laneLayout = [];
    state.detailIndex = null;
    state.thread = "";
    state.query = "";
    ui.search.value = "";
    ui.threadSelect.replaceChildren();
    ui.virtualZones.replaceChildren();
    ui.zoneEvolution.replaceChildren();
    ui.evolutionWindow.replaceChildren();
    ui.evolutionWindow.disabled = true;
    ui.evolutionOpen.disabled = true;
    ui.virtualDescription.textContent = "No group selected.";
    ui.virtualLoading.hidden = true;
    ui.virtualZones.setAttribute("aria-busy", "false");
    ui.virtualZoneSearch.disabled = false;
    ui.virtualAllZones.disabled = false;
    ui.allTimelineRanges.disabled = true;
    [ui.tree, ui.rankedZones, ui.details, ui.phaseBudget, ui.aggregateOnly, ui.functions, ui.modules, ui.stack, ui.provenance, ui.evidenceList, ui.laneLabels].forEach((element) => element.replaceChildren());
    ui.timelineCanvas.getContext("2d")?.clearRect(0, 0, ui.timelineCanvas.width, ui.timelineCanvas.height);
    ui.timelineStage.style.height = "";
    ui.timelineScroll.scrollTop = 0;
    ui.timeline.classList.add("empty");
    ui.timelineCoverage.textContent = "No occurrence selected. Change the group filters to inspect a recorded window.";
    renderGpu();
    ui.viewport.textContent = "";
    ui.filterCounts.textContent = "No occurrence selected.";
    ["phase-panel", "aggregate-panel", "samples-panel", "stack-panel", "sample-legend", "support-legend"].forEach((id) => { byId(id).hidden = true; });
    renderOverview();
    renderOccurrenceOptions();
    renderCaptureHealth();
    updateControls();
    setStatus("No groups match these filters.");
  }

  function updateTimelineScopeStatus(timelineScope, timelineEvents, compactTimeline) {
    const density = Boolean(state.timelineDensityLanes?.size);
    let ranges = `${timelineScope.events.length} loaded ranges`;
    if (compactTimeline) ranges = `${timelineEvents.length} displayed ranges (${timelineScope.events.length} loaded ranges)`;
    else if (density && !timelineScope.events.length) ranges = "Activity overview";
    let densityNotice = "";
    if (density) densityNotice = " · large NVTX ranges plus density";
    else if (state.timelineSampleDensityLanes?.size) densityNotice = " · sampled stacks aggregated";
    ui.viewport.textContent = `${durationText(state.viewEnd - state.viewStart)} shown · ${ranges}${densityNotice} · ${state.focusedThread ? state.laneLayout.length + " of " + state.lanes.length : state.lanes.length} lanes${state.thread ? " · analytical thread selected" : ""}`;
    ui.viewport.title = `Viewport [${state.viewStart}, ${state.viewEnd}) ns`;
  }

  function renderLoadedTimeline(updatePanels = true) {
    if (!state.detail) return;
    if (!state.lanes.length) setupLanes(state.detailIndex);
    const timelineScope = {
      events: uniqueRecords([...(state.detail.events || []).filter(overlapsView), ...state.searchMatches.events], "event"),
      samples: uniqueRecords([...(state.detail.samples || []).filter(sampleInView), ...state.searchMatches.samples], "sample").filter(matchesSampleSource),
      bands: (state.detail.support_bands instanceof SupportRows
        ? state.detail.support_bands.withExtra(state.searchMatches.bands).filterCells(band => overlapsView(band) && matchesSampleSource(band))
        : uniqueRecords([...(state.detail.support_bands || []).filter(overlapsView), ...state.searchMatches.bands], "support").filter(matchesSampleSource)),
    };
    projectionOwners.set(timelineScope.samples, [state.detail.samples, state.searchMatches.samples]);
    const phases = recordedPhases(timelineScope.events);
    const compactTimeline = phases.length > 0 && !ui.allTimelineRanges.checked && !state.query;
    const timelineEvents = compactTimeline
      ? compactTimelineEvents(timelineScope.events)
      : timelineScope.events;
    ui.allTimelineRanges.disabled = !state.lanes.some((lane) => lane.event_count > 0);
    renderTimeline(timelineEvents, timelineScope.samples, timelineScope.bands);
    renderCollector();
    if (!updatePanels) return;
    renderSelection();
    renderStack();
    renderInspector();
    byId("stack-panel").hidden = !state.sampleId;
    byId("sample-legend").hidden = !state.lanes.some((lane) => lane.sample_count > 0) && timelineScope.samples.length === 0;
    byId("support-legend").hidden = timelineScope.bands.length === 0;
    updateTimelineScopeStatus(timelineScope, timelineEvents, compactTimeline);
    updateControls();
  }

  function renderPendingAnalysis() {
    const pending = state.analysisError ? `${state.analysisError}. No partial denominator is shown.`
      : "Loading complete viewport statistics; no partial denominator is shown.";
    ui.filterCounts.textContent = pending;
    [ui.rankedZones, ui.tree, ui.functions, ui.modules].forEach((container) => {
      container.replaceChildren(node("p", pending, "empty"));
    });
    ui.phaseBudget.replaceChildren();
    addDefinition(ui.phaseBudget, "Status", pending);
    ui.functionDenominator.textContent = pending;
    ui.moduleDenominator.textContent = pending;
    byId("samples-panel").hidden = false;
  }

  function updateAutomaticSampleKind(analysis) {
    if (analysis && !state.sampleKindExplicit) {
      const samples = analysis.samples.filter((sample) => sampleInView(sample) && threadMatches(sample));
      const previousSampleKind = state.sampleKind;
      if (samples.some((sample) => sample.kind === "periodic-python")) state.sampleKind = "periodic-python";
      else if (samples.some((sample) => (sample.kind || "periodic-cpu") === "periodic-cpu")) state.sampleKind = "periodic-cpu";
      else state.sampleKind = manifest?.capabilities?.python_sampling ? "periodic-python" : "periodic-cpu";
      if (ui.sampleSource) ui.sampleSource.value = state.sampleKind;
      if (state.query && state.sampleKind !== previousSampleKind) scheduleIndexedSearch(0);
    }
  }

  function renderAll() {
    if (virtualMode()) { renderVirtual(); return; }
    if (!state.detail) return;
    const analysis = currentAnalysisScope();
    updateAutomaticSampleKind(analysis);
    renderMode();
    if (!state.lanes.length) setupLanes(state.detailIndex);
    const occurrencePanel = byId("occurrence-panel");
    const samplesPanel = byId("samples-panel");
    if (sampleFirst(state.detail)) occurrencePanel.parentNode.insertBefore(samplesPanel, occurrencePanel);
    else byId("recorded-detail").insertBefore(samplesPanel, byId("recorded-detail").querySelector(".analysis-split"));
    renderOverview();
    renderOccurrenceOptions();
    renderProvenance();
    renderAggregateOnly();
    renderLoadedTimeline();
    if (!analysis) {
      if (!state.analysis) renderPendingAnalysis();
      renderGpu();
      return;
    }
    const scope = {
      events: visibleEvents(analysis.events),
      samples: visibleSamples(analysis.samples),
      bands: visibleSupportBands(analysis.bands),
    };
    const summary = summarize(scope.samples);
    const rendered = {
      events: eventsForDom(scope.events),
      samples: samplesForDom(scope.samples),
      bands: supportBandsForDom(scope.bands),
      functions: summaryRowsForDom(summary.functions),
      modules: summaryRowsForDom(summary.modules),
    };
    renderWarningsAndCounts(scope, rendered, summary);
    renderPhaseBudget();
    renderTree(rendered.events);
    renderRankedZones(scope.events);
    renderSummaries(summary, rendered.functions, rendered.modules);
    byId("phase-panel").hidden = !state.detail.phase_budget;
    byId("samples-panel").hidden = false;
    renderGpu();
  }

  function selectEvent(id, rerender = true, sourceRecord = null) {
    if (!state.detail) return;
    const event = (state.detail.events || []).find((item) => String(item.id) === id) || sourceRecord;
    if (event) state.selectedSnapshot = { ...event };
    state.eventId = id;
    state.sampleId = "";
    state.selectionTarget = "record";
    const loadedEvents = state.detail.events || [];
    // Match the displayed scope; offscreen selections need cached ancestry for Reveal.
    const events = uniqueRecords([...(event && overlapsView(event) ? loadedEvents.filter(overlapsView) : loadedEvents), ...state.searchMatches.events,
      ...(event ? [event] : [])], "event");
    if (!compactTimelineEvents(events).some((record) => String(record.id) === id)) ui.allTimelineRanges.checked = true;
    if (rerender) renderAll();
  }

  function retainSampleSnapshot(sample) {
    if (manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
      const cost = canonicalBytes(sample) * 4 + 128;
      const previous = state.selectedSnapshot;
      const snapshot = { ...sample };
      projectionSizes.set(snapshot, cost);
      state.selectedSnapshot = snapshot;
      if (!detailPages.makeRoom()) {
        state.selectedSnapshot = previous;
        throw new Error("Selected stack exceeds detail memory budget; narrow the selected scope");
      }
    } else state.selectedSnapshot = { ...sample };
  }

  function selectSample(id, rerender = true, sourceRecord = null) {
    if (!state.detail) return false;
    const sample = (state.detail.samples || []).find((item) => String(item.id) === id) || sourceRecord;
    if (sample) {
      try { retainSampleSnapshot(sample); }
      catch (error) { setTimelineCoverage(error.message); return false; }
    }
    if (sample) {
      state.sampleKind = sample.kind || "periodic-cpu";
      state.sampleKindExplicit = true;
      if (ui.sampleSource) ui.sampleSource.value = state.sampleKind;
    }
    state.sampleId = id;
    state.eventId = "";
    state.selectionTarget = "record";
    if (rerender) renderAll();
    return true;
  }

  function showUnretainedWindow(summary, id) {
    const targetGroupKey = windowGroupKey(summary);
    const reloadSummary = virtualMode() && (!state.virtualRows || state.virtualGroupKey !== targetGroupKey);
    if (!virtualMode() || reloadSummary) clearWindow();
    else {
      ++state.request;
      ++state.viewportRequest;
      ++state.inspectorRequest;
      ++state.searchRequest;
      ++state.analysisRequest;
      clearTimeout(state.analysisTimer);
      clearTimeout(state.searchTimer);
      state.detail = null;
      state.detailIndex = null;
      state.analysis = null;
      state.analysisError = "";
      state.inspectorRows = null;
      state.inspectorToken = "";
      state.searchMatches = { events: [], samples: [], bands: [] };
      state.searchReadyQuery = "";
      state.eventId = "";
      state.sampleId = "";
      state.gpuId = "";
      state.selectedSnapshot = null;
      state.selectionTarget = "";
      state.rangeStart = null;
      state.rangeEnd = null;
      ui.rangeStart.value = "";
      ui.rangeEnd.value = "";
      state.lanes = [];
      state.laneLayout = [];
      clearCoverageError();
      ui.timelineRetry.hidden = true;
    }
    transitionWindow(id);
    renderGpu();
    state.groupKey = targetGroupKey;
    renderOverview();
    renderOccurrenceOptions();
    updateControls();
    if (reloadSummary && selectedGroup()) selectVirtualGroup(selectedGroup());
    ui.timelineCoverage.textContent = "Recorded detail was not retained for this occurrence; its Summary remains available.";
    if (manifest.schema === "ovperf-hot-path-v3") renderV3ScopeNavigation(summary)
      .catch((error) => setStatus(`Recorded child scopes unavailable: ${viewerErrorMessage(error)}`, true));
    setStatus("Recorded NVTX detail was not retained for this occurrence; its compact summary remains available.", true);
  }

  function prepareRecordedWindow(summary, id, notice) {
    ++state.viewportRequest;
    ++state.inspectorRequest;
    ++state.searchRequest;
    ++state.analysisRequest;
    clearTimeout(state.analysisTimer);
    clearTimeout(state.searchTimer);
    state.view = "recorded";
    renderMode();
    transitionWindow(id);
    state.detail = null;
    state.collectorSeries = [];
    ui.collectorGraphs.replaceChildren();
    ui.collectorChoices.replaceChildren();
    ui.collectorDetails.textContent = "";
    ui.collectorStatus.textContent = `${collectorExtractionText()} Selected retained scope: loading collector catalog… Visible interval: unknown until retained metadata and samples load.`;
    ui.collectorFind.hidden = true;
    ui.collectorFit.hidden = true;
    ui.collectorRetry.hidden = true;
    state.groupKey = windowGroupKey(summary);
    const group = selectedGroup();
    if (group?.v3Metadata && !isAlternateBoundary(group.representative)) state.v3PrimaryGroup = group;
    const legacySummary = manifest.schema !== "ovperf-hot-path-v3" && group && group.windows.length >= 2
      && ["frame", "iteration"].includes(windowKind(group.windows[0]))
      && group.windows.every((window) => !window.zone_data);
    const recordedNotice = notice || (legacySummary
      ? "Summary statistics are unavailable. Regenerate the report to add compact zone summaries."
      : "");
    state.eventId = "";
    state.sampleId = "";
    state.selectedSnapshot = null;
    state.selectionTarget = "";
    state.rangeStart = null;
    state.rangeEnd = null;
    state.inspectorPage = 0;
    state.inspectorRows = null;
    state.inspectorToken = "";
    state.searchMatches = { events: [], samples: [], bands: [] };
    state.searchReadyQuery = "";
    state.analysis = null;
    state.analysisError = "";
    state.detailIndex = null;
    state.lanes = [];
    clearCoverageError();
    ui.allTimelineRanges.checked = false;
    state.focusedThread = "";
    state.detailLane = "";
    ui.threadId.value = "";
    ui.threadId.setCustomValidity("");
    renderOverview();
    renderOccurrenceOptions();
    updateControls();
    setStatus(`Loading ${summary.label || id}…`);
    setTimelineLoading(true);
    return recordedNotice;
  }

  function activateRecordedWindow(summary, detail, index, embedded, id, recordedNotice) {
    state.detail = detail;
    state.detailIndex = index;
    setupCollector(index, detail);
    state.viewStart = big(detail.focal_start_ns ?? detail.start_ns);
    state.viewEnd = big(detail.focal_end_ns ?? detail.end_ns);
    ui.resetView.textContent = detail.context ? "Fit context" : "Fit window";
    state.thread = Object.hasOwn(detail, "selected_thread")
      ? String(detail.selected_thread || "") : "";
    renderThreadOptions();
    setupLanes(index);
    ui.timelineScroll.scrollTop = 0;
    ui.rangeStart.value = "";
    ui.rangeEnd.value = "";
    renderAll();
    if (manifest.schema === "ovperf-hot-path-v3") renderV3ScopeNavigation(summary)
      .catch((error) => setStatus(`Recorded child scopes unavailable: ${viewerErrorMessage(error)}`, true));
    if (index) {
      refreshCollectorMetrics();
      refreshViewportPages();
      scheduleViewportAnalysis();
    }
    else {
      setTimelineLoading();
      ui.timelineCoverage.textContent = state.lanes.length
        ? "Legacy whole-window detail ready."
        : "Known empty retained detail: no NVTX intervals, CPU samples, or support bands were recorded.";
    }
    let status = recordedNotice;
    if (!status) {
      if (embedded && Object.hasOwn(embedded, id)) status = "Selected-window export · embedded data";
      else status = index ? "Inspecting a recorded occurrence with indexed detail. Pages follow the visible expanded lanes and time."
        : "Inspecting legacy recorded detail. The complete selected window was loaded because v1 has no viewport index.";
    }
    setStatus(status);
  }

  function loadRecordedWindowIndex(summary) {
    return manifest.schema === "ovperf-hot-path-v3" ? loadV3DetailIndex(summary) : loadDetailIndex(summary);
  }

  async function selectWindow(id, notice = "") {
    const summary = (manifest.windows || []).find((window) => String(window.id) === id);
    if (!summary && manifest.schema === "ovperf-hot-path-v3" && manifest.catalog) {
      try { await openV3Window(id, notice); }
      catch (error) { setStatus(viewerErrorMessage(error), true); }
      return;
    }
    if (!summary) return;
    if (!hasRecordedDetail(summary)) {
      showUnretainedWindow(summary, id);
      return;
    }
    const request = ++state.request;
    const recordedNotice = prepareRecordedWindow(summary, id, notice);
    try {
      const embedded = globalThis.OVPERF_HOT_PATH_EMBEDDED;
      let index = null;
      let detail;
      if (embedded && Object.hasOwn(embedded, id)) detail = await loadWindow(summary);
      else if (manifest.schema === "ovperf-hot-path-v2" || manifest.schema === "ovperf-hot-path-v3") {
        index = await loadRecordedWindowIndex(summary);
        detail = detailFromIndex(index);
      } else detail = await loadWindow(summary);
      if (request !== state.request) return;
      activateRecordedWindow(summary, detail, index, embedded, id, recordedNotice);
    } catch (error) {
      if (request !== state.request) return;
      state.detail = null;
      ui.collectorStatus.textContent = `${collectorExtractionText()} Selected retained scope: failed to load or validate · ${viewerErrorMessage(error)}. Visible interval: unknown.`;
      ui.collectorRetry.hidden = false;
      setTimelineLoading();
      updateControls();
      setStatus(viewerErrorMessage(error), true);
    }
  }

  function zoomSelection() {
    if (!state.detail) return;
    const selected = selectedRecord();
    let start = state.selectionTarget === "range" ? state.rangeStart : null;
    let end = state.selectionTarget === "range" ? state.rangeEnd : null;
    if (start === null && selected && state.eventId) {
      start = big(selected.start_ns);
      end = big(selected.end_ns);
    } else if (start === null && selected && state.sampleId) {
      start = big(selected.timestamp_ns);
      end = start + 1n;
    }
    if (start === null && state.rangeStart !== null) {
      start = state.rangeStart;
      end = state.rangeEnd;
    }
    if (start === null || end === null) return;
    const windowStart = big(state.detail.start_ns);
    const windowEnd = big(state.detail.end_ns);
    start = clamp(start, windowStart, windowEnd - 1n);
    end = clamp(end, start + 1n, windowEnd);
    setViewport({ start, end });
  }

  function resetView() {
    if (!state.detail) return;
    const bounds = contextBounds(state.detail);
    setViewport({ start: big(bounds.start_ns), end: big(bounds.end_ns) });
  }

  function resetFilters() {
    state.focusedThread = "";
    state.detailLane = "";
    ui.threadId.value = "";
    ui.threadId.setCustomValidity("");
    state.thread = "";
    state.query = "";
    ui.threadSelect.value = "";
    ui.search.value = "";
    resetView();
  }

  function updateViewportStatus() {
    if (!state.detail) return;
    const label = `${durationText(state.viewEnd - state.viewStart)} shown · ${state.focusedThread ? state.laneLayout.length + " of " + state.lanes.length : state.lanes.length} lanes${state.thread ? " · analytical thread selected" : ""}`;
    const title = `Viewport [${state.viewStart}, ${state.viewEnd}) ns`;
    const rangeStart = state.rangeStart === null ? "" : String(state.rangeStart);
    const rangeEnd = state.rangeEnd === null ? "" : String(state.rangeEnd);
    if (ui.viewport.textContent !== label) ui.viewport.textContent = label;
    if (ui.viewport.title !== title) ui.viewport.title = title;
    if (ui.rangeStart.value !== rangeStart) ui.rangeStart.value = rangeStart;
    if (ui.rangeEnd.value !== rangeEnd) ui.rangeEnd.value = rangeEnd;
    renderSelection();
    updateControls();
  }

  function releaseViewportProjections() {
    if (!state.detail) return;
    detailRecordSnapshots.delete(state.detail);
    state.detail.samples = []; state.detail.support_bands = [];
    state.timelineSamples = []; state.timelineBands = [];
    const paint = state.timelinePaintData;
    // Retire paint flags before replacement projection can report new density on the same lane.
    if (paint?.sampleDensityOwner === state.timelineSampleDensityLanes) {
      for (const id of paint.sampleDensityLanes || []) state.timelineSampleDensityLanes.delete(id);
    }
    // Keep exact NVTX and overviews, but drop every reference to superseded compact rows.
    state.timelinePaintData = paint && { ...paint,
      lanes: new Map([...paint.lanes].map(([id, records]) => [id, { ...records, samples: [], bands: [] }])),
      pageLanes: null, leafDepths: new Map(), supportProjections: new Map(), supportToken: null,
      pendingSamples: true, sampleDensityLanes: new Set(), sampleDensityOwner: null,
    };
    if (paint?.sampleDensityLanes?.size) setTimelineCoverage();
    state.hitRegions = []; state.timelineProjectionRows = null;
    detailPages.trim();
  }

  function renderAfterNavigation(immediate = false) {
    if (immediate) {
      updateViewportStatus();
      scheduleTimelinePaint();
      renderAll();
      return;
    }
    if (state.detailIndex && manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
      state.analysis = null;
      renderPendingAnalysis();
    }
    ++state.viewportRequest;
    if (state.detailIndex) setTimelineLoading();
    const previousError = Boolean(state.analysisError || state.coverageError);
    state.analysisError = "";
    clearCoverageError();
    if (previousError) {
      ui.timelineRetry.hidden = true;
      if (!state.analysis && state.detailIndex) renderPendingAnalysis();
    }
    updateViewportStatus();
    scheduleTimelinePaint();
    clearTimeout(state.analysisTimer);
    const analysisRequest = ++state.analysisRequest;
    clearTimeout(state.searchTimer);
    ++state.searchRequest;
    state.searchMatches = { events: [], samples: [], bands: [] };
    state.searchReadyQuery = "";
    labelPreviousAnalysis("updating…");
    const coverage = state.analysis
      ? `Viewport changed · waiting 150 ms to update complete statistics. Previous complete scope [${state.analysis.start}, ${state.analysis.end}) ns remains displayed.`
      : "Viewport changed · waiting 150 ms to load complete statistics; no partial denominator is shown.";
    if (ui.timelineCoverage.textContent !== coverage) setTimelineCoverage(coverage);
    scheduleAnalysisRefresh(analysisRequest, () => {
      if (state.detailIndex) {
        return Promise.all([
          refreshViewportPages(),
          refreshViewportAnalysis(analysisRequest),
          refreshCollectorMetrics(),
          refreshGpuEvidence(),
          state.query ? scheduleIndexedSearch(0) : null,
        ]);
      }
      else {
        renderAll();
        ui.timelineCoverage.textContent = "Legacy whole-window detail ready.";
      }
      return Promise.resolve();
    }, 150);
  }

  function setViewport(viewport, immediate = false) {
    if (!state.detail) return;
    const bounded = panViewport(viewport.start, viewport.end, 0n, big(state.detail.start_ns), big(state.detail.end_ns));
    state.viewStart = bounded.start;
    state.viewEnd = bounded.end;
    renderAfterNavigation(immediate);
  }

  function zoomViewport(numerator, denominator, anchor = (state.viewStart + state.viewEnd) / 2n) {
    if (!state.detail) return;
    setViewport(scaleViewport(state.viewStart, state.viewEnd, big(state.detail.start_ns), big(state.detail.end_ns), anchor, numerator, denominator));
  }

  function openNvtxZones(laneId = null) {
    if (!state.detail) return;
    const selectedLane = state.thread && state.lanes.find((item) => item.id === state.thread && item.event_count > 0);
    const lane = laneId ? state.lanes.find((item) => item.id === laneId)
      : selectedLane || state.lanes.find((item) => !item.collapsed && item.event_count > 0)
        || state.lanes.find((item) => item.event_count > 0);
    if (!lane?.event_count) return;
    lane.collapsed = false;
    state.detailLane = lane.id;
    collapseState.set(laneStateKey(lane.id), false);
    ui.allTimelineRanges.checked = true;
    hideTimelineTooltip();
    // Opening NVTX reveals the lane; only explicit zoom controls change time bounds.
    renderAfterNavigation(true);
    layoutLanes();
    scrollToLane(lane.id);
  }

  function clearSelection() {
    state.eventId = "";
    state.sampleId = "";
    state.selectedSnapshot = null;
    state.selectionTarget = "";
    state.rangeStart = null;
    state.rangeEnd = null;
    detailPages.trim();
    renderSelection();
    renderStack();
    renderInspector();
    updateControls();
    scheduleTimelinePaint();
  }

  function revealSelectedViewport(selected) {
    const laneId = recordLaneId(selected);
    const eventMap = new Map((state.detail.events || []).map((event) => [String(event.id), event]));
    let depth = 0;
    if (state.eventId) depth = Number.isInteger(selected.depth) ? selected.depth : eventDepth(selected, eventMap);
    const lane = state.lanes.find((item) => item.id === laneId);
    if (lane && state.eventId) lane.eventRows = Math.max(lane.eventRows || 0, depth + 1);
    setLaneCollapsed(laneId, false);
    const layout = state.laneLayout.find((item) => item.lane.id === laneId);
    if (layout) scrollToLane(laneId, state.sampleId ? layout.sampleTop : 7 + depth * 18);
    state.selectionTarget = "record";
    zoomSelection();
    ui.timeline.focus();
  }

  function revealedSourceRecord(selectedPage, recordType, selected) {
    const samplePage = selectedPage?.compact ? { ...selectedPage, compact: { ...selectedPage.compact,
      entries: selectedPage.compact.entries.filter(row => String(row.id) === String(selected.id)) } } : selectedPage;
    if (!selectedPage) return selected;
    const records = recordType === "event" ? selectedPage.events : collectPageRecords([samplePage], "samples", projectionBudget([selectedPage]), null, null,
      row => String(row.id) === String(selected.id));
    return records.find((record) => String(record.id) === String(selected.id)) || selected;
  }

  function retainRevealedRecord(current, selected, recordType) {
    if (current !== selected) {
      if (recordType === "sample") retainSampleSnapshot(current);
      else state.selectedSnapshot = { ...current };
    }
  }

  async function revealAncestorsAndViewport(current, selected, recordType, index, windowId, loadPage) {
    const seen = new Set();
    for (let depth = 0; recordType === "event" && current?.parent_id !== null && current?.parent_id !== undefined && depth < 256; depth += 1) {
      const parentId = String(current.parent_id);
      if (seen.has(parentId)) break;
      seen.add(parentId);
      let parentPageId = current.parent_page_id;
      if (!parentPageId) {
        const entry = await findIdentityEntry(parentId, "event", index, windowId);
        if (state.windowId !== windowId) return;
        parentPageId = entry?.pageId;
      }
      const parentPage = await loadPage(parentPageId);
      if (!parentPage || state.windowId !== windowId) break;
      current = (parentPage.events || []).find((record) => String(record.id) === parentId) || null;
    }
    refreshDetailRecords();
    if (state.eventId === String(selected.id)) selectEvent(state.eventId, false, selected);
    revealSelectedViewport(selected);
  }

  async function revealSelected() {
    const selected = selectedRecord();
    if (!selected) return;
    if (!state.detailIndex) {
      revealSelectedViewport(selected);
      return;
    }
    const index = state.detailIndex;
    const windowId = state.windowId;
    const recordType = state.sampleId ? "sample" : "event";
    const loadPage = async (pageId) => {
      if (!pageId) return null;
      const cached = detailPages.get(String(pageId));
      if (cached) return cached;
      const descriptor = index.pages.find((page) => String(page.id) === String(pageId));
      if (!descriptor) throw new Error(`Indexed identity refers to missing detail page ${pageId}`);
      const page = await loadDetailPage(descriptor, windowId);
      return state.windowId === windowId ? page : null;
    };
    let selectedPageId = selected.page_id;
    if (!selectedPageId) {
      const identity = selected.source_id ?? selected.id;
      const entry = identity === undefined ? null : await findIdentityEntry(String(identity), recordType, index, windowId);
      if (state.windowId !== windowId) return;
      selectedPageId = entry?.pageId;
    }
    const selectedPage = await loadPage(selectedPageId);
    if (state.windowId !== windowId) return;
    let current = revealedSourceRecord(selectedPage, recordType, selected);
    retainRevealedRecord(current, selected, recordType);
    return revealAncestorsAndViewport(current, selected, recordType, index, windowId, loadPage);
  }

  function applyExactRange() {
    if (!state.detail) return;
    const validInteger = /^\d+$/;
    const startText = ui.rangeStart.value.trim();
    const endText = ui.rangeEnd.value.trim();
    let message = "";
    if (!validInteger.test(startText) || !validInteger.test(endText)) message = "Enter integer nanosecond bounds.";
    else {
      const start = big(startText);
      const end = big(endText);
      if (start < big(state.detail.start_ns) || end > big(state.detail.end_ns) || end <= start) message = `Range must be inside [${state.detail.start_ns}, ${state.detail.end_ns}) with end after start.`;
      else {
        state.rangeStart = start;
        state.rangeEnd = end;
        state.selectionTarget = "range";
      }
    }
    ui.rangeStart.setCustomValidity(message);
    ui.rangeEnd.setCustomValidity(message);
    if (message) { ui.rangeStart.reportValidity(); return; }
    renderAfterNavigation(true);
  }

  function normalizedWheelDelta(event) {
    let scale = 1;
    if (event.deltaMode === 1) scale = 16;
    else if (event.deltaMode === 2) scale = ui.timelineScroll.clientHeight;
    return { x: event.deltaX * scale, y: event.deltaY * scale };
  }

  function hitTimeline(clientX, clientY) {
    const rect = ui.timelineCanvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const metrics = timelineMetrics();
    if (x < metrics.plotLeft || x > metrics.plotLeft + metrics.plotWidth
      || y < TIMELINE_RULER || y > metrics.height) return null;
    return state.hitRegions.findLast((hit) => x >= hit.x && x <= hit.x + hit.width && y >= hit.y && y <= hit.y + hit.height);
  }

  function hideTimelineTooltip() {
    timelineHover = null;
    if (ui.timelineTooltip) ui.timelineTooltip.hidden = true;
  }

  function positionTimelineTooltip(tooltip, event) {
    const box = tooltip.getBoundingClientRect();
    const left = event.clientX + 12 + box.width > innerWidth - 8 ? event.clientX - box.width - 12 : event.clientX + 12;
    const top = event.clientY + 12 + box.height > innerHeight - 8 ? event.clientY - box.height - 12 : event.clientY + 12;
    tooltip.style.left = `${Math.max(8, Math.min(left, innerWidth - box.width - 8))}px`;
    tooltip.style.top = `${Math.max(8, Math.min(top, innerHeight - box.height - 8))}px`;
  }

  function showTimelineTooltip(event) {
    const tooltip = ui.timelineTooltip;
    if (!tooltip) return;
    const target = document.elementFromPoint(event.clientX, event.clientY);
    if (!state.detail || virtualMode() || !target || !ui.timelineSurface.contains(target) || target.closest("button")) {
      hideTimelineTooltip();
      return;
    }
    const hit = hitTimeline(event.clientX, event.clientY);
    if (!hit) { tooltip.hidden = true; return; }
    const record = hit.record;
    if (hit.type === "nvtx-overview") {
      tooltip.textContent = "Large recorded NVTX ranges are shown above density. Zoom in to resolve smaller zones; clicking preserves the time range.";
    } else {
      let label;
      if (hit.type === "band") label = frameLabel(record.frame);
      else label = hit.type === "sample" ? frameLabel((record.frames || []).at(-1))
        : record.label || record.activity_kind || "[Unlabeled range]";
      const durationLabel = hit.type === "band" ? "Estimated sample support" : "Duration";
      const timing = hit.type === "sample"
        ? `Sample at +${durationText(big(record.timestamp_ns) - big(state.detail.start_ns))} · call duration unavailable`
        : `${durationLabel}: ${durationText(big(record.end_ns) - big(record.start_ns))}`;
      tooltip.textContent = `${label}\n${timing}`;
    }
    tooltip.hidden = false;
    positionTimelineTooltip(tooltip, event);
  }

  function cancelTimelineDrag() {
    const drag = state.drag;
    if (!drag) return false;
    if (drag.pointerId !== undefined && ui.timelineScroll.hasPointerCapture?.(drag.pointerId)) ui.timelineScroll.releasePointerCapture(drag.pointerId);
    if (drag.rangeMode) {
      state.rangeStart = drag.previousRangeStart;
      state.rangeEnd = drag.previousRangeEnd;
      state.selectionTarget = drag.previousSelectionTarget;
    }
    state.drag = null;
    updateViewportStatus();
    scheduleTimelinePaint();
    return true;
  }

  function editableTarget(target) {
    return Boolean(target?.matches?.("input, textarea, select, [contenteditable=true]"));
  }

  function setupDetailMemoryControl() {
    // Hosted viewers also support bundles whose older HTML lacks this control.
    if (!ui.detailMemory) {
      const toolbar = document.querySelector(".timeline-toolbar");
      if (!toolbar) return;
      const label = node("label", "Detail memory ");
      ui.detailMemory = node("select");
      ui.detailMemory.id = "detail-memory-budget";
      for (const mib of [64, 128, 256, 512, 1024]) {
        const option = node("option", mib === 1024 ? "1 GiB" : `${mib} MiB`);
        option.value = String(mib);
        ui.detailMemory.append(option);
      }
      label.append(ui.detailMemory);
      toolbar.append(label);
    }
    ui.detailMemory.title = "Budget for decoded detail pages, not total browser memory. Increase for more detail; zoom in to need less memory.";
    ui.detailMemory.value = String(DETAIL_PAGE_CACHE_BYTES / 1024 ** 2);
    ui.detailMemory.addEventListener("change", () => {
      const mib = Number(ui.detailMemory.value);
      if (![64, 128, 256, 512, 1024].includes(mib)) return;
      DETAIL_PAGE_CACHE_BYTES = mib * 1024 ** 2;
      state.gpuEvidence = { token: "", pending: false, error: "", analysis: null };
      // Invalidate pending navigation before resizing, including its analysis.
      ++state.viewportRequest;
      ++state.analysisRequest;
      if (state.detailIndex && manifest?.required_capabilities?.includes(COMPACT_LAYOUT)) {
        state.analysis = null;
        releaseViewportProjections();
        renderPendingAnalysis();
      }
      detailPages.resize(DETAIL_PAGE_CACHE_BYTES);
      refreshDetailRecords();
      renderProvenance();
      renderAfterNavigation();
    });
  }

  function selectTimelineHit(hit) {
    if (hit) {
      if (hit.type === "nvtx-overview") openNvtxZones(hit.laneId);
      else if (hit.type === "event") selectEvent(hit.id, true, hit.record);
      else if (hit.type === "sample") selectSample(hit.id);
      else if (hit.type === "gpu") {
        const record = timelineGpuActivities().find((item) => String(item.id) === hit.id);
        if (record) selectGpu(record);
      }
    }
  }

  function setupTimelineInteractions() {
    if (!ui.timelineSurface) return;
    ui.timelineSurface.addEventListener("pointerleave", hideTimelineTooltip);
    globalThis.window.addEventListener("scroll", hideTimelineTooltip, true);
    globalThis.window.addEventListener("blur", hideTimelineTooltip);
    globalThis.window.addEventListener("keydown", (event) => { if (event.key === "Escape") hideTimelineTooltip(); });
    ui.timelineScroll.addEventListener("scroll", scheduleTimelinePaint, { passive: true });
    ui.timelineScroll.addEventListener("wheel", (event) => {
      hideTimelineTooltip();
      if (!state.detail) return;
      const delta = normalizedWheelDelta(event);
      if (event.ctrlKey) {
        event.preventDefault();
        zoomViewport(delta.y < 0 ? 4n : 5n, delta.y < 0 ? 5n : 4n, timeForCanvasX(event.clientX));
      } else if (event.shiftKey || Math.abs(delta.x) > Math.abs(delta.y)) {
        event.preventDefault();
        const pixels = event.shiftKey ? delta.y : delta.x;
        const metrics = timelineMetrics();
        const timeDelta = (state.viewEnd - state.viewStart) * BigInt(Math.round(pixels * 1_000)) / BigInt(Math.max(1, Math.round(metrics.plotWidth * 1_000)));
        setViewport(panViewport(state.viewStart, state.viewEnd, timeDelta, big(state.detail.start_ns), big(state.detail.end_ns)));
      }
    }, { passive: false });
    ui.timelineScroll.addEventListener("pointerdown", (event) => {
      hideTimelineTooltip();
      if (!state.detail || event.button !== 0 || editableTarget(event.target) || event.target.closest("button")) return;
      state.drag = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        viewportStart: state.viewStart,
        viewportEnd: state.viewEnd,
        scrollTop: ui.timelineScroll.scrollTop,
        rangeMode: state.interactionMode === "range" && !state.spacePan,
        previousRangeStart: state.rangeStart,
        previousRangeEnd: state.rangeEnd,
        previousSelectionTarget: state.selectionTarget,
        moved: false,
      };
    });
    ui.timelineScroll.addEventListener("pointermove", (event) => {
      const drag = state.drag;
      if (!drag) {
        timelineHover = { clientX: event.clientX, clientY: event.clientY };
        showTimelineTooltip(timelineHover);
        return;
      }
      if (drag.pointerId !== event.pointerId) return;
      const dx = event.clientX - drag.startX;
      const dy = event.clientY - drag.startY;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      if (!drag.moved) {
        drag.moved = true;
        ui.timelineScroll.setPointerCapture(event.pointerId);
      }
      if (drag.rangeMode) {
        const first = timeForCanvasX(drag.startX);
        const second = timeForCanvasX(event.clientX);
        state.rangeStart = minBig(first, second);
        state.rangeEnd = maxBig(first, second);
        if (state.rangeEnd <= state.rangeStart) state.rangeEnd = state.rangeStart + 1n;
        state.selectionTarget = "range";
        updateViewportStatus();
        scheduleTimelinePaint();
      } else {
        const metrics = timelineMetrics();
        const delta = -(drag.viewportEnd - drag.viewportStart) * BigInt(Math.round(dx * 1_000)) / BigInt(Math.max(1, Math.round(metrics.plotWidth * 1_000)));
        const next = panViewport(drag.viewportStart, drag.viewportEnd, delta, big(state.detail.start_ns), big(state.detail.end_ns));
        state.viewStart = next.start;
        state.viewEnd = next.end;
        ui.timelineScroll.scrollTop = Math.max(0, drag.scrollTop - dy);
        renderAfterNavigation();
      }
    });
    ui.timelineScroll.addEventListener("pointerup", (event) => {
      const drag = state.drag;
      if (!drag) return;
      if (drag.pointerId !== event.pointerId) return;
      state.drag = null;
      if (drag.moved) {
        if (ui.timelineScroll.hasPointerCapture(event.pointerId)) ui.timelineScroll.releasePointerCapture(event.pointerId);
        renderAfterNavigation();
        return;
      }
      if (timelineFrame) {
        (globalThis.cancelAnimationFrame || clearTimeout)(timelineFrame);
        timelineFrame = 0;
        drawTimeline();
      }
      const hit = hitTimeline(event.clientX, event.clientY);
      selectTimelineHit(hit);
    });
    ui.timelineScroll.addEventListener("pointercancel", cancelTimelineDrag);
    ui.timeline.addEventListener("keydown", (event) => {
      if (!state.detail || editableTarget(event.target) || event.target.closest?.("button")) return;
      const span = state.viewEnd - state.viewStart;
      const pan = (delta) => setViewport(panViewport(state.viewStart, state.viewEnd, delta, big(state.detail.start_ns), big(state.detail.end_ns)));
      let handled = true;
      switch (event.key) {
        case "ArrowLeft": pan(-(span / 10n || 1n)); break;
        case "ArrowRight": pan(span / 10n || 1n); break;
        case "ArrowUp": ui.timelineScroll.scrollBy({ top: -COLLAPSED_LANE_HEIGHT }); break;
        case "ArrowDown": ui.timelineScroll.scrollBy({ top: COLLAPSED_LANE_HEIGHT }); break;
        case "PageUp": ui.timelineScroll.scrollBy({ top: -ui.timelineScroll.clientHeight }); break;
        case "PageDown": ui.timelineScroll.scrollBy({ top: ui.timelineScroll.clientHeight }); break;
        case "+": case "=": zoomViewport(4n, 5n); break;
        case "-": zoomViewport(5n, 4n); break;
        case "Home": resetView(); break;
        case "Escape": if (!cancelTimelineDrag()) clearSelection(); break;
        case " ": state.spacePan = true; break;
        default:
          if (event.key.toLocaleLowerCase() === "f") zoomSelection();
          else handled = false;
      }
      if (handled) event.preventDefault();
    });
    ui.timeline.addEventListener("keyup", (event) => { if (event.key === " ") state.spacePan = false; });
    ui.timeline.addEventListener("blur", () => { state.spacePan = false; });
    if (globalThis.ResizeObserver) new ResizeObserver(() => { layoutLanes(); scheduleTimelinePaint(); }).observe(ui.timelineSurface);
  }

  function scopeText(lanes = state.lanes) {
    const collapsed = lanes.filter((lane) => lane.collapsed).length;
    return `${state.detail.label || state.detail.id}; [${state.viewStart}, ${state.viewEnd}) ns; ${state.thread ? "analytical thread " + state.thread : "all analytical threads"}; ${lanes.length} painted lanes (${collapsed} collapsed)`;
  }

  function v3SummarySvg() {
    const group = selectedGroup();
    const page = state.v3ZonePage;
    const rows = v3VisibleZoneRows();
    const width = 1400;
    const height = 225 + Math.min(rows.length, MAX_EXPORTED_ZONE_ROWS) * 28;
    const svg = svgNode("svg", { xmlns: SVG_NS, width, height, viewBox: `0 0 ${width} ${height}`, role: "img",
      "aria-label": "Visible page of complete-group zone rankings" });
    svg.append(svgNode("title", {}, "Recorded group zone ranking — visible page subset"));
    appendRetentionMetadata(svg);
    svg.append(svgNode("desc", {}, `Source ${sourceText()}. ${group?.window_count || 0} recorded occurrences. ${metricName()} ${state.sortDirection} ranking; visible page filters: query ${ui.virtualZoneSearch.value || "none"}, all zones ${ui.virtualAllZones.checked}. Only currently displayed rows are pictured; per-zone statistics retain complete-group observed-only denominators. Missing values are not zero-filled.`));
    svg.append(svgNode("rect", { x: 0, y: 0, width, height, fill: (presentationColors["background"] || "#0a0d12") }));
    svg.append(svgNode("text", { x: 25, y: 40, fill: presentationColors.text || "#edf3f8", "font-size": 24 }, "ovperf recorded group zone ranking"));
    svg.append(svgNode("text", { x: 25, y: 66, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 13 }, `${metricName()} ${state.sortDirection} · visible zone page ${page?.start + 1 || 0}–${page?.next || 0} of ${group?.v3Metadata?.zone_summary?.count || 0}; ${rows.length} displayed; ${group?.window_count || 0} occurrence denominator`));
    svg.append(svgNode("text", { x: 25, y: 90, fill: "#ffcc66", "font-size": 13 }, "Exact producer-computed observed-only zone statistics; this graphic is a visible subset."));
    svg.append(svgNode("text", { x: 25, y: 113, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 12 }, `Source: ${sourceText()} · Viewer: ${viewerRelease?.build_id || "bundled snapshot"}`));
    svg.append(svgNode("text", { x: 25, y: 136, fill: "#ffcc66", "font-size": 12 }, `Warnings: ${allWarnings().slice(0, 2).join("; ") || "none"} · Missing observations are gaps, never zero.`));
    ["Zone", "Median", "P95", "P99", "Sum", "Observed/total"].forEach((label, index) =>
      svg.append(svgNode("text", { x: [25, 650, 795, 935, 1075, 1220][index], y: 170, fill: "#b9ef5f", "font-size": 12 }, label)));
    rows.slice(0, MAX_EXPORTED_ZONE_ROWS).forEach((row, index) => {
      const y = 197 + index * 28;
      [String(row.label || row.key).slice(0, 75), medianDurationText(big(row.median_twice_ns)),
        durationText(row.p95_ns), durationText(row.p99_ns), durationText(row.sum_ns),
        `${row.observed_count}/${group.window_count}`].forEach((value, column) =>
        svg.append(svgNode("text", { x: [25, 650, 795, 935, 1075, 1220][column], y, fill: presentationColors.text || "#edf3f8", "font-size": 11 }, value)));
    });
    return svg;
  }

  function exportedStackText(stackLabels) {
    if (stackLabels.length) {
      const remainder = stackLabels.length > 6 ? " (+" + (stackLabels.length - 6) + " more)" : "";
      return stackLabels.slice(0, 6).join(" → ") + remainder;
    }
    if (state.coverageError || state.analysisError) return "sampled detail unavailable; see warnings";
    if (state.timelinePaintData?.pendingSamples || ui.timelineLoading.hidden === false) return "sampled detail loading; no loaded samples in this visible subset";
    return "none recorded in the selected scope";
  }

  function exportSvgDocument() {
    if (virtualMode() && manifest.schema === "ovperf-hot-path-v3") return v3SummarySvg();
    if (virtualMode()) return evolutionSvg(true);
    const scrollTop = Math.max(0, ui.timelineScroll.scrollTop - ui.timelineStage.offsetTop);
    const scrollBottom = ui.timelineScroll.scrollTop + ui.timelineScroll.clientHeight - ui.timelineStage.offsetTop;
    const lanes = state.laneLayout.filter((layout) => layout.bottom >= scrollTop && layout.top <= scrollBottom).map((layout) => layout.lane);
    const laneIds = new Set(lanes.map((lane) => lane.id));
    const events = (state.detail.events || []).filter((event) => overlapsView(event) && laneIds.has(recordLaneId(event)));
    const samples = (state.detail.samples || []).filter((sample) => matchesSampleSource(sample) && sampleInView(sample) && laneIds.has(recordLaneId(sample)));
    const gpuFilter = (record) => (!state.gpuDevice || String(record.device_id) === state.gpuDevice)
      && (!state.gpuLane || String(record.lane_id) === state.gpuLane);
    const warnings = allWarnings();
    const stackLabels = [...new Set(samples.flatMap((sample) => (sample.frames || []).map(frameLabel)))];
    const stackText = exportedStackText(stackLabels);
    const sourceLocations = [...new Set(samples.flatMap((sample) => (sample.frames || []).map((frame) => {
      const location = frameSourceLocation(frame);
      const source = frameSourceLink(frame);
      const revision = source ? " · Kit " + source.revision : "";
      return location ? `${location}${revision}` : "";
    }).filter(Boolean)))];
    const sourceLines = sourceLocations.slice(0, 6).flatMap((text) => text.match(/.{1,155}/gu) || []);
    if (sourceLocations.length > 6) sourceLines.push(`(+${sourceLocations.length - 6} more source locations omitted)`);
    const collectorStatus = collectorAvailabilityText();
    const collectorStatusLines = collectorStatus.match(/.{1,175}(?:\s|$)|.{1,175}/gu) || [];
    const sourceHeight = (sourceLines.length + collectorStatusLines.length) * 18;
    const width = 1400;
    const laneHeight = 82;
    const collectorSeries = state.collectorSeries.filter((series) => state.collectorChoices.get(String(series.id)));
    const collectorHeight = collectorSeries.length * 84;
    const height = collectorHeight + 215 + sourceHeight + Math.max(1, lanes.length) * laneHeight + Math.min(3, warnings.length) * 20;
    const svg = svgNode("svg", { xmlns: SVG_NS, width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Selected ovperf hot-path scope" });
    svg.append(svgNode("title", {}, "Selected ovperf hot-path scope"));
    appendRetentionMetadata(svg);
    svg.append(svgNode("desc", {}, `Source: ${sourceText()}. Visible visual subset: ${scopeText(lanes)}. ${collectorStatus} GPU filter: device ${state.gpuDevice || "all"}, lane ${state.gpuLane || "all"}. Collapsed lanes and dense records use labeled activity aggregation. Legend: NVTX intervals, largest recorded branch, ${sampleSourceLabel()} samples, recorded GPU activities and metric points. This graphic shows only loaded visible records, not complete-scope rankings or utilization. Warnings: ${warnings.join("; ") || "none"}.`));
    svg.append(svgNode("rect", { x: 0, y: 0, width, height, fill: (presentationColors["background"] || "#0a0d12") }));
    svg.append(svgNode("text", { x: 26, y: 38, fill: presentationColors.text || "#edf3f8", "font-family": "system-ui, sans-serif", "font-size": 24, "font-weight": 700 }, "ovperf selected hot-path scope"));
    svg.append(svgNode("text", { x: 26, y: 67, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-family": "monospace", "font-size": 13 }, `Source: ${sourceText()} · Viewer: ${viewerRelease?.build_id || "bundled snapshot"}`));
    svg.append(svgNode("text", { x: 26, y: 89, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-family": "monospace", "font-size": 13 }, `Visible subset: ${scopeText(lanes)} · GPU device ${state.gpuDevice || "all"}, lane ${state.gpuLane || "all"}`));
    svg.append(svgNode("text", { x: 26, y: 116, fill: "#b9ef5f", "font-family": "system-ui, sans-serif", "font-size": 13 }, "Visible subset: blue = NVTX; green = recorded GPU activity/branch; gold = CPU or GPU metric point; magenta = search"));
    svg.append(svgNode("text", { x: 26, y: 139, fill: "#ffcc66", "font-family": "system-ui, sans-serif", "font-size": 13 }, `Warnings (${warnings.length}): ${warnings.slice(0, 3).join("; ") || "none"}`));
    svg.append(svgNode("text", { x: 26, y: 162, fill: (presentationColors["text"] || "#f0e9ff"), "font-family": "monospace", "font-size": 13 }, `Sampled stack/library labels: ${stackText}`));
    sourceLines.forEach((text, index) => svg.append(svgNode("text", { x: 26, y: 182 + index * 18, fill: (presentationColors["text"] || "#f0e9ff"), "font-family": "monospace", "font-size": 13 }, text)));
    collectorStatusLines.forEach((text, index) => svg.append(svgNode("text", { x: 26, y: 182 + (sourceLines.length + index) * 18, fill: presentationColors["plot-text"] || "#9aabbc", "font-family": "system-ui, sans-serif", "font-size": 11 }, text)));
    collectorSeries.forEach((series, index) => {
      const y = 195 + sourceHeight + index * 84;
      const group = svgNode("g", { transform: `translate(0 ${y})` });
      group.append(svgNode("text", { x: 26, y: 0, fill: presentationColors.text || "#edf3f8", "font-size": 12 }, `${series.metric_name || series.label} · ${series.unit || "unknown unit"}`),
        svgNode("text", { x: 26, y: 15, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 10 }, collectorContext(series)));
      const plot = collectorPlot(series, collectorRecords(series), { width, plotLeft: 180, plotWidth: width - 206 }, false, collectorNotice());
      plot.setAttribute("y", "22");
      group.append(plot);
      svg.append(group);
    });
    const hot = new Set((state.detail.hot_path || []).map(String));
    lanes.forEach((lane, index) => {
      const y = 200 + sourceHeight + collectorHeight + index * laneHeight;
      const laneEvents = events.filter((event) => recordLaneId(event) === lane.id);
      const laneSamples = samples.filter((sample) => recordLaneId(sample) === lane.id);
      const gpuActivities = timelineGpuActivities().filter((record) => gpuFilter(record) && String(record.lane_id) === lane.id && overlapsView(record));
      const gpuScope = currentGpuScope();
      const gpuMetrics = (gpuScope?.gpuMetrics || state.detail.gpu_metrics || []).filter((record) => gpuFilter(record) && String(record.lane_id) === lane.id && inView(record.timestamp_ns));
      const gpuMemory = (gpuScope?.gpuMemory || state.detail.gpu_memory || []).filter((record) => gpuFilter(record) && String(record.lane_id) === lane.id && inView(record.timestamp_ns));
      const aggregated = lane.collapsed || laneEvents.length > 2_000 || laneSamples.length > 2_000;
      let laneNotice = "";
      if (lane.collapsed) laneNotice = " · collapsed coverage";
      else if (aggregated) laneNotice = " · density aggregation";
      svg.append(svgNode("text", { x: 26, y: y + 13, fill: presentationColors.text || "#edf3f8", "font-family": "system-ui, sans-serif", "font-size": 13 }, `${lane.label}${laneNotice}`));
      svg.append(svgNode("line", { x1: 180, y1: y + 22, x2: width - 26, y2: y + 22, stroke: (presentationColors["plot-border"] || "#2b3644") }));
      const drawnEvents = aggregated ? laneEvents.filter((_, recordIndex) => recordIndex % Math.max(1, Math.ceil(laneEvents.length / 500)) === 0) : laneEvents;
      drawnEvents.forEach((event) => {
        const position = trackPosition(event.start_ns, event.end_ns);
        const x = 180 + position.left / 100 * (width - 206);
        const w = Math.max(2, position.width / 100 * (width - 206));
        const isMatch = eventQueryMatches(event);
        svg.append(svgNode("rect", { x, y: y + 18, width: w, height: 24, rx: 2, fill: hot.has(String(event.id)) ? "#567f20" : "#255f96", stroke: isMatch ? "#ff78bc" : "#86b6e8", "stroke-width": isMatch ? 3 : 1 }));
        if (w > 55) svg.append(svgNode("text", { x: x + 4, y: y + 34, fill: "#ffffff", "font-family": "system-ui, sans-serif", "font-size": 10 }, String(event.label || "[Unlabeled range]").slice(0, Math.max(4, Math.floor(w / 7)))));
      });
      const drawnSamples = aggregated ? laneSamples.filter((_, recordIndex) => recordIndex % Math.max(1, Math.ceil(laneSamples.length / 500)) === 0) : laneSamples;
      drawnSamples.forEach((sample) => {
        const x = 180 + percent(big(sample.timestamp_ns), state.viewStart, state.viewEnd) / 100 * (width - 206);
        svg.append(svgNode("line", { x1: x, y1: y + 50, x2: x, y2: y + 68, stroke: "#e1ad3d", "stroke-width": 2 }));
      });
      gpuActivities.slice(0, 500).forEach((record) => {
        const position = trackPosition(record.start_ns, record.end_ns);
        const x = 180 + position.left / 100 * (width - 206);
        const w = Math.max(2, position.width / 100 * (width - 206));
        svg.append(svgNode("rect", { x, y: y + 18, width: w, height: 24, rx: 2,
          fill: "#567f20", stroke: "#b9ef5f" }));
        if (w > 55) svg.append(svgNode("text", { x: x + 4, y: y + 34, fill: "#ffffff", "font-size": 10 },
          String(record.label || record.activity_kind || "GPU activity").slice(0, Math.max(4, Math.floor(w / 7)))));
      });
      gpuMetrics.slice(0, 500).forEach((record) => {
        const x = 180 + percent(big(record.timestamp_ns), state.viewStart, state.viewEnd) / 100 * (width - 206);
        svg.append(svgNode("circle", { cx: x, cy: y + 55, r: 3, fill: "#e1ad3d" }));
      });
      gpuMemory.slice(0, 500).forEach((record) => {
        const x = 180 + percent(big(record.timestamp_ns), state.viewStart, state.viewEnd) / 100 * (width - 206);
        svg.append(svgNode("rect", { x: x - 2, y: y + 61, width: 4, height: 4, fill: "#ff78bc" }));
      });
      if (gpuActivities.length || gpuMetrics.length || gpuMemory.length) svg.append(svgNode("text", { x: 184, y: y + 76, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-size": 10 },
        `GPU visible subset: ${Math.min(500, gpuActivities.length)}/${gpuActivities.length} activities, ${Math.min(500, gpuMetrics.length)}/${gpuMetrics.length} points, ${Math.min(500, gpuMemory.length)}/${gpuMemory.length} memory changes`));
      if (aggregated) svg.append(svgNode("text", { x: 184, y: y + 76, fill: (presentationColors["plot-text"] || "#9aabbc"), "font-family": "system-ui, sans-serif", "font-size": 10 }, `Activity density subset · ${laneEvents.length} loaded NVTX records · ${laneSamples.length} loaded ${sampleSourceLabel()} samples; not utilization`));
    });
    return svg;
  }

  function safeFileName(extension) {
    const detail = virtualMode() ? selectedGroup().windows[0] : state.detail;
    const base = String(detail.label || detail.id || "hot-path").replace(/[^a-z0-9._-]+/gi, "-").replace(/^-|-$/g, "") || "hot-path";
    return `${base}-${virtualMode() ? "summary-" + state.sortMetric : "selected"}.${extension}`;
  }

  function download(blob, fileName) {
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = fileName;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  function safeJson(value) {
    const escapes = { "<": String.raw`\u003c`, ">": String.raw`\u003e`, "&": String.raw`\u0026`, "\u2028": String.raw`\u2028`, "\u2029": String.raw`\u2029` };
    return JSON.stringify(value).replace(/[<>&\u2028\u2029]/g, (character) => escapes[character]);
  }

  function safeInlineAsset(value, endTag) {
    return String(value).replace(new RegExp(`</${endTag}`, "gi"), String.raw`<\/${endTag}`);
  }

  function subsetPhaseBudget(events, sourceBudget, start, end) {
    if (!sourceBudget || !Array.isArray(sourceBudget.phases)) return null;
    const phaseIds = new Set(sourceBudget.phases.map((phase) => String(phase.id)));
    const phases = events
      .filter((event) => phaseIds.has(String(event.id)))
      .map((event) => ({
        id: String(event.id),
        label: event.label,
        inclusive_ns: String(big(event.end_ns) - big(event.start_ns)),
      }));
    const intervals = events
      .filter((event) => phaseIds.has(String(event.id)))
      .map((event) => [big(event.start_ns), big(event.end_ns)])
      .filter(([intervalStart, intervalEnd]) => intervalEnd > intervalStart)
      .sort((left, right) => compareBig(left[0], right[0]));
    let union = 0n;
    let unionStart = null;
    let unionEnd = null;
    intervals.forEach(([intervalStart, intervalEnd]) => {
      if (unionStart === null || intervalStart > unionEnd) {
        if (unionStart !== null) union += unionEnd - unionStart;
        unionStart = intervalStart;
        unionEnd = intervalEnd;
      } else if (intervalEnd > unionEnd) {
        unionEnd = intervalEnd;
      }
    });
    if (unionStart !== null) union += unionEnd - unionStart;
    const boundary = end > start ? end - start : 0n;
    return {
      boundary_ns: String(boundary),
      recorded_union_ns: String(union),
      uncovered_ns: String(boundary > union ? boundary - union : 0n),
      phases,
    };
  }

  function exportScopeChanged(scope) {
    return state.windowId !== scope.windowId || state.viewStart !== scope.viewStart
      || state.viewEnd !== scope.viewEnd || state.thread !== scope.thread
      || (scope.sampleKind !== undefined && state.sampleKind !== scope.sampleKind)
      || (scope.gpuDevice !== undefined && state.gpuDevice !== scope.gpuDevice)
      || (scope.gpuLane !== undefined && state.gpuLane !== scope.gpuLane)
      || (scope.query !== undefined && state.query !== scope.query)
      || (scope.detailCacheBytes !== undefined && DETAIL_PAGE_CACHE_BYTES !== scope.detailCacheBytes)
      || (scope.collectorSelection && JSON.stringify(scope.collectorSelection) !== JSON.stringify(collectorSelection()));
  }

  function legacyHtmlExportDetail(detail) {
    const recordCount = ["events", "samples", "support_bands", "gpu_activities", "gpu_metrics", "gpu_memory", "cuda_api", "collector_metrics"]
      .reduce((total, name) => total + (Array.isArray(detail[name]) ? detail[name].length : 0), 0);
    if (recordCount > MAX_HTML_EXPORT_RECORDS) {
      setStatus(`HTML export scope contains ${recordCount.toLocaleString()} legacy records; narrow the selected window below the ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} record export limit.`, true);
      return null;
    }
    return detail;
  }

  async function loadHtmlExportScope(scope, exportOwner = null) {
    if (!scope.detailIndex) return legacyHtmlExportDetail(scope.detail);
    const laneIds = new Set(scope.lanes.filter((lane) => !scope.thread || String(lane.global_tid ?? lane.id) === scope.thread || lane.id === scope.thread).map((lane) => lane.id));
    const descriptors = scope.detailIndex.pages.filter((page) => (collectorPage(page) ? selectedCollectorPage(page, scope.collectorSelection, scope.collectorSeries) : (page.record_kind?.startsWith("gpu_") || laneIds.has(String(page.lane_id))))
      && big(page.end_ns) > scope.viewStart && big(page.start_ns) < scope.viewEnd);
    const subwindowsDirectory = scope.detail.subwindows?.schema === "ovperf-hot-path-directory-v3" ? scope.detail.subwindows : null;
    const recordCount = descriptors.reduce((sum, page) => sum + Number(page.logical_record_count ?? page.record_count ?? (Number(page.event_count || 0) + Number(page.sample_count || 0) + Number(page.support_band_count || 0))), 0)
      + Number(subwindowsDirectory?.count || 0);
    if (recordCount > MAX_HTML_EXPORT_RECORDS) {
      setStatus(`HTML export scope contains ${recordCount.toLocaleString()} indexed records; narrow the time or analytical thread scope below the ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} record export limit.`, true);
      return null;
    }
    let reservation;
    try {
    reservation = reserveCompactPages(descriptors);
    const pages = [];
    for (let offset = 0; offset < descriptors.length; offset += 4) {
      setStatus(`Preparing complete HTML export · ${Math.min(offset, descriptors.length)}/${descriptors.length} detail pages validated…`);
      try {
        pages.push(...await loadReservedPages(descriptors.slice(offset, offset + 4), scope.windowId, reservation));
      } catch (error) {
        setStatus(`HTML export failed: ${viewerErrorMessage(error)}. No export was created.`, true);
        return null;
      }
      if (exportScopeChanged(scope)) {
        setStatus("HTML export canceled because the selected window, time range, or analytical thread changed. No export was created.", true);
        return null;
      }
    }
    const phaseRows = await phaseRowsForEvents(scope.detailIndex, pages.flatMap((page) => page.events || []),
      () => !exportScopeChanged(scope));
    if (exportScopeChanged(scope)) {
      setStatus("HTML export canceled because the selected scope changed. No export was created.", true);
      return null;
    }
    const budget = projectionBudget(pages, reservation);
    budget.current = () => !exportScopeChanged(scope);
    const result = {
      ...scope.detail,
      phase_budget: scope.detail.phase_budget ? { ...scope.detail.phase_budget, phases: phaseRows } : undefined,
      subwindows: subwindowsDirectory ? await readV3Directory(subwindowsDirectory, "subwindows") : scope.detail.subwindows,
      events: uniqueRecords(pages.flatMap((page) => page.events || []), "event"),
      samples: uniqueRecords(collectPageRecords(pages, "samples", budget, scope.viewStart, scope.viewEnd), "sample"),
      support_bands: uniqueRecords(collectPageRecords(pages, "support_bands", budget, scope.viewStart, scope.viewEnd), "support"),
      cuda_api: uniqueRecords(pages.flatMap((page) => page.cuda_api || []), "cuda_api"),
      gpu_activities: uniqueRecords(pages.flatMap((page) => page.gpu_activities || []), "gpu_activity"),
      gpu_metrics: uniqueRecords(pages.flatMap((page) => page.gpu_metrics || []), "gpu_metric"),
      gpu_memory: uniqueRecords(pages.flatMap((page) => page.gpu_memory || []), "gpu_memory"),
      collector_metrics: uniqueRecords(pages.flatMap((page) => page.collector_metrics || []), "collector_metric"),
    };
    exportOwner?.rows.push(...reservation.rows);
    return result;
    } finally { releaseCompactPages(reservation); }
  }

  async function exportV3GroupSummaryHtml() {
    const group = selectedGroup();
    if (!group?.v3Metadata) throw new Error("No complete v3 group summary is selected");
    const zonesDirectory = group.v3Metadata.zone_summary;
    const minimum = group.v3Directory.count + zonesDirectory.count;
    if (minimum > MAX_HTML_EXPORT_RECORDS) throw new Error(`Group summary contains at least ${minimum.toLocaleString()} records; the ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} record HTML export limit applies`);
    const windows = await readV3Directory(group.v3Directory, "windows");
    const zones = await readV3Directory(zonesDirectory, "zone-summary");
    const recordCount = windows.length + zones.length + zones.reduce((sum, zone) => sum + (inlineEvolution(zone)?.length ?? zone.evolution.count), 0);
    if (recordCount > MAX_HTML_EXPORT_RECORDS) throw new Error(`Group summary contains ${recordCount.toLocaleString()} records; the ${MAX_HTML_EXPORT_RECORDS.toLocaleString()} record HTML export limit applies`);
    if (group !== selectedGroup() || !virtualMode()) throw new Error("Selected group changed during HTML export");
    const summaries = new Map(windows.map((window) => [String(window.id), { window_id: String(window.id), zones: [] }]));
    const exact = Object.create(null);
    for (const [index, zone] of zones.entries()) {
      const evolution = inlineEvolution(zone) ?? await readV3Directory(zone.evolution, "zone-evolution");
      if (evolution.length !== zone.observed_count) throw new Error(`Incomplete zone evolution ${zone.key}`);
      exact[zone.key] = { median_twice_ns: zone.median_twice_ns, p95_ns: zone.p95_ns,
        p99_ns: zone.p99_ns, sum_ns: zone.sum_ns, observed: zone.observed_count,
        clipped_count: zone.clipped_count };
      const identity = { ...zone };
      for (const key of ["evolution", "evolution_inline", "rank", "observed_count", "missing_count",
        "median_twice_ns", "p95_ns", "p99_ns", "sum_ns", "clipped_count"]) delete identity[key];
      evolution.forEach((value) => {
        const summary = summaries.get(String(value.window_id));
        if (!summary) throw new Error(`Unknown group occurrence ${value.window_id}`);
        summary.zones.push({ ...identity, inclusive_ns: value.inclusive_ns,
          clipped_count: null });
      });
      if (group !== selectedGroup() || !virtualMode()) throw new Error("Selected group changed during HTML export");
      if (index % 16 === 0) setStatus(`Preparing exact group summary HTML · ${index + 1}/${zones.length} zones validated…`);
    }
    const zoneId = `zones:export:${group.v3Id}`;
    const compactWindows = windows.map((window) => {
      const summary = { ...window, detail_available: false, zone_data: { id: zoneId } };
      delete summary.detail_index;
      delete summary.child_scopes;
      delete summary.data_path;
      delete summary.data_paths;
      delete summary.part_count;
      return summary;
    });
    const subsetManifest = {
      ...manifest,
      schema: "ovperf-hot-path-v2",
      source: { ...manifest.source, subset: true },
      windows: compactWindows,
      resources: [],
      subset: { kind: "virtual-group", source_schema: "ovperf-hot-path-v3", source_group_id: group.v3Id,
        retention_coverage: group.v3Metadata.coverage,
        metric: state.sortMetric, sort_direction: state.sortDirection, zone_key: state.zoneKey,
        zone_query: ui.virtualZoneSearch.value, all_zones: ui.virtualAllZones.checked,
        zone_stats: exact, record_count: recordCount },
    };
    delete subsetManifest.catalog;
    delete subsetManifest.required_capabilities;
    downloadStandaloneHtml(subsetManifest, { [zoneId]: { id: zoneId, summaries: [...summaries.values()] } }, "ovperf recorded group summary");
    setStatus(`Exact group summary exported with ${windows.length} chronological occurrences, ${zones.length} zones, and observed-only statistics; per-occurrence clipped counts remain unknown.`);
  }

  async function exportStandaloneHtml() {
    if (!exportAssets || typeof exportAssets.css !== "string" || typeof exportAssets.js !== "string") {
      setStatus("Packaged viewer source is unavailable for standalone HTML export.", true);
      return;
    }
    if (virtualMode() && manifest.schema === "ovperf-hot-path-v3") {
      await exportV3GroupSummaryHtml();
      return;
    }
    if (virtualMode()) {
      const group = selectedGroup();
      const terms = kindTerms(group.windows[0]);
      const windows = group.windows.map((window) => {
        const summary = { ...window, detail_available: false, zone_data: { id: window.zone_data.id } };
        delete summary.data_path;
        delete summary.data_paths;
        delete summary.part_count;
        delete summary.detail_index;
        return summary;
      });
      const embedded = Object.fromEntries([...new Set(group.windows.map((window) => String(window.zone_data.id)))]
        .map((id) => [id, zoneLoaded.get(id)]));
      const subsetManifest = {
        ...manifest,
        source: { ...manifest.source, subset: true },
        windows,
        resources: [],
        subset: { kind: "virtual-group", metric: state.sortMetric, sort_direction: state.sortDirection, zone_key: state.zoneKey, zone_query: ui.virtualZoneSearch.value, all_zones: ui.virtualAllZones.checked },
      };
      downloadStandaloneHtml(subsetManifest, embedded, `ovperf ${terms.singular} summary`);
      setStatus(`Summary exported with all per-${terms.singular} zone statistics and chronological charts. Recorded event detail remains in the original report.`);
      return;
    }
    const scope = {
      windowId: state.windowId,
      viewStart: state.viewStart,
      viewEnd: state.viewEnd,
      thread: state.thread,
      sampleKind: state.sampleKind,
      gpuDevice: state.gpuDevice,
      gpuLane: state.gpuLane,
      collectorSelection: collectorSelection(),
      collectorSeries: state.collectorSeries,
      query: state.query,
      detailCacheBytes: DETAIL_PAGE_CACHE_BYTES,
      detail: state.detail,
      detailIndex: state.detailIndex,
      lanes: state.lanes.slice(),
      summary: selectedWindowSummary(),
    };
    const exportOwner = reserveCompactPages([]);
    try {
    // Complete the requested refresh before a download can navigate away from its loads.
    const refresh = state.analysisRefresh;
    if (refresh?.request === state.analysisRequest) await refresh.start();
    if (exportScopeChanged(scope)) {
      setStatus("HTML export canceled because the selected scope changed. No export was created.", true);
      return;
    }
    const exportDetail = await loadHtmlExportScope(scope, exportOwner);
    if (!exportDetail) return;
    if (exportScopeChanged(scope)) {
      setStatus("HTML export canceled because the selected window, time range, or analytical thread changed. No export was created.", true);
      return;
    }
    const summary = scope.summary;
    const id = String(scope.detail.id);
    const suffix = " [exported subset]";
    const label = String(scope.detail.label || id).endsWith(suffix) ? String(scope.detail.label || id) : `${scope.detail.label || id}${suffix}`;
    const overlapsScope = (record) => big(record.end_ns) > scope.viewStart && big(record.start_ns) < scope.viewEnd;
    const inScope = (timestamp) => big(timestamp) >= scope.viewStart && big(timestamp) < scope.viewEnd;
    const matchesScopeThread = (record) => !scope.thread || eventLane(record) === scope.thread;
    const matchesScopeSource = (record) => (record.kind || "periodic-cpu") === scope.sampleKind;
    const selectedEvents = (exportDetail.events || []).filter((event) => overlapsScope(event) && matchesScopeThread(event)).map((event) => {
      const start = clamp(big(event.start_ns), scope.viewStart, scope.viewEnd);
      const end = clamp(big(event.end_ns), scope.viewStart, scope.viewEnd);
      const clipped = start !== big(event.start_ns) || end !== big(event.end_ns);
      return {
        ...event,
        original_start_ns: event.original_start_ns || event.start_ns,
        original_end_ns: event.original_end_ns || event.end_ns,
        start_ns: String(start),
        end_ns: String(end),
        inclusive_ns: String(end - start),
        self_ns: clipped ? null : event.self_ns,
        clipped: Boolean(event.clipped || clipped),
      };
    });
    const selectedIds = new Set(selectedEvents.map((event) => String(event.id)));
    const selectedBands = (exportDetail.support_bands || [])
      .filter((band) => matchesScopeSource(band) && overlapsScope(band) && matchesScopeThread(band))
      .map((band) => ({
        ...band,
        start_ns: String(clamp(big(band.start_ns), scope.viewStart, scope.viewEnd)),
        end_ns: String(clamp(big(band.end_ns), scope.viewStart, scope.viewEnd)),
      }));
    const selectedSubwindows = (Array.isArray(exportDetail.subwindows) ? exportDetail.subwindows : [])
      .filter(overlapsScope)
      .map((subwindow) => ({
        ...subwindow,
        start_ns: String(clamp(big(subwindow.start_ns), scope.viewStart, scope.viewEnd)),
        end_ns: String(clamp(big(subwindow.end_ns), scope.viewStart, scope.viewEnd)),
      }));
    const notice = `Standalone subset: this file contains only selected window ${scope.detail.id} scope [${scope.viewStart}, ${scope.viewEnd}) ns${scope.thread ? " on thread " + scope.thread : ""} from ${sourceText()}; sample source: ${scope.sampleKind}.`;
    const detail = {
      ...scope.detail,
      label,
      start_ns: String(scope.viewStart),
      end_ns: String(scope.viewEnd),
      focal_start_ns: String(scope.viewStart),
      focal_end_ns: String(scope.viewEnd),
      context: {start_ns: String(scope.viewStart), end_ns: String(scope.viewEnd)},
      selected_thread: scope.thread || null,
      events: selectedEvents,
      samples: (exportDetail.samples || []).filter((sample) => matchesScopeSource(sample) && inScope(sample.timestamp_ns) && matchesScopeThread(sample)),
      support_bands: selectedBands,
      cuda_api: (exportDetail.cuda_api || []).filter(overlapsScope).filter(matchesScopeThread)
        .map((record) => ({ ...record, original_start_ns: record.original_start_ns || record.start_ns,
          original_end_ns: record.original_end_ns || record.end_ns,
          start_ns: String(clamp(big(record.start_ns), scope.viewStart, scope.viewEnd)),
          end_ns: String(clamp(big(record.end_ns), scope.viewStart, scope.viewEnd)) })),
      gpu_activities: (exportDetail.gpu_activities || []).filter(overlapsScope)
        .filter((record) => (!scope.gpuDevice || String(record.device_id) === scope.gpuDevice)
          && (!scope.gpuLane || String(record.lane_id) === scope.gpuLane))
        .map((record) => ({ ...record, original_start_ns: record.original_start_ns || record.start_ns,
          original_end_ns: record.original_end_ns || record.end_ns,
          start_ns: String(clamp(big(record.start_ns), scope.viewStart, scope.viewEnd)),
          end_ns: String(clamp(big(record.end_ns), scope.viewStart, scope.viewEnd)) })),
      gpu_metrics: (exportDetail.gpu_metrics || []).filter((record) => inScope(record.timestamp_ns)
        && (!scope.gpuDevice || String(record.device_id) === scope.gpuDevice)
        && (!scope.gpuLane || String(record.lane_id) === scope.gpuLane)),
      gpu_memory: (exportDetail.gpu_memory || []).filter((record) => inScope(record.timestamp_ns)
        && (!scope.gpuDevice || String(record.device_id) === scope.gpuDevice)
        && (!scope.gpuLane || String(record.lane_id) === scope.gpuLane)),
      collector_series: scope.collectorSeries.filter((series) => scope.collectorSelection.includes(String(series.id))),
      collector_metrics: (exportDetail.collector_metrics || []).filter((record) => inScope(record.timestamp_ns) && scope.collectorSelection.includes(String(record.series_id))),
      hot_path: (scope.detail.hot_path || []).filter((item) => {
        const value = String(item);
        return selectedIds.has(value) || (value.startsWith("unattributed:") && selectedIds.has(value.slice("unattributed:".length)));
      }),
      subwindows: selectedSubwindows,
      warnings: [...(scope.detail.warnings || []), notice],
    };
    const phaseBudget = subsetPhaseBudget(selectedEvents, exportDetail.phase_budget, scope.viewStart, scope.viewEnd);
    if (phaseBudget) detail.phase_budget = phaseBudget;
    else delete detail.phase_budget;
    delete detail.sample_summary;
    const windowSummary = {
      ...summary,
      label,
      start_ns: String(scope.viewStart),
      end_ns: String(scope.viewEnd),
      subwindows: selectedSubwindows,
    };
    delete windowSummary.data_path;
    delete windowSummary.data_paths;
    delete windowSummary.part_count;
    delete windowSummary.zone_data;
    delete windowSummary.detail_index;
    delete windowSummary.collector_coverage;
    const subsetManifest = {
      ...manifest,
      source: { ...manifest.source, subset: true },
      windows: [windowSummary],
      resources: [],
      subset: {
        kind: "selected-window",
        source_window_id: scope.detail.id,
        start_ns: String(scope.viewStart),
        end_ns: String(scope.viewEnd),
        global_tid: scope.thread || null,
        sample_kind: scope.sampleKind,
        gpu_device_id: scope.gpuDevice || null,
        gpu_lane_id: scope.gpuLane || null,
        collector_series: scope.collectorSelection,
      },
    };
    delete subsetManifest.catalog;

    downloadStandaloneHtml(subsetManifest, { [id]: detail }, "ovperf hot-path selected-window subset");
    setStatus("Selected window exported as a standalone HTML subset with embedded data and viewer resources.");
    } finally { releaseCompactPages(exportOwner); }
  }

  function downloadStandaloneHtml(subsetManifest, embedded, title) {
    subsetManifest = { ...subsetManifest, viewer: {
      ...subsetManifest.viewer, detail_cache_mib: DETAIL_PAGE_CACHE_BYTES / 1024 ** 2,
    } };
    const body = document.body.cloneNode(true);
    body.querySelector("#ai-analysis-content details")?.removeAttribute("open");
    body.querySelectorAll("script").forEach((script) => script.remove());
    body.querySelectorAll(".bundled-viewer-fallback, [data-ovperf-bundled-viewer], [data-ovperf-run-info], #gpu-evidence, #v3-scope-navigation, #v3-window-id, #v3-group-id, #v3-group-page, #v3-window-page").forEach((element) => element.remove());
    delete body.dataset.ovperfProfileUiBuild;
    // Rebuild dynamic content from the exported subset; hidden panes may hold a previous group.
    ["window-overview", "virtual-zones", "zone-evolution", "provenance", "warning-list", "diagnostic-list", "filter-counts", "ranked-zones", "phase-budget", "aggregate-only", "nvtx-tree", "selection-details", "function-summary", "module-summary", "full-stack", "window-select", "evolution-window", "thread-select", "lane-labels", "evidence-list", "collector-graphs", "collector-choices", "collector-sample-details", "collector-scope-targets", "collector-discovery-status"].forEach((id) => body.querySelector(`#${id}`).replaceChildren());
    ["collector-find-scopes", "collector-cancel-discovery"].forEach((id) => { body.querySelector(`#${id}`).hidden = true; });
    body.querySelector("#occurrence-position").textContent = "Selected scope";
    body.querySelector("#zone-evolution-title").textContent = "Boundary evolution";
    const serializedBody = new XMLSerializer().serializeToString(body);
    const bodyContents = serializedBody.slice(serializedBody.indexOf(">") + 1, serializedBody.lastIndexOf("</body>"));
    const bootstrap = [
      `globalThis.OVPERF_HOT_PATH_MANIFEST=${safeJson(subsetManifest)};`,
      `globalThis.OVPERF_HOT_PATH_EMBEDDED=${safeJson(embedded)};`,
      `globalThis.OVPERF_HOT_PATH_EXPORT_ASSETS=${safeJson(exportAssets)};`,
      `globalThis.OVPERF_HOT_PATH_VIEWER_RELEASE=${safeJson(viewerRelease || null)};`,
    ].join("\n");
    const html = [
      "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
      `<title>${title}</title><style>`,
      safeInlineAsset(exportAssets.css, "style"),
      "</style></head><body>",
      bodyContents,
      "<script>",
      bootstrap,
      "<" + "/script><script>",
      safeInlineAsset(exportAssets.js, "script"),
      "<" + "/script></body></html>",
    ].join("");
    download(new Blob([html], { type: "text/html;charset=utf-8" }), safeFileName("html"));
  }

  function svgExportScope(terms) {
    if (virtualMode() && manifest.schema === "ovperf-hot-path-v3") return "Visible page of complete-group zone rankings";
    if (virtualMode()) return "Displayed zones' virtual statistics and stacked " + terms.singular + " evolution";
    return "Selected scope";
  }

  function exportSvg() {
    const zoneCount = virtualMode() ? visibleVirtualRows().length : 0;
    if (zoneCount > MAX_EXPORTED_ZONE_ROWS) {
      setStatus(`Static SVG/PNG export has ${zoneCount} displayed zones. Filter to ${MAX_EXPORTED_ZONE_ROWS} or fewer; HTML export retains the complete group.`, true);
      return;
    }
    const text = new XMLSerializer().serializeToString(exportSvgDocument());
    download(new Blob([text], { type: "image/svg+xml;charset=utf-8" }), safeFileName("svg"));
    const group = selectedGroup();
    const terms = kindTerms(group?.windows[0] || {});
    setStatus(`${svgExportScope(terms)} exported as SVG with source and warnings.`);
  }

  function exportPng() {
    const zoneCount = virtualMode() ? visibleVirtualRows().length : 0;
    if (zoneCount > MAX_EXPORTED_ZONE_ROWS) {
      setStatus(`Static SVG/PNG export has ${zoneCount} displayed zones. Filter to ${MAX_EXPORTED_ZONE_ROWS} or fewer; HTML export retains the complete group.`, true);
      return;
    }
    const svg = exportSvgDocument();
    const fileName = safeFileName("png");
    const group = selectedGroup();
    const terms = kindTerms(group?.windows[0] || {});
    const scope = svgExportScope(terms);
    const width = Number(svg.getAttribute("width"));
    const height = Number(svg.getAttribute("height"));
    const source = new XMLSerializer().serializeToString(svg);
    const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml;charset=utf-8" }));
    const image = new Image();
    image.addEventListener("load", () => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      context.drawImage(image, 0, 0);
      URL.revokeObjectURL(url);
      canvas.toBlob((blob) => {
        if (!blob) { setStatus("PNG export is unavailable in this browser.", true); return; }
        download(blob, fileName);
        setStatus(`${scope} exported as PNG with source and warnings.`);
      }, "image/png");
    });
    image.addEventListener("error", () => {
      URL.revokeObjectURL(url);
      setStatus("The browser could not render the PNG export.", true);
    });
    image.src = url;
  }

  function renderHostedReleaseError(releaseError) {
    setStatus(`${releaseError} Use Open bundled viewer to load the stored snapshot.`, true);
    if (globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL) globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL("failed", releaseError);
    else {
      document.querySelector("[data-ovperf-fallback-message]").textContent = `${releaseError} `;
      const loading = document.querySelector("[data-ovperf-loading-progress]");
      if (loading) loading.hidden = true;
      const retry = document.querySelector("[data-ovperf-retry]");
      retry.hidden = false;
      retry.addEventListener("click", () => location.reload());
    }
  }

  function renderCaptureInformation() {
    state.view = "information";
    byId("occurrence-panel").hidden = true;
    ["aggregate-panel", "samples-panel", "stack-panel"].forEach((id) => { byId(id).hidden = true; });
    ui.overview.replaceChildren(
      node("h3", "Capture information"),
      node("p", "No supported timing evidence was recorded, so no frame or interval was fabricated.", "scope-note"),
    );
    const capabilities = Object.entries(manifest.capabilities || {})
      .map(([name, available]) => `${name.replaceAll("_", " ")}: ${available ? "available" : "unavailable"}`);
    ui.overview.append(node("p", capabilities.join(" · ") || "Capture capabilities were not recorded.", "filter-counts"));
    ui.provenance.replaceChildren();
    addDefinition(ui.provenance, "Capture", sourceText());
    addDefinition(ui.provenance, "Timing evidence", "Unavailable; no synthetic window was created");
    renderCaptureHealth();
    updateControls();
    ui.cohortSelect.disabled = true;
    setStatus("Capture information · no supported timing evidence.");
    globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL?.("ready");
  }

  function setupV3InitialGroups() {
    if (state.v3Group && state.groups.length) {
      const group = state.groups[0];
      group.v3Id = String(state.v3Group.id);
      group.v3Directory = state.v3Group.windows;
      group.v3Metadata = state.v3Group;
      group.window_count = state.v3Group.window_count;
      group.medianTwice = big(state.v3Group.median_twice_ns);
      group.p95 = big(state.v3Group.p95_ns);
      if (state.v3Group.retainedWindows) group.windows = state.v3Group.retainedWindows;
      (state.v3InitialGroups || []).forEach((metadata) => ingestV3Group(metadata));
      const lookup = node("label", "Open window ID ");
      const input = node("input");
      input.type = "search";
      input.id = "v3-window-id";
      lookup.append(input);
      document.querySelector(".overview-controls").append(lookup);
      const groupLookup = node("label", "Open group ID ");
      const groupInput = node("input");
      groupInput.type = "search";
      groupInput.id = "v3-group-id";
      groupLookup.append(groupInput);
      document.querySelector(".overview-controls").append(groupLookup);
      groupInput.addEventListener("input", async () => {
        const id = groupInput.value.trim();
        if (!id) return;
        const request = state.v3CatalogRequest = (state.v3CatalogRequest || 0) + 1;
        try {
          const target = await findV3Entry(manifest.catalog.groups, "groups", id);
          if (!target || request !== state.v3CatalogRequest) return;
          await openV3Window(String(target.representative_window_id));
        } catch (error) {
          if (request === state.v3CatalogRequest) setStatus(viewerErrorMessage(error), true);
        }
      });
      setupV3CatalogBrowsing();
      input.addEventListener("input", async () => {
        const id = input.value.trim();
        if (!id || id === state.windowId) return;
        const request = state.v3CatalogRequest = (state.v3CatalogRequest || 0) + 1;
        try {
          const window = await findV3Entry(manifest.catalog.windows, "windows", id);
          if (!window || request !== state.v3CatalogRequest) return;
          await openV3Window(id);
        } catch (error) {
          if (request === state.v3CatalogRequest) setStatus(viewerErrorMessage(error), true);
        }
      });
    }
  }

  function initializeWindowSelection() {
    if (manifest.schema === "ovperf-hot-path-v3" && manifest.source?.capture_bounds?.start_ns) {
      captureStart = big(manifest.source.capture_bounds.start_ns);
    } else captureStart = manifest.windows.reduce((earliest, window) => minBig(big(window.start_ns), earliest), big(manifest.windows[0].start_ns));
    const cohorts = [...new Set(state.groups.flatMap((group) => group.windows).map(cohortKey))];
    const initialV3Group = state.v3Group && state.groups.find((group) => group.v3Id === String(state.v3Group.id));
    if (initialV3Group) state.cohort = cohortKey(initialV3Group.representative);
    else state.cohort = cohorts.includes('["measured",false]') ? '["measured",false]' : cohorts[0];
    renderCohortOptions();
    return initialV3Group;
  }

  function pendingStylesheet(link) {
    return new Promise(resolve => {
      const settled = () => {
        link.removeEventListener("load", settled);
        link.removeEventListener("error", settled);
        resolve();
      };
      link.addEventListener("load", settled);
      link.addEventListener("error", settled);
    });
  }

  function formatRunInfoTimes() {
    for (const time of document.querySelectorAll("[data-ovperf-run-info] time[datetime]")) {
      time.textContent = formatRunTimestamp(time.getAttribute("datetime"));
    }  }

  function validateHostedManifest() {
    const releaseError = hostedReleaseError();
    if (releaseError) {
      renderHostedReleaseError(releaseError);
      return false;
    }
    if (!manifest || !supportsManifest(manifest.schema) || !Array.isArray(manifest.windows)) {
      const reason = "Missing or unsupported manifest.js (expected ovperf-hot-path-v1, ovperf-hot-path-v2 or ovperf-hot-path-v3).";
      setStatus(reason, true);
      globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL?.("failed", reason);
      return false;
    }
    return true;
  }

  function setupViewerControls() {
    ui.summaryView.addEventListener("click", () => {
      const group = selectedGroup();
      if (!group) return;
      selectVirtualGroup(group);
    });
    ui.recordedView.addEventListener("click", () => {
      const group = selectedGroup();
      if (group) selectWindow(state.windowId || String(group.representative.id));
    });
    ui.virtualRetry.addEventListener("click", () => {
      const group = selectedGroup();
      if (group) selectVirtualGroup(group);
    });
    ui.virtualAllZones.addEventListener("change", renderVirtual);
    ui.virtualZoneSearch.addEventListener("input", renderVirtual);
    ui.evolutionOpen.addEventListener("click", () => {
      if (ui.evolutionWindow.value) {
        if (manifest.schema === "ovperf-hot-path-v3") openV3Window(ui.evolutionWindow.value).catch(reportViewerError);
        else selectWindow(ui.evolutionWindow.value);
      }
    });
    const selectVisibleGroup = () => {
      const groups = visibleGroups();
      const current = groups.find((group) => group.key === state.groupKey);
      if (current && (current.v3Metadata || current.windows.some((window) => String(window.id) === state.windowId))) {
        renderOverview();
        if (virtualMode()) renderVirtual();
        else renderOccurrenceOptions();
      } else if (groups.length) selectGroup(preferredOverviewGroup(groups));
      else clearWindow();
    };
    ui.cohortSelect.addEventListener("change", () => {
      state.cohort = ui.cohortSelect.value;
      selectVisibleGroup();
    });
    ui.alternateBoundaries.addEventListener("change", () => {
      if (manifest.schema === "ovperf-hot-path-v3") {
        // A paged catalog retains whole-cohort statistics, not just manifest.windows.
        loadV3CatalogPage("groups", state.v3CatalogPages?.groups?.offset || 0)
          .catch(reportViewerError);
        const primary = state.groups.find((group) => group.key === state.v3PrimaryGroup?.key) || state.v3PrimaryGroup;
        if (!ui.alternateBoundaries.checked && isAlternateBoundary(selectedGroup()?.representative) && primary) {
          if (!state.groups.includes(primary)) state.groups.push(primary);
          if (visibleGroups().includes(primary)) {
            selectGroup(primary);
            return;
          }
        }
      } else state.groups = buildWindowGroups(manifest.windows, ui.alternateBoundaries.checked);
      selectVisibleGroup();
    });
    ui.groupSearch.addEventListener("input", selectVisibleGroup);
    ui.occurrenceSearch.addEventListener("input", renderOccurrenceOptions);
    ui.occurrenceSort.addEventListener("change", renderOccurrenceOptions);
    ui.allTimelineRanges.addEventListener("change", showAllNvtxThreads);
    ui.applyThread.addEventListener("click", applyThreadId);
    ui.threadId.addEventListener("input", () => ui.threadId.setCustomValidity(""));
    ui.threadId.addEventListener("keydown", (event) => { if (event.key === "Enter") applyThreadId(); });
    ui.allThreads.addEventListener("click", () => { ui.threadId.value = ""; applyThreadId(); });
    if (ui.sampleSource) {
      ui.sampleSource.value = state.sampleKind;
      ui.sampleSource.addEventListener("change", () => {
        state.sampleKind = ui.sampleSource.value;
        state.sampleKindExplicit = true;
        state.sampleId = "";
        state.selectedSnapshot = null;
        state.searchMatches = { events: [], samples: [], bands: [] };
        state.searchReadyQuery = "";
        ++state.searchRequest;
        renderAll();
        if (state.query) scheduleIndexedSearch();
      });
    }
    setupDetailMemoryControl();
    setupTimelineInteractions();
    const stepWindow = (step) => {
      const options = occurrenceOptions();
      const index = options.findIndex(({ window }) => String(window.id) === state.windowId);
      const next = options[index + step];
      if (index >= 0 && next) selectWindow(String(next.window.id));
    };
    ui.previousWindow.addEventListener("click", () => stepWindow(-1));
    ui.nextWindow.addEventListener("click", () => stepWindow(1));
    ui.windowSelect.addEventListener("change", () => selectWindow(ui.windowSelect.value));
    ui.threadSelect.addEventListener("change", () => {
      state.thread = ui.threadSelect.value;
      if (state.focusedThread) state.focusedThread = state.thread;
      ui.threadId.value = state.thread;
      ui.threadId.setCustomValidity("");
      if (state.coverageErrorSource === "search" || state.coverageErrorSource === "inspector") {
        clearCoverageError();
        ui.timelineRetry.hidden = !state.analysisError;
      }
      const previousError = Boolean(state.analysisError);
      state.analysisError = "";
      if (previousError) {
        ui.timelineRetry.hidden = true;
        if (!state.analysis && state.detailIndex) renderPendingAnalysis();
      }
      state.inspectorPage = 0;
      state.inspectorRows = null;
      state.inspectorToken = "";
      ++state.inspectorRequest;
      renderAll();
      revealThreadLane(state.thread);
      loadInspectorPage(0);
      scheduleViewportAnalysis();
      labelPreviousAnalysis("updating…");
      setTimelineCoverage(state.analysis
        ? `Analytical thread changed · waiting 150 ms. Previous complete scope [${state.analysis.start}, ${state.analysis.end}) ns remains displayed.`
        : "Analytical thread changed · waiting 150 ms to load complete statistics; no partial denominator is shown.");
      if (state.query) scheduleIndexedSearch();
    });
    ui.search.addEventListener("input", () => {
      state.query = ui.search.value.trim().toLocaleLowerCase();
      scheduleIndexedSearch();
      renderAll();
    });
    ui.collectorSearch.addEventListener("input", filterCollectorChoices);
    ui.collectorFind.addEventListener("click", discoverCollectorScopes);
    ui.collectorCancel.addEventListener("click", () => cancelCollectorDiscovery());
    ui.collectorFit.addEventListener("click", resetView);
    ui.collectorRetry.addEventListener("click", () => {
      if (!state.detail) { selectWindow(state.windowId); return; }
      refreshCollectorMetrics();
    });
    ui.zoom.addEventListener("click", zoomSelection);
    ui.openNvtx.addEventListener("click", () => openNvtxZones());
    ui.zoomIn.addEventListener("click", () => zoomViewport(4n, 5n));
    ui.zoomOut.addEventListener("click", () => zoomViewport(5n, 4n));
    ui.resetView.addEventListener("click", resetView);
    ui.resetFilters.addEventListener("click", resetFilters);
    ui.panMode.addEventListener("click", () => { state.interactionMode = "pan"; updateControls(); scheduleTimelinePaint(); });
    ui.rangeMode.addEventListener("click", () => { state.interactionMode = "range"; updateControls(); scheduleTimelinePaint(); });
    ui.applyRange.addEventListener("click", applyExactRange);
    ui.rangeStart.addEventListener("input", () => ui.rangeStart.setCustomValidity(""));
    ui.rangeEnd.addEventListener("input", () => ui.rangeEnd.setCustomValidity(""));
    ui.revealSelection.addEventListener("click", () => revealSelected().catch((error) => setStatus(viewerErrorMessage(error), true)));
    ui.evidencePrevious.addEventListener("click", () => loadInspectorPage(state.inspectorPage - 1));
    ui.evidenceNext.addEventListener("click", () => loadInspectorPage(state.inspectorPage + 1));
    ui.timelineRetry.addEventListener("click", () => {
      if (state.analysisError) scheduleViewportAnalysis(0);
      else if (state.query && state.searchReadyQuery !== state.query) scheduleIndexedSearch(0);
      else refreshViewportPages();
    });
    ui.exportHtml.addEventListener("click", () => exportStandaloneHtml().catch((error) => {
      setStatus(`HTML export failed: ${viewerErrorMessage(error)}. No export was created.`, true);
    }));
    ui.exportSvg.addEventListener("click", exportSvg);
    ui.exportPng.addEventListener("click", exportPng);
  }

  function restoreSubsetControls(subset) {
    state.view = "recorded";
    state.sortMetric = ["median", "p95", "p99", "sum"].includes(subset.metric) ? subset.metric : "p95";
    state.sortDirection = ["ascending", "descending"].includes(subset.sort_direction) ? subset.sort_direction : "descending";
    state.zoneKey = subset.zone_key || "";
    ui.virtualZoneSearch.value = subset.zone_query || "";
    ui.virtualAllZones.checked = Boolean(subset.all_zones);
    ui.recordedView.disabled = subset.kind === "virtual-group";
  }

  async function initialize() {
    try {
      formatRunInfoTimes();
      if (!presentationReady) {
        // Hosted styles can be nonblocking. Wait for initial head styles to load
        // (or fail), then cache colors before the first usable plot or export.
        if (document.readyState !== "complete") {
          globalThis.addEventListener("load", initialize, { once: true });
          return;
        }
        // A media switch can reload a stylesheet after window.load (WebKit).
        const pendingStyles = [...document.querySelectorAll('head link[rel~="stylesheet"]')]
          .filter(link => link.sheet && matchMedia(link.media || "all").media
            !== matchMedia(link.sheet.media.mediaText || "all").media);
        if (pendingStyles.length) {
          await Promise.all(pendingStyles.map(pendingStylesheet));
        }
        resolvePresentationColors();
        presentationReady = true;
      }
    if (manifest?.schema === "ovperf-hot-path-v3" && !Array.isArray(manifest.windows)) {
      prepareV3().then(initialize).catch((error) => {
        const reason = viewerErrorMessage(error);
        setStatus(reason, true);
        globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL?.("failed", reason);
      });
      return;
    }
    if (!validateHostedManifest()) return;
    renderAiAnalysis();
    if (!manifest.windows.length) {
      renderCaptureInformation();
      return;
    }
    byId("occurrence-panel").hidden = false;
    state.groups = buildWindowGroups(manifest.windows);
    setupV3InitialGroups();
    const initialV3Group = initializeWindowSelection();
    // Exported HTML clones the current controls; reset browsing filters to its subset.
    ui.groupSearch.value = "";
    ui.occurrenceSearch.value = "";
    ui.windowSelect.title = "Offsets are relative to the first recorded boundary in this capture.";
    ui.alternateBoundaries.checked = false;
    const subset = manifest.subset || {};
    restoreSubsetControls(subset);
    setupViewerControls();
    let initialView = "";
    if (subset.kind === "selected-window") initialView = "recorded";
    else if (subset.kind === "virtual-group") initialView = "summary";
    selectGroup(
      initialV3Group || preferredOverviewGroup(visibleGroups()) || preferredOverviewGroup(state.groups), initialView,
    );
    if (manifest.schema === "ovperf-hot-path-v3" && manifest.catalog) {
      loadV3CatalogPage("windows", 0).catch(reportViewerError);
    }
    if (!ui.overview.children.length) throw new Error("Hosted viewer overview did not render.");
    globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL?.("ready");
    } catch (error) {
      const reason = viewerErrorMessage(error);
      setStatus(reason, true);
      globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL?.("failed", reason);
    }
  }

  globalThis.OVPERF_HOT_PATH_VIEWER_STARTED = true;
  globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS?.("Building initial view…");
  setTimeout(initialize, 0);
}());
