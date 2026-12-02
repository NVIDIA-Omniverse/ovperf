// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
(() => {
  'use strict';
  const mount = document.getElementById('timeline');
  const source = document.getElementById('timeline-data');
  if (!mount || !source) return;
  const data = JSON.parse(source.textContent);
  const enrichment = data.enrichment;
  const enrichedEvents = new Map((enrichment?.events || []).map(event => [event.id, event]));
  const alignments = new Map((enrichment?.alignments || []).map(model => [model.domain, model]));
  const linksByEvent = new Map(), eventsByClock = new Map();
  for (const link of enrichment?.links || []) for (const id of [link.from, link.to]) {
    if (!linksByEvent.has(id)) linksByEvent.set(id, []);
    linksByEvent.get(id).push(link);
  }
  for (const event of enrichedEvents.values()) {
    if (!eventsByClock.has(event.clock_domain)) eventsByClock.set(event.clock_domain, []);
    eventsByClock.get(event.clock_domain).push(event);
  }
  for (const events of eventsByClock.values()) events.sort((a, b) => BigInt(a.start_ns) < BigInt(b.start_ns) ? -1 : BigInt(a.start_ns) > BigInt(b.start_ns) ? 1 : 0);
  let enrichedView = null, enrichedIndices = [], captureSnapshot;
  source.remove();
  function decode(columns, key, Type) {
    const raw = atob(columns[key]);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Type(bytes.buffer);
  }
  function unpack(payload) {
    return {rows: payload.rows, metrics: payload.metrics || [], starts: decode(payload.columns, 'start', Float64Array),
      durations: decode(payload.columns, 'duration', Float64Array),
      threadIds: payload.columns.thread === undefined ? null : decode(payload.columns, 'thread', Uint32Array),
      sims: decode(payload.columns, 'sim', BigInt64Array), names: decode(payload.columns, 'name', Uint32Array)};
  }
  let loaded = unpack(data);
  captureSnapshot = loaded;
  let {starts, durations, sims, names, rows} = loaded;
  delete data.columns;
  const frames = data.frames, collapsed = loaded;
  let layout = 'collapsed', roster = data.rows, threaded, chosenFrames = [];
  const empty = () => ({rows: roster.map(row => ({...row, offset: 0, count: 0})),
    metrics: [], starts: new Float64Array(), durations: new Float64Array(), sims: new BigInt64Array(), names: new Uint32Array()});
  function threadSnapshot() {
    if (!threaded) {
      const index = decode({index: data.thread_index}, 'index', Uint32Array);
      threaded = {rows: data.thread_rows, metrics: collapsed.metrics};
      for (const key of ['starts', 'durations', 'sims', 'names', 'threadIds']) {
        const values = collapsed[key];
        threaded[key] = new values.constructor(index.length);
        for (let i = 0; i < index.length; i++) threaded[key][i] = values[index[i]];
      }
      delete data.thread_index;
    }
    return threaded;
  }
  function captureView() {
    return layout === 'thread' ? (data.remote ? empty() : threadSnapshot()) : captureSnapshot;
  }
  function useSnapshot(snapshot) {
    loaded = snapshot;
    ({starts, durations, sims, names, rows} = snapshot);
    selected = null;
  }
  let requestKey = '', wantedViewport, viewportBusy = false;
  let remoteStatus = '', frameController, frameGeneration = 0;
  async function requestRange(begin, end, firstRow, lastRow, pixels, detail, signal, view = layout) {
    const url = new URL(data.remote.url, location.href);
    if (url.origin !== location.origin || !['http:', 'https:'].includes(url.protocol)) {
      throw new Error('Serve this capture through YATP, or open its standalone export.');
    }
    for (const [key, value] of Object.entries({start: begin, end, row_start: firstRow, row_end: lastRow, pixels})) url.searchParams.set(key, value);
    if (detail) url.searchParams.set('detail', '1');
    url.searchParams.set('layout', view);
    const response = await fetch(url, {signal, credentials: 'same-origin'});
    if (!response.ok) throw new Error(response.status === 413
      ? 'Too many spans for exact details. Select fewer frames or a smaller time range.'
      : `Timeline request failed (HTTP ${response.status}).`);
    return response.json();
  }
  function updateViewport(firstRow, lastRow) {
    if (enrichedView || !data.remote || !roster.length) return;
    const pixels = Math.max(1, Math.min(2000, Math.ceil(plotWidth())));
    const key = [layout, left, span, firstRow, lastRow, pixels].join(':');
    if (key === requestKey) return;
    requestKey = key;
    wantedViewport = {begin: left, end: left + span, firstRow, lastRow, pixels, layout};
    if (!viewportBusy) loadViewport();
  }
  async function loadViewport() {
    if (enrichedView) return;
    // One request in flight, one latest view waiting. Continuous gestures must
    // neither postpone fetching nor cancel useful immutable capture data.
    const request = wantedViewport;
    const {begin, end, firstRow, lastRow, pixels} = request;
    viewportBusy = true;
    remoteStatus = 'Loading viewport… showing previously loaded spans.';
    hover.textContent = remoteStatus;
    try {
      const payload = await requestRange(begin, end, firstRow, lastRow, pixels, false, undefined, request.layout);
      const current = wantedViewport;
      if (!enrichedView && request.layout === layout && end > current.begin && begin < current.end && lastRow > current.firstRow && firstRow < current.lastRow) {
        useSnapshot(unpack(payload));
        remoteStatus = payload.sampled
          ? `Sampled overview: ${starts.length.toLocaleString()} of ${payload.total.toLocaleString()} matching spans. Zoom in for individual spans.`
          : `${starts.length.toLocaleString()} matching spans loaded.`;
        hover.textContent = 'Hover a span for recorded timing and identity.';
      }
    } catch (error) {
      if (!enrichedView && request === wantedViewport) {
        remoteStatus = `${error.message} Showing previously loaded spans.`;
        hover.textContent = remoteStatus;
      }
    }
    viewportBusy = false;
    schedule();
    if (request !== wantedViewport) loadViewport();
  }
  const palette = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc949', '#af7aa1', '#ff9da7'];
  const producers = [...new Set(rows.map(row => row.producer))].sort();
  const color = row => {
    let index = producers.indexOf(row.producer);
    if (index < 0) { index = producers.length; producers.push(row.producer); }
    return palette[index % palette.length];
  };
  // Display headings are not span rows: keep server row identities unchanged.
  function groupRows(sourceRows, entries) {
    const grouped = [];
    let previousProcess;
    for (const entry of entries) {
      const row = sourceRows[entry.row];
      const process = JSON.stringify([row.source, row.producer, row.pid, row.thread]);
      if (process !== previousProcess) {
        grouped.push({heading: row});
        previousProcess = process;
      }
      grouped.push(entry);
    }
    return grouped;
  }
  let displayRows = groupRows(roster, roster.map((row, index) => ({row: index})));
  function identity(row) {
    return `Process ${row.pid || 'unrecorded'}` + (row.thread === undefined ? '' : ` · Thread ${data.threads[row.thread] || 'unrecorded'}`);
  }
  function element(tag, parent, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    if (parent) parent.append(node);
    return node;
  }
  function button(parent, label, action) {
    const node = element('button', parent, label);
    node.type = 'button';
    node.addEventListener('click', action);
    return node;
  }
  function lowerBound(begin, end, value, values = starts) {
    while (begin < end) {
      const mid = Math.floor((begin + end) / 2);
      if (values[mid] < value) begin = mid + 1;
      else end = mid;
    }
    return begin;
  }
  function frameBound(value) {
    let lo = 0, hi = frames.length;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (frames[mid][1] < value) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
  let minimum = Infinity, maximum = -Infinity;
  for (const row of rows) {
    if (!row.count) continue;
    minimum = Math.min(minimum, starts[row.offset]);
    const last = row.offset + row.count - 1;
    maximum = Math.max(maximum, starts[last] + durations[last]);
  }
  if (!Number.isFinite(minimum)) minimum = maximum = 0;
  if (data.remote) [minimum, maximum] = data.remote.extent;
  let extent = Math.max(maximum - minimum, 0.001);
  const captureExtent = [minimum, maximum, extent];
  const totalSpans = data.remote ? data.remote.total : starts.length;
  let left = minimum, span = extent, width = 0, height = 0, pending = false;
  const rowHeight = 28, labelWidth = 240, axisHeight = 52;
  let selected = null, drag = null, ruler = null, rulerMode = false;
  const visibleMarkers = [];
  const toolbar = element('div', mount, undefined, 'timeline-toolbar');
  if (data.thread_rows) {
    const label = element('label', toolbar, 'View ');
    const select = element('select', label);
    select.id = 'timeline-layout';
    for (const [value, text] of [['collapsed', 'Collapsed'], ['thread', 'Per thread']]) {
      element('option', select, text).value = value;
    }
    select.addEventListener('change', () => {
      layout = select.value;
      roster = layout === 'thread' ? data.thread_rows : data.rows;
      displayRows = groupRows(roster, roster.map((row, index) => ({row: index})));
      useSnapshot(data.remote ? empty() : layout === 'thread' ? threadSnapshot() : collapsed);
      requestKey = '';
      showFrames(chosenFrames);
      schedule();
    });
  }
  const enrichmentControls = element('div', mount, undefined, 'timeline-frame-controls');
  enrichmentControls.hidden = !enrichment;
  const clockSelect = element('select', enrichmentControls);
  clockSelect.setAttribute('aria-label', 'Clock panel');
  clockSelect.disabled = true;
  const serviceSelect = element('select', enrichmentControls);
  serviceSelect.setAttribute('aria-label', 'Service filter');
  serviceSelect.disabled = true;
  const clockNote = element('p', mount, '', 'section-note');
  clockNote.hidden = !enrichment;
  clockSelect.onchange = () => projectEnrichment();
  serviceSelect.onchange = () => projectEnrichment();
  button(enrichmentControls, 'Capture timeline', restoreCapture);
  button(toolbar, 'Fit to capture', () => { left = minimum; span = extent; schedule(); });
  button(toolbar, 'Zoom in', () => zoom(0.5, 0.5));
  button(toolbar, 'Zoom out', () => zoom(2, 0.5));
  button(toolbar, 'Pan left', () => { left -= span / 4; clamp(); schedule(); });
  button(toolbar, 'Pan right', () => { left += span / 4; clamp(); schedule(); });
  const rulerButton = button(toolbar, 'Box ruler', () => {
    rulerMode = !rulerMode; rulerButton.setAttribute('aria-pressed', String(rulerMode));
  });
  rulerButton.setAttribute('aria-pressed', 'false');
  button(toolbar, 'Clear ruler', () => { ruler = null; schedule(); });
  const rulerLabel = element('span', toolbar, '', 'section-note');
  element('span', toolbar, 'Scroll: page · Ctrl-wheel: zoom · Drag: pan · Shift-drag: zoom range · Box ruler: drag to measure', 'section-note');
  const status = element('p', mount, '', 'section-note');
  status.id = 'timeline-status';
  const viewport = element('div', mount, undefined, 'timeline-viewport');
  const canvas = element('canvas', viewport);
  canvas.id = 'timeline-canvas';
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', 'Capture timeline. Arrow keys pan; plus and minus zoom; Home fits capture.');
  const hover = element('pre', mount, 'Hover a span for recorded timing and identity.', 'timeline-details');
  hover.id = 'timeline-hover';
  const selection = element('pre', mount, 'Click a span to keep its details here.', 'timeline-details');
  selection.id = 'timeline-selection';
  const context = canvas.getContext('2d');
  const plotWidth = () => Math.max(1, width - labelWidth - 4);
  const x = time => labelWidth + (time - left) / span * plotWidth();
  const timeAt = px => left + (px - labelWidth) / plotWidth() * span;
  function clamp() {
    span = Math.max(0.000001, Math.min(extent, span));
    left = Math.max(minimum, Math.min(maximum - span, left));
  }
  function zoom(factor, fraction) {
    const anchor = left + span * fraction;
    span *= factor;
    span = Math.max(0.000001, Math.min(extent, span));
    left = anchor - span * fraction;
    clamp(); schedule();
  }
  function schedule() {
    if (!pending) { pending = true; requestAnimationFrame(draw); }
  }
  function draw() {
    pending = false;
    viewport.style.height = `${Math.max(220, axisHeight + displayRows.length * rowHeight)}px`;
    const toolbarHeight = toolbar.getBoundingClientRect().height;
    canvas.style.top = `${toolbarHeight}px`;
    canvas.style.height = `${Math.min(viewport.clientHeight, Math.max(220, window.innerHeight - toolbarHeight - 16))}px`;
    const bounds = canvas.getBoundingClientRect();
    width = bounds.width; height = bounds.height;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.fillStyle = '#0f1115'; context.fillRect(0, 0, width, height);
    context.font = '12px ui-monospace, monospace';
    const scrollTop = Math.max(0, bounds.top - viewport.getBoundingClientRect().top);
    const firstRow = Math.floor(scrollTop / rowHeight);
    const lastRow = Math.min(displayRows.length, firstRow + 256, Math.ceil((scrollTop + height - axisHeight) / rowHeight));
    const visibleRows = displayRows.slice(firstRow, lastRow).filter(entry => entry.row !== undefined);
    const eventPositions = new Map();
    if (visibleRows.length) updateViewport(visibleRows[0].row, visibleRows[visibleRows.length - 1].row + 1);
    context.save(); context.beginPath(); context.rect(0, axisHeight, width, height - axisHeight); context.clip();
    for (let r = firstRow; r < lastRow; r++) {
      const entry = displayRows[r], y = axisHeight + r * rowHeight - scrollTop;
      if (entry.heading) {
        const group = entry.heading;
        context.fillStyle = '#232b38'; context.fillRect(0, y, width, rowHeight);
        context.save(); context.beginPath(); context.rect(6, y, labelWidth - 12, rowHeight); context.clip();
        context.fillStyle = '#e8ecf4';
        context.fillText(`${group.producer} · ${group.source.split(/[\\/]/).pop()}`, 8, y + 12);
        context.fillStyle = '#9aa5bc'; context.fillText(identity(group), 8, y + 25);
        context.restore();
        continue;
      }
      const row = rows[entry.row];
      context.fillStyle = r % 2 ? '#161a22' : '#12151c'; context.fillRect(0, y, width, rowHeight - 1);
      context.save(); context.beginPath(); context.rect(6, y, labelWidth - 12, rowHeight); context.clip();
      context.fillStyle = '#46516a'; context.fillRect(14, y, 1, rowHeight);
      context.restore();
      context.save(); context.beginPath(); context.rect(labelWidth, y, plotWidth(), rowHeight); context.clip();
      const end = row.offset + row.count;
      let i = Math.max(row.offset, lowerBound(row.offset, end, left) - 1);
      function bar(index) {
        if (starts[index] + durations[index] < left) return;
        const xx = x(starts[index]), ww = Math.max(1, durations[index] / span * plotWidth());
        const enriched = enrichedIndices[index];
        if (enrichedView && enriched) {
          eventPositions.set(enriched.id, {start: xx, end: x(starts[index] + durations[index]), y: y + rowHeight / 2});
          const uncertainty = Number(alignments.get(enriched.clock_domain)?.uncertainty_ns || 0) / 1e6;
          context.fillStyle = '#eac57430';
          context.fillRect(x(starts[index] - uncertainty), y + 2, ww + 2 * uncertainty / span * plotWidth(), rowHeight - 4);
        }
        context.fillStyle = color(row); context.fillRect(xx, y + 4, ww, rowHeight - 8);
        if (selected && selected.index === index) {
          context.strokeStyle = '#fff'; context.strokeRect(xx, y + 3, ww, rowHeight - 6);
        }
        if (ww > 50) {
          context.save(); context.beginPath(); context.rect(Math.max(labelWidth, xx) + 3, y, Math.min(ww - 6, width - Math.max(labelWidth, xx)), rowHeight); context.clip();
          context.fillStyle = '#0b0d10'; context.fillText(data.names[names[index]], Math.max(labelWidth, xx) + 4, y + 18); context.restore();
        }
      }
      while (i < end && starts[i] <= left + span) {
        bar(i);
        // Skip starts sharing this pixel; draw the last too, retaining a long tail.
        const nextTime = timeAt(Math.floor(x(starts[i])) + 1);
        const next = enrichedView ? i + 1 : Math.max(i + 1, lowerBound(i + 1, end, nextTime));
        if (next > i + 1) bar(next - 1);
        i = next;
      }
      context.restore();
    }
    if (enrichedView) {
      context.save(); context.beginPath(); context.rect(labelWidth, axisHeight, plotWidth(), height - axisHeight); context.clip();
      for (const link of enrichedView.links) {
        const from = eventPositions.get(link.from), to = eventPositions.get(link.to);
        if (!from || !to) continue;
        const a = from[link.from_endpoint || 'end'], b = to[link.to_endpoint || 'start'];
        context.strokeStyle = link.kind === 'inferred' ? '#eac574' : '#ffffff';
        context.setLineDash(link.kind === 'inferred' ? [4, 3] : []);
        context.beginPath(); context.moveTo(a, from.y); context.lineTo(b, to.y); context.stroke();
        const angle = Math.atan2(to.y - from.y, b - a);
        context.beginPath(); context.moveTo(b - 6 * Math.cos(angle - .5), to.y - 6 * Math.sin(angle - .5));
        context.lineTo(b, to.y); context.lineTo(b - 6 * Math.cos(angle + .5), to.y - 6 * Math.sin(angle + .5)); context.stroke();
      }
      context.setLineDash([]); context.restore();
    }
    context.restore();
    context.fillStyle = '#191e28'; context.fillRect(0, 0, width, axisHeight);
    context.fillStyle = '#cfd5e3'; context.fillText(enrichedView ? 'Clock-relative time' : 'Monotonic time from origin', 8, 18); context.fillText(enrichedView ? 'Declared related work' : 'Frame anchors', 8, 41);
    context.save(); context.beginPath(); context.rect(labelWidth, 0, plotWidth(), axisHeight); context.clip();
    for (let n = 0; n <= 5; n++) {
      const xx = labelWidth + n / 5 * plotWidth();
      context.fillStyle = '#9aa5bc'; context.fillText(`${(left + span * n / 5).toFixed(3)} ms`, xx + 3, 17);
    }
    visibleMarkers.length = 0;
    let f = frameBound(left);
    while (!enrichedView && f < frames.length && frames[f][1] <= left + span) {
      const xx = x(frames[f][1]);
      visibleMarkers.push({x: xx, frame: frames[f]});
      context.fillStyle = '#e3bd6b'; context.fillRect(xx, 27, 1, 19);
      const next = Math.max(f + 1, frameBound(timeAt(Math.floor(xx) + 36)));
      context.fillText(String(frames[f][0]), xx + 3, 41); f = next;
    }
    context.restore();
    if (ruler) {
      context.save(); context.beginPath(); context.rect(labelWidth, 0, plotWidth(), height); context.clip();
      const a = x(ruler[0]), b = x(ruler[1]);
      context.fillStyle = '#ffd16622'; context.fillRect(a, 0, b - a, height);
      context.strokeStyle = '#ffd166'; context.lineWidth = 2;
      context.strokeRect(a, 1, b - a, height - 2); context.restore();
    }
    rulerLabel.textContent = ruler ? `${ruler[0].toFixed(3)}–${ruler[1].toFixed(3)} ms · Δ ${(ruler[1] - ruler[0]).toFixed(3)} ms` : '';
    if (drag && drag.range) {
      context.fillStyle = '#8cbaff44'; context.fillRect(Math.min(drag.x, drag.current), axisHeight, Math.abs(drag.current - drag.x), height - axisHeight);
    }
    status.textContent = enrichedView
      ? `${enrichedIndices.length} visible operations · ${enrichedView.links.length} relationships · clock ${clockSelect.value} · origin ${enrichedView.origin} ns`
      : `${totalSpans.toLocaleString()} spans · ${rows.length} rows · viewport ${left.toFixed(6)}–${(left + span).toFixed(6)} ms · origin ${data.origin} ns${remoteStatus ? ` · ${remoteStatus}` : ''}`;
  }
  function position(event) {
    const box = canvas.getBoundingClientRect();
    return {x: event.clientX - box.left, y: event.clientY - box.top};
  }
  function hit(point) {
    if (point.x < labelWidth || point.y < axisHeight) return null;
    const scrollTop = Math.max(0, canvas.getBoundingClientRect().top - viewport.getBoundingClientRect().top);
    const r = Math.floor((point.y - axisHeight + scrollTop) / rowHeight);
    const entry = displayRows[r];
    if (!entry || entry.row === undefined) return null;
    const row = rows[entry.row], end = row.offset + row.count, time = timeAt(point.x);
    let lo = row.offset, hi = end;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (starts[mid] <= time) lo = mid + 1;
      else hi = mid;
    }
    const i = lo - 1;
    if (i >= row.offset && time <= starts[i] + Math.max(durations[i], span / plotWidth())) return {index: i, row};
    return null;
  }
  function description(item, snapshot = loaded) {
    if (enrichedView && snapshot === loaded && enrichedIndices[item.index]) {
      const event = enrichedIndices[item.index];
      return JSON.stringify({event, membership: enrichedView.declared.has(event.id) ? 'declared anchor membership'
        : enrichedView.linked.has(event.id) ? 'related endpoint' : 'temporal membership',
        links: enrichedView.links.filter(link => link.from === event.id || link.to === event.id)}, null, 2);
    }
    const {starts, durations, sims, names} = snapshot;
    const {index: i, row} = item;
    const mono = BigInt(data.origin) + BigInt(Math.round(starts[i] * 1e6));
    return `${data.names[names[i]]} · ${durations[i].toFixed(6)} ms\nProducer: ${row.producer} · Source: ${row.source}\nPID: ${row.pid || 'unrecorded'} · TID: ${threadId(i, row, snapshot)}\nmono_start_ns=${mono} · sim_time_ns=${sims[i]}\nCapture offset: ${starts[i].toFixed(6)} ms`;
  }
  function threadId(index, row, snapshot) {
    return (snapshot.threadIds ? data.threads[snapshot.threadIds[index]] : row.tid) || 'unrecorded';
  }
  canvas.addEventListener('wheel', event => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    zoom(Math.exp(Math.max(-1, Math.min(1, event.deltaY * 0.002))), Math.max(0, Math.min(1, (position(event).x - labelWidth) / plotWidth())));
  }, {passive: false});
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    const point = position(event);
    if (point.x < labelWidth) return;
    drag = {x: point.x, current: point.x, left, range: !rulerMode && event.shiftKey, ruler: rulerMode, moved: false};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    const point = position(event);
    if (drag) {
      drag.current = Math.max(labelWidth, Math.min(width, point.x));
      drag.moved ||= Math.abs(point.x - drag.x) > 3;
      if (drag.ruler) ruler = [timeAt(Math.min(drag.x, drag.current)), timeAt(Math.max(drag.x, drag.current))];
      else if (!drag.range) { left = drag.left - (point.x - drag.x) / plotWidth() * span; clamp(); }
      schedule(); return;
    }
    const item = hit(point);
    hover.textContent = item ? description(item) : 'Hover a span for recorded timing and identity.';
  });
  canvas.addEventListener('pointerup', event => {
    if (!drag) return;
    if (drag.ruler) {
      ruler = [timeAt(Math.min(drag.x, drag.current)), timeAt(Math.max(drag.x, drag.current))];
    } else if (drag.range && drag.moved) {
      const a = timeAt(Math.min(drag.x, drag.current)), b = timeAt(Math.max(drag.x, drag.current));
      left = a; span = b - a; clamp();
    } else if (!drag.moved) {
      const point = position(event);
      const marker = point.y >= 25 && point.y < axisHeight
        ? visibleMarkers.find(item => point.x >= item.x - 3 && point.x <= item.x + 30)
        : null;
      if (marker) {
        left = marker.frame[1]; span = Math.max(marker.frame[2], 0.000001); clamp();
        input.value = String(marker.frame[0]);
      } else {
        selected = hit(point);
        selection.textContent = selected ? description(selected) : 'Click a span to keep its details here.';
      }
    }
    drag = null; canvas.releasePointerCapture(event.pointerId); schedule();
  });
  canvas.addEventListener('pointercancel', () => { drag = null; schedule(); });
  canvas.addEventListener('keydown', event => {
    if (event.key === '+' || event.key === '=') zoom(0.5, 0.5);
    else if (event.key === '-') zoom(2, 0.5);
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { left += (event.key === 'ArrowLeft' ? -1 : 1) * span / 4; clamp(); schedule(); }
    else if (event.key === 'Home') { left = minimum; span = extent; schedule(); }
    else return;
    event.preventDefault();
  });
  window.addEventListener('scroll', schedule, {passive: true});
  window.addEventListener('resize', schedule);
  new ResizeObserver(schedule).observe(viewport);

  function restoreCapture() {
    enrichedView = null; enrichedIndices = []; requestKey = '';
    clockSelect.disabled = true; serviceSelect.disabled = true;
    useSnapshot(captureView());
    displayRows = groupRows(roster, roster.map((row, index) => ({row: index})));
    [minimum, maximum, extent] = captureExtent;
    left = minimum; span = extent; ruler = null;
    viewport.style.height = `${Math.max(220, axisHeight + displayRows.length * rowHeight)}px`;
    clockNote.textContent = enrichment ? 'Capture timeline uses the frame clock. Other declared clocks are available in enriched frame views.' : '';
    selection.textContent = 'Click a span to keep its details here.';
    schedule();
  }
  const panelFor = event => alignments.get(event.clock_domain)?.reference || event.clock_domain;
  const shifted = event => BigInt(event.start_ns) + BigInt(alignments.get(event.clock_domain)?.offset_ns || 0);
  function relatedLinks(ids) {
    const queue = [...ids], links = new Set();
    for (let i = 0; i < queue.length; i++) {
      for (const link of linksByEvent.get(queue[i]) || []) {
        links.add(link);
        for (const id of [link.from, link.to]) if (!ids.has(id)) { ids.add(id); queue.push(id); }
      }
    }
    return [...links];
  }
  function frameRelationships(frame) {
    const anchors = enrichment.anchors.filter(anchor => anchor.frame_index === frame[0]);
    if (!anchors.length) return null;
    const root = enrichedEvents.get(anchors.find(anchor => !anchor.parent)?.event || anchors[0].event);
    const anchorIds = new Set(anchors.map(anchor => anchor.id));
    const declared = new Set(anchors.map(anchor => anchor.event));
    for (const membership of enrichment.memberships || []) if (anchorIds.has(membership.anchor)) declared.add(membership.event);
    const ids = new Set(declared);
    const pool = eventsByClock.get(root.clock_domain) || [];
    const begin = BigInt(root.start_ns), end = BigInt(root.end_ns);
    let lo = 0, hi = pool.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (BigInt(pool[mid].start_ns) < begin) lo = mid + 1; else hi = mid; }
    for (let i = lo; i < pool.length && BigInt(pool[i].start_ns) < end; i++) ids.add(pool[i].id);
    const links = relatedLinks(ids);
    const linked = new Set(links.flatMap(link => [link.from, link.to]));
    const events = [...ids].map(id => enrichedEvents.get(id)).filter(Boolean);
    return {events, links, declared, linked, root, anchors};
  }
  function selectEnrichment(frame) {
    enrichedView = frameRelationships(frame);
    if (!enrichedView) { restoreCapture(); return; }
    const {events, root} = enrichedView;
    clockSelect.disabled = false; serviceSelect.disabled = false;
    clockSelect.replaceChildren(); serviceSelect.replaceChildren();
    for (const panel of new Set(events.map(panelFor))) element('option', clockSelect, panel).value = panel;
    clockSelect.value = panelFor(root);
    element('option', serviceSelect, 'All services').value = '';
    const labels = new Map((enrichment.sources || []).map(source => [source.id, source.label || source.id]));
    for (const source of new Set(events.map(event => event.source))) element('option', serviceSelect, labels.get(source) || source).value = source;
    projectEnrichment();
  }
  function projectEnrichment() {
    if (!enrichedView) return;
    const events = enrichedView.events.filter(event => panelFor(event) === clockSelect.value && (!serviceSelect.value || event.source === serviceSelect.value));
    const origin = panelFor(enrichedView.root) === clockSelect.value ? shifted(enrichedView.root)
      : events.reduce((earliest, event) => earliest === null || shifted(event) < earliest ? shifted(event) : earliest, null) || 0n;
    enrichedView.origin = String(origin);
    const groups = new Map();
    for (const event of events) {
      const key = JSON.stringify([event.source, event.producer, event.pid]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(event);
    }
    const sourceLabels = new Map((enrichment.sources || []).map(source => [source.id, source.label || source.id]));
    const nextRows = [], entries = [];
    for (const group of groups.values()) {
      group.sort((a, b) => shifted(a) < shifted(b) ? -1 : shifted(a) > shifted(b) ? 1 : a.id.localeCompare(b.id));
      const lanes = [];
      for (const event of group) {
        const start = shifted(event), duration = BigInt(event.end_ns) - BigInt(event.start_ns);
        let lane = lanes.find(row => row.end <= start);
        if (!lane) { lane = {events: [], end: start}; lanes.push(lane); }
        lane.events.push(event); lane.end = start + duration;
      }
      for (const lane of lanes) {
        const event = lane.events[0];
        nextRows.push({source: sourceLabels.get(event.source) || event.source, producer: event.producer || event.source,
          pid: event.pid, offset: entries.length, count: lane.events.length});
        entries.push(...lane.events);
      }
    }
    const nameIds = new Map(data.names.map((name, index) => [name, index]));
    for (const event of entries) if (!nameIds.has(event.name)) { nameIds.set(event.name, data.names.length); data.names.push(event.name); }
    useSnapshot({rows: nextRows, metrics: [], starts: Float64Array.from(entries, event => Number(shifted(event) - origin) / 1e6),
      durations: Float64Array.from(entries, event => Number(BigInt(event.end_ns) - BigInt(event.start_ns)) / 1e6),
      sims: BigInt64Array.from(entries, event => BigInt(event.sim_time_ns ?? -1)), names: Uint32Array.from(entries, event => nameIds.get(event.name))});
    enrichedIndices = entries;
    displayRows = groupRows(nextRows, nextRows.map((row, index) => ({row: index})));
    minimum = 0; maximum = 0;
    for (let i = 0; i < starts.length; i++) { minimum = Math.min(minimum, starts[i]); maximum = Math.max(maximum, starts[i] + durations[i]); }
    extent = Math.max(maximum - minimum, .001); left = minimum; span = extent; ruler = null;
    viewport.style.height = `${Math.max(220, axisHeight + displayRows.length * rowHeight)}px`;
    const models = [...new Set(events.map(event => event.clock_domain))].map(domain => ({domain, alignment: alignments.get(domain) || 'raw clock'}));
    clockNote.textContent = `Independent clock panels have separate origins. Cross-panel relationships have no elapsed arrows. Solid: observed; dashed: source-inferred. Yellow bands: declared clock uncertainty. Frame summaries exclude other raw clock domains. ${JSON.stringify(models)}`;
    selection.textContent = 'Select an operation for exact identity, membership, and relationship evidence.';
    hover.textContent = 'Hover a span for recorded timing and identity.';
    schedule();
  }
  function renderEnrichment(section, frame) {
    const relationships = frameRelationships(frame);
    if (!relationships) return;
    const {anchors, links} = relationships;
    button(section, 'Explore this frame in timeline', () => { selectEnrichment(frame); toolbar.scrollIntoView({block: 'start'}); });
    const strip = element('div', section, undefined, 'timeline-anchor-strip');
    const roots = anchors.filter(anchor => !anchor.parent);
    const inspect = value => { selection.textContent = JSON.stringify(value, null, 2); };
    for (const anchor of anchors.filter(anchor => anchor.parent && roots.some(root => root.id === anchor.parent))) {
      const event = enrichedEvents.get(anchor.event);
      const duration = event ? Number(BigInt(event.end_ns) - BigInt(event.start_ns)) / 1e6 : null;
      button(strip, `${anchor.label || anchor.id} · ${duration === null ? 'unresolved' : duration.toFixed(3) + ' ms'}`, () => inspect({anchor, event}));
    }
    const tree = element('details', section); element('summary', tree, 'Declared anchor hierarchy');
    function branch(anchor, parent) {
      const entry = element('details', parent), event = enrichedEvents.get(anchor.event);
      element('summary', entry, anchor.label || anchor.id);
      element('pre', entry, JSON.stringify({anchor, event}, null, 2), 'timeline-details');
      for (const child of anchors.filter(child => child.parent === anchor.id)) branch(child, entry);
    }
    for (const anchor of roots) branch(anchor, tree);
    const ids = new Set(anchors.map(anchor => anchor.id));
    for (const breakdown of enrichment.breakdowns || []) {
      if (!ids.has(breakdown.anchor)) continue;
      const detail = element('details', section); element('summary', detail, breakdown.label || 'Attributed interval breakdown');
      element('p', detail, breakdown.method);
      const anchor = anchors.find(anchor => anchor.id === breakdown.anchor), parent = enrichedEvents.get(anchor.event);
      if (!parent) continue;
      let cursor = BigInt(parent.start_ns);
      const segments = [];
      for (const segment of breakdown.segments) {
        if (BigInt(segment.start_ns) > cursor) segments.push({start_ns: String(cursor), end_ns: segment.start_ns, label: 'Unprofiled'});
        segments.push(segment); cursor = BigInt(segment.end_ns);
      }
      if (cursor < BigInt(parent.end_ns)) segments.push({start_ns: String(cursor), end_ns: parent.end_ns, label: 'Unprofiled'});
      table(detail, ['Attribution', 'Duration ms', 'Event'], segments.map(segment => [segment.label, (Number(BigInt(segment.end_ns) - BigInt(segment.start_ns)) / 1e6).toFixed(6), segment.event || '—']));
    }
    const detail = element('details', section); element('summary', detail, 'Boundary relationships and evidence');
    for (const link of links) {
      const from = enrichedEvents.get(link.from), to = enrichedEvents.get(link.to);
      const state = !from || !to ? 'unresolved endpoint' : panelFor(from) !== panelFor(to) ? 'separate clocks; schematic only' : 'same display clock';
      const row = element('details', detail); element('summary', row, `${link.label || link.relationship || 'Communication'} · ${link.kind} · ${state}`);
      element('pre', row, JSON.stringify({link, from, to}, null, 2), 'timeline-details');
    }
  }
  const frameControls = element('form', mount, undefined, 'timeline-frame-controls');
  const label = element('label', frameControls, 'Frame IDs or ranges ');
  const input = element('input', label);
  input.id = 'timeline-frame-ids'; input.placeholder = 'e.g. 0, 2-4';
  const rootSelect = enrichment ? element('select', frameControls) : null;
  if (rootSelect) {
    rootSelect.setAttribute('aria-label', 'Recorded root anchor');
    element('option', rootSelect, 'Choose a recorded anchor').value = '';
    for (const anchor of enrichment.anchors.filter(anchor => !anchor.parent && anchor.frame_index !== null)) {
      const option = element('option', rootSelect, `${anchor.label || anchor.id} · ${anchor.id}`);
      option.value = anchor.id;
    }
    rootSelect.onchange = () => {
      const anchor = enrichment.anchors.find(anchor => anchor.id === rootSelect.value);
      navigateFrame(frames.find(frame => frame[0] === anchor?.frame_index));
    };
  }
  const selectButton = element('button', frameControls, 'Show selected frames'); selectButton.type = 'submit';
  button(frameControls, 'Clear frames', () => {
    frameGeneration++;
    if (frameController) frameController.abort();
    frameViews.replaceChildren(); input.value = ''; frameStatus.textContent = 'No frames selected.';
    if (rootSelect) rootSelect.value = '';
    if (enrichedView) restoreCapture();
  });
  function navigateFrame(frame) { if (frame) { input.value = String(frame[0]); showFrames([frame]); } }
  button(frameControls, 'Previous frame', () => navigateFrame(frames[Math.max(0, frames.indexOf(chosenFrames[0]) - 1)]));
  button(frameControls, 'Next frame', () => navigateFrame(frames[Math.min(frames.length - 1, frames.indexOf(chosenFrames[0]) + 1)]));
  const rankedFrames = [...frames].sort((a, b) => a[2] - b[2]);
  button(frameControls, 'Median frame', () => navigateFrame(rankedFrames[Math.floor((rankedFrames.length - 1) / 2)]));
  button(frameControls, 'Tail frame', () => navigateFrame(rankedFrames[rankedFrames.length - 1]));
  const frameStatus = element('p', mount, `No frames selected. ${frames.length} frames available.`, 'section-note');
  frameStatus.id = 'timeline-frame-status'; frameStatus.setAttribute('role', 'status');
  const frameViews = element('div', mount); frameViews.id = 'timeline-frames';
  if (enrichment?.excluded_metrics?.length) {
    const detail = element('details', mount); element('summary', detail, 'Other-clock metric samples (excluded from frame summaries)');
    table(detail, ['Source', 'Clock', 'Producer', 'Metric', 'Value', 'Unit', 'Monotonic ns', 'Simulation ns'],
      enrichment.excluded_metrics.map(metric => [metric.source, metric.clock_domain, metric.producer, metric.name, metric.value, metric.unit, metric.mono_time_ns, metric.sim_time_ns]));
  }
  function table(parent, headers, values) {
    const tableNode = element('table', parent, undefined, 'spans');
    const heading = element('tr', element('thead', tableNode));
    for (const value of headers) element('th', heading, value);
    const body = element('tbody', tableNode);
    for (const valuesRow of values) {
      const tr = element('tr', body);
      for (const value of valuesRow) element('td', tr, String(value));
    }
  }
  function svgNode(parent, tag, attrs, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node); return node;
  }
  function renderFrame(frame, snapshot) {
    const {rows, starts, durations, sims, names, metrics} = snapshot;
    const [id, begin, duration, sim, end] = frame;
    const section = element('section', null, undefined, 'tick');
    section.dataset.frameId = id;
    element('h2', section, `${data.anchor} ${id} · sim_time_ns start=${sim} · wall ${duration.toFixed(1)} ms`);
    if (enrichment) renderEnrichment(section, frame);
    const items = [], visibleRows = [];
    for (const [rowIndex, row] of rows.entries()) {
      const indices = [];
      let first = lowerBound(row.offset, row.offset + row.count, begin, starts);
      if (end > begin && first > row.offset && starts[first - 1] + durations[first - 1] > begin) first--;
      for (let i = first; i < row.offset + row.count && starts[i] < end; i++) {
        items.push([i, row]);
        if (data.names[names[i]] !== data.anchor) indices.push(i);
      }
      if (indices.length) visibleRows.push({row: rowIndex, indices});
    }
    const groupedRows = groupRows(rows, visibleRows);
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const svgWidth = 1100, svgLeft = 240, chartWidth = svgWidth - svgLeft - 24;
    const svgHeight = 28 + groupedRows.length * 30 + 36;
    svg.setAttribute('width', svgWidth); svg.setAttribute('height', svgHeight); svg.setAttribute('viewBox', `0 0 ${svgWidth} ${svgHeight}`);
    section.append(svg);
    svgNode(svg, 'rect', {width: '100%', height: '100%', fill: '#0f1115'});
    const frameX = time => svgLeft + (time - begin) / Math.max(duration, 0.001) * chartWidth;
    for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
      const xx = svgLeft + fraction * chartWidth;
      svgNode(svg, 'line', {x1: xx, x2: xx, y1: 20, y2: svgHeight - 20, stroke: '#2a2f3a'});
      svgNode(svg, 'text', {x: xx, y: svgHeight - 6, fill: '#8b93a7', 'font-size': 11, 'text-anchor': 'middle'}, `${(duration * fraction).toFixed(1)} ms`);
    }
    groupedRows.forEach((entry, index) => {
      const y = 28 + index * 30;
      if (entry.heading) {
        const group = entry.heading;
        svgNode(svg, 'rect', {x: 0, y, width: svgWidth, height: 28, fill: '#232b38'});
        svgNode(svg, 'text', {x: 8, y: y + 12, fill: '#e8ecf4', 'font-size': 11}, `${group.producer} · ${group.source.split(/[\\/]/).pop()}`);
        svgNode(svg, 'text', {x: 8, y: y + 25, fill: '#9aa5bc', 'font-size': 11}, identity(group));
        return;
      }
      const row = rows[entry.row], indices = entry.indices;
      svgNode(svg, 'line', {x1: 14, x2: 14, y1: y, y2: y + 30, stroke: '#46516a'});
      svgNode(svg, 'rect', {x: svgLeft, y, width: chartWidth, height: 20, fill: '#161a22', rx: 3});
      for (const i of indices) {
        const xx = frameX(Math.max(begin, starts[i]));
        const ww = Math.min(svgLeft + chartWidth - xx,
          Math.max(frameX(Math.min(end, starts[i] + durations[i])) - xx, 1.5));
        const rect = svgNode(svg, 'rect', {x: xx, y: y + 2, width: ww, height: 16, fill: color(row), rx: 2});
        svgNode(rect, 'title', {}, description({index: i, row}, snapshot));
        if (ww > 48) svgNode(svg, 'text', {x: xx + 4, y: y + 14, fill: '#0b0d10', 'font-size': 10}, data.names[names[i]]);
      }
    });
    items.sort((a, b) => starts[a[0]] - starts[b[0]]);
    const details = element('details', section);
    element('summary', details, `Span table (${items.length})`);
    table(details, ['lane', 'thread', 'name', 'ms', 'sim_time_ns', 'offset_ms'], items.map(([i, row]) => [row.label, threadId(i, row, snapshot), data.names[names[i]], durations[i].toFixed(3), sims[i], (starts[i] - begin).toFixed(3)]));
    const samples = metrics.filter(metric => metric[0] >= begin && metric[0] < end).sort((a, b) => a[0] - b[0]);
    if (samples.length) {
      const detail = element('details', section);
      element('summary', detail, `Metric samples (${samples.length})`);
      table(detail, ['producer', 'kind', 'name', 'value', 'unit', 'sim_time_ns', 'offset_ms'], samples.map(metric => [...metric.slice(1, 7), (metric[0] - begin).toFixed(3)]));
    }
    return section;
  }
  async function showFrames(chosen) {
    chosenFrames = chosen;
    if (rootSelect) rootSelect.value = enrichment.anchors.find(anchor => !anchor.parent && anchor.frame_index === chosen[0]?.[0])?.id || '';
    const generation = ++frameGeneration;
    if (frameController) frameController.abort();
    frameViews.replaceChildren();
    if (!chosen.length) { frameStatus.textContent = 'No frames selected.'; if (enrichedView) restoreCapture(); return; }
    frameStatus.textContent = `Loading ${chosen.length} selected frames…`;
    try {
      let snapshot = enrichedView ? captureView() : loaded;
      if (data.remote) {
        frameController = new AbortController();
        const begin = chosen[0][1], end = chosen.reduce((maximum, frame) => Math.max(maximum, frame[4]), begin);
        snapshot = empty();
        if (end > begin && roster.length) {
          const payload = await requestRange(begin, end, 0, roster.length, 2000, true, frameController.signal);
          if (generation !== frameGeneration) return;
          if (payload.sampled) throw new Error('Exact frame details unavailable. Select fewer frames.');
          snapshot = unpack(payload);
        }
      }
      for (const frame of chosen) frameViews.append(renderFrame(frame, snapshot));
      if (enrichment) selectEnrichment(chosen[0]);
      frameStatus.textContent = `${chosen.length} frames selected.`;
    } catch (error) {
      if (generation !== frameGeneration || error.name === 'AbortError') return;
      frameViews.replaceChildren();
      if (enrichedView) restoreCapture();
      frameStatus.textContent = error.message;
    }
  }
  frameControls.addEventListener('submit', event => {
    event.preventDefault();
    const ranges = [];
    for (const token of input.value.trim().split(/[,\s]+/).filter(Boolean)) {
      const match = /^(\d+)(?:-(\d+))?$/.exec(token);
      if (!match || Number(match[1]) > Number(match[2] ?? match[1])) {
        frameGeneration++; if (frameController) frameController.abort();
        frameViews.replaceChildren(); if (enrichedView) restoreCapture();
        frameStatus.textContent = `Invalid frame selection: ${token}`; return;
      }
      ranges.push([Number(match[1]), Number(match[2] ?? match[1])]);
    }
    const chosen = frames.filter(frame => ranges.some(([lo, hi]) => frame[0] >= lo && frame[0] <= hi));
    showFrames(chosen);
  });
  const middle = Math.max(0, Math.floor((frames.length - 10) / 2));
  const initialFrames = frames.slice(middle, middle + 10);
  if (initialFrames.length) {
    left = initialFrames[0][1];
    span = Math.max(...initialFrames.map(frame => frame[4])) - left;
    clamp();
    input.value = `${initialFrames[0][0]}-${initialFrames[initialFrames.length - 1][0]}`;
    showFrames(initialFrames);
  }
  schedule();
})();
