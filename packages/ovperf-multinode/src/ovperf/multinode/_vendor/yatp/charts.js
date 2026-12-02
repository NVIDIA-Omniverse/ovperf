// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
(() => {
  'use strict';
  function createChart(host) {
    const source = host.querySelector('script');
    const data = JSON.parse(source.textContent);
    source.remove();
    const points = data.points;
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'display:block;width:100%;height:215px';
    canvas.setAttribute('aria-label', host.getAttribute('aria-label'));
    const detail = document.createElement('p');
    detail.className = 'section-note';
    detail.textContent = 'Hover for recorded values.';
    host.append(canvas, detail);
    let low = 0, high = 0;
    for (const point of points) { low = Math.min(low, point[1]); high = Math.max(high, point[1]); }
    if (low === high) high = low + 1;
    let width = 1, plot = 1;
    const x = frame => 76 + frame / data.frames * plot;
    const y = value => 24 + (high - value) / (high - low) * 150;
    function draw() {
      width = canvas.clientWidth;
      if (!width) return;
      plot = Math.max(1, width - 100);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(215 * dpr);
      const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
      ctx.font = '11px system-ui'; ctx.fillStyle = '#9aa3b5'; ctx.fillText(data.unit, 76, 14);
      for (const value of [low, (low + high) / 2, high]) {
        ctx.strokeStyle = '#28313e'; ctx.beginPath(); ctx.moveTo(76, y(value)); ctx.lineTo(width - 24, y(value)); ctx.stroke();
        ctx.textAlign = 'right'; ctx.fillText(Number(value.toPrecision(3)).toString(), 68, y(value) + 4);
      }
      ctx.textAlign = 'center';
      for (const frame of new Set([0, Math.floor((data.frames - 1) / 2), data.frames - 1])) ctx.fillText(String(frame), x(frame), 194);
      ctx.fillText('Frame', width / 2, 212);
      ctx.strokeStyle = '#8cbcff'; ctx.fillStyle = '#8cbcff'; ctx.lineWidth = 1.5;
      // One bucket per horizontal pixel retains extrema, endpoints, and gaps.
      const buckets = new Map();
      for (let i = 0; i < points.length; i++) {
        const point = points[i], pixel = Math.floor(x(point[0]));
        const bucket = buckets.get(pixel);
        if (bucket) { bucket.last = i; bucket.min = Math.min(bucket.min, point[1]); bucket.max = Math.max(bucket.max, point[1]); }
        else buckets.set(pixel, {first: i, last: i, min: point[1], max: point[1]});
      }
      for (const [pixel, bucket] of buckets) {
        const first = points[bucket.first], last = points[bucket.last];
        if (data.style === 'bars') {
          const barWidth = Math.max(1, plot / data.frames * .75);
          const top = y(Math.max(0, bucket.max)), bottom = y(Math.min(0, bucket.min));
          ctx.fillRect(pixel - barWidth / 2, top, barWidth, Math.max(1, bottom - top));
        } else if (data.style === 'points') {
          ctx.beginPath(); ctx.arc(pixel, y(bucket.min), 2.5, 0, Math.PI * 2); ctx.fill();
          if (bucket.max !== bucket.min) { ctx.beginPath(); ctx.arc(pixel, y(bucket.max), 2.5, 0, Math.PI * 2); ctx.fill(); }
        } else {
          ctx.beginPath(); ctx.moveTo(pixel, y(bucket.min)); ctx.lineTo(pixel, y(bucket.max)); ctx.stroke();
          ctx.beginPath(); ctx.arc(pixel, y(first[1]), 2, 0, Math.PI * 2); ctx.fill();
          const next = points[bucket.last + 1];
          // Derived values separated by missing frames remain disconnected.
          if (next && next[0] - last[0] === 1) {
            ctx.beginPath(); ctx.moveTo(x(last[0]), y(last[1])); ctx.lineTo(x(next[0]), y(next[1])); ctx.stroke();
          }
        }
      }
    }
    canvas.addEventListener('pointermove', event => {
      const frame = (event.offsetX - 76) / plot * data.frames;
      let lo = 0, hi = points.length;
      while (lo < hi) { const mid = Math.floor((lo + hi) / 2); if (points[mid][0] < frame) lo = mid + 1; else hi = mid; }
      let index = Math.min(lo, points.length - 1);
      if (index > 0 && Math.abs(points[index - 1][0] - frame) < Math.abs(points[index][0] - frame)) index--;
      const point = points[index];
      detail.textContent = `${point[2]} · ${Number(point[1].toPrecision(6))} ${data.unit}`;
    });
    new ResizeObserver(draw).observe(canvas);
    draw();
  }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting && entry.target.clientWidth && !entry.target.closest('details:not([open])')) {
        observer.unobserve(entry.target); createChart(entry.target);
      }
    }
  });
  for (const host of document.querySelectorAll('.series-chart')) {
    observer.observe(host);
    const details = host.closest('details');
    if (details) details.addEventListener('toggle', () => {
      if (details.open && host.querySelector('script')) { observer.unobserve(host); observer.observe(host); }
    });
  }
})();
