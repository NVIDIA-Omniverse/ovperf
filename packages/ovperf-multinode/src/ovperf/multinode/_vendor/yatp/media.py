# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inline video controls shared by capture cards and static reports."""

VIDEO_SCRIPT = """
function element(tag, text) { const node = document.createElement(tag); node.textContent = text; return node; }
function appendCaptureVideo(media, videos, title, artifactURL) {
  const video = document.createElement('video');
  video.controls = true; video.playsInline = true; video.preload = 'metadata';
  video.setAttribute('aria-label', title + ' video');
  const show = artifact => { video.src = artifactURL(artifact) + '#t=0.001'; };
  show(videos[0]); media.append(video);
  if (videos.length > 1) {
    const select = document.createElement('select'); select.setAttribute('aria-label', 'Capture video');
    for (const [index, artifact] of videos.entries()) {
      const option = element('option', artifact.label || artifact.path); option.value = index; select.append(option);
    }
    select.onchange = () => show(videos[Number(select.value)]); media.append(select);
  } else {
    const label = element('span', videos[0].label || videos[0].path); label.className = 'media-label'; media.append(label);
  }
}
"""
