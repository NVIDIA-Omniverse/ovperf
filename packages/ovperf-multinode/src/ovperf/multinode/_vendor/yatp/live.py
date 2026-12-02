# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only runtime observations embedded in the YATP capture browser."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import struct
import zlib

from importlib.resources import files


def png_rgba(shape, pixels):
    """Encode the runtime's RGBA8 image without changing its source metadata."""
    if (len(shape) != 3 or shape[2] != 4 or
            any(type(size) is not int or size <= 0 for size in shape) or
            shape[0] * shape[1] * 4 != len(pixels)):
        raise ValueError('Invalid RGBA8 image shape')
    height, width, _ = shape

    def chunk(kind, value):
        return (struct.pack('!I', len(value)) + kind + value +
                struct.pack('!I', zlib.crc32(kind + value)))

    stride = width * 4
    rows = b''.join(b'\0' + pixels[offset:offset + stride]
                    for offset in range(0, len(pixels), stride))
    return (b'\x89PNG\r\n\x1a\n' +
            chunk(b'IHDR', struct.pack('!IIBBBBB', width, height, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(rows, level=1)) + chunk(b'IEND', b''))


MAX_HEADER_BYTES = 64 * 1024
MAX_PAYLOAD_BYTES = 256 * 1024 * 1024


async def _exchange(reader, writer, request):
    header = json.dumps({**request, 'payload_bytes': 0}, separators=(',', ':')).encode()
    if len(header) > MAX_HEADER_BYTES:
        raise ValueError('Observation request header exceeds its size limit')
    writer.write(struct.pack('!I', len(header)) + header)
    await writer.drain()
    (size,) = struct.unpack('!I', await reader.readexactly(4))
    if not 0 < size <= MAX_HEADER_BYTES:
        raise ValueError('Observation response header exceeds its size limit or is empty')
    response = json.loads(await reader.readexactly(size))
    if not isinstance(response, dict):
        raise ValueError('Observation response header must be an object')
    size = response.get('payload_bytes')
    if type(size) is not int or not 0 <= size <= MAX_PAYLOAD_BYTES:
        raise ValueError('Observation payload size must be a bounded nonnegative integer')
    return response, await reader.readexactly(size)


async def observe(endpoint, sensor, after_sequence):
    descriptor = json.loads(endpoint.read_text())
    port, token = descriptor['port'], descriptor['token']
    if type(port) is not int or not 0 < port <= 65535 or not isinstance(token, str) or not token:
        raise ValueError('Invalid local observation endpoint')
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    try:
        description, payload = await _exchange(reader, writer, {'token': token})
        if payload or 'error' in description:
            raise ValueError('Observation handshake rejected')
        if 'observe_sensors' not in description.get('operations', ()):
            return dict(state='unavailable', sensors=description.get('sensors', []))
        sensors = description['sensors']
        entry = next((entry for entry in sensors if entry['id'] == sensor), None)
        if entry is None or entry['preview'] != 'image':
            return dict(state='unavailable' if sensor else 'waiting',
                        sensors=sensors, receipt=description.get('receipt'))
        description, pixels = await _exchange(reader, writer, dict(
            operation='observe_sensors', sensor=sensor, after_sequence=after_sequence))
        if 'error' in description:
            return dict(state='unavailable', sensors=sensors)
        result = dict(state='ready', sensors=description['sensors'],
                      receipt=description.get('receipt'))
        frame, receipt = description.get('frame'), result['receipt']
        if frame and (frame.get('format') != 'rgba8_srgb' or frame.get('origin') != 'top_left'):
            return {**result, 'state': 'unavailable'}
        if frame and pixels and receipt and frame['sensor'] == sensor and all(
                frame[key] == receipt[key] for key in ('world_generation', 'timeline_epoch')):
            result.update(frame=frame, image=base64.b64encode(
                png_rgba(frame['shape'], pixels)).decode('ascii'))
        return result
    finally:
        writer.close()
        await writer.wait_closed()


def live_response(capture, manifest, route, query):
    if manifest.get('state') != 'running':
        return _reply(410, dict(state='ended'))
    try:
        if not route:
            return 200, 'text/html; charset=utf-8', files(__package__).joinpath('live.html').read_bytes()
        if route != ('observe',):
            return _reply(404, dict(state='unavailable'))
        association = manifest.get('live_view')
        relative = association.get('attachment') if isinstance(association, dict) else None
        if not isinstance(relative, str) or not relative:
            return _reply(400, dict(state='unavailable'))
        path = Path(relative)
        endpoint = (capture / path).resolve()
        if path.is_absolute() or '..' in path.parts or not endpoint.is_relative_to(capture):
            return _reply(400, dict(state='unavailable'))
        if not endpoint.is_file():
            return _reply(200, dict(state='waiting'))
        try:
            if set(query) - {'sensor', 'after_sequence'} or any(len(v) != 1 for v in query.values()):
                raise ValueError('Unsupported observation query')
            sensor = query.get('sensor', [None])[0]
            after = query.get('after_sequence', [None])[0]
            after = None if after is None else int(after)
            if after is not None and after < 0:
                raise ValueError('Invalid sequence')
        except (TypeError, ValueError):
            return _reply(400, dict(state='unavailable'))
        result = asyncio.run(asyncio.wait_for(observe(endpoint, sensor, after), 5))
        return _reply(200, result)
    except Exception:
        return _reply(503, dict(state='disconnected'))


def _reply(status, value):
    # Preserve nanosecond integers across JavaScript's double-precision JSON parser.
    for key in ('frame', 'receipt'):
        if value.get(key) is not None:
            value[key] = {**value[key], 'simulation_time_ns': str(value[key]['simulation_time_ns'])}
    return status, 'application/json', json.dumps(value, separators=(',', ':')).encode()
