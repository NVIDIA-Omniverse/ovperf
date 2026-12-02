# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, lossless retained sample pages and virtual support identities."""
import re
from collections import Counter

from .profile_common import _safe_json_bytes

POLICY = 'retained-compact-v1'
LAYOUT = 'sample-stack-support-v1'
CAPABILITIES = ('inline-zone-evolution-v1', LAYOUT)
PAGE_ROWS = 2048
PAGE_BYTES = 8 * 1024**2
canonical = _safe_json_bytes


def frames(page, row):
    if 'frames' in row:
        return row['frames']
    return [page['frame_table'][index] for index in page['stack_table'][row['stack_ref']]]


def _validate_compact_dictionaries(frame_table, stack_table):
    if any(type(frame) is not dict or not isinstance(frame.get('identity'), str) for frame in frame_table):
        raise ValueError('invalid compact frame')
    for stack in stack_table:
        if (type(stack) is not list or any(type(i) is not int or not 0 <= i < len(frame_table) for i in stack)):
            raise ValueError('invalid compact frame reference')


def _compact_tables(page, capabilities):
    if (page.get('layout') != LAYOUT or page.get('schema') != 'ovperf-hot-path-page-v3'
            or page.get('kind') not in ('samples', 'support_cells')
            or capabilities is not None and LAYOUT not in capabilities
            or 'fields' in page):
        raise ValueError('invalid or undeclared compact layout')
    tables = [page.get(key) for key in ('entries', 'frame_table', 'stack_table')]
    if (any(type(value) is not list for value in tables) or not tables[0]
            or sum(map(len, tables)) > PAGE_ROWS
            or len(canonical(page)) + 32 > PAGE_BYTES):
        raise ValueError('compact page row or byte limit')
    rows, frame_table, stack_table = tables
    for key, count in (('frame_count', len(frame_table)), ('stack_count', len(stack_table))):
        if type(page.get(key)) is not int or page[key] != count:
            raise ValueError('compact dictionary count')
    _validate_compact_dictionaries(frame_table, stack_table)
    return rows, stack_table


def _compact_row_frames(page, row, stack_table):
    if type(row) is not dict or ('frames' in row) == ('stack_ref' in row):
        raise ValueError('conflicting or missing compact stack')
    if 'stack_ref' in row and (type(row['stack_ref']) is not int or not 0 <= row['stack_ref'] < len(stack_table)):
        raise ValueError('invalid compact stack reference')
    if (any(not isinstance(row.get(key),str) for key in ('id','source_id','kind','lane_id'))
            or not isinstance(row.get('timestamp_ns'),str)
            or str(int(row['timestamp_ns'])) != row['timestamp_ns']):
        raise ValueError('invalid compact sample identity or timestamp')
    value = frames(page, row)
    if (type(value) is not list or any(type(f) is not dict or not isinstance(f.get('identity'), str) for f in value)):
        raise ValueError('invalid literal stack')
    return value


def _compact_stack_widths(value):
    sample_width = sum(len(canonical(frame)) + 1 for frame in value) - bool(value)
    prefix_width, support_width, complete = 0, 0, True
    for depth, frame in enumerate(value):
        prefix_width += len(canonical(frame['identity'])) + bool(depth)
        complete = complete and frame.get('complete', True)
        support_width = max(support_width, prefix_width + len(canonical(frame)) - 2
            + 3 * (len(str(depth)) - 1) + len(canonical(complete)) - 4)
    return sample_width, support_width


def _compact_support_width(row, value, support_width):
    if (not value or row.get('sample_id') != row.get('id')
            or not isinstance(row.get('emission_window_id'), str) or not row['emission_window_id']
            or not isinstance(row.get('timestamp_ns'), str)
            or any(not isinstance(row.get(key),str) or str(int(row[key]))!=row[key] for key in ('start_ns','end_ns'))
            or int(row['start_ns']) >= int(row['end_ns'])):
        raise ValueError('invalid support cell')
    base = support_record(row, {}, 0, [], True)
    projected_width = len(canonical(base)) + support_width
    return projected_width


def _validate_compact_counts(page, rows, logical):
    expected = (len(rows), 0) if page['kind'] == 'samples' else (0, logical)
    if any(type(page.get(key)) is not int or page[key] != count for key, count in
           zip(('logical_sample_count', 'logical_support_count'), expected)):
        raise ValueError('compact logical count mismatch')


def validate_page(page, capabilities=None):
    rows, stack_table = _compact_tables(page, capabilities)
    logical = 0
    stack_widths = {}
    for row in rows:
        value = _compact_row_frames(page, row, stack_table)
        key = row.get('stack_ref')
        if key is None or key not in stack_widths:
            sample_width, support_width = _compact_stack_widths(value)
            if key is not None: stack_widths[key] = sample_width, support_width
        else:
            sample_width, support_width = stack_widths[key]
        if page['kind'] == 'support_cells':
            projected_width = _compact_support_width(row, value, support_width)
            logical += len(value)
        else:
            base = {**{k: v for k, v in row.items() if k not in ('frames', 'stack_ref')}, 'frames': []}
            projected_width = len(canonical(base)) + sample_width
        if projected_width > PAGE_BYTES - 128:
            raise ValueError('projected single-record limit exceeded')
    _validate_compact_counts(page, rows, logical)
    return page


def _empty_compact_page(kind):
    return {'schema': 'ovperf-hot-path-page-v3', 'kind': kind, 'layout': LAYOUT,
            'entries': [], 'frame_table': [], 'stack_table': [], 'frame_count': 0,
            'stack_count': 0, 'logical_sample_count': 0, 'logical_support_count': 0}


def _literal_compact_stacks(page):
    uses = Counter(row['stack_ref'] for row in page['entries'] if 'stack_ref' in row)
    frame_uses = Counter(i for stack, n in uses.items() for i in set(page['stack_table'][stack]))
    literal = set()
    for stack, n in uses.items():
        indexes = page['stack_table'][stack]
        cost = len(canonical(indexes)) + 1 + sum(len(canonical(page['frame_table'][i])) + 1
            for i in set(indexes) if frame_uses[i] == 1)
        if n * (len(canonical([page['frame_table'][i] for i in indexes])) + 10) <= cost + n * (len(str(stack)) + 13):
            literal.add(stack)
    return literal


def _inline_compact_stacks(page, literal):
    for row in page['entries']:
        if row.get('stack_ref') in literal:
            row['frames'] = frames(page, row)
            del row['stack_ref']
    kept = sorted({row['stack_ref'] for row in page['entries'] if 'stack_ref' in row})
    indexes = sorted({i for stack in kept for i in page['stack_table'][stack]})
    mapping = {old: new for new, old in enumerate(indexes)}
    stack_mapping = {old: new for new, old in enumerate(kept)}
    page['frame_table'] = [page['frame_table'][i] for i in indexes]
    page['stack_table'] = [[mapping[i] for i in page['stack_table'][stack]] for stack in kept]
    for row in page['entries']:
        if 'stack_ref' in row: row['stack_ref'] = stack_mapping[row['stack_ref']]
    page['frame_count'], page['stack_count'] = len(indexes), len(kept)


def _finish_compact_page(page):
    literal = _literal_compact_stacks(page)
    if literal:
        _inline_compact_stacks(page, literal)
    return validate_page(page)


def _compact_frame_indexes(value, frame_ids):
    additions = {}
    indexes = []
    for frame in value:
        key = canonical(frame)
        if key in frame_ids: index = frame_ids[key]
        else:
            if key not in additions: additions[key] = (len(frame_ids) + len(additions), frame)
            index = additions[key][0]
        indexes.append(index)
    return additions, indexes


def _compact_candidate(original, indexes, stack_ids, additions):
    stack_key = tuple(indexes)
    new_stack = stack_key not in stack_ids
    extra = len(additions) + int(new_stack)
    # A deep/large unique stack remains a literal bounded record.
    literal = extra + 1 > PAGE_ROWS
    row = ({**original} if literal else
           {**{k: v for k, v in original.items() if k != 'frames'},
            'stack_ref': stack_ids.get(stack_key, len(stack_ids))})
    added_width = len(canonical(row)) + 1
    if not literal:
        added_width += sum(len(key) + 1 for key in additions)
        if new_stack: added_width += len(canonical(indexes)) + 1
    return row, stack_key, new_stack, extra, literal, added_width


def _append_compact_dictionaries(page, additions, indexes, frame_ids, stack_ids, stack_key, new_stack):
    for key, (index, frame) in additions.items():
        frame_ids[key] = index
        page['frame_table'].append(frame)
    if new_stack:
        stack_ids[stack_key] = len(page['stack_table'])
        page['stack_table'].append(indexes)


def _fit_compact_row(original, row, literal, added_width, width, limit):
    if width + added_width > limit:
        literal, row = True, dict(original)
        added_width = len(canonical(row)) + 1
        if width + added_width > limit:
            raise ValueError('compact single-record/page byte limit exceeded')
    return row, literal, added_width


def _append_compact_entry(page, row, value, kind, frame_ids, stack_ids):
    page['entries'].append(row)
    page['frame_count'], page['stack_count'] = len(frame_ids), len(stack_ids)
    page['logical_sample_count' if kind == 'samples' else 'logical_support_count'] += 1 if kind == 'samples' else len(value)


def _compact_candidate_count(page, frame_ids, stack_ids, literal, extra):
    return len(page['entries']) + len(frame_ids) + len(stack_ids) + 1 + (0 if literal else extra)


def pack_pages(kind, rows):
    """Repack stored rows plus local dictionaries, never their depth expansion."""

    page = _empty_compact_page(kind)
    limit = PAGE_BYTES - len(canonical(page)) - 128

    frame_ids, stack_ids, width = {}, {}, 0
    for original in rows:
        value = original['frames']
        if type(value) is not list:
            raise ValueError('invalid sample frames')
        while True:
            additions, indexes = _compact_frame_indexes(value, frame_ids)
            row, stack_key, new_stack, extra, literal, added_width = _compact_candidate(original, indexes, stack_ids, additions)
            count = _compact_candidate_count(page, frame_ids, stack_ids, literal, extra)
            if page['entries'] and (count > PAGE_ROWS or width + added_width > limit):
                yield _finish_compact_page(page)
                page, frame_ids, stack_ids, width = _empty_compact_page(kind), {}, {}, 0
                continue
            row, literal, added_width = _fit_compact_row(original, row, literal, added_width, width, limit)
            if not literal:
                _append_compact_dictionaries(page, additions, indexes, frame_ids, stack_ids, stack_key, new_stack)
            _append_compact_entry(page, row, value, kind, frame_ids, stack_ids)
            width += added_width
            break
    if page['entries']:
        yield _finish_compact_page(page)


def support_record(row, frame, depth, prefix, complete):
    identity = f"support:{row['emission_window_id']}:{row['sample_id']}:{depth}"
    return {'id': identity, 'source_id': identity, 'global_tid': row['global_tid'],
            'lane_id': row['lane_id'], 'kind': row['kind'], 'start_ns': row['start_ns'],
            'end_ns': row['end_ns'], 'depth': depth, 'prefix': prefix,
            'prefix_complete': complete, 'frame': frame, 'sample_ids': [row['sample_id']]}


def project(page):
    """Yield canonical records without retaining a materialized depth population."""
    for row in page['entries']:
        value = frames(page, row)
        if page['kind'] == 'samples':
            yield {**{key: val for key, val in row.items() if key != 'stack_ref'}, 'frames': value}
            continue
        prefix, complete = [], True
        for depth, frame in enumerate(value):
            prefix.append(frame['identity'])
            complete = complete and frame.get('complete', True)
            yield support_record(row, frame, depth, list(prefix), complete)


def batches(records, *, current=lambda: True):
    batch, size = [], 0
    for record in records:
        if not current(): raise InterruptedError('compact projection cancelled')
        width = len(canonical(record)) + 1
        if width > PAGE_BYTES - 32: raise ValueError('projected single-record limit exceeded')
        if batch and (len(batch) == PAGE_ROWS or size + width > PAGE_BYTES - 32):
            yield batch
            batch, size = [], 0
        batch.append(record)
        size += width
    if batch: yield batch


def parse_support_id(identity, namespace):
    prefix = f'support:{namespace}:'
    if not isinstance(identity, str) or not identity.startswith(prefix):
        raise ValueError('support identity namespace mismatch')
    sample, separator, depth = identity[len(prefix):].rpartition(':')
    if not sample or not separator or not re.fullmatch(r'0|[1-9](?a:\d*)', depth):
        raise ValueError('invalid support identity depth')
    return sample, int(depth)
