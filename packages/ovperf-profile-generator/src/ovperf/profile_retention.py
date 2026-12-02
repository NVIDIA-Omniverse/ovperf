# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disk-backed selection before per-window aggregation and publication."""
import json

POLICY = 'median-neighbors-v1'
CAPABILITY = 'representative-context-v1'
OWNERSHIP = ('invocation', 'test', 'workload', 'worker', 'process', 'cache_pass', 'cohort')


def ownership(window):
    return [None if window.get(k) == 'unclassified' else window.get(k) for k in OWNERSHIP]


def representative(db, group):
    count = db.execute('SELECT count(*) FROM windows WHERE group_id=?', (group,)).fetchone()[0]
    def duration(offset):
        return db.execute('SELECT end-start FROM windows WHERE group_id=? ORDER BY end-start,start,ordinal LIMIT 1 OFFSET ?',
                          (group, offset)).fetchone()[0]
    median = duration((count-1)//2) + duration(count//2)
    chosen = min(db.execute('SELECT id,start,end,ordinal FROM windows WHERE group_id=?', (group,)),
                 key=lambda row: (abs(2*(row['end']-row['start'])-median), row['start'], row['ordinal']))['id']
    return chosen, count, median, duration((count*95+99)//100-1)


def _retain_primary_context(db, group):
    chosen, count, median, p95 = representative(db, group)
    focal = db.execute('SELECT * FROM windows WHERE id=?', (chosen,)).fetchone()
    window = json.loads(focal['payload'])
    neighbors = [focal]
    for compare, order in (('<', 'DESC'), ('>', 'ASC')):
        neighbor = db.execute(f'SELECT * FROM windows WHERE group_id=? AND (start,end,ordinal){compare}(?,?,?) '
                              f'ORDER BY start {order},end {order},ordinal {order} LIMIT 1',
                              (group, focal['start'], focal['end'], focal['ordinal'])).fetchone()
        if neighbor is not None:
            neighbors.append(neighbor)
    neighbors.sort(key=lambda row: (row['start'], row['end'], row['ordinal']))
    start, end = min(r['start'] for r in neighbors), max(r['end'] for r in neighbors)
    coverage = {'state': 'selected', 'statistics_scope': 'retained-occurrences',
                'boundary_statistics_scope': 'original-population', 'original_window_count': count,
                'discarded_window_count': count-len(neighbors),
                'representative_window_id': chosen, 'retained_window_ids': [r['id'] for r in neighbors],
                'median_twice_ns': str(median), 'p95_ns': str(p95),
                'start_ns': str(start), 'end_ns': str(end)}
    db.execute('INSERT INTO contexts VALUES(?,?,?,?,?,?)',
               (group, json.dumps(ownership(window)), start, end, json.dumps(coverage), window.get('domain_identity')))
    db.execute('UPDATE windows SET retained=0,representative=0 WHERE group_id=?', (group,))
    for row in neighbors:
        payload = json.loads(row['payload'])
        payload['context'] = {'group_id': group, 'start_ns': str(start), 'end_ns': str(end),
                              'domain_identity': window.get('domain_identity'),
                              'ownership': dict(zip(OWNERSHIP, ownership(window)))}
        db.execute('UPDATE windows SET retained=1,representative=?,payload=? WHERE id=?',
                   (row['id'] == chosen, json.dumps(payload), row['id']))


def select_contexts(store):
    db = store.db
    db.execute('CREATE TABLE contexts(group_id TEXT PRIMARY KEY,ownership TEXT,start INTEGER,end INTEGER,payload TEXT,domain TEXT)')
    # A primary total is eligible only when discovery found no enclosing iteration.
    primary = "json_extract(payload,'$.kind') IN ('frame','iteration') AND json_extract(payload,'$.mode') NOT IN ('delmia-total','joint-control-total')"
    for group, in db.execute('SELECT DISTINCT group_id FROM windows WHERE '+primary):
        _retain_primary_context(db, group)
    # Retain nested intersections only. An enclosing wrapper cannot restore the
    # discarded population. Separate intersections keep disjoint contexts apart.
    db.execute('CREATE TABLE contextual_windows AS SELECT * FROM windows WHERE 0')
    for row in db.execute('SELECT * FROM windows WHERE group_id NOT IN (SELECT group_id FROM contexts)'):
        window = json.loads(row['payload'])
        # Unknown/shared lanes are not proof of an independent no-primary scope.
        # Match compatible recorded identities, rejecting known contradictions.
        known = [(i, v) for i, v in enumerate(ownership(window)) if v is not None]
        condition = ' AND '.join(f"(json_extract(ownership,'$[{i}]') IS NULL OR json_extract(ownership,'$[{i}]')=?)" for i, _ in known) or '1'
        contexts = db.execute('SELECT * FROM contexts WHERE '+condition, [v for _, v in known])
        has_primary = False
        for context in contexts:
            has_primary = True
            start, end = max(row['start'], context['start']), min(row['end'], context['end'])
            if start >= end:
                continue
            from .hot_path_v3 import sha
            group = 'context-group:'+sha((row['group_id']+context['group_id']).encode())
            identity = 'context-window:'+sha((row['id']+context['group_id']).encode())
            payload = {**window, 'id': identity, 'group_id': group, 'start_ns': str(start), 'end_ns': str(end),
                       'original_start_ns': window['start_ns'], 'original_end_ns': window['end_ns'],
                       'context': {'group_id': context['group_id'], 'start_ns': str(context['start']), 'end_ns': str(context['end']),
                                   'domain_identity': context['domain'],
                                   'ownership': dict(zip(OWNERSHIP, json.loads(context['ownership'])))},
                       'statistics_scope': 'retained-context-intersection'}
            db.execute('INSERT INTO contextual_windows VALUES(?,?,?,?,?,?,?,?,?)',
                       (identity, group, start, end, row['pid'], row['ordinal'], 1, 0, json.dumps(payload)))
        if has_primary:
            db.execute('DELETE FROM windows WHERE id=?', (row['id'],))
        else:
            window['retention_fallback'] = 'not_applicable: no eligible primary iteration/frame series in this ownership scope'
            db.execute('UPDATE windows SET payload=? WHERE id=?', (json.dumps(window), row['id']))
    db.execute('DELETE FROM windows WHERE group_id IN (SELECT group_id FROM contexts) AND retained=0')
    db.execute('INSERT INTO windows SELECT * FROM contextual_windows')
    for group, in db.execute('SELECT DISTINCT group_id FROM contextual_windows'):
        chosen, _, _, _ = representative(db, group)
        db.execute('UPDATE windows SET representative=1 WHERE id=?', (chosen,))
    db.execute('DROP TABLE contextual_windows')


def coverage(db, group):
    row = db.execute('SELECT payload FROM contexts WHERE group_id=?', (group,)).fetchone()
    return json.loads(row[0]) if row else None


def index_owners(store):
    """Recorded enclosing identities, indexed once and kept in scratch SQLite."""
    db = store.db
    db.execute('CREATE TABLE owners(lane TEXT,start INTEGER,end INTEGER,field TEXT,value TEXT,domain TEXT)')
    db.execute('CREATE TABLE ownership_excluded(n INTEGER PRIMARY KEY,parent TEXT)')
    db.execute('CREATE TABLE owner_descriptors(id TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE context_phases(id TEXT PRIMARY KEY)')
    import re
    for row in db.execute("SELECT id,lane,start,end,label,domain FROM records WHERE kind='events'"):
        label = row['label']
        worker = re.match(r'^worker\[([^]]+)\](?:\s|$)', label.lower())
        cohort = next((name for name in ('setup','binding','warmup','measured','teardown')
                       if label.lower() == name or label.lower().endswith('.'+name)), None)
        if worker: field, value = 'worker', worker.group(1)
        elif label.lower() in ('cold_pass','warm_pass'): field, value = 'cache_pass', label.lower().removesuffix('_pass')
        elif re.search(r'(?:^|[/\\])[^/\\]+\.py::', label): field, value = 'test', label
        elif cohort: field, value = 'cohort', cohort
        else: continue
        db.execute('INSERT INTO owners VALUES(?,?,?,?,?,?)', (row['lane'], row['start'], row['end'], field, value, row['domain']))
        db.execute('INSERT INTO owner_descriptors VALUES(?)', (row['id'],))
    # Configured render warmup classification is already recorded on boundaries.
    db.execute("""INSERT INTO owners SELECT json_extract(payload,'$.global_tid'),start,end,'cohort',
        json_extract(payload,'$.cohort'),json_extract(payload,'$.domain_identity') FROM windows
        WHERE json_extract(payload,'$.cohort') != 'unclassified'""")
    db.execute('CREATE INDEX owner_lane ON owners(lane,field,start,end)')
    db.execute('CREATE INDEX context_parent ON records(parent) WHERE parent IS NOT NULL')


def filter_owners(store, window):
    store.db.execute('DELETE FROM ownership_excluded')
    owner = (window.get('context') or {}).get('ownership') or window
    for field in ('worker', 'test', 'cache_pass', 'cohort'):
        if owner.get(field) is None:
            continue
        # Device execution inherits only an unambiguous recorded launch's lane.
        # Keep membership first so ownership lookups never scan discarded records.
        store.db.execute("""INSERT OR IGNORE INTO ownership_excluded
            SELECT r.n,r.parent FROM selected s CROSS JOIN records r USING(n)
            WHERE coalesce((SELECT o.value FROM owners o
                WHERE o.field=? AND (o.field!='cohort' OR o.domain IS ?)
                AND o.lane=CASE WHEN r.kind='gpu_activities'
                    THEN json_extract(r.payload,'$.association.host.global_tid') ELSE r.lane END
                AND o.start<=CASE WHEN r.kind='gpu_activities'
                    THEN CAST(json_extract(r.payload,'$.association.host.start_ns') AS INTEGER) ELSE r.start END
                AND o.end>=CASE WHEN r.kind='gpu_activities'
                    THEN CAST(json_extract(r.payload,'$.association.host.end_ns') AS INTEGER) ELSE r.end END
                ORDER BY o.end-o.start,o.value LIMIT 1),?) != ?""",
                (field, (window.get('context') or window).get('domain_identity'), owner[field], owner[field]))
    store.db.execute('DELETE FROM selected WHERE n IN (SELECT n FROM ownership_excluded)')


def context_phases(store, window):
    """Expose meaningful recorded roots below enclosing ownership descriptors."""
    db = store.db
    db.execute('DELETE FROM context_phases')
    db.execute('''WITH RECURSIVE roots(id) AS (
        SELECT r.id FROM selected s CROSS JOIN records r USING(n)
            LEFT JOIN records p ON p.id=r.parent LEFT JOIN selected ps ON ps.n=p.n
            WHERE r.kind='events' AND ps.n IS NULL
        UNION SELECT r.id FROM windows w JOIN records r ON r.id=json_extract(w.payload,'$.boundary_source')
            JOIN selected s ON s.n=r.n WHERE w.group_id=?
        UNION SELECT r.id FROM roots p JOIN owner_descriptors d ON d.id=p.id
            JOIN records r ON r.parent=p.id JOIN selected s ON s.n=r.n)
        INSERT INTO context_phases SELECT id FROM roots WHERE id NOT IN (SELECT id FROM owner_descriptors)''',
        (window['context']['group_id'],))
    db.execute('''UPDATE selected SET phase=(SELECT r.id IN (SELECT id FROM context_phases)
        AND coalesce(r.nesting,'') NOT IN ('unknown','async','ambiguous') FROM records r WHERE r.n=selected.n)''')
    db.execute('UPDATE selected SET zone_phase=phase')
