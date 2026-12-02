# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve explicitly declared, one-to-one correlation keys into enrichment.

Optional rule fields: ``{name}`` placeholders in ``from``/``to`` (both sides must
capture the same values, as ``WorldBarrierPhase{n}`` and ``RegionPhase{n}``),
``fan_out`` (one ``from`` may join every ``to`` sharing its key), ``scope``
(keys compare only within one ``host``, ``service`` or ``instance``, given by
the caller's ``scope_of``) and ``relationship`` (default ``communication``).
"""

from collections import defaultdict
import re

PLACEHOLDER = re.compile(r"\{(\w+)\}")
SCOPES = ('capture', 'host', 'service', 'instance')


def name_pattern(name):
    """``WorldBarrierPhase{n}`` matches ``WorldBarrierPhase2`` and captures ``n=2``; plain names match exactly."""
    parts = PLACEHOLDER.split(name)
    return re.compile(''.join(re.escape(part) if i % 2 == 0 else f'(?P<{part}>\\S+?)'
                              for i, part in enumerate(parts)) + r'\Z')


def check_rules(rules):
    """Raise ``ValueError`` for a malformed ``match_rules`` list."""
    if not isinstance(rules, list):
        raise ValueError("match_rules must be a list")
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f'rule {index} must be an object')
        for field in ('from', 'to', 'key'):
            value = rule.get(field)
            if not isinstance(value, str) or not value or any(c.isspace() for c in value):
                raise ValueError(f'rule {index}: {field} requires a nonempty token')
        for field in ('from_endpoint', 'to_endpoint'):
            if rule.get(field) not in ('start', 'end'):
                raise ValueError(f'rule {index}: {field} must be start or end')
        if rule.get('scope', 'capture') not in SCOPES:
            raise ValueError(f'rule {index}: scope must be one of {", ".join(SCOPES)}, with a scope_of for non-capture scopes')


def resolve(spans, rules, scope_of=None):
    """Return enrichment links and diagnostics; keys are capture-scoped opaque tokens.

    ``scope_of(span, scope)`` names the host, service or instance of a span,
    for rules with a ``scope``.
    """
    links, diagnostics = [], []
    check_rules(rules)
    for index, rule in enumerate(rules):
        scope = rule.get('scope', 'capture')
        if scope != 'capture' and scope_of is None:
            raise ValueError(f'rule {index}: scope must be one of {", ".join(SCOPES)}, with a scope_of for non-capture scopes')
        patterns = [name_pattern(rule['from']), name_pattern(rule['to'])]
        groups = [defaultdict(list), defaultdict(list)]
        for span in spans:
            matches = [(side, pattern.match(span.name)) for side, pattern in enumerate(patterns)]
            sides = [(side, match) for side, match in matches if match]
            if not sides:
                continue
            values = [token.partition('=')[2] for token in (span.details.split() if isinstance(span.details, str) else [])
                      if token.partition('=')[0] == 'key.' + rule['key']]
            if len(values) != 1 or not values[0]:
                diagnostics.append(dict(rule=index, event=span.event_id, reason='missing or repeated key'))
                continue
            where = '' if scope == 'capture' else scope_of(span, scope)
            if where is None:
                diagnostics.append(dict(rule=index, event=span.event_id, reason=f'no {scope} to scope the key'))
                continue
            for side, match in sides:
                groups[side][(where, values[0], tuple(sorted(match.groupdict().items())))].append(span.event_id)
        left, right = groups
        for group in sorted(left.keys() | right.keys()):
            send, receive = left.get(group, []), right.get(group, [])
            many = rule.get('fan_out') and len(send) == 1 and receive and send[0] not in receive
            if not many and (len(send) != 1 or len(receive) != 1 or send == receive):
                diagnostics.append(dict(rule=index, key=group[1], reason='expected distinct one-to-one endpoints',
                                        from_candidates=send, to_candidates=receive))
                continue
            for target in receive:
                links.append(dict(id=f'match:{index}:{len(links)}', **{
                    'from': send[0], 'to': target,
                    'from_endpoint': rule['from_endpoint'], 'to_endpoint': rule['to_endpoint'],
                    'kind': 'observed', 'relationship': rule.get('relationship', 'communication'),
                    'evidence': f"Rule {index}: {rule['from']} -> {rule['to']}; unique key.{rule['key']}={group[1]}",
                }))
    return links, diagnostics
