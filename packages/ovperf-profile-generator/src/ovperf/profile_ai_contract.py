# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inert saved-analysis schema and evidence helpers; no AI execution."""
from __future__ import annotations
import hashlib
import heapq
import json
import math
import re
import time
from pathlib import Path

_APP_UPDATE = 'App Update'


PROMPT_REVISION = "profile-bottleneck-6"


MAX_OUTPUT_BYTES = 64 * 1024


MAX_FACTS = 96


MAX_SECONDS = 1800
TOTAL_SECONDS = 5400
DEADLINE_ENV = "OVPERF_PROFILE_DEADLINE_EPOCH"


INVALID_OUTPUT_REASONS = frozenset({
    "terminal_io", "terminal_event_json", "terminal_event_schema", "terminal_incomplete",
    "terminal_stop_reason", "terminal_content", "answer_json", "answer_schema", "answer_identity",
    "answer_citation", "answer_measurement", "answer_text", "answer_uncertainty",
    "saved_result_identity", "saved_result_policy", "saved_result_schema", "saved_result_answer", "saved_result_limit",
})
_INVALID_OUTPUT_REASON_CODES = {
    f"Saved AI analysis unavailable: invalid output ({code})": code for code in INVALID_OUTPUT_REASONS
}


class _InvalidOutput(ValueError):
    """A private rejection code alongside the existing validation error message."""
    def __init__(self, reason, message="invalid_output"):
        super().__init__(message)
        self.reason = reason


def _attempt_failure_details(attempt):
    details = []
    if isinstance(attempt, dict):
        code = attempt.get("exit_code")
        if type(code) is int and -255 <= code <= 255:
            details.append(f"exit {code}")
        stop = attempt.get("terminal_stop_reason")
        if isinstance(stop, str) and stop in {"error", "length", "aborted"}:
            details.append(f"stop {stop}")
        reduction = attempt.get("reduction_reason")
        if isinstance(reduction, str) and reduction in {"capture_deadline", "enclosing_deadline", "generation_deadline"}:
            details.append(f"reduction {reduction}")
    return details


def ai_failure_reason(result):
    """Summarize saved diagnostics without publishing untrusted reason or attempt text."""
    category = result.get("category")
    categories = {"budget_exhausted", "evidence_unavailable", "request_limit", "isolation_unavailable",
        "unsupported_cli", "version_timeout", "timeout", "memory_limit", "scratch_limit", "output_limit",
        "pi_failed", "invalid_output", "missing_cli", "unsupported_claim", "missing_credential",
        "skill_mismatch", "unsupported_endpoint", "pi_error", "aborted"}
    cause = category.replace("_", " ") if isinstance(category, str) and category in categories else "unknown cause"
    attempt = result.get("attempt")
    details = []
    reason = result.get("reason")
    if category == "invalid_output" and isinstance(reason, str):
        reason = _INVALID_OUTPUT_REASON_CODES.get(reason, reason)
        if reason in INVALID_OUTPUT_REASONS:
            details.append(f"reason {reason}")
    details.extend(_attempt_failure_details(attempt))
    return f"AI analysis unavailable: {cause}" + (f" ({'; '.join(details)})" if details else "")


def enclosing_deadline():
    """Absolute wall deadline can cross SSH; monotonic clocks cannot."""
    import os
    value = os.environ.get(DEADLINE_ENV)
    if value is None:
        return None
    deadline = float(value)
    if not math.isfinite(deadline):
        raise ValueError("invalid Profile deadline")
    return deadline


def processing_seconds(captures, workers=2, capture_seconds=TOTAL_SECONDS):
    """Finite serial waves at the configured bounded capture concurrency."""
    return math.ceil(max(0, captures) / max(1, workers)) * capture_seconds


LIMITS = [
    "This is a bounded selection of retained measurements, not all capture activity.",
    "NVTX elapsed time includes waits and overlapping work; sums are not wall-clock utilization or CPU execution time.",
    "Each fact describes one recorded window, not a cohort mean; mode differences do not establish optimization savings.",
    "Missing CUDA records do not establish an idle GPU, saturation, or a device bottleneck.",
    "CPU API duration is not device execution. Kernel-internal causes require Nsight Compute evidence.",
    "Causal explanations are hypotheses; samples, symbols, counters or additional profiling may be needed.",
]


ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        **{key: {"type": "string"} for key in ("source_sha256", "request_sha256", "prompt_revision", "conclusion")},
        "state": {"type": "string", "enum": ["ready", "insufficient_evidence"]},
        **{key: {"type": "array", "items": {"type": "string"}} for key in ("citations", "hypotheses", "missing_evidence")},
        "observations": {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "properties": {key: {"type": "string"} for key in ("citation", "value", "unit")},
            "required": ["citation", "value", "unit"]}},
    },
    "required": ["source_sha256", "request_sha256", "prompt_revision", "conclusion", "state",
                 "citations", "hypotheses", "missing_evidence", "observations"],
}


def window_priority(window):
    return (bool((window.get("ai_samples") or {}).get("functions") or window.get("ai_gpu")),
            window.get("cohort") == "measured", bool(window.get("detail_available")),
            int(window["end_ns"]) - int(window["start_ns"]), str(window["id"]))


def device_interval(window, record):
    context = window.get('ai_context') or window
    start, end = int(context['start_ns']), int(context['end_ns'])
    association = record.get('association') or {}
    host = association.get('host') or {}
    if (window.get('ai_context') and association.get('state') == 'matched'
        and start <= int(host.get('start_ns', end)) < end):
        return int(record['start_ns']), int(record['end_ns'])
    return max(start, int(record['start_ns'])), min(end, int(record['end_ns']))


def _eligible_functions(samples, check):
    for row in samples.get("functions", []):
        check()
        if int(row["self"]) > 0 and int(samples.get("eligible_samples", 0)) > 0:
            yield row


def _eligible_devices(window, check):
    for record in window.get("ai_gpu", []):
        check()
        left, right = device_interval(window, record)
        if right > left:
            yield record


def _checked_zones(zones, window, check):
    for zone in zones:
        check()
        if zone.get("label") == _APP_UPDATE:
            window["ai_kit_marker"] = True
        yield zone


def _select_measured_group(groups, window, row, key):
    from .hot_path import _window_group_key
    if window.get("cohort") == "measured":
        group = _window_group_key(window)
        if group not in groups or key > window_priority(groups[group][0]):
            groups[group] = row
        if len(groups) > 12:
            del groups[min(groups, key=lambda group: window_priority(groups[group][0]))]


def select_windows(windows, check=lambda: None):
    """Scan retained eligibility across groups, storing only bounded candidates."""
    candidates, best, groups = [], {}, {}
    for window, zones in windows:
        check()
        samples = window.get("ai_samples") or {}

        functions = heapq.nlargest(4, _eligible_functions(samples, check),
            key=lambda row: (int(row["self"]), str(row["identity"])))

        devices = heapq.nlargest(4, _eligible_devices(window, check), key=lambda row, window=window: (
            device_interval(window, row)[1] - device_interval(window, row)[0], str(row["id"])))
        window = {**window, "ai_samples": {**samples, "functions": functions}, "ai_gpu": devices}
        # Bounded zone summaries, including marker detection, are loaded under the AI clock.

        top_zones = heapq.nlargest(4, _checked_zones(zones, window, check), key=lambda row: (
            row.get("phase") is True, int(row["inclusive_ns"]), str(row["key"])))
        row = (window, top_zones)
        key = window_priority(window)
        for kind, present in (("cpu_samples", functions), ("device_execution", devices)):
            if present and (kind not in best or key > window_priority(best[kind][0])):
                best[kind] = row
        _select_measured_group(groups, window, row, key)
        candidates = heapq.nlargest(12, [*candidates, row], key=lambda row: window_priority(row[0]))
    selected = {row[0]["id"]: row for row in best.values()}
    for row in [*sorted(groups.values(), key=lambda row: window_priority(row[0]), reverse=True), *candidates]:
        if len(selected) < 12:
            selected.setdefault(row[0]["id"], row)
    return sorted(selected.values(), key=lambda row: window_priority(row[0]), reverse=True)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _size(value):
    return len(json.dumps(value, ensure_ascii=False).encode())


def _bounded_evidence_facts(candidates, phase_groups, check):
    facts, fact_ids = [], set()
    # Reserve both supported measured kinds before any elapsed/context facts.
    reserved = [next((f for f in candidates if f["kind"] == kind), None)
                for kind in ("cpu_samples", "device_execution")]
    # Share capacity with CPU and boundary context even when many groups have phases.
    reserved_phases = []
    for fact in (phases[index] for index in range(4) for phases in phase_groups.values() if index < len(phases)):
        check()
        if len(reserved_phases) < MAX_FACTS // 2 and _size([*reserved_phases, fact]) <= 12 * 1024:
            reserved_phases.append(fact)
    reserved += reserved_phases
    for fact in [*reserved, *candidates]:
        check()
        if fact is not None and fact["id"] not in fact_ids and len(facts) < MAX_FACTS and _size([*facts, fact]) <= 24 * 1024:
            facts.append(fact)
            fact_ids.add(fact["id"])
    # Preserve ordinary boundary-first presentation after reserving packet capacity.
    facts = list({fact["id"]: fact for fact in candidates if fact["id"] in fact_ids}.values())
    return facts


def _evidence_limits(manifest, facts, candidates):
    limits = list(LIMITS)
    sample_sources = manifest.get("capabilities", {}).get("sample_sources", {})
    cpu = sample_sources.get("periodic-cpu")
    if isinstance(cpu, dict):
        if cpu.get("eligible_samples") == 0:
            limits.append("No eligible periodic CPU samples were found in the selected extraction scope; collection outside this scope is unknown.")
        elif cpu.get("retained_samples") == 0:
            limits.append("Eligible periodic CPU samples exist in the extraction scope but were not retained in representative detail.")
    if len(facts) < len(candidates):
        limits.append("Some retained facts were omitted by the bounded evidence packet; omission does not mean capture-wide absence.")
    if manifest.get("schema", "").endswith("v2"):
        limits.append("This bundle version supplies CPU/NVTX evidence only; retained device evidence is unsupported.")
    for kind, note in (("cpu_samples", "No retained CPU sample measurements are included in this selection."),
                       ("device_execution", "No retained device execution measurements are included in this selection.")):
        if not any(fact["kind"] == kind for fact in facts):
            limits.append(note)
    if manifest.get('scope', {}).get('window_retention') == 'median-neighbors-v1':
        limits.append('Median-neighbor retention: zone facts cover retained occurrences only; CPU samples and device facts use their declared context intervals. Discarded iterations are unavailable. Original-population boundary aggregates are not full-run zone statistics.')
    return limits


def _kit_marker(manifest, request, window):
    kit_workload = request.get("context", {}).get("workload") in {"kit", "isaac-sim", "isaac-lab"} or any(
        process.get("global_pid") == window.get("process") and
        re.fullmatch(r"(?:kit|isaac-sim|isaacsim|isaac-lab)(?:\.exe)?", process.get("name", ""), re.I)
        for process in manifest.get("processes", []))
    return kit_workload and (window.get("label") == _APP_UPDATE or window.get("ai_kit_marker", False))


def _window_evidence_facts(manifest, window, zones, candidates, phase_groups):
    from .hot_path import _safe_diagnostic_text, _window_group_key
    start, end = int(window["start_ns"]), int(window["end_ns"])
    request = manifest["analysis_request"]
    scope = {"window_id": window["id"], "process": window.get("process"),
             "boundary": _safe_diagnostic_text(str(window.get("label", "")))[:256],
             "phase": window.get("cohort", "unknown"),
             "interval": {"start_ns": str(start), "end_ns": str(end)}}
    def add(label, value, reference, *, kind="nvtx_elapsed", unit="ns", **extra):
        fact = {**scope, "label": _safe_diagnostic_text(str(label))[:256],
                "value": str(value), "unit": unit, "reference": reference, "kind": kind, **extra}
        fact = {"id": "fact:" + _hash(fact), **fact}
        candidates.append(fact)
        return fact
    add("Recorded boundary elapsed time", end - start, {"window_id": window["id"]}, kind="boundary_elapsed")
    kit_marker = _kit_marker(manifest, request, window)
    phases = []
    for zone in zones:
        fact = add(zone.get("label") or "NVTX zone", zone["inclusive_ns"],
            {"window_id": window["id"], "zone_key_sha256": _hash(zone["key"])})
        if zone.get("phase") is True:
            phases.append(fact)
    if window.get("cohort") == "measured" and phases:
        phase_groups.setdefault(_window_group_key(window), phases)
    samples = window.get("ai_samples") or {}
    context = window.get('ai_context') or {'start_ns': str(start), 'end_ns': str(end)}
    for function in samples.get("functions", []):
        add(function["label"], function["self"], {"window_id": window["id"], "function_identity_sha256": _hash(function["identity"])},
            kind="cpu_samples", unit="samples", denominator=str(samples["eligible_samples"]),
            interval={'start_ns': context['start_ns'], 'end_ns': context['end_ns']})
    for record in window.get("ai_gpu", []):
        left, right = device_interval(window, record)
        if right > left:
            add(record["label"], right - left, {"window_id": window["id"], "record_id": record["id"]},
                kind="device_execution", process=record.get("process"),
                interval={"start_ns": str(left), "end_ns": str(right)})
    return kit_marker


def evidence_context(manifest, windows, *, deadline=None):
    """Use only already retained window/zone facts, with exact per-fact scope."""
    request = manifest["analysis_request"]
    kit_marker = False
    candidates = []
    phase_groups = {}
    retained_scopes = []
    def check():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("analysis deadline expired")
    for window, zones in select_windows(windows, check):
        start, end = int(window["start_ns"]), int(window["end_ns"])
        if end <= start:
            continue
        if window.get('retention_coverage'):
            retained_scopes.append({'window_id':window['id'], 'context':window.get('ai_context'),
                                    'coverage':window['retention_coverage']})
        kit_marker |= _window_evidence_facts(manifest, window, zones, candidates, phase_groups)
    facts = _bounded_evidence_facts(candidates, phase_groups, check)
    limits = _evidence_limits(manifest, facts, candidates)
    return {"source_sha256": manifest["source"]["sha256"],
            **({'retention': {'policy':'median-neighbors-v1','scopes':retained_scopes}}
               if manifest.get('scope',{}).get('window_retention') == 'median-neighbors-v1' else {}),
            "capture": manifest["source"]["capture"],
            "request_sha256": _hash(request), "prompt_revision": PROMPT_REVISION,
            "kit_verified": bool(kit_marker),
            "evidence": facts, "missing_evidence": limits}


def _text(value):
    # Analysis text may cite documentation links, queries and fragments
    # included; it must not name host paths.
    from .hot_path import _hide_local_paths
    if (not isinstance(value, str) or not value.strip() or len(value) > 2000
            or _hide_local_paths(value) != value):
        raise _InvalidOutput("answer_text", "invalid analysis text")
    return value


_CLAIM_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*", re.I)
_CLAIM_UNIT = re.compile(r"(?:[fpnum]?s|seconds?|milliseconds?|samples?|bytes?|fps|percent)\b", re.I)


def _numeric_claim(text):
    return (re.search(r"%|\bpercent\b", text, re.I) is not None
            or any(_CLAIM_UNIT.match(text, match.end()) for match in _CLAIM_NUMBER.finditer(text)))


def _unsupported_claim(text, context, recorded, interpretation=True):
    # Ignore an explicit non-finding, then still check the rest of the prose.
    text = re.sub(r"\b(?:(?:does|do) not|cannot) establish (?:a )?(?:causal )?(?:cpu|gpu|device|processor)"
                  r"(?: or (?:cpu|gpu|device|processor))? bottleneck\b", "", text, flags=re.I)
    gap_note = not interpretation and (re.match(r"(?:Missing|Need|Collect|Measure|Record|Capture|Use|Obtain)\b", text, re.I)
        or re.search(r"\b(?:unavailable|unknown|needed|required)\b", text, re.I))
    gap_note = gap_note and not re.search(r"\b(?:causes?|causing|because|therefore|proves?|shows?|due to)\b", text, re.I)
    if not gap_note and re.search(r"\b(?:idle|idleness|utilization|saturation|saturated|occupancy|register (?:pressure|spilling|spills)|roofline|SASS)\b", text, re.I):
        return True
    if _numeric_claim(text):
        return True
    if re.search(r"\b(?:gpu|device|cpu|processor)\s+(?:\w+\s+){0,4}(?:idle|saturated|fully occupied|bottleneck)\b|"
                 r"\b(?:utilization|saturation|occupancy|register pressure)\s+(?:is|was|at|causes|reaches)\b", text, re.I):
        return True
    if not context.get("kit_verified"):
        return any(re.search(r"\b" + re.escape(phase) + r"\b", text, re.I) and
                   not re.search(r"\b" + re.escape(phase) + r"\b", recorded, re.I)
                   for phase in ("startup", "loading", "shutdown", _APP_UPDATE))
    return False


def _answer_observations(observations, facts):
    clean = []
    for row in observations:
        if not isinstance(row, dict) or not isinstance(row.get("citation"), str):
            raise _InvalidOutput("answer_schema", "invalid observation")
        fact = facts.get(row["citation"])
        if fact is None or row.get("value") != fact["value"] or row.get("unit") != fact["unit"]:
            raise _InvalidOutput("answer_measurement", "measurement mismatch")
        clean.append({"citation": fact["id"], "value": fact["value"], "unit": fact["unit"]})
    return clean


def _validate_answer_citations(citations, observations, state, facts):
    if (not isinstance(citations, list) or len(citations) > MAX_FACTS
            or any(not isinstance(item, str) or item not in facts for item in citations)
            or not isinstance(observations, list) or len(observations) > MAX_FACTS
            or (state == "ready" and (not citations or not observations))):
        raise _InvalidOutput("answer_citation", "uncited analysis")


def _answer(answer, context):
    if not isinstance(answer, dict):
        raise _InvalidOutput("answer_schema", "invalid answer")
    for key in ("source_sha256", "request_sha256", "prompt_revision"):
        if answer.get(key) != context[key]:
            raise _InvalidOutput("answer_identity", "analysis identity mismatch")
    state = answer.get("state")
    if state not in ("ready", "insufficient_evidence"):
        raise _InvalidOutput("answer_schema", "invalid analysis state")
    facts = {fact["id"]: fact for fact in context["evidence"]}
    citations = answer.get("citations")
    observations = answer.get("observations")
    _validate_answer_citations(citations, observations, state, facts)
    clean = _answer_observations(observations, facts)
    result = {"state": state, "conclusion": _text(answer.get("conclusion")),
              "citations": citations, "observations": clean}
    for key in ("hypotheses", "missing_evidence"):
        rows = answer.get(key)
        if not isinstance(rows, list) or len(rows) > 20 or (key == "missing_evidence" and not rows):
            raise _InvalidOutput("answer_uncertainty", "missing uncertainty")
        result[key] = [_text(row) for row in rows]
    recorded = " ".join(str(fact.get(key, "")) for fact in facts.values() for key in ("boundary", "phase", "label"))

    if _unsupported_claim(result["conclusion"], context, recorded):
        raise ValueError("unsupported_claim")
    for key in ("hypotheses", "missing_evidence"):
        result[key] = [row for row in result[key] if not _unsupported_claim(row, context, recorded, interpretation=key == "hypotheses")]
    return result


def _saved_rejection_reason(result, manifest):
    """Return only fixed rejection codes; integrity authenticates the manifest."""
    try:
        if not isinstance(result, dict):
            return "saved_result_schema"
        if _size(result) > MAX_OUTPUT_BYTES:
            return "saved_result_limit"
        if (result.get("source_sha256") != manifest["source"]["sha256"]
                or result.get("capture") != manifest["source"]["capture"]
                or result.get("request_sha256") != _hash(manifest["analysis_request"])
                or result.get("request_sha256") != manifest.get("analysis_request_sha256")
                or not isinstance(result.get("prompt_revision"), str)
                or len(result["prompt_revision"]) > 128
                or result["prompt_revision"] != manifest["analysis_request"].get("ai_prompt_revision", result["prompt_revision"])):
            return "saved_result_identity"
        if "ai_policy" in manifest["analysis_request"] and result.get("policy") != manifest["analysis_request"]["ai_policy"]:
            return "saved_result_policy"
        if result.get("state") == "unavailable":
            _text(result.get("reason"))
            _text(result.get("next_step"))
            return None
        if result.get("analysis_request") != manifest["analysis_request"]:
            return "saved_result_schema"
        try:
            _answer(result, result)
        except (KeyError, TypeError, ValueError):
            return "saved_result_answer"
        return None
    except (KeyError, TypeError, ValueError):
        return "saved_result_schema"


def valid_saved(result, manifest):
    """Identity check for reuse; integrity authenticates the containing manifest."""
    return _saved_rejection_reason(result, manifest) is None


def retry_needed(bundle):
    try:
        return json.loads((Path(bundle) / "manifest.json").read_text()).get("ai_analysis", {}).get("state") in {"unavailable", "insufficient_evidence"}
    except (OSError, ValueError, AttributeError):
        return False


MAX_POLICY_BYTES = 4096


def recorded_policy(policy):
    """Check the shape of a caller's analysis policy and return a copy to record.

    The generator records the policy as given and compares it for reuse; what
    its settings mean is the caller's business.
    """
    if (not isinstance(policy, dict) or not policy
            or not all(isinstance(key, str) and key for key in policy)
            or not all(value is None or isinstance(value, (str, int, bool)) for value in policy.values())
            or _size(policy) > MAX_POLICY_BYTES):
        raise ValueError("invalid analysis policy")
    return dict(policy)


def policy_matches(bundle, policy):
    """Freshness is a processing decision, never an offline readability gate."""
    try:
        manifest = json.loads((Path(bundle) / "manifest.json").read_text())
        return manifest.get("ai_analysis", {}).get("policy") == policy
    except (OSError, ValueError, AttributeError):
        return False
