# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from ovperf import profile_ai_contract
from ovperf.profile_ai_contract import PROMPT_REVISION, policy_matches, recorded_policy
from ovperf.profile_common import analysis_request

# Stand-ins: the generator knows no real policy; it records what a caller passes.
POLICY = {"harness": "example-harness", "model": "example/model-a", "requested_seconds": 600,
          "strict": True, "note": None}
OTHER_POLICY = {**POLICY, "model": "example/model-b"}


def test_request_records_a_policy_only_when_one_is_passed():
    default = analysis_request({"path": "trace.nsys-rep"})
    assert default["ai_prompt_revision"] == PROMPT_REVISION and "ai_policy" not in default
    recorded = analysis_request({"path": "trace.nsys-rep"}, ai_policy=POLICY)
    assert recorded["ai_policy"] == POLICY and recorded["ai_policy"] is not POLICY
    assert {key: value for key, value in recorded.items() if key != "ai_policy"} == default
    assert analysis_request({"path": "trace.nsys-rep"}, ai_policy=OTHER_POLICY) != recorded


@pytest.mark.parametrize("policy", [
    {}, [], "policy", {"": "x"}, {1: "x"}, {"model": 1.5}, {"model": {"nested": "x"}}, {"model": ["x"]},
    {"note": "x" * 4097},
], ids=["empty", "list", "text", "empty-key", "number-key", "float", "nested", "list-value", "too-large"])
def test_malformed_policy_is_refused(policy):
    with pytest.raises(ValueError, match="invalid analysis policy"):
        recorded_policy(policy)
    with pytest.raises(ValueError, match="invalid analysis policy"):
        analysis_request({"path": "trace.nsys-rep"}, ai_policy=policy)


def test_recorded_policy_is_a_copy_of_any_flat_object():
    assert recorded_policy(POLICY) == POLICY and recorded_policy(POLICY) is not POLICY
    assert recorded_policy({"note": "x" * 4000}) == {"note": "x" * 4000}


def test_saved_analysis_matches_only_the_policy_it_was_made_under(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"ai_analysis": {"policy": POLICY}}))
    assert policy_matches(tmp_path, POLICY)
    assert not policy_matches(tmp_path, OTHER_POLICY)
    assert not policy_matches(tmp_path / "missing", POLICY)


def _saved_analysis(conclusion):
    request = {"scope": {}, "bundle_version": 3}
    request_hash = profile_ai_contract._hash(request)
    manifest = {"source": {"sha256": "a" * 64, "capture": "c.nsys-rep"}, "analysis_request": request,
                "analysis_request_sha256": request_hash}
    fact = {"id": "fact:1", "value": "5", "unit": "ns", "label": "zone", "boundary": "frame", "phase": "measured"}
    result = {"source_sha256": "a" * 64, "capture": "c.nsys-rep", "request_sha256": request_hash,
              "prompt_revision": "p", "state": "ready", "analysis_request": request, "evidence": [fact],
              "citations": ["fact:1"], "observations": [{"citation": "fact:1", "value": "5", "unit": "ns"}],
              "conclusion": conclusion, "hypotheses": [], "missing_evidence": ["more captures"]}
    return result, manifest


@pytest.mark.parametrize("conclusion", [
    "The zone dominates the recorded window; see https://docs.example.com/guide#zones.",
    "The zone dominates the recorded window; see https://docs.example.com/guide?section=zones.",
])
def test_analysis_text_may_cite_links_with_a_query_or_fragment(conclusion):
    assert profile_ai_contract._text(conclusion) == conclusion
    assert profile_ai_contract.valid_saved(*_saved_analysis(conclusion))


@pytest.mark.parametrize("conclusion", [
    "The zone dominates the recorded window; compare '/home/user/trace.nsys-rep'.",
    "The zone dominates the recorded window; compare C:\\Users\\me\\trace.nsys-rep.",
])
def test_analysis_text_naming_a_host_path_stays_invalid(conclusion):
    with pytest.raises(ValueError):
        profile_ai_contract._text(conclusion)
    assert not profile_ai_contract.valid_saved(*_saved_analysis(conclusion))
