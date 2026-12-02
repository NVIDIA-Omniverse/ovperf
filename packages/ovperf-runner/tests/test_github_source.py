# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GitHub source selection: selectors, release choice, resolution failures, precedence and recorded identity."""
from __future__ import annotations

import json
import subprocess

import pytest

from ovperf import github_source as gs
from ovperf.recording import PerfRecorder

REPO = "Example-Org/simulation-sample"
C = {name: name[0] * 40 for name in ("aaa", "bbb", "ccc", "ddd", "eee")}

# A release listing as GitHub returns one, newest first: versioned tags under a prefix among other tags.
LISTING = [
    {"tag_name": "devrc/0.3.3", "draft": False, "prerelease": False},
    {"tag_name": "devrc/0.3.2", "draft": False, "prerelease": True},
    {"tag_name": "devrc/0.3.1", "draft": False, "prerelease": False},
    {"tag_name": "devrc/0.3.0", "draft": False, "prerelease": False},
    {"tag_name": "warehouse-scenario-input-2eb3d435e8f1", "draft": False, "prerelease": True},
    {"tag_name": "isaacsim-standalone", "draft": False, "prerelease": False},
    {"tag_name": "deps", "draft": False, "prerelease": False},
    {"tag_name": "pr-246-fpgs-profiles-20261006", "draft": True, "prerelease": False},
]


def release(version=None, prefix="devrc/", include_prereleases=True):
    return gs.ReleaseSelector(prefix, gs.parse_release_version(version), include_prereleases)


# -- selectors ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    (None, None), ("latest", None), ("0.3.2", "==0.3.2"), ("0.3.2rc1", "==0.3.2rc1"),
    ("~=0.3.0", "~=0.3.0"), ("==0.3.*", "==0.3.*"), (">=0.3,<0.4", "<0.4,>=0.3"),
])
def test_release_versions_accepted(raw, expected):
    assert gs.parse_release_version(raw) == expected


@pytest.mark.parametrize("raw", ["0.3", "3", "", "  ", "banana", "~=", 3])
def test_release_versions_rejected(raw):
    with pytest.raises(gs.SourceError):
        gs.parse_release_version(raw)


def test_two_part_version_names_the_unambiguous_forms():
    with pytest.raises(gs.SourceError, match=r"~=0\.3\.0.*==0\.3\.\*"):
        gs.parse_release_version("0.3")


def test_repository_spellings_are_one_identity():
    url = gs.normalize_repository(f"https://github.com/{REPO}")
    assert url == REPO
    assert gs.repository_key(url) == gs.repository_key(REPO.lower())
    assert gs.recorded_name(f"https://github.com/{REPO}.git") == "simulation-sample"
    with pytest.raises(gs.SourceError):
        gs.normalize_repository("https://gitlab.com/a/b")


def test_selector_kinds():
    assert gs.parse_selector({"repository": REPO, "branch": "main"}).kind == "branch"
    assert gs.parse_selector({"repository": REPO, "revision": C["aaa"]}).kind == "revision"
    selector = gs.parse_selector({"repository": REPO, "release": {"prefix": "devrc/"}})
    assert selector.kind == "release" and selector.release == gs.ReleaseSelector("devrc/", None, True)
    # Benchmarks spell the branch their own way; their other keys are theirs to check.
    assert gs.parse_selector({"repository": REPO, "ref": "main", "slot_minutes": 180}, aliases={"ref": "branch"}).branch == "main"


@pytest.mark.parametrize("raw, message", [
    ({"repository": REPO, "branch": "main", "release": {"prefix": ""}}, "exactly one"),
    ({"repository": REPO}, "exactly one"),
    ({"branch": "main"}, "repository is required"),
    ({"repository": REPO, "revision": "abc"}, "40-hex"),
    ({"repository": REPO, "branch": "-x"}, "branch name"),
    ({"repository": REPO, "release": {"version": "~=0.3.0"}}, "prefix is required"),
    ({"repository": REPO, "release": {"prefix": "a b"}}, "tag prefix"),
    ({"repository": REPO, "release": {"prefix": "", "include_prereleases": "no"}}, "true or false"),
    ({"repository": REPO, "release": {"prefix": "", "channel": "x"}}, "unknown keys"),
])
def test_selector_rejections(raw, message):
    with pytest.raises(gs.SourceError, match=message):
        gs.parse_selector(raw)


def test_alias_names_appear_in_errors():
    with pytest.raises(gs.SourceError, match="revision, ref, release|ref, revision, release"):
        gs.parse_selector({"repository": REPO, "ref": "main", "revision": C["aaa"]}, aliases={"ref": "branch"})


# -- release choice ----------------------------------------------------------------------------------------------

def test_latest_patch_of_a_minor_line():
    assert gs.select_release(release("~=0.3.0"), LISTING).tag == "devrc/0.3.3"


def test_prereleases_are_included_by_default():
    listing = [{"tag_name": "devrc/0.3.4", "draft": False, "prerelease": True}, *LISTING]
    assert gs.select_release(release(), listing).tag == "devrc/0.3.4"
    assert gs.select_release(release(include_prereleases=False), listing).tag == "devrc/0.3.3"


def test_pep440_prerelease_versions_follow_the_same_rule():
    listing = [{"tag_name": "devrc/0.4.0rc1", "draft": False, "prerelease": False}, *LISTING]
    assert gs.select_release(release(), listing).tag == "devrc/0.4.0rc1"
    assert gs.select_release(release(include_prereleases=False), listing).tag == "devrc/0.3.3"


def test_exact_pin_selects_a_prerelease_even_when_excluded():
    assert gs.select_release(release("0.3.2", include_prereleases=False), LISTING).tag == "devrc/0.3.2"


def test_order_is_by_version_not_listing_or_latest_flag():
    shuffled = sorted(LISTING, key=lambda r: r["tag_name"])  # 0.3.0 first
    assert gs.select_release(release(), shuffled).tag == "devrc/0.3.3"
    assert gs.select_release(release("==0.3.*"), [*shuffled, {"tag_name": "devrc/0.10.0", "draft": False}]).tag == "devrc/0.3.3"
    assert gs.select_release(release(), [*shuffled, {"tag_name": "devrc/0.10.0", "draft": False}]).tag == "devrc/0.10.0"


def test_non_version_and_draft_releases_are_not_candidates():
    assert [r.tag for r in gs.release_candidates("", LISTING)] == []
    assert gs.select_release(release(prefix=""), [*LISTING, {"tag_name": "0.9.0"}]).tag == "0.9.0"
    assert all(r.tag.startswith("devrc/") for r in gs.release_candidates("devrc/", LISTING))


def test_no_matching_release_lists_the_newest():
    with pytest.raises(gs.NoMatch, match=r"~=0\.4\.0.*0\.3\.3, 0\.3\.2 \(prerelease\)"):
        gs.select_release(release("~=0.4.0"), LISTING, repository=REPO)


# -- resolution --------------------------------------------------------------------------------------------------

class FakeTransport:
    def __init__(self, listing=LISTING, refs=None, fail=None):
        self.listing, self.refs, self.fail = listing, refs or {}, fail
        self.calls = []

    def releases(self, repository):
        self.calls.append(("releases", repository))
        if self.fail:
            raise self.fail
        return list(self.listing)

    def commit(self, repository, ref):
        self.calls.append(("commit", ref))
        if ref not in self.refs:
            raise gs.NoMatch(f"no ref {ref}")
        return self.refs[ref]


def test_resolve_each_kind():
    transport = FakeTransport(refs={"devrc/0.3.3": C["ccc"], "main": C["bbb"]})
    found = gs.resolve(gs.SourceSelector(REPO, release=release("~=0.3.0")), transport)
    assert found == gs.ResolvedSource(REPO, "release", C["ccc"], "devrc/0.3.3", "0.3.3")
    assert found.tool_version == "0.3.3"
    branch = gs.resolve(gs.SourceSelector(REPO, branch="main"), transport)
    assert branch.commit == C["bbb"] and branch.tool_version == C["bbb"]
    pinned = gs.resolve(gs.SourceSelector(REPO, revision=C["aaa"]), FakeTransport(fail=AssertionError("no lookups")))
    assert pinned.commit == C["aaa"]


def test_failures_never_substitute():
    with pytest.raises(gs.ResolutionError):
        gs.resolve(gs.SourceSelector(REPO, release=release()), FakeTransport(fail=gs.ResolutionError("401")))
    with pytest.raises(gs.NoMatch):
        gs.resolve(gs.SourceSelector(REPO, branch="gone"), FakeTransport())
    with pytest.raises(gs.ResolutionError, match="full commit"):
        gs.resolve(gs.SourceSelector(REPO, branch="main"), FakeTransport(refs={"main": "abc"}))


def _gh(monkeypatch, answers):
    """``gh api`` answered from ``answers``: a list of (returncode, stdout, stderr) or an exception, in call order."""
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        code, out, err = answer
        return subprocess.CompletedProcess(argv, code, out, err)
    monkeypatch.setattr(gs.subprocess, "run", run)
    return calls


def test_gh_transport_reads_every_page(monkeypatch):
    # gh --paginate --jq prints one object per line across all pages.
    lines = "\n".join(json.dumps(r) for r in LISTING)
    calls = _gh(monkeypatch, [(0, lines + "\n", ""), (0, C["ccc"] + "\n", "")])
    found = gs.resolve(gs.SourceSelector(REPO, release=release()), gs.GhCliTransport())
    assert found.tag == "devrc/0.3.3" and found.commit == C["ccc"]
    assert "--paginate" in calls[0] and calls[1][2] == f"repos/{REPO}/commits/devrc%2F0.3.3"


@pytest.mark.parametrize("answer, error", [
    ((1, "", "gh: HTTP 401: Bad credentials"), gs.ResolutionError),
    ((1, "", "gh: HTTP 403: API rate limit exceeded"), gs.ResolutionError),
    ((1, "", "gh: HTTP 502: Bad Gateway"), gs.ResolutionError),
    (subprocess.TimeoutExpired("gh", 120), gs.ResolutionError),
    (FileNotFoundError("gh"), gs.ResolutionError),
    ((0, "not json\n", ""), gs.ResolutionError),
    ((1, "", "gh: Not Found (HTTP 404)"), gs.NoMatch),
])
def test_gh_transport_failures_are_typed(monkeypatch, answer, error):
    _gh(monkeypatch, [answer])
    with pytest.raises(error):
        gs.GhCliTransport().releases(REPO)


def test_gh_transport_reads_a_release_asset(monkeypatch):
    image_set = {"source_revision": C["ccc"], "version": "0.3.3"}
    _gh(monkeypatch, [(0, json.dumps([{"name": "release-image-set.json", "id": 7}]), ""), (0, json.dumps(image_set), "")])
    assert gs.GhCliTransport().release_asset_json(REPO, "devrc/0.3.3", "release-image-set.json") == image_set
    _gh(monkeypatch, [(0, "[]", "")])
    assert gs.GhCliTransport().release_asset_json(REPO, "devrc/0.3.0", "release-image-set.json") is None


# -- job-level sources, overrides and precedence -----------------------------------------------------------------

def test_github_sources_round_trip_with_resolution():
    raw = {f"https://github.com/{REPO}": {"release": {"prefix": "devrc/", "version": "~=0.3.0"}}}
    sources = gs.parse_github_sources(raw)
    assert list(sources) == [REPO]
    frozen = gs.resolve_job_sources(sources, FakeTransport(refs={"devrc/0.3.3": C["ccc"]}))
    text = gs.canonical_github_sources_json(frozen)
    again = gs.parse_github_sources(text)
    assert again == frozen and again[REPO].resolved.version == "0.3.3"
    # Frozen entries are kept, never resolved twice.
    assert gs.resolve_job_sources(again, FakeTransport(fail=AssertionError("resolved twice"))) == again


@pytest.mark.parametrize("raw, message", [
    ({}, "non-empty"),
    ("[1]", "non-empty"),
    ("{", "JSON"),
    ({REPO: {"branch": "main"}, REPO.lower(): {"branch": "main"}}, "same repository"),
    ({REPO: {"repository": "other/repo", "branch": "main"}}, "does not match"),
    ({REPO: {"release": {"prefix": "devrc/"}, "resolved": {"commit": C["aaa"]}}}, "tag and version"),
    ({REPO: {"revision": C["aaa"], "resolved": {"commit": C["bbb"]}}}, "differs"),
])
def test_github_sources_rejections(raw, message):
    with pytest.raises(gs.SourceError, match=message):
        gs.parse_github_sources(raw)


def test_job_sources_from_env():
    assert gs.job_sources_from_env({}) == {}
    env = {gs.GITHUB_SOURCES_ENV: json.dumps({REPO: {"branch": "main"}})}
    assert gs.job_sources_from_env(env)[REPO].selector.branch == "main"


def test_overrides():
    main = gs.SourceSelector(REPO, branch="main")
    names = ("--x-source", "--x-release", "--x-release-prefix")
    assert gs.apply_overrides(main, source=C["aaa"], names=names).revision == C["aaa"]
    assert gs.apply_overrides(main, source="feature/x", names=names).branch == "feature/x"
    exact = gs.apply_overrides(main, release_version="0.3.2", release_prefix="devrc/", names=names)
    assert exact.release == gs.ReleaseSelector("devrc/", "==0.3.2", True)
    configured = gs.SourceSelector(REPO, release=gs.ReleaseSelector("devrc/", None, False))
    assert gs.apply_overrides(configured, release_version="~=0.3.0").release == gs.ReleaseSelector("devrc/", "~=0.3.0", False)
    assert gs.apply_overrides(main) is main
    with pytest.raises(gs.SourceError, match="--x-release-prefix"):
        gs.apply_overrides(main, release_version="0.3.2", names=names)
    with pytest.raises(gs.SourceError, match="cannot be combined"):
        gs.apply_overrides(main, source="main", release_version="0.3.2", names=names)
    with pytest.raises(gs.SourceError, match="ambiguous"):
        gs.apply_overrides(main, release_version="0.3", release_prefix="devrc/")


def test_job_level_selection_wins_and_conflicts_with_benchmark_overrides():
    default = gs.SourceSelector(REPO, branch="main")
    job = gs.parse_github_sources({REPO.lower(): {"release": {"prefix": "devrc/"}}})
    assert gs.effective_source(default, job_sources=job).selector.kind == "release"
    assert gs.effective_source(default).selector is default
    assert gs.effective_source(default, job_sources={"other/repo": job[REPO.lower()]}).selector is default
    with pytest.raises(gs.SourceError, match="github_sources"):
        gs.effective_source(default, job_sources=job, overridden=True)


# -- recording ---------------------------------------------------------------------------------------------------

def test_recorded_identity(tmp_path):
    recorder = PerfRecorder("t", tmp_path / "a", tmp_path)
    gs.record_github_source(recorder, gs.ResolvedSource(REPO, "release", C["ccc"], "devrc/0.3.3", "0.3.3"))
    assert recorder.tool_versions == {"simulation-sample": "0.3.3"}
    assert (recorder.measured_repo, recorder.measured_commit_sha, recorder.measured_source) == (REPO, C["ccc"], "github-release")
    branch = PerfRecorder("t", tmp_path / "b", tmp_path)
    gs.record_github_source(branch, gs.ResolvedSource(REPO, "branch", C["bbb"]), branch="main")
    assert branch.tool_versions == {"simulation-sample": C["bbb"]}
    assert (branch.measured_branch, branch.measured_source) == ("main", "branch-head")


def test_requested_selector_is_recorded(tmp_path):
    recorder = PerfRecorder("t", tmp_path / "a", tmp_path)
    gs.record_requested(recorder, gs.SourceSelector(REPO, release=release("~=0.3.0")))
    metric = recorder.metrics[0]
    assert metric.name == "github_source.simulation-sample.requested"
    assert json.loads(metric.value)["release"] == {"prefix": "devrc/", "version": "~=0.3.0", "include_prereleases": True}


class _Response:
    def __init__(self, body, link=None):
        self._body = json.dumps(body).encode()
        self.headers = {"Link": link} if link else {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_transport_follows_every_page_and_sends_the_token(monkeypatch):
    import urllib.request
    seen = []
    pages = {
        "https://api.github.com/repos/o/r/releases?per_page=100":
            _Response(LISTING[:3], '<https://api.github.com/repos/o/r/releases?per_page=100&page=2>; rel="next"'),
        "https://api.github.com/repos/o/r/releases?per_page=100&page=2": _Response(LISTING[3:]),
        "https://api.github.com/repos/o/r/commits/devrc%2F0.3.3": _Response({"sha": C["ccc"]}),
    }

    def urlopen(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization")))
        return pages[request.full_url]
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    found = gs.resolve(gs.SourceSelector("o/r", release=release()), gs.HttpTransport("tok"))
    assert (found.tag, found.commit) == ("devrc/0.3.3", C["ccc"])
    assert len(seen) == 3 and all(auth == "Bearer tok" for _, auth in seen)


@pytest.mark.parametrize("code, error", [(404, gs.NoMatch), (401, gs.ResolutionError), (502, gs.ResolutionError)])
def test_http_transport_failures_are_typed(monkeypatch, code, error):
    import urllib.error
    import urllib.request

    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, code, "x", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(error):
        gs.HttpTransport(None).releases("o/r")


def test_tokens_come_from_the_usual_variables():
    assert gs.token_from_env({"GITHUB_TOKEN": " a "}) == "a"
    assert gs.token_from_env({"OVPERF_SOURCE_PRECHECK_TOKEN": "s", "GH_TOKEN": "g"}) == "g"
    assert gs.token_from_env({}) is None
