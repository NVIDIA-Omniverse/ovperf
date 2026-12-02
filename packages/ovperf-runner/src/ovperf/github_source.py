# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which commit of a GitHub repository a benchmark builds: a branch head, a pinned commit, or a GitHub release
picked by tag prefix and a PEP 440 version constraint.

One selector model, one release choice and one recorded identity, shared by the runner (which resolves a job's
``--github-sources`` once and hands the frozen commits to every worker), the benchmarks that build a GitHub
checkout, and the service's stop-condition pre-flight. Pytest-independent; ``packaging`` is imported lazily as
in ``native_ovphysx_selection``.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from .ovlib_versions import normalize_distribution_name


GITHUB_SOURCES_ENV = "OVPERF_GITHUB_SOURCES"
KINDS = ("branch", "revision", "release")
# The selection kind as a run records it (``set_measured_repo(source=...)``).
RECORDED_KIND = {"branch": "branch-head", "revision": "pinned-revision", "release": "github-release"}

_OWNER_NAME = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_GITHUB_URL = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?")
_REVISION = re.compile(r"[0-9a-f]{40}")
_BRANCH = re.compile(r"[\w./-]+")
_PREFIX = re.compile(r"[\w./-]*")
_SPECIFIER_START = re.compile(r"\s*(~=|==|!=|>=|<=|>|<|===)")


class SourceError(ValueError):
    """A selector that can never resolve: rejected before any host is booked."""


class NoMatch(RuntimeError):
    """GitHub answered, and nothing it has satisfies the selector (a missing branch, no matching release)."""


class ResolutionError(RuntimeError):
    """GitHub could not be asked: authentication, rate limit, timeout, transport, or an answer that does not parse.
    An infrastructure failure, never a reason to run another source."""


@dataclass(frozen=True)
class ReleaseSelector:
    prefix: str
    version: str | None = None  # None is "latest"; otherwise "==X.Y.Z" or a PEP 440 specifier set.
    include_prereleases: bool = True

    def to_json(self) -> dict[str, Any]:
        return {"prefix": self.prefix, "version": self.version or "latest", "include_prereleases": self.include_prereleases}


@dataclass(frozen=True)
class SourceSelector:
    repository: str  # owner/name
    branch: str | None = None
    revision: str | None = None
    release: ReleaseSelector | None = None

    @property
    def kind(self) -> str:
        return "branch" if self.branch else "revision" if self.revision else "release"

    def to_json(self) -> dict[str, Any]:
        if self.release is not None:
            return {"release": self.release.to_json()}
        return {"branch": self.branch} if self.branch else {"revision": self.revision}

    def describe(self) -> str:
        if self.release is not None:
            return f"{self.repository} release {self.release.prefix}{self.release.version or 'latest'}"
        return f"{self.repository}@{self.branch or self.revision}"


@dataclass(frozen=True)
class ResolvedSource:
    repository: str
    kind: str
    commit: str
    tag: str | None = None
    version: str | None = None

    @property
    def tool_version(self) -> str:
        """What a run records under the repository's name, and what the service's pre-flight compares with it."""
        return self.version if self.kind == "release" and self.version else self.commit

    def to_json(self) -> dict[str, Any]:
        found: dict[str, Any] = {"commit": self.commit}
        if self.tag:
            found["tag"] = self.tag
        if self.version:
            found["version"] = self.version
        return found


@dataclass(frozen=True)
class Release:
    tag: str
    version: str
    prerelease: bool


# -- selectors ------------------------------------------------------------------------------------------------

def normalize_repository(value: object, where: str = "repository") -> str:
    """``owner/name`` from ``owner/name`` or ``https://github.com/owner/name``."""
    text = str(value).strip() if isinstance(value, str) else ""
    if _OWNER_NAME.fullmatch(text):
        return text
    found = _GITHUB_URL.fullmatch(text)
    if found:
        return found.group(1)
    raise SourceError(f"{where} must be OWNER/NAME or https://github.com/OWNER/NAME, got {value!r}")


def repository_key(repository: str) -> str:
    """The repository's identity: case-insensitive owner/name."""
    return normalize_repository(repository).lower()


def recorded_name(repository: str) -> str:
    """The tool-version key a run records the source under: the normalized repository name."""
    return normalize_distribution_name(normalize_repository(repository).rsplit("/", 1)[1])


def parse_release_version(value: object, where: str = "release.version") -> str | None:
    """``latest`` (None), an exact version of three or more components (``==`` it), or a PEP 440 specifier set."""
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SourceError(f"{where} must be 'latest', an exact version or a PEP 440 specifier, got {value!r}")
    text = value.strip()
    if text == "latest":
        return None
    if _SPECIFIER_START.match(text):
        try:
            return str(SpecifierSet(text))
        except InvalidSpecifier as exc:
            raise SourceError(f"{where}: {text!r} is not a PEP 440 specifier set") from exc
    try:
        version = Version(text)
    except InvalidVersion as exc:
        raise SourceError(f"{where} must be 'latest', an exact version or a PEP 440 specifier, got {text!r}") from exc
    if len(version.release) < 3:
        # PEP 440 reads ==0.3 as 0.3.0: a bare two-part version would pin when "the latest 0.3" was meant.
        raise SourceError(f"{where} {text!r} is ambiguous: write ~={text}.0 (latest {text}.x, or later minors) "
                          f"or =={text}.* (latest {text}.x only), or a full version such as {text}.0")
    return f"=={text}"


def parse_release(raw: object, where: str = "release") -> ReleaseSelector:
    if not isinstance(raw, Mapping):
        raise SourceError(f"{where} must be an object with prefix, and optionally version and include_prereleases")
    unknown = set(raw) - {"prefix", "version", "include_prereleases"}
    if unknown:
        raise SourceError(f"{where} has unknown keys {sorted(unknown)}")
    if "prefix" not in raw:
        raise SourceError(f"{where}.prefix is required (the literal tag prefix, e.g. 'devrc/', or '')")
    prefix = raw["prefix"]
    if not isinstance(prefix, str) or not _PREFIX.fullmatch(prefix):
        raise SourceError(f"{where}.prefix must be a tag prefix such as 'devrc/', got {prefix!r}")
    include = raw.get("include_prereleases", True)
    if not isinstance(include, bool):
        raise SourceError(f"{where}.include_prereleases must be true or false")
    return ReleaseSelector(prefix, parse_release_version(raw.get("version"), f"{where}.version"), include)


def parse_selector(raw: object, *, where: str = "source", repository: str | None = None,
                   aliases: Mapping[str, str] | None = None) -> SourceSelector:
    """A selector from ``{repository, branch | revision | release}``. Keys a benchmark spells its own way are given
    as ``aliases`` (factory sample's ``ref`` is ``branch``); keys outside the selector are the benchmark's to check.
    ``repository`` names it when the mapping does not (a job's ``github_sources`` is keyed by repository)."""
    if not isinstance(raw, Mapping):
        raise SourceError(f"{where} must be an object")
    fields = {(aliases or {}).get(key, key): value for key, value in raw.items()}
    chosen = [kind for kind in KINDS if kind in fields]
    if len(chosen) != 1:
        raise SourceError(f"{where} takes exactly one of {', '.join(_spelled(k, aliases) for k in KINDS)}")
    named = fields.get("repository", repository)
    if named is None:
        raise SourceError(f"{where}.repository is required")
    repo = normalize_repository(named, f"{where}.repository")
    if repository is not None and "repository" in fields and repository_key(repo) != repository_key(repository):
        raise SourceError(f"{where}.repository {repo!r} does not match its key {repository!r}")
    kind = chosen[0]
    if kind == "branch":
        branch = fields["branch"]
        if not isinstance(branch, str) or not _BRANCH.fullmatch(branch) or branch.startswith("-") or ".." in branch:
            raise SourceError(f"{where}.{_spelled('branch', aliases)} must be a branch name, got {branch!r}")
        return SourceSelector(repo, branch=branch)
    if kind == "revision":
        revision = fields["revision"]
        if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
            raise SourceError(f"{where}.revision must be a full 40-hex commit, got {revision!r}")
        return SourceSelector(repo, revision=revision)
    return SourceSelector(repo, release=parse_release(fields["release"], f"{where}.release"))


def _spelled(kind: str, aliases: Mapping[str, str] | None) -> str:
    return next((alias for alias, target in (aliases or {}).items() if target == kind), kind)


def apply_overrides(selector: SourceSelector, *, source: str | None = None, release_version: str | None = None,
                    release_prefix: str | None = None, names: tuple[str, str, str] = ("--source", "--release", "--release-prefix")
                    ) -> SourceSelector:
    """A benchmark's own source options over its configured selector. ``source`` is a 40-hex commit (pinned) or a
    branch; either release option makes the source a release, filling what the configured release does not give.
    ``names`` are the benchmark's option names, for the errors."""
    source_name, version_name, prefix_name = names
    if source is not None and (release_version is not None or release_prefix is not None):
        raise SourceError(f"{source_name} cannot be combined with {version_name} or {prefix_name}")
    if source is not None:
        if _REVISION.fullmatch(source):
            return SourceSelector(selector.repository, revision=source)
        if _BRANCH.fullmatch(source) and not source.startswith("-") and ".." not in source:
            return SourceSelector(selector.repository, branch=source)
        raise SourceError(f"{source_name} takes a full commit hash or a branch name, got {source!r}")
    if release_version is None and release_prefix is None:
        return selector
    base = selector.release
    if release_prefix is None and base is None:
        raise SourceError(f"{version_name} needs {prefix_name}: the configuration selects no release prefix")
    prefix = release_prefix if release_prefix is not None else base.prefix  # type: ignore[union-attr]
    if not _PREFIX.fullmatch(prefix):
        raise SourceError(f"{prefix_name} must be a tag prefix such as 'devrc/', got {prefix!r}")
    version = parse_release_version(release_version, version_name) if release_version is not None else (base.version if base else None)
    include = base.include_prereleases if base else True
    return SourceSelector(selector.repository, release=ReleaseSelector(prefix, version, include))


# -- a job's github_sources -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class JobSource:
    """One entry of a job's ``github_sources``: the request, and its frozen resolution once the runner made one."""
    selector: SourceSelector
    resolved: ResolvedSource | None = None


def parse_github_sources(raw: object, where: str = "github_sources") -> dict[str, JobSource]:
    """``{repository: selector}`` (optionally with the runner's ``resolved``), keyed by canonical owner/name."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise SourceError(f"{where} must be a JSON object: {exc}") from exc
    if not isinstance(raw, Mapping) or not raw:
        raise SourceError(f"{where} must be a non-empty object of repository to selector")
    parsed: dict[str, JobSource] = {}
    seen: dict[str, str] = {}
    for key, value in raw.items():
        repository = normalize_repository(key, f"{where} key")
        identity = repository_key(repository)
        if identity in seen:
            raise SourceError(f"{where} names {seen[identity]!r} and {key!r}, the same repository")
        seen[identity] = str(key)
        if not isinstance(value, Mapping):
            raise SourceError(f"{where}[{key!r}] must be an object")
        request = {k: v for k, v in value.items() if k != "resolved"}
        selector = parse_selector(request, where=f"{where}[{key!r}]", repository=repository)
        resolved = _parse_resolved(selector, value["resolved"], f"{where}[{key!r}].resolved") if "resolved" in value else None
        parsed[repository] = JobSource(selector, resolved)
    return parsed


def _parse_resolved(selector: SourceSelector, raw: object, where: str) -> ResolvedSource:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("commit"), str) or not _REVISION.fullmatch(raw["commit"]):
        raise SourceError(f"{where} must carry the full 40-hex commit")
    if selector.kind == "revision" and raw["commit"] != selector.revision:
        raise SourceError(f"{where} commit differs from the pinned revision")
    tag, version = raw.get("tag"), raw.get("version")
    if selector.kind == "release" and not (isinstance(tag, str) and isinstance(version, str)):
        raise SourceError(f"{where} of a release must carry its tag and version")
    return ResolvedSource(selector.repository, selector.kind, raw["commit"],
                          tag if isinstance(tag, str) else None, version if isinstance(version, str) else None)


def canonical_github_sources_json(sources: Mapping[str, JobSource]) -> str:
    body = {}
    for repository in sorted(sources, key=repository_key):
        entry = sources[repository]
        body[repository] = {**entry.selector.to_json(), **({"resolved": entry.resolved.to_json()} if entry.resolved else {})}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def effective_source(default: SourceSelector, *, job_sources: Mapping[str, JobSource] | None = None,
                     overridden: bool = False) -> JobSource:
    """The selector (and frozen resolution, if any) a benchmark builds for ``default.repository``. A job-level
    selection wins over the benchmark's configuration; ``overridden`` says the benchmark's own source options were
    used, which a job-level selection for the same repository makes a conflict."""
    for repository, entry in (job_sources or {}).items():
        if repository_key(repository) == repository_key(default.repository):
            if overridden:
                raise SourceError(f"github_sources selects {repository} for this job; drop the benchmark's own source options")
            return entry
    return JobSource(default)


# -- release choice -------------------------------------------------------------------------------------------

def release_candidates(prefix: str, releases: Iterable[Mapping[str, Any]]) -> list[Release]:
    """Non-draft releases whose tag is ``prefix`` + a PEP 440 version; anything else (``deps``, ``isaacsim-standalone``)
    is not a candidate."""
    from packaging.version import InvalidVersion, Version

    found = []
    for release in releases:
        tag = release.get("tag_name")
        if release.get("draft") or not isinstance(tag, str) or not tag.startswith(prefix):
            continue
        try:
            version = Version(tag[len(prefix):])
        except InvalidVersion:
            continue
        found.append(Release(tag, tag[len(prefix):], bool(release.get("prerelease")) or version.is_prerelease))
    return found


def select_release(selector: ReleaseSelector, releases: Iterable[Mapping[str, Any]], *, repository: str = "") -> Release:
    """The highest-versioned candidate the constraint allows. GitHub's "Latest" flag, dates and listing order play no
    part. Prereleases count unless ``include_prereleases`` is false; an exact pin selects one regardless."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    candidates = sorted(release_candidates(selector.prefix, releases), key=lambda r: Version(r.version), reverse=True)
    specifier = SpecifierSet(selector.version or "")
    exact = selector.version is not None and selector.version.startswith("==") and "*" not in selector.version and "," not in selector.version
    for release in candidates:
        if release.prerelease and not selector.include_prereleases and not exact:
            continue
        if specifier.contains(Version(release.version), prereleases=True):
            return release
    newest = ", ".join(r.version + (" (prerelease)" if r.prerelease else "") for r in candidates[:5]) or "none"
    raise NoMatch(f"{repository or 'the repository'} has no release tagged {selector.prefix!r} + a version matching "
                  f"{selector.version or 'latest'}{'' if selector.include_prereleases else ' (prereleases excluded)'}; "
                  f"newest {selector.prefix!r} versions: {newest}")


# -- resolution -----------------------------------------------------------------------------------------------

class Transport(Protocol):
    def releases(self, repository: str) -> list[dict[str, Any]]:
        """Every release (all pages), each with at least ``tag_name``, ``draft`` and ``prerelease``."""

    def commit(self, repository: str, ref: str) -> str:
        """The full commit ``ref`` (a branch or tag) points at; NoMatch when there is no such ref."""


def resolve(selector: SourceSelector, transport: Transport) -> ResolvedSource:
    if selector.revision:
        return ResolvedSource(selector.repository, "revision", selector.revision)
    if selector.branch:
        return ResolvedSource(selector.repository, "branch", _checked_commit(transport.commit(selector.repository, selector.branch)))
    assert selector.release is not None
    release = select_release(selector.release, transport.releases(selector.repository), repository=selector.repository)
    commit = _checked_commit(transport.commit(selector.repository, release.tag))
    return ResolvedSource(selector.repository, "release", commit, release.tag, release.version)


def _checked_commit(value: object) -> str:
    if not isinstance(value, str) or not _REVISION.fullmatch(value.strip()):
        raise ResolutionError(f"GitHub answered {value!r} where a full commit was expected")
    return value.strip()


class GhCliTransport:
    """``gh api`` with the environment's GH_TOKEN (or gh's own login): how hosts and the controller ask GitHub."""

    def __init__(self, *, timeout: float = 120.0, env: Mapping[str, str] | None = None, gh: str = "gh") -> None:
        self._timeout = timeout
        self._env = dict(env) if env is not None else None
        self._gh = gh

    def _api(self, *args: str) -> str:
        try:
            done = subprocess.run([self._gh, "api", *args], capture_output=True, text=True, timeout=self._timeout,
                                  env=self._env, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ResolutionError(f"gh api {args[-1] if args else ''}: {exc}") from exc
        if done.returncode:
            message = (done.stderr or done.stdout).strip()
            if "HTTP 404" in message or "Not Found" in message:
                raise NoMatch(message)
            raise ResolutionError(f"gh api {' '.join(args)} failed (exit {done.returncode}): {message[-400:]}")
        return done.stdout

    def releases(self, repository: str) -> list[dict[str, Any]]:
        out = self._api("--paginate", f"repos/{repository}/releases?per_page=100",
                        "--jq", ".[] | {tag_name, draft, prerelease}")
        try:
            return [json.loads(line) for line in out.splitlines() if line.strip()]
        except ValueError as exc:
            raise ResolutionError(f"unreadable release listing of {repository}: {exc}") from exc

    def commit(self, repository: str, ref: str) -> str:
        from urllib.parse import quote
        return self._api(f"repos/{repository}/commits/{quote(ref, safe='')}", "--jq", ".sha").strip()

    def release_asset_json(self, repository: str, tag: str, name: str) -> dict[str, Any] | None:
        """A release's JSON asset named ``name``, or None when the release has no such asset."""
        from urllib.parse import quote
        assets = json.loads(self._api(f"repos/{repository}/releases/tags/{quote(tag, safe='')}", "--jq", "[.assets[] | {name, id}]") or "[]")
        found = next((a for a in assets if a.get("name") == name), None)
        if found is None:
            return None
        text = self._api("-H", "Accept: application/octet-stream", f"repos/{repository}/releases/assets/{found['id']}")
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ResolutionError(f"release asset {name} of {repository}@{tag} is not JSON: {exc}") from exc
        return data if isinstance(data, dict) else None


TOKEN_ENVS = ("GH_TOKEN", "GITHUB_TOKEN", "OVPERF_SOURCE_PRECHECK_TOKEN")


def token_from_env(env: Mapping[str, str] | None = None) -> str | None:
    import os
    source = env if env is not None else os.environ
    return next((source[name].strip() for name in TOKEN_ENVS if source.get(name, "").strip()), None)


class HttpTransport:
    """The REST API over urllib, for processes that may not have ``gh`` (the controller, the service)."""

    def __init__(self, token: str | None, *, base_url: str = "https://api.github.com", timeout: float = 30.0) -> None:
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def _get(self, path: str) -> tuple[Any, str | None]:
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        url = path if path.startswith("https://") else f"{self._base_url}/{path.lstrip('/')}"
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "ovperf"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            with urlopen(Request(url, headers=headers), timeout=self._timeout) as response:
                body = response.read().decode("utf-8")
                link = response.headers.get("Link") or ""
        except HTTPError as exc:
            if exc.code == 404:
                raise NoMatch(f"GitHub GET {path}: 404 Not Found") from exc
            raise ResolutionError(f"GitHub GET {path} failed with {exc.code}") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise ResolutionError(f"GitHub GET {path}: {exc}") from exc
        try:
            data = json.loads(body) if body else None
        except ValueError as exc:
            raise ResolutionError(f"GitHub GET {path} answered with something other than JSON") from exc
        found = re.search(r'<([^>]+)>;\s*rel="next"', link)
        next_url = found.group(1) if found and found.group(1).startswith(self._base_url + "/") else None
        return data, next_url

    def releases(self, repository: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        path: str | None = f"repos/{repository}/releases?per_page=100"
        while path:
            data, path = self._get(path)
            if not isinstance(data, list):
                raise ResolutionError(f"the release listing of {repository} is not a list")
            items.extend(item for item in data if isinstance(item, dict))
        return items

    def commit(self, repository: str, ref: str) -> str:
        from urllib.parse import quote
        data, _ = self._get(f"repos/{repository}/commits/{quote(ref, safe='')}")
        return data.get("sha") if isinstance(data, dict) else None  # type: ignore[return-value]


def resolve_job_sources(sources: Mapping[str, JobSource], transport: Transport) -> dict[str, JobSource]:
    """Every unresolved entry resolved once; an already frozen entry is kept as it is."""
    return {repository: entry if entry.resolved else JobSource(entry.selector, resolve(entry.selector, transport))
            for repository, entry in sources.items()}


# -- recording ------------------------------------------------------------------------------------------------

def record_requested(recorder, selector: SourceSelector) -> None:
    """The request, before resolution: a run that fails before measuring still says what it asked for. (A job-level
    request is also in the report's ``github_sources``, written by the plugin.)"""
    recorder.record_metric(f"github_source.{recorded_name(selector.repository)}.requested",
                           json.dumps({"repository": selector.repository, **selector.to_json()}, sort_keys=True),
                           description="the GitHub source selector the run asked for")


def job_sources_from_env(env: Mapping[str, str] | None = None) -> dict[str, JobSource]:
    """The job's frozen ``github_sources`` as the runner exported them for pytest (empty when the job has none)."""
    import os
    raw = (env if env is not None else os.environ).get(GITHUB_SOURCES_ENV, "").strip()
    return parse_github_sources(raw, GITHUB_SOURCES_ENV) if raw else {}


def record_github_source(recorder, resolved: ResolvedSource, *, branch: str | None = None) -> None:
    """The measured repository with its full commit and selection kind, and the tool version the service's version
    window and pre-flight compare: the release version for a release, the full commit otherwise."""
    recorder.set_measured_repo(resolved.repository, commit_sha=resolved.commit, branch=branch,
                               source=RECORDED_KIND[resolved.kind])
    recorder.record_tool_version(recorded_name(resolved.repository), resolved.tool_version)
