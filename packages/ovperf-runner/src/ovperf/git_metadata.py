# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit, urlunsplit

from ._text import clean_optional_text as _clean_optional_text
from ._retrieval import validate_retrieval_url


GIT_COMMAND_TIMEOUT_SECONDS = 10.0

# The ovperf package's own build identity. A remote worker runs the launcher's
# synced workspace WITHOUT a .git dir, so it cannot derive its own commit; the
# launcher stamps these into the worker environment instead (the remote executor does).
OVPERF_DISTRIBUTION_NAME = "ovperf-runner"
BUILD_VERSION_ENV = "OVPERF_BUILD_VERSION"
BUILD_COMMIT_ENV = "OVPERF_BUILD_COMMIT"
BUILD_DIRTY_ENV = "OVPERF_BUILD_DIRTY"


def sanitize_repository_url(value: str | None) -> str | None:
    """Strip credentials (URL userinfo) from an ``http(s)://`` repository URL.

    A git remote configured as ``https://<user>:<token>@host/repo.git`` would
    otherwise carry the token into report JSONs, remote worker command lines,
    and logs (which are packaged and uploaded). Values without a scheme —
    local paths and scp-style ``git@host:repo`` remotes — pass through
    unchanged; their userinfo is an SSH login, not a secret.
    """
    if not value or "://" not in value:
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return "<invalid repository URL>"
    if "@" not in parts.netloc:
        return value
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))


@dataclass(frozen=True)
class GitMetadata:
    repository: str | None
    commit_sha: str | None
    source: str
    branch: str | None = None
    path: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        # Sanitize at the single choke point every construction goes through —
        # resolution from a local remote, explicit --measured-repo values, and
        # metadata dicts read back from existing reports.
        object.__setattr__(self, "repository", sanitize_repository_url(self.repository))

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "repository": self.repository,
            "commit_sha": self.commit_sha,
            "source": self.source,
        }
        if self.branch:
            data["branch"] = self.branch
        if self.path:
            data["path"] = self.path
        if self.error:
            data["error"] = self.error
        return data


def resolve_measured_git_metadata(
    measured_repo: str | Path | None,
    *,
    fallback_root: Path | None = None,
    commit_sha: str | None = None,
    branch: str | None = None,
    path: str | Path | None = None,
    source: str | None = None,
) -> GitMetadata:
    explicit_commit = _clean_optional_text(commit_sha)
    explicit_source = _clean_optional_text(source)
    if explicit_commit is not None:
        explicit_path = _clean_optional_text(path)
        fallback_path = fallback_root.resolve().as_posix() if fallback_root else None
        repository = (
            _clean_optional_text(measured_repo)
            or explicit_path
            or fallback_path
        )
        return GitMetadata(
            repository=repository,
            commit_sha=explicit_commit,
            source=explicit_source or "explicit",
            branch=_clean_optional_text(branch),
            path=explicit_path,
        )
    if explicit_source is not None:
        explicit_path = _clean_optional_text(path)
        fallback_path = fallback_root.resolve().as_posix() if fallback_root else None
        repository = (
            _clean_optional_text(measured_repo)
            or explicit_path
            or fallback_path
        )
        return GitMetadata(
            repository=repository,
            commit_sha=None,
            source=explicit_source,
            branch=_clean_optional_text(branch),
            path=explicit_path,
            error="Measured commit SHA was not provided.",
        )

    if measured_repo is not None and str(measured_repo).strip():
        target = str(measured_repo).strip()
        if _is_remote_git_target(target):
            return _remote_git_metadata(target)
        return _local_git_metadata(Path(target).expanduser())

    if fallback_root is not None:
        return _local_git_metadata(fallback_root)

    return GitMetadata(
        repository=None,
        commit_sha=None,
        source="unknown",
        error="No measured git repository was configured.",
    )


def _is_remote_git_target(value: str) -> bool:
    # http:// counts as remote so that _remote_git_metadata can reject it: Git
    # lookups require HTTPS, SSH or a local path.
    return bool(
        value.lower().startswith(("git@", "ssh://", "http://", "https://"))  # NOSONAR(S5332)
        or re.match(r"^[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:", value)
    )


def _remote_git_metadata(url: str) -> GitMetadata:
    # Every http:// URL is rejected here before Git runs, loopback included.
    if url.lower().startswith(("http://", "https://")):  # NOSONAR(S5332)
        try:
            validate_retrieval_url(url, allow_loopback=False)
        except ValueError as exc:
            return GitMetadata(
                repository=url, commit_sha=None, source="remote", error=str(exc),
            )
    deadline = time.monotonic() + GIT_COMMAND_TIMEOUT_SECONDS
    # Resolve insteadOf locally so URL-specific Git config cannot override our
    # TLS/redirect settings on the rewritten destination. --get-url never connects.
    resolved = _run_git(["ls-remote", "--get-url", url], timeout=GIT_COMMAND_TIMEOUT_SECONDS)
    if resolved.returncode != 0:
        return GitMetadata(repository=url, commit_sha=None, source="remote", error=_completed_error(resolved))
    effective_url = resolved.stdout.strip()
    completed = _run_git(
        ["ls-remote", url, "HEAD"],
        timeout=max(0.001, deadline - time.monotonic()),
        remote_url=effective_url,
    )
    if completed.returncode != 0:
        return GitMetadata(
            repository=url,
            commit_sha=None,
            source="remote",
            error=_completed_error(completed),
        )

    first_line = completed.stdout.splitlines()[0] if completed.stdout.splitlines() else ""
    fields = first_line.split()
    commit_sha = fields[0] if fields else None
    return GitMetadata(repository=url, commit_sha=commit_sha, source="remote")


def _local_git_metadata(path: Path) -> GitMetadata:
    path = path.resolve()
    if not path.exists():
        return GitMetadata(
            repository=path.as_posix(),
            commit_sha=None,
            source="local",
            path=path.as_posix(),
            error="Path does not exist.",
        )

    root = _git_stdout(["-C", path.as_posix(), "rev-parse", "--show-toplevel"])
    if root is None:
        return GitMetadata(
            repository=path.as_posix(),
            commit_sha=None,
            source="local",
            path=path.as_posix(),
            error="Path is not inside a git repository.",
        )

    root_path = Path(root)
    commit_sha = _git_stdout(["-C", root_path.as_posix(), "rev-parse", "HEAD"])
    branch = _git_stdout(["-C", root_path.as_posix(), "rev-parse", "--abbrev-ref", "HEAD"])
    remote = _git_stdout(["-C", root_path.as_posix(), "remote", "get-url", "origin"])
    repository = remote or root_path.as_posix()
    error = None if commit_sha else "Could not resolve git HEAD."
    return GitMetadata(
        repository=repository,
        commit_sha=commit_sha,
        source="local",
        branch=branch if branch and branch != "HEAD" else None,
        path=root_path.as_posix(),
        error=error,
    )


def _git_stdout(args: Sequence[str]) -> str | None:
    completed = _run_git(args, timeout=GIT_COMMAND_TIMEOUT_SECONDS)
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def _run_git(
    args: Sequence[str], *, timeout: float, remote_url: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    command = ["git", *args]
    if remote_url is not None:
        # Apply after Git's insteadOf rewriting as well as to the input URL.
        # Disable redirects: libcurl redirects are not Git protocol invocations.
        env["GIT_ALLOW_PROTOCOL"] = "https:ssh"
        env.pop("GIT_SSL_NO_VERIFY", None)
        # A rewrite can add credentials to the URL; command lines are visible
        # to every local user, so the per-URL keys use it without them (a key
        # without a user name matches the URL with any user name).
        key_url = sanitize_repository_url(remote_url) or remote_url
        command = [
            "git", "-c", "http.followRedirects=false", "-c", "http.sslVerify=true",
            "-c", f"http.{key_url}.followRedirects=false",
            "-c", f"http.{key_url}.sslVerify=true", *args,
        ]
    try:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(
            command,
            returncode=1,
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}",
        )


def _completed_error(completed: subprocess.CompletedProcess[str]) -> str:
    message = (completed.stderr or completed.stdout or "git command failed").strip()
    return re.sub(r"(https?://)[^/\s]*@", r"\1<redacted>@", message, flags=re.IGNORECASE)


@dataclass(frozen=True)
class OvperfBuild:
    """Identity of the ovperf code that is actually running."""

    version: str | None
    commit_sha: str | None
    dirty: bool | None
    # "env": stamped by the launcher (a remote worker); "git": derived from a
    # local checkout; "unknown": no checkout and nothing stamped.
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "commit_sha": self.commit_sha,
            "dirty": self.dirty,
            "source": self.source,
        }


def resolve_ovperf_build() -> OvperfBuild:
    """Resolve the running ovperf build, preferring a launcher-stamped identity.

    On a remote worker the workspace has no ``.git`` (it is excluded from the
    sync), so the launcher passes its resolved version/commit via the
    ``OVPERF_BUILD_*`` environment variables. A deployment that cannot read its
    checkout as a repository can stamp ``OVPERF_BUILD_COMMIT`` alone. When
    nothing is stamped the identity comes from the source checkout the runner
    runs from, if any.
    """
    env_version = _clean_optional_text(os.environ.get(BUILD_VERSION_ENV))
    env_commit = _clean_optional_text(os.environ.get(BUILD_COMMIT_ENV))
    if env_version is not None or env_commit is not None:
        return OvperfBuild(
            # A partial stamp (commit only) should still
            # report the version of the distribution actually installed here
            # rather than degrading the whole identity to "unknown".
            version=env_version or _ovperf_version(),
            commit_sha=env_commit,
            dirty=_parse_optional_bool(os.environ.get(BUILD_DIRTY_ENV)),
            source="env",
        )
    return _local_ovperf_build()


def describe_ovperf_build(build: OvperfBuild) -> str:
    """One-line human description, e.g. ``ovperf 0.1.0 (commit abc123def456-dirty)``."""
    version = build.version or "unknown"
    commit = build.commit_sha[:12] if build.commit_sha else "unknown"
    if build.dirty:
        commit += "-dirty"
    return f"ovperf {version} (commit {commit})"


def _local_ovperf_build() -> OvperfBuild:
    version = _ovperf_version()
    root = _ovperf_repo_root()
    if root is None:
        return OvperfBuild(
            version=version, commit_sha=None, dirty=None, source="unknown"
        )
    commit_sha = _git_stdout(["-C", root, "rev-parse", "HEAD"])
    return OvperfBuild(
        version=version,
        commit_sha=commit_sha,
        dirty=_git_tree_dirty(root),
        source="git" if commit_sha else "unknown",
    )


def _ovperf_version() -> str | None:
    try:
        return metadata.version(OVPERF_DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return None


def _ovperf_repo_root() -> str | None:
    """The source checkout this module runs from, or None for an installed wheel.

    Git finds a work tree around any folder inside it, including a .venv in
    the user's own project, so the repository is accepted only when it tracks
    this very module file. Otherwise a wheel installed there would report that
    project's commit and dirty state as the ovperf build.
    """
    module = Path(__file__).resolve()
    root = _git_stdout(["-C", module.parent.as_posix(), "rev-parse", "--show-toplevel"])
    if root is None:
        return None
    tracked = _run_git(
        ["-C", root, "ls-files", "--error-unmatch", "--", module.as_posix()],
        timeout=GIT_COMMAND_TIMEOUT_SECONDS,
    )
    return root if tracked.returncode == 0 else None


def _git_tree_dirty(root: str) -> bool | None:
    completed = _run_git(
        ["-C", root, "status", "--porcelain"], timeout=GIT_COMMAND_TIMEOUT_SECONDS
    )
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


def _parse_optional_bool(value: str | None) -> bool | None:
    text = _clean_optional_text(value)
    if text is None:
        return None
    return text.lower() in {"1", "true", "yes", "on", "dirty"}
