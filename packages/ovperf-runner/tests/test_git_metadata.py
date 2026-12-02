# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import ovperf.git_metadata as git_metadata
from ovperf.git_metadata import resolve_measured_git_metadata


def _clear_ovperf_build_env(monkeypatch) -> None:
    for name in (
        git_metadata.BUILD_VERSION_ENV,
        git_metadata.BUILD_COMMIT_ENV,
        git_metadata.BUILD_DIRTY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_resolve_ovperf_build_prefers_env_stamp(monkeypatch) -> None:
    monkeypatch.setenv(git_metadata.BUILD_VERSION_ENV, "1.2.3")
    monkeypatch.setenv(git_metadata.BUILD_COMMIT_ENV, "a" * 40)
    monkeypatch.setenv(git_metadata.BUILD_DIRTY_ENV, "1")
    # A worker must report the launcher's stamp, never shell out to git.
    monkeypatch.setattr(
        git_metadata,
        "_local_ovperf_build",
        lambda: pytest.fail("should not derive locally when env is stamped"),
    )

    build = git_metadata.resolve_ovperf_build()

    assert build.source == "env"
    assert build.version == "1.2.3"
    assert build.commit_sha == "a" * 40
    assert build.dirty is True
    assert (
        git_metadata.describe_ovperf_build(build)
        == "ovperf 1.2.3 (commit aaaaaaaaaaaa-dirty)"
    )


def test_resolve_ovperf_build_derives_from_git(monkeypatch) -> None:
    _clear_ovperf_build_env(monkeypatch)
    monkeypatch.setattr(git_metadata, "_ovperf_version", lambda: "0.9.9")
    monkeypatch.setattr(git_metadata, "_ovperf_repo_root", lambda: "/repo")
    monkeypatch.setattr(
        git_metadata,
        "_git_stdout",
        lambda args: "b" * 40 if "rev-parse" in args else None,
    )
    monkeypatch.setattr(git_metadata, "_git_tree_dirty", lambda root: False)

    build = git_metadata.resolve_ovperf_build()

    assert build.source == "git"
    assert build.version == "0.9.9"
    assert build.commit_sha == "b" * 40
    assert build.dirty is False
    assert git_metadata.describe_ovperf_build(build) == "ovperf 0.9.9 (commit bbbbbbbbbbbb)"


def test_resolve_ovperf_build_unknown_without_checkout(monkeypatch) -> None:
    _clear_ovperf_build_env(monkeypatch)
    monkeypatch.setattr(git_metadata, "_ovperf_version", lambda: None)
    monkeypatch.setattr(git_metadata, "_ovperf_repo_root", lambda: None)

    build = git_metadata.resolve_ovperf_build()

    assert build.source == "unknown"
    assert build.version is None
    assert build.commit_sha is None
    assert git_metadata.describe_ovperf_build(build) == "ovperf unknown (commit unknown)"


def test_resolve_remote_git_metadata_uses_ls_remote(monkeypatch) -> None:
    sha = "c" * 40
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        if "--get-url" in args:
            return subprocess.CompletedProcess(args, 0, args[-1] + "\n", "")
        return subprocess.CompletedProcess(args, 0, f"{sha}\tHEAD\n", "")

    monkeypatch.setattr(git_metadata.subprocess, "run", fake_run)

    metadata = resolve_measured_git_metadata("git@github.com:example-org/sample.git")

    assert calls[1][-3:] == ["ls-remote", "git@github.com:example-org/sample.git", "HEAD"]
    assert metadata.repository == "git@github.com:example-org/sample.git"
    assert metadata.commit_sha == sha
    assert metadata.source == "remote"
    assert metadata.as_dict()["commit_sha"] == sha


def test_resolve_explicit_git_metadata_skips_git_commands(monkeypatch, tmp_path: Path) -> None:
    def fail_run(args, **kwargs):
        raise AssertionError(f"unexpected git command: {args}")

    monkeypatch.setattr(git_metadata.subprocess, "run", fail_run)

    metadata = resolve_measured_git_metadata(
        "example-org/example-project",
        fallback_root=tmp_path,
        commit_sha="d" * 40,
        branch="feature",
        path=tmp_path / "checkout",
    )

    assert metadata.repository == "example-org/example-project"
    assert metadata.commit_sha == "d" * 40
    assert metadata.source == "explicit"
    assert metadata.branch == "feature"
    assert metadata.path == (tmp_path / "checkout").as_posix()


def test_resolve_local_git_metadata_reports_non_repo_path(tmp_path: Path) -> None:
    metadata = resolve_measured_git_metadata(tmp_path)

    assert metadata.repository == tmp_path.as_posix()
    assert metadata.commit_sha is None
    assert metadata.source == "local"
    assert metadata.error == "Path is not inside a git repository."


def test_git_metadata_strips_credentials_from_repository_url() -> None:
    metadata = git_metadata.GitMetadata(
        repository="https://user:ghp_secret@github.com/org/repo.git",
        commit_sha="0" * 40,
        source="local",
    )

    assert metadata.repository == "https://github.com/org/repo.git"
    assert metadata.as_dict()["repository"] == "https://github.com/org/repo.git"


def test_sanitize_repository_url_cases() -> None:
    sanitize = git_metadata.sanitize_repository_url

    assert sanitize(None) is None
    assert sanitize("/home/user/src/repo") == "/home/user/src/repo"
    # scp-style ssh remotes carry a login, not a secret.
    assert sanitize("git@github.com:org/repo.git") == "git@github.com:org/repo.git"
    assert sanitize("https://github.com/org/repo.git") == "https://github.com/org/repo.git"
    assert (
        sanitize("https://user:token@github.com/org/repo.git")
        == "https://github.com/org/repo.git"
    )
    assert sanitize("https://token@host:8443/x.git") == "https://host:8443/x.git"


@pytest.mark.parametrize("url", [
    "http://user:example-password@git.example/repo.git",
    "HTTP://git.example/repo.git", "http://127.0.0.1/repo.git",
])
def test_http_remote_is_rejected_before_git_without_local_path_fallback(monkeypatch, url):
    monkeypatch.setattr(git_metadata.subprocess, "run", lambda *a, **kw: pytest.fail("network call"))
    metadata = resolve_measured_git_metadata(url)
    assert metadata.source == "remote"
    assert metadata.path is None
    assert metadata.commit_sha is None
    assert "HTTPS" in metadata.error
    assert "example-password" not in str(metadata.as_dict())


def test_explicit_http_metadata_never_contacts_remote(monkeypatch):
    monkeypatch.setattr(git_metadata.subprocess, "run", lambda *a, **kw: pytest.fail("network call"))
    metadata = resolve_measured_git_metadata("http://user:secret@git.example/repo", commit_sha="a" * 40)
    assert metadata.repository == "http://git.example/repo"
    assert metadata.commit_sha == "a" * 40
    assert metadata.error is None


def test_remote_git_restricts_rewritten_protocols_and_redirects(monkeypatch):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "http:https:ssh")
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    def run(args, **kwargs):
        if "--get-url" in args:
            return subprocess.CompletedProcess(args, 0, "https://rewritten.example/repo\n", "")
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == "https:ssh"
        assert "GIT_SSL_NO_VERIFY" not in kwargs["env"]
        assert "http.followRedirects=false" in args
        assert "http.https://rewritten.example/repo.sslVerify=true" in args
        assert "http.https://rewritten.example/repo.followRedirects=false" in args
        return subprocess.CompletedProcess(args, 0, f"{'b' * 40}\tHEAD\n", "")
    monkeypatch.setattr(git_metadata.subprocess, "run", run)
    assert resolve_measured_git_metadata("https://git.example/repo").commit_sha == "b" * 40


def test_real_git_rejects_https_to_http_rewrite(monkeypatch, tmp_path):
    config = tmp_path / "gitconfig"
    config.write_text('[url "http://127.0.0.1:1/"]\n    insteadOf = https://git.example/\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    metadata = resolve_measured_git_metadata("https://git.example/repo")
    assert metadata.commit_sha is None
    assert "transport 'http' not allowed" in metadata.error


def test_malformed_url_remains_nonfatal_and_redacted():
    metadata = resolve_measured_git_metadata("https://user:secret@[invalid/repo")
    assert metadata.commit_sha is None
    assert metadata.source == "remote"
    assert "HTTPS" in metadata.error
    assert "secret" not in str(metadata.as_dict())


def test_git_error_redacts_url_userinfo():
    result = subprocess.CompletedProcess([], 1, "", "fatal: https://user:secret@git.example/repo")
    assert "secret" not in git_metadata._completed_error(result)


@pytest.mark.parametrize("trust_certificate", [True, False])
def test_real_git_tls_and_redirect_policy(monkeypatch, tmp_path, trust_certificate):
    import shutil
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("real Git TLS qualification requires openssl")
    certificate, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run([
        openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
        "-keyout", str(key), "-out", str(certificate), "-subj", "/CN=127.0.0.1",
        "-addext", "subjectAltName=IP:127.0.0.1",
    ], check=True, capture_output=True)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/must-not-follow")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    url = f"https://127.0.0.1:{server.server_port}/repo"
    # Deliberately hostile per-URL settings on an insteadOf destination.
    config = tmp_path / "gitconfig"
    config.write_text(
        f'[url "{url}"]\n    insteadOf = https://rewrite.example/repo\n'
        f'[http "{url}"]\n    sslVerify = false\n    followRedirects = true\n'
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    if trust_certificate:
        monkeypatch.setenv("GIT_SSL_CAINFO", str(certificate))
    else:
        monkeypatch.delenv("GIT_SSL_CAINFO", raising=False)
    try:
        metadata = resolve_measured_git_metadata("https://rewrite.example/repo")
        assert metadata.commit_sha is None
        if trust_certificate:
            assert requests == ["/repo/info/refs?service=git-upload-pack"]
            assert "302" in metadata.error
        else:
            assert requests == []
            assert "certificate" in metadata.error.lower()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"},
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_installed_package_inside_another_project_has_no_git_build_identity(monkeypatch, tmp_path) -> None:
    # A wheel installed in .venv inside some other Git project must not report
    # that project's commit or dirty state as the ovperf build.
    project = tmp_path / "project"
    project.mkdir()
    _git("init", "-q", cwd=project)
    (project / "README").write_text("project", encoding="utf-8")
    _git("add", "README", cwd=project)
    _git("commit", "-q", "-m", "project", cwd=project)
    (project / "dirty").write_text("dirty", encoding="utf-8")
    module = project / ".venv" / "lib" / "site-packages" / "ovperf" / "git_metadata.py"
    module.parent.mkdir(parents=True)
    module.write_text("# installed copy", encoding="utf-8")
    monkeypatch.setattr(git_metadata, "__file__", str(module))
    for name in (git_metadata.BUILD_VERSION_ENV, git_metadata.BUILD_COMMIT_ENV, git_metadata.BUILD_DIRTY_ENV):
        monkeypatch.delenv(name, raising=False)

    assert git_metadata._ovperf_repo_root() is None
    build = git_metadata.resolve_ovperf_build()
    assert build.commit_sha is None
    assert build.dirty is None
    assert build.source == "unknown"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_source_checkout_keeps_its_git_build_identity(monkeypatch, tmp_path) -> None:
    checkout = tmp_path / "checkout"
    module = checkout / "src" / "ovperf" / "git_metadata.py"
    module.parent.mkdir(parents=True)
    module.write_text("# source", encoding="utf-8")
    _git("init", "-q", cwd=checkout)
    _git("add", ".", cwd=checkout)
    _git("commit", "-q", "-m", "source", cwd=checkout)
    monkeypatch.setattr(git_metadata, "__file__", str(module))

    assert Path(git_metadata._ovperf_repo_root()).resolve() == checkout.resolve()


def test_rewritten_credentials_never_reach_git_command_lines(monkeypatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(list(command))
        if "--get-url" in command:
            return subprocess.CompletedProcess(command, 0, "https://user:synthetic-token@git.example.com/repo.git\n", "")
        return subprocess.CompletedProcess(command, 0, "0123456789abcdef\tHEAD\n", "")

    monkeypatch.setattr(git_metadata.subprocess, "run", fake_run)

    metadata = resolve_measured_git_metadata("https://git.example.com/repo.git")

    assert metadata.commit_sha == "0123456789abcdef"
    assert commands and all("synthetic-token" not in part for command in commands for part in command)
    assert "http.https://git.example.com/repo.git.sslVerify=true" in commands[-1]
