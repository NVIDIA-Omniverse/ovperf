# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workspace uploads leave key files out of untracked folders."""

import shutil
import subprocess
import tarfile

import pytest

from ovperf import remote, remote_cli

SECRETS = ("id_rsa", "id_ed25519.pub", "key.pem", "tls.key", ".ssh/config", ".aws/credentials",
           ".netrc", "conf/auth.json", "store.p12")


def _write(root, relative, text="x"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _names(archive_path):
    with tarfile.open(archive_path) as archive:
        return {name.removeprefix("./") for name in archive.getnames()}


def test_untracked_folder_upload_leaves_key_files_out(tmp_path, monkeypatch):
    monkeypatch.delenv(remote.WORKSPACE_OVERLAY_DIR_ENV, raising=False)
    root = tmp_path / "project"
    for relative in ("pyproject.toml", "src/keep.py", *SECRETS):
        _write(root, relative)
    archive_path = tmp_path / "workspace.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    names = _names(archive_path)
    assert {"pyproject.toml", "src/keep.py"} <= names
    assert not names & set(SECRETS)
    assert not any(name.startswith((".ssh", ".aws")) for name in names)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_tracked_files_are_uploaded_as_committed(tmp_path, monkeypatch):
    monkeypatch.delenv(remote.WORKSPACE_OVERLAY_DIR_ENV, raising=False)
    root = tmp_path / "repo"
    for relative in ("pyproject.toml", "certs/ca.pem", "untracked.key"):
        _write(root, relative)

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "pyproject.toml", "certs/ca.pem")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init")
    archive_path = tmp_path / "workspace.tar.gz"

    remote._create_workspace_archive(root, archive_path)

    assert _names(archive_path) == {"pyproject.toml", "certs/ca.pem"}


def test_ssh_run_without_pyproject_stops_before_any_host(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as raised:
        remote_cli._parse_args(["--executor-type", "ssh"], env={"OVPERF_SSH_HOSTS": "user@worker.example.com"})

    assert raised.value.code == 2
    assert "need its pyproject.toml" in capsys.readouterr().err
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    remote_cli._parse_args(["--executor-type", "ssh"], env={"OVPERF_SSH_HOSTS": "user@worker.example.com"})


def _git_project(root):
    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "pyproject.toml", "worker_key")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init")


IDENTITY_STYLES = {
    "-i KEY": lambda key: {"ssh_options": ("-i", key)},
    "-iKEY": lambda key: {"ssh_options": (f"-i{key}",)},
    "-o IdentityFile=KEY": lambda key: {"ssh_options": ("-o", f"IdentityFile={key}")},
    "-oidentityfile KEY": lambda key: {"ssh_options": (f"-oidentityfile {key}",)},
    "-o IDENTITYFILE KEY": lambda key: {"ssh_options": ("-o", f"IDENTITYFILE {key}")},
    "ssh -i KEY": lambda key: {"ssh_command": f"ssh -i {key}"},
}


@pytest.mark.parametrize("tracked", [False, True], ids=["untracked-folder", "git-checkout"])
@pytest.mark.parametrize("style", list(IDENTITY_STYLES))
def test_the_ssh_identity_file_is_never_uploaded(tmp_path, monkeypatch, style, tracked):
    if tracked and shutil.which("git") is None:
        pytest.skip("needs git")
    monkeypatch.delenv(remote.WORKSPACE_OVERLAY_DIR_ENV, raising=False)
    root = tmp_path / "project"
    for relative in ("pyproject.toml", "worker_key"):
        _write(root, relative)
    if tracked:
        _git_project(root)
    monkeypatch.chdir(root)
    config = remote.RemoteRunConfig(hosts=("worker",), report_dir=tmp_path,
                                    **IDENTITY_STYLES[style](str(root / "worker_key")))
    uploaded = {}

    def fake_stream(command, **kwargs):
        uploaded["names"] = _names(kwargs["archive_path"])
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(remote, "_stream_archive_over_ssh", fake_stream)
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()

    remote._sync_remote_workspace(config=config, host="worker", remote_workdir="/w", report_dir=tmp_path,
                                  metadata_dir=metadata_dir)

    assert "pyproject.toml" in uploaded["names"]
    assert "worker_key" not in uploaded["names"]


def test_identity_options_are_read_in_every_form():
    config = remote.RemoteRunConfig(
        hosts=("worker",), report_dir=remote.Path("/tmp"), ssh_command="ssh -i /k/one",
        ssh_options=("-i", "/k/two", "-i/k/three", "-o", "IdentityFile=/k/four", "-oIdentityFile /k/five",
                     "-o", "identityfile=/k/six", "-p", "22", "-o", "BatchMode=yes"),
    )

    assert [str(path) for path in remote._ssh_identity_paths(config)] == [
        "/k/one", "/k/two", "/k/three", "/k/four", "/k/five", "/k/six",
    ]


def test_api_run_without_pyproject_stops_before_any_host(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_x():\n    pass\n", encoding="utf-8")

    def contacted(*args, **kwargs):
        raise AssertionError("the run went on without a pyproject.toml")

    for name in ("_collect_pytest_nodeids", "_run_ssh_command", "_run_tracked_ssh_subprocess"):
        monkeypatch.setattr(remote, name, contacted)
    config = remote.RemoteRunConfig(hosts=("user@worker.example.com",), report_dir=tmp_path / "r",
                                    include_localhost=False)

    with pytest.raises(ValueError, match="pyproject.toml"):
        remote.run_remote_perf_tests(config, ["tests"])
