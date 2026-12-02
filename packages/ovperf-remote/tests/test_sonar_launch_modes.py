# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import shlex
import stat
import subprocess
import sys
import tarfile
import time

import pytest

from ovperf import remote


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX worker launch modes")


@pytest.mark.parametrize("mask", [0o002, 0o027, 0o077])
def test_detached_benchmark_keeps_inline_umask_and_private_state(tmp_path, mask):
    def body(directory):
        return (
            f"umask > {shlex.quote(str(directory / 'mask'))}; "
            f": > {shlex.quote(str(directory / 'artifact'))}"
        )

    inline = tmp_path / "inline"
    inline.mkdir()
    subprocess.run(["sh", "-c", f"umask {mask:03o}; " + body(inline)], check=True)
    detached = tmp_path / "detached"
    detached.mkdir()
    report = tmp_path / "report"
    script = remote._remote_detached_launch_script(body(detached), str(report))
    subprocess.run(["sh", "-c", f"umask {mask:03o}; " + script], check=True, capture_output=True)
    state = report / remote._DETACHED_RUN_SUBDIR
    deadline = time.monotonic() + 5
    while not (state / "status").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (state / "status").read_text().strip() == "0"
    assert int((detached / "mask").read_text(), 8) == int((inline / "mask").read_text(), 8)
    assert stat.S_IMODE((detached / "artifact").stat().st_mode) == stat.S_IMODE((inline / "artifact").stat().st_mode)
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    for name in ("run.sh", "pid", "status", "log"):
        assert stat.S_IMODE((state / name).stat().st_mode) == 0o600


def test_workspace_sync_preserves_archive_modes_inside_private_root(tmp_path):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, mode in (("pyproject.toml", 0o644), ("runner.sh", 0o755)):
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
    workdir = tmp_path / "workspace"
    subprocess.run(
        ["sh", "-c", remote._remote_workspace_sync_script(str(workdir))],
        input=payload.getvalue(), check=True, capture_output=True,
    )
    assert stat.S_IMODE(workdir.stat().st_mode) == 0o700
    assert stat.S_IMODE((workdir / "pyproject.toml").stat().st_mode) == 0o644
    assert stat.S_IMODE((workdir / "runner.sh").stat().st_mode) == 0o755
