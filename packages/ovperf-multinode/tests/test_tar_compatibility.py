# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe remote extraction requires the patched stdlib data filter."""

import io
import tarfile

import pytest

from ovperf.multinode.coordination import extract_tar_archive


@pytest.mark.parametrize("observed", [False, True])
def test_missing_tar_data_filter_fails_before_extraction(tmp_path, monkeypatch, observed):
    archive_path = tmp_path / "results.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        member = tarfile.TarInfo("safe.json")
        member.size = 2
        archive.addfile(member, io.BytesIO(b"{}"))
    monkeypatch.delattr(tarfile, "data_filter")
    extraction_calls = []
    monkeypatch.setattr(tarfile.TarFile, "extractall", lambda *args, **kwargs: extraction_calls.append(kwargs))
    events = []
    destination = tmp_path / "collected"
    with pytest.raises(ValueError, match=r"Python 3\.10\.12\+.*3\.11\.4\+.*backport"):
        extract_tar_archive(archive_path, destination, progress_observer=events.append if observed else None)
    assert extraction_calls == []
    assert not destination.exists()
    assert events == []
