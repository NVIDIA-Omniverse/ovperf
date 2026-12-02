# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused regressions for source-preserving Sonar corrections."""
import itertools
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

import pytest

from ovperf.hot_path_gpu import synchronization_api
from ovperf import profile_ai_contract as ai
from ovperf import profile_process as process


def test_synchronization_suffix_matching_is_bounded():
    subprocess.run(
        [sys.executable, "-c", "from ovperf.hot_path_gpu import synchronization_api; "
         "assert synchronization_api('cudaEventSynchronize' + '_ptsz' * 100000); "
         "assert not synchronization_api('cudaEventSynchronize' + '_ptsz' * 100000 + '!')"],
        check=True, timeout=3,
    )


def test_synchronization_suffix_classification_preserves_unicode_digits():
    bases = ("cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize",
             "cuEventSynchronize", "cuStreamSynchronize", "cuCtxSynchronize")
    suffixes = ("", "_ptsz", "_ptds", "_v12", "_v١٢", "_v１２", "_v", "_ptsz!", "\n")
    for base in (*bases, "unknown", "x_cudaEventSynchronize", ""):
        for first, second in itertools.product(suffixes, repeat=2):
            name = base + first + second
            expected = re.sub(r"(?:_(?:v\d+|ptsz|ptds))+$", "", name) in bases
            assert synchronization_api(name) is expected
    assert not synchronization_api(None)


@pytest.mark.parametrize("field", ["conclusion", "hypotheses", "missing_evidence"])
@pytest.mark.parametrize("length", [2000, 2001])
def test_ai_prose_limits_apply_to_live_and_saved_answers(field, length):
    request = {"ai_prompt_revision": ai.PROMPT_REVISION}
    manifest = {"source": {"sha256": "a" * 64, "capture": "trace.nsys-rep"},
                "analysis_request": request, "analysis_request_sha256": ai._hash(request)}
    answer = {"source_sha256": "a" * 64, "capture": "trace.nsys-rep",
              "request_sha256": ai._hash(request), "prompt_revision": ai.PROMPT_REVISION,
              "analysis_request": request, "state": "insufficient_evidence", "conclusion": "Unverified.",
              "citations": [], "observations": [], "hypotheses": [], "missing_evidence": ["Unavailable."],
              "evidence": []}
    text = "5 ms " + "x" * (length - 5) if length > 2000 else "x" * length
    answer[field] = text if field == "conclusion" else [text]
    if length == 2000:
        assert ai._answer(answer, answer)[field] == answer[field]
        assert ai._saved_rejection_reason(answer, manifest) is None
    else:
        with pytest.raises(ValueError, match="invalid analysis text"):
            ai._answer(answer, answer)
        assert ai._saved_rejection_reason(answer, manifest) == "saved_result_answer"


def test_numeric_claim_matching_keeps_the_bounded_reference_language():
    reference = re.compile(
        r"%|\bpercent\b|(?<![\w.])\d+(?:\.\d+)?\s*(?:%|percent\b|"
        r"(?:[fpnum]?s|seconds?|milliseconds?|samples?|bytes?|fps)\b)", re.I,
    )
    numbers = ("", "1", "12.3", "١٢", "１２.٣", ".1", "x1", "1.", "1.2.3", "1 2")
    spaces = ("", " ", "\n", "\u2003")
    units = ("!", "s", "ns", "seconds", "millisecond", "samples", "bytes", "fps", "percent", "%", "ſ", "small")
    for number, space, unit in itertools.product(numbers, spaces, units):
        text = number + space + unit
        assert ai._numeric_claim(text) is (reference.search(text) is not None)
    for text in ("1" * 1999 + "!", "1." + "1" * 1997 + "!", "1" + " " * 1998 + "!", "1 " * 999 + "1!"):
        assert len(text) == 2000
        assert ai._numeric_claim(text) is (reference.search(text) is not None)


def test_protocol_decimal_identifiers_remain_ascii_only():
    from ovperf.hot_path_collector import _metric
    from ovperf.profile_common import collector_coverage
    from ovperf.profile_compact import parse_support_id
    assert _metric("gpu.12.nvml_utilization_ratio") == ("ratio", "device", "12", "NVML")
    assert _metric("gpu.١٢.nvml_utilization_ratio") is None
    assert collector_coverage("w", 1, [{"metric_name": "gpu.12.nvml_utilization_ratio"}])["default_families"] == ["gpu"]
    assert collector_coverage("w", 1, [{"metric_name": "gpu.١٢.nvml_utilization_ratio"}])["default_families"] == []
    assert parse_support_id("support:w:sample:12", "w") == ("sample", 12)
    with pytest.raises(ValueError, match="invalid support identity depth"):
        parse_support_id("support:w:sample:1٢", "w")


def test_sqlite_cursor_close_uses_a_snapshot_of_tracked_cursors():
    from ovperf.profile_common import _ClosingSQLiteConnection

    class ReleasingCursor(sqlite3.Cursor):
        def close(self):
            self.connection._cursors.discard(self)
            super().close()

    db = sqlite3.connect(":memory:", factory=_ClosingSQLiteConnection)
    cursors = [db.cursor(factory=ReleasingCursor) for _ in range(3)]
    db.close()
    assert not db._cursors
    for cursor in cursors:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            cursor.execute("SELECT 1")


def test_device_selection_clips_each_window_before_selecting_its_top_four():
    devices = [{"id": str(index), "start_ns": str(start), "end_ns": str(end)}
               for index, (start, end) in enumerate(((0, 10), (5, 15), (10, 20), (15, 25), (20, 30)))]
    windows = [({"id": name, "start_ns": str(start), "end_ns": str(end), "ai_gpu": devices}, [])
               for name, start, end in (("left", 0, 20), ("right", 10, 30))]
    selected = {window["id"]: [record["id"] for record in window["ai_gpu"]]
                for window, _ in ai.select_windows(windows)}
    assert selected == {"left": ["2", "1", "0", "3"], "right": ["4", "3", "2", "1"]}


@pytest.mark.parametrize("field", ["hypotheses", "missing_evidence"])
@pytest.mark.parametrize("count", [20, 21])
def test_ai_prose_item_limits_apply_to_live_and_saved_answers(field, count):
    request = {"ai_prompt_revision": ai.PROMPT_REVISION}
    manifest = {"source": {"sha256": "a" * 64, "capture": "trace.nsys-rep"},
                "analysis_request": request, "analysis_request_sha256": ai._hash(request)}
    answer = {"source_sha256": "a" * 64, "capture": "trace.nsys-rep", "request_sha256": ai._hash(request),
              "prompt_revision": ai.PROMPT_REVISION, "analysis_request": request, "state": "insufficient_evidence",
              "conclusion": "Unverified.", "citations": [], "observations": [], "hypotheses": [],
              "missing_evidence": ["Unavailable."], "evidence": []}
    answer[field] = ["Unverified."] * count
    if count == 20:
        assert len(ai._answer(answer, answer)[field]) == count
        assert ai._saved_rejection_reason(answer, manifest) is None
    else:
        with pytest.raises(ValueError, match="missing uncertainty"):
            ai._answer(answer, answer)
        assert ai._saved_rejection_reason(answer, manifest) == "saved_result_answer"


class _ScandirProbe:
    def __init__(self, entries, observe):
        self.entries = entries
        self.observe = observe

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.entries.close()

    def __iter__(self):
        return self

    def __next__(self):
        return self.observe(next(self.entries))


def test_visible_accounting_stats_a_regular_file_once(tmp_path, monkeypatch):
    content = tmp_path / "content"
    content.write_bytes(b"data")
    stat_calls = []
    stat = os.stat

    def count_path_stat(path, *args, **kwargs):
        if path in (content, str(content)):
            stat_calls.append(content)
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", count_path_stat)
    assert process.temporary_bytes(tmp_path, None) == 4
    assert stat_calls == [content]


def test_temporary_accounting_continues_after_a_directory_disappears(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    vanished, live, outside = root / "vanished", root / "live", tmp_path / "outside"
    vanished.mkdir(parents=True)
    trigger = vanished / "trigger"
    trigger.write_bytes(b"removed before accounting")
    live.mkdir()
    outside.mkdir()
    content = live / "content"
    content.write_bytes(b"x" * 4096)
    os.link(content, live / "alias")
    (root / "file-link").symlink_to(content)
    (outside / "excluded").write_bytes(b"x" * 8192)
    (root / "directory-link").symlink_to(outside, target_is_directory=True)
    detached = outside / "linked"
    detached.write_bytes(b"x" * 1024)
    (root / "external-file-link").symlink_to(detached)
    (root / "dangling").symlink_to(outside / "missing")
    (root / "loop").symlink_to(root / "loop")
    scandir = os.scandir

    def remove_trigger(entry):
        trigger.unlink()
        vanished.rmdir()
        return entry

    def remove_after_discovery(path):
        entries = scandir(path)
        return _ScandirProbe(entries, remove_trigger) if Path(path) == vanished else entries

    monkeypatch.setattr(os, "scandir", remove_after_discovery)
    assert process.temporary_bytes(root, None) == 5120
    assert not vanished.exists()


def test_visible_accounting_preserves_checkpoint_exception_identity(tmp_path):
    (tmp_path / "content").write_bytes(b"x")
    error = FileNotFoundError("owner lost during visible accounting")
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error

    with pytest.raises(FileNotFoundError) as caught:
        process.temporary_bytes(tmp_path, None, check=check)
    assert caught.value is error


@pytest.mark.parametrize("error", [FileNotFoundError("removed directory"),
                                 PermissionError("denied directory"), OSError(5, "scan failed")])
def test_visible_accounting_handles_only_expected_directory_errors(tmp_path, monkeypatch, error):
    denied, live = tmp_path / "denied", tmp_path / "live"
    denied.mkdir()
    live.mkdir()
    (live / "content").write_bytes(b"x" * 4096)
    scandir = os.scandir

    def deny_scan(path):
        if Path(path) == denied:
            raise error
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny_scan)
    if isinstance(error, (FileNotFoundError, PermissionError)):
        assert process.temporary_bytes(tmp_path, None) == 4096
    else:
        with pytest.raises(OSError) as caught:
            process.temporary_bytes(tmp_path, None)
        assert caught.value is error
