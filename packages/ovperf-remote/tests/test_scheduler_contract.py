# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scheduler and aggregation contracts that plugins and odd paths rely on."""

import queue

import pytest

from ovperf import executors, remote


def _job():
    worker = remote.WorkerRun(host="worker", run_name="worker", transport="ssh")
    return remote.WorkerJob(worker=worker, assigned_nodeids=("t::a",), pytest_args=(), assignment_index=1)


def test_a_job_that_raises_still_reports_a_failed_result(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "_run_worker_job", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    completed = queue.Queue()
    recorded = []

    remote._run_threaded_worker_job(job=_job(), assignment_index=1, config=None, report_dir=tmp_path,
                                    run_id="run", completed=completed,
                                    record_result=lambda name, index, result: recorded.append((name, index, result)))

    name, index, result = completed.get_nowait()
    assert (name, index) == ("worker", 1)
    assert result["outcome"] == "failed"
    assert "RuntimeError: boom" in result["errors"][0]
    assert recorded == [("worker", 1, result)]


class _OddTransport:
    name = "odd-transport"
    steps = ()

    def acquire(self, config):
        return (remote.WorkerRun(host="h", run_name="h", transport="queue"),)

    def release(self, workers, *, config):
        return None

    def run_job(self, job, *, config, report_dir, run_id):
        raise AssertionError("never started")


def test_workers_with_an_unsupported_transport_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(executors, "_REGISTRY", dict(executors._REGISTRY))
    executors.register_executor(_OddTransport())
    config = remote.RemoteRunConfig(hosts=(), report_dir=tmp_path, executor_type="odd-transport")

    with pytest.raises(ValueError, match="unsupported transport 'queue'"):
        remote._run_admitted_remote_perf_tests(config, ())


@pytest.mark.parametrize(("path", "expected"), [("./a/b.png", "remotes/w/a/b.png"),
                                                (".hidden/x.json", "remotes/w/.hidden/x.json"),
                                                ("plain.txt", "remotes/w/plain.txt")])
def test_artifact_paths_keep_leading_dots(path, expected):
    test = {"artifacts": [{"path": path}]}

    remote._prefix_artifact_paths(test, prefix="remotes/w")

    assert test["artifacts"][0]["path"] == expected
