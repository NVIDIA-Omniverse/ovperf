# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-host abort of tracked SSH commands, used when one machine's GTL task ends under a running test."""

from __future__ import annotations

import subprocess
import sys

import ovperf.remote as remote


def _sleeper(host: str) -> subprocess.Popen:
    # ``host`` is only an argument, as it is in an ssh command line.
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", host], **remote._ssh_process_group_kwargs())


def test_abort_ends_only_the_commands_to_that_host_and_refuses_later_ones():
    target, other = _sleeper("perflab1@10.0.0.5"), _sleeper("perflab1@10.0.0.6")
    try:
        remote._register_ssh_process(target)
        remote._register_ssh_process(other)

        assert remote.abort_ssh_host("perflab1@10.0.0.5") == 1

        assert target.poll() is not None and other.poll() is None
        later = _sleeper("perflab1@10.0.0.5")
        remote._register_ssh_process(later)  # a command started after the abort ends at once
        assert later.wait(timeout=10) is not None
        remote.restore_ssh_host("perflab1@10.0.0.5")
        again = _sleeper("perflab1@10.0.0.5")
        remote._register_ssh_process(again)
        assert again.poll() is None
        remote._unregister_ssh_process(again)
        remote._terminate_process_tree(again)
    finally:
        remote.restore_ssh_host("perflab1@10.0.0.5")
        for process in (target, other):
            remote._unregister_ssh_process(process)
            if process.poll() is None:
                remote._terminate_process_tree(process)


def test_abort_of_a_host_with_no_command_running_is_harmless():
    assert remote.abort_ssh_host("perflab1@10.0.0.9") == 0
    remote.restore_ssh_host("perflab1@10.0.0.9")
