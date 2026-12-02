# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory limits include descendants created by any thread and fail closed."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from ovperf import profile_common as common


@pytest.mark.skipif(not sys.platform.startswith('linux') or not Path('/proc/thread-self/children').is_file(),reason='Linux child lists unavailable')
def test_linux_memory_monitor_includes_grandchild_created_by_worker_thread(monkeypatch):
    code="""import subprocess,sys,threading

def launch():
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
    print(child.pid,flush=True)
    child.wait()
thread=threading.Thread(target=launch)
thread.start()
thread.join()
"""
    child=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True)
    grandchild=None
    try:
        grandchild=psutil.Process(int(child.stdout.readline()))
        root=psutil.Process(os.getpid())
        expected={p.pid for p in [root,*root.children(recursive=True)]}
        assert {child.pid,grandchild.pid}<=expected
        def forbidden(*args,**kwargs):raise AssertionError('must not scan all host PIDs')
        monkeypatch.setattr(psutil.Process,'children',forbidden)
        assert {p.pid for p in common._linux_process_tree(root)}==expected
        assert common._process_tree_rss(root.pid)>=sum(p.memory_info().rss for p in [psutil.Process(child.pid),grandchild])
    finally:
        if grandchild is not None:
            try:grandchild.kill()
            except psutil.NoSuchProcess:pass
        child.terminate();child.wait(timeout=10)
        child.stdout.close()


def test_memory_monitor_retains_portable_fallback(monkeypatch):
    calls=[]
    descendant=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=256))
    root=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=512),children=lambda **kwargs:calls.append(kwargs) or [descendant])
    monkeypatch.setattr(common.sys,'platform','other')
    monkeypatch.setattr(common.psutil,'Process',lambda pid:root)
    assert common._process_tree_rss(123)==768
    assert calls==[{'recursive':True}]


@pytest.mark.skipif(not sys.platform.startswith('linux') or not Path('/proc/thread-self/children').is_file(),reason='Linux child lists unavailable')
def test_linux_memory_monitor_fails_closed_if_child_lists_cannot_be_read(monkeypatch):
    def denied(path):raise PermissionError('child lists inaccessible')
    monkeypatch.setattr(common.os,'listdir',denied)
    with pytest.raises(RuntimeError,match='cannot verify resident-memory usage'):
        common._process_tree_rss(os.getpid())


def test_missing_task_directory_on_live_process_uses_complete_fallback(monkeypatch):
    child=SimpleNamespace(pid=2)
    root=SimpleNamespace(pid=1,is_running=lambda:True,children=lambda **kwargs:[child])
    def missing(path):raise FileNotFoundError(path)
    monkeypatch.setattr(common.os,'listdir',missing)
    assert common._linux_process_tree(root)==[root,child]
