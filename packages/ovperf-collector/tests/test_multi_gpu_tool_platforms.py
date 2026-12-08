# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linux qualification tools must reject Windows before acquiring resources."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("name", ["multi_gpu_check", "multi_gpu_in_process", "multi_gpu_perf"])
def test_linux_tool_rejects_windows_before_starting_work(name, monkeypatch, capsys):
    if name == "multi_gpu_check":
        pytest.importorskip("psutil", reason="tools/multi_gpu_check.py needs psutil")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"), raising=False)
    def unexpected(*args, **kwargs):
        pytest.fail("unsupported tool started a workload or collector")
    monkeypatch.setattr(module.subprocess, "Popen", unexpected)
    import ovperf_collector
    monkeypatch.setattr(ovperf_collector, "init", unexpected)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "requires Linux" in capsys.readouterr().err
