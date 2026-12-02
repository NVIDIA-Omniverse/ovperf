# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distribution boundaries and import direction for coordinated execution."""
import ast
import re
from pathlib import Path
import subprocess
import sys
import tomllib


ROOT = Path(__file__).parents[3]
SOURCE = ROOT / "packages/ovperf-multinode/src"
REMOTE = ROOT / "packages/ovperf-remote/src"
MODULES = {"coordination", "measurements", "_coordination_node"}
# Docker registry auth is shipped by the GTL backend under these import names; coordination imports it lazily.
AUTH_MODULES = {"_docker_auth", "_docker_auth_target", "_gtl_credentials"}
ALLOWED_OVPERF = ({f"ovperf.multinode.{module}" for module in MODULES} | {"ovperf.remote"}
                  | {f"ovperf.{module}" for module in AUTH_MODULES})


def _imports(path, package="ovperf.multinode"):
    """Imported module names; relative imports resolve inside ``package``."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            yield f"{package}.{node.module}" if node.level else node.module or ""
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_execution_imports_only_stdlib_and_remote_helpers():
    for path in (SOURCE / "ovperf/multinode" / f"{name}.py" for name in MODULES):
        for name in _imports(path):
            assert name.split(".")[0] in sys.stdlib_module_names or name in ALLOWED_OVPERF, (path, name)


def test_remote_never_imports_coordination():
    # One direction only: coordination -> remote. The reverse would be a cycle.
    names = {name for path in (REMOTE / "ovperf").glob("*.py") for name in _imports(path, "ovperf")}
    assert not any(name.startswith("ovperf.multinode") for name in names)


def test_deployed_node_resources_support_python_310_syntax():
    for path in (SOURCE / "ovperf/multinode/_coordination_node.py",):
        ast.parse(path.read_text(), feature_version=(3, 10))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not node.level and node.module.split(".")[0] in sys.stdlib_module_names
            elif isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names)


def test_namespace_and_existing_distribution_direction():
    metadata = tomllib.loads((SOURCE.parent / "pyproject.toml").read_text())
    assert metadata["project"]["name"] == "ovperf-multinode"
    # Measure() builds its watcher from the C sources ovperf-collector packages from 0.5.0.
    assert metadata["project"]["dependencies"] == ["ovperf-collector>=0.5.0,<0.6", "ovperf-remote"]
    assert metadata["project"]["requires-python"] == ">=3.10"
    assert not (SOURCE / "ovperf/__init__.py").exists()
    remote = tomllib.loads((REMOTE.parent / "pyproject.toml").read_text())
    assert remote["project"]["dependencies"] == ["ovperf-runner>=0.1.4.dev0", "pytest>=9.0.3,<9.1"]
    assert remote["project"]["requires-python"] == ">=3.10"
    assert not (REMOTE / "ovperf/__init__.py").exists()
    assert not (REMOTE / "ovperf/workloads").exists()
    runner = tomllib.loads((ROOT / "packages/ovperf-runner/pyproject.toml").read_text())
    assert not any(
        dependency.startswith(("ovperf-remote", "ovperf-runtime", "ovperf-workloads"))
        for dependency in runner["project"]["dependencies"]
    )
    for name in ("ovperf-runtime", "ovperf-workloads"):
        assert not (ROOT / "packages" / name / "pyproject.toml").exists()


def test_coordination_import_does_not_load_workloads_or_tests():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; import ovperf.multinode.coordination; "
         "assert not {'omni_simulation', 'ovperf_gtl_backend', 'ovperf.dashboard'} & sys.modules.keys()"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_every_child_python_the_package_starts_runs_isolated():
    """``python -c``, ``python -`` and a staged script must not import from the child's working folder (``-I``)."""
    unisolated = []
    for path in sorted((SOURCE / "ovperf/multinode").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 2:
                continue
            first, second = node.elts[0], node.elts[1]
            # A host's interpreter (``self.python``, ``agent.python``, ``host.python``) or a literal one (``python3``),
            # then its first argument; the credential helper of authenticated Docker pulls included.
            interpreter = (isinstance(first, ast.Attribute) and first.attr == "python") or (
                isinstance(first, ast.Constant) and isinstance(first.value, str) and re.fullmatch(r"python[0-9.]*", first.value))
            if interpreter and not (isinstance(second, ast.Constant) and second.value == "-I"):
                unisolated.append(f"{path.name}:{node.lineno}")
    assert unisolated == [], unisolated


def test_a_local_session_ignores_modules_planted_in_the_working_folder(tmp_path, monkeypatch):
    import pytest
    from ovperf.multinode.coordination import Host, LocalTransport, RunSession

    if not Path("/etc/machine-id").is_file() or sys.platform != "linux":
        pytest.skip("needs a Linux host with a machine identity")
    work, canary = tmp_path / "work", tmp_path / "canary"
    work.mkdir()
    canary.mkdir()
    for name in ("json", "pathlib", "psutil"):
        (work / f"{name}.py").write_text(f"open({str(canary / name)!r}, 'w').close()\n")
    monkeypatch.chdir(work)
    session = RunSession((Host("local", LocalTransport()),), tmp_path / "run")
    session.preflight()
    assert session.result.hosts["local"]["physical_identity"]
    assert list(canary.iterdir()) == []


def test_a_session_start_ignores_modules_planted_in_the_working_folder(tmp_path, monkeypatch):
    """The supervisor's launch, ovperf-remote's helper, checks its run folder with a ``python3 -c`` of its own that
    imports ``collections``. Started from ``/``, a ``collections.py`` in the caller's folder never runs. A plain
    interpreter that does not load ``collections`` at startup (a distribution's own Python may) shows the difference."""
    import os

    import pytest
    from ovperf.multinode.coordination import Host, LocalTransport, RunSession

    if not Path("/etc/machine-id").is_file() or sys.platform != "linux":
        pytest.skip("needs a Linux host with a machine identity")
    plain = Path(os.path.realpath(getattr(sys, "_base_executable", sys.executable)))
    loaded = subprocess.run([str(plain), "-c", "import sys; print('collections' in sys.modules)"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30).stdout.strip()
    if loaded != "False":
        pytest.skip("this interpreter loads collections at startup, so a planted one could not run anyway")
    bin_dir, work, canary = tmp_path / "bin", tmp_path / "work", tmp_path / "canary"
    for folder in (bin_dir, work, canary):
        folder.mkdir()
    (bin_dir / "python3").symlink_to(plain)
    # It still provides what the guard imports, so the launch would go on as if nothing had happened.
    (work / "collections.py").write_text(f"open({str(canary / 'collections')!r}, 'w').close()\nfrom _collections import deque\n")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.chdir(work)
    with RunSession((Host("local", LocalTransport()),), tmp_path / "run") as session:
        assert session.agents["local"].heartbeat_ready
    assert list(canary.iterdir()) == []


def test_an_attempts_hardware_probe_ignores_modules_planted_in_the_working_folder(tmp_path, monkeypatch):
    """``MultiNodeAttempt.preflight`` hands ovperf-remote's hardware probe a runner; the ``[python, "-"]`` it is asked to
    run still runs isolated, so a planted ``json.py`` neither runs nor costs the attempt its hardware."""
    from types import SimpleNamespace

    import pytest
    from ovperf.multinode.coordination import Deadlines, LocalTransport, PreparedHost
    from ovperf.multinode.session import MultiNodeAttempt

    if not Path("/etc/machine-id").is_file() or sys.platform != "linux":
        pytest.skip("needs a Linux host with a machine identity")
    work, canary = tmp_path / "work", tmp_path / "canary"
    work.mkdir()
    canary.mkdir()
    for name in ("json", "pathlib", "psutil"):
        (work / f"{name}.py").write_text(f"open({str(canary / name)!r}, 'w').close()\n")
    monkeypatch.chdir(work)
    # Only the probe is under test: the host needs neither Docker nor a GPU here.
    monkeypatch.setattr(PreparedHost, "docker", lambda self: {"version": "test", "nvidia_runtime": False})
    monkeypatch.setattr(PreparedHost, "devices", lambda self, required=False, refresh=False: [])
    node = SimpleNamespace(make_transport=LocalTransport, work_root="/tmp/ovperf-{uid}")  # A local Host's default.
    attempt = MultiNodeAttempt({"local": node}, {}, tmp_path / "run", deadlines=Deadlines(), measure=None)
    attempt.preflight()
    assert attempt.hardware["local"]
    assert list(canary.iterdir()) == []
