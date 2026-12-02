# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the generated POSIX worker script locally against a stand-in uv."""

import os
import shutil
import stat
import subprocess
import sys

import pytest

from ovperf import remote

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell"
)

FAKE_UV = """#!/bin/sh
# Stand-in for uv: record argv as the process list shows it, and what `run` sees.
log={log}
printf 'argv:%s\\n' "$*" >> "$log"
case "$1" in
  auth)
    printf 'stdin:%s\\n' "$(cat)" >> "$log"
    mkdir -p "$UV_CREDENTIALS_DIR" && printf 'stored\\n' > "$UV_CREDENTIALS_DIR/credentials.toml"
    ;;
  run)
    printf 'credentials_dir:%s\\n' "${{UV_CREDENTIALS_DIR:-}}" >> "$log"
    [ -f "$UV_CREDENTIALS_DIR/credentials.toml" ] && printf 'credentials_present:yes\\n' >> "$log"
    for name in RR_TOKEN RR_INJECT RR_DOLLAR RR_QUOTE RR_PLAIN; do
      eval "value=\\${{$name-<unset>}}"
      printf 'env:%s=%s\\n' "$name" "$value" >> "$log"
    done
    ;;
esac
exit 0
"""


@pytest.fixture
def worker(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / ".ovperf" / "runs" / "run-1"
    workdir = home / ".ovperf" / "workspace-run-1-w"
    bin_dir = tmp_path / "bin"
    for folder in (home, workdir, bin_dir):
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    log = tmp_path / "uv.log"
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV.format(log=log), encoding="utf-8")
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    env = {"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
           "LANG": "C.UTF-8"}
    return {"home": home, "root": root, "workdir": workdir, "log": log, "env": env, "tmp": tmp_path}


# What an executor that logs uv in to a package index supplies: the credentials (fetched on the worker by its
# pre-auth prelude) and the login itself (first in its environment prelude). ovperf.remote names no index.
FETCHED = "export UV_AUTH_LOGIN_USERNAME=user-1 UV_AUTH_LOGIN_PASSWORD=synthetic-secret-1"
LOGIN = ("printf '%s' \"$UV_AUTH_LOGIN_PASSWORD\" | uv auth login https://packages.example.com/simple "
         '--username "$UV_AUTH_LOGIN_USERNAME" --password -')


def _run(worker, *, dotenv_payload=None, extra_env=None, **script_options):
    report_dir = str(worker["root"] / "w")
    dotenv_path = None
    if dotenv_payload is not None:
        dotenv_path = str(worker["root"] / ".w-private" / "ovperf-remote.env")
        os.makedirs(os.path.dirname(dotenv_path), mode=0o700, exist_ok=True)
        with open(dotenv_path, "w", encoding="utf-8") as stream:
            stream.write(dotenv_payload)
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="w", remote_workdir=str(worker["workdir"]),
        remote_report_dir=report_dir, remote_commands=(("uv", "run", "ovperf"),),
        remote_dotenv_path=dotenv_path, **script_options,
    )
    env = dict(worker["env"], **(extra_env or {}))
    completed = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, timeout=60)
    log = worker["log"].read_text(encoding="utf-8") if worker["log"].exists() else ""
    return completed, log, report_dir


def test_an_executors_index_login_is_stored_in_a_private_folder_removed_after_the_job(worker):
    completed, log, _ = _run(worker, remote_pre_auth_prelude=FETCHED, remote_env_prelude=LOGIN)

    assert completed.returncode == 0, completed.stderr
    private_dir = worker["root"] / ".w-private"
    lines = log.splitlines()
    # The login ran after the private folder was set, and the workload saw it.
    assert [line for line in lines if line.startswith("argv:auth login")] == [
        "argv:auth login https://packages.example.com/simple --username user-1 --password -"]
    assert "stdin:synthetic-secret-1" in lines
    assert f"credentials_dir:{private_dir / 'uv-credentials'}" in lines
    assert "credentials_present:yes" in lines
    assert not private_dir.exists()
    assert not (worker["home"] / ".local" / "share" / "uv").exists()


def test_remote_itself_logs_in_to_no_index(worker):
    script = remote._remote_run_script(
        worker_host="worker", worker_run_name="w", remote_workdir=str(worker["workdir"]),
        remote_report_dir=str(worker["root"] / "w"), remote_commands=(("uv", "run", "ovperf"),),
        remote_pre_auth_prelude=FETCHED,
    )
    completed, log, _ = _run(worker, remote_pre_auth_prelude=FETCHED)

    assert "auth login" not in script and "https://" not in script
    assert completed.returncode == 0, completed.stderr
    assert not any(line.startswith("argv:auth") for line in log.splitlines())


def test_without_login_credentials_uv_keeps_the_accounts_store(worker):
    completed, log, _ = _run(worker)

    assert completed.returncode == 0, completed.stderr
    assert "credentials_dir:" in log.splitlines()
    assert not any(line.startswith("argv:auth login") for line in log.splitlines())


def test_credentials_in_a_dotenv_without_an_executor_prelude_keep_the_accounts_store(worker):
    # Nothing logs in for a plain SSH job, so the account's own uv logins must stay visible to it.
    payload = "UV_AUTH_LOGIN_USERNAME=user-1\nUV_AUTH_LOGIN_PASSWORD=synthetic-secret-1\n"

    completed, log, _ = _run(worker, dotenv_payload=payload)

    assert completed.returncode == 0, completed.stderr
    assert "credentials_dir:" in log.splitlines()
    assert not any(line.startswith("argv:auth") for line in log.splitlines())
    assert not (worker["root"] / ".w-private").exists()


def test_private_folder_is_removed_when_the_workload_fails(worker, tmp_path):
    failing = tmp_path / "bin" / "uv"
    failing.write_text("#!/bin/sh\n[ \"$1\" = run ] && exit 3\nexit 0\n", encoding="utf-8")
    completed, _, _ = _run(worker, dotenv_payload="RR_TOKEN='x'\n")

    assert completed.returncode == 3
    assert not (worker["root"] / ".w-private").exists()


DOTENV = """# synthetic values
RR_TOKEN=plain-token
RR_INJECT=$(touch {marker})
export RR_DOLLAR=a$b
RR_QUOTE="it's `date`"
RR_PLAIN==a=b:c,d/e.f@g%h+i-j
"""


def _dotenv(worker):
    marker = worker["tmp"] / "marker"
    source = worker["tmp"] / "project.env"
    source.write_text(DOTENV.format(marker=marker), encoding="utf-8")
    return source, marker


def test_dotenv_values_reach_the_worker_as_text(worker):
    source, marker = _dotenv(worker)
    payload = remote._dotenv_payload([source])

    completed, log, _ = _run(worker, dotenv_payload=payload)

    assert completed.returncode == 0, completed.stderr
    assert not marker.exists()
    lines = log.splitlines()
    assert "env:RR_TOKEN=plain-token" in lines
    assert f"env:RR_INJECT=$(touch {marker})" in lines
    assert "env:RR_DOLLAR=a$b" in lines
    assert "env:RR_QUOTE=it's `date`" in lines
    assert "env:RR_PLAIN==a=b:c,d/e.f@g%h+i-j" in lines
    # Values without special characters stay readable in the uploaded file.
    assert "RR_TOKEN=plain-token" in payload.splitlines()


def test_dotenv_payload_matches_local_parsing_and_names_no_local_folder(worker):
    from ovperf import remote_cli

    source, _ = _dotenv(worker)
    payload = remote._dotenv_payload([source])
    worker_values = dict(remote._dotenv_items(payload))

    assert worker_values == remote_cli._dotenv_values(source)
    header = payload.splitlines()[0]
    assert header.endswith("project.env")
    assert str(source.parent) not in header


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_windows_env_file_reading_gives_the_same_values(worker):
    source, marker = _dotenv(worker)
    payload_path = worker["tmp"] / "payload.env"
    payload_path.write_text(remote._dotenv_payload([source]), encoding="utf-8")
    code = "import json, os; print(json.dumps({k: os.environ.get(k) for k in ('RR_TOKEN', 'RR_INJECT', 'RR_DOLLAR', 'RR_QUOTE', 'RR_PLAIN')}))"
    env = dict(os.environ, UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never")
    completed = subprocess.run(
        ["uv", "run", "--no-project", "--python", sys.executable, "--env-file", str(payload_path), "--",
         sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
    )

    assert completed.returncode == 0, completed.stderr
    import json

    assert json.loads(completed.stdout.strip().splitlines()[-1]) == remote_cli_values(source)
    assert not marker.exists()


def remote_cli_values(source):
    from ovperf import remote_cli

    return remote_cli._dotenv_values(source)


MULTI_LINE = """CERT="-----BEGIN CERTIFICATE-----
MIIBabc/def+
AbCd==
-----END CERTIFICATE-----"
JSON='{"a": 1,
 "b": "two"}'
NEXT=after
"""
CERT = "-----BEGIN CERTIFICATE-----\nMIIBabc/def+\nAbCd==\n-----END CERTIFICATE-----"


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_quoted_multi_line_values_keep_their_line_breaks(tmp_path):
    from ovperf import remote_cli

    source = tmp_path / "project.env"
    source.write_text(MULTI_LINE, encoding="utf-8")
    payload_path = tmp_path / "payload.env"
    payload_path.write_text(remote._dotenv_payload([source]), encoding="utf-8")

    sourced = subprocess.run(
        ["sh", "-c", 'set -a; . "$1"; set +a; printf "%s\\0%s\\0%s" "$CERT" "$JSON" "$NEXT"', "sh", str(payload_path)],
        capture_output=True, text=True, check=True, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )

    assert sourced.stdout.split("\0") == [CERT, '{"a": 1,\n "b": "two"}', "after"]
    assert "AbCd" not in dict(remote._dotenv_items(payload_path.read_text(encoding="utf-8")))
    assert remote_cli._dotenv_values(source) == {"CERT": CERT, "JSON": '{"a": 1,\n "b": "two"}', "NEXT": "after"}


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_a_line_break_in_a_file_name_stays_in_the_comment(tmp_path):
    source = tmp_path / "x\ntouch PWNED"
    source.write_text("A=1\n", encoding="utf-8")
    payload = remote._dotenv_payload([source])
    payload_path = tmp_path / "payload.env"
    payload_path.write_text(payload, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()

    subprocess.run(["sh", "-c", 'set -a; . "$1"; set +a', "sh", str(payload_path)], cwd=work, check=True,
                   env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})

    assert payload.splitlines()[0].startswith("# ")
    assert payload.splitlines()[1:] == ["A=1"]
    assert not (work / "PWNED").exists()


HASHES = """PASSWORD=abc#def
URL=https://example.com/a#frag
QUOTED="q#1" # a comment after the value
PLAIN=value # a comment
# a whole-line comment
EMPTY= # nothing but a comment
LEADING=#abc
ESCAPED=x\\ #y
SPACED=a #c
"""
# As sh reads the original file: a comment starts at a '#' after unquoted,
# unescaped whitespace.
HASH_VALUES = {"PASSWORD": "abc#def", "URL": "https://example.com/a#frag", "QUOTED": "q#1", "PLAIN": "value",
               "EMPTY": "", "LEADING": "#abc", "ESCAPED": "x #y", "SPACED": "a"}


def _sourced(payload_path, names):
    """The values sh gives NAMES after `set -a; . payload`."""
    import json

    code = "import json, os, sys; print(json.dumps({n: os.environ.get(n) for n in sys.argv[1:]}))"
    completed = subprocess.run(
        ["sh", "-c", 'set -a; . "$1"; set +a; shift; exec "$0" -I -c "$CODE" "$@"', sys.executable,
         str(payload_path), *names],
        capture_output=True, text=True, check=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CODE": code},
    )
    return json.loads(completed.stdout)


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_a_hash_inside_a_word_stays_in_the_value(tmp_path):
    from ovperf import remote_cli

    source = tmp_path / "project.env"
    source.write_text(HASHES, encoding="utf-8")
    payload_path = tmp_path / "payload.env"
    payload_path.write_text(remote._dotenv_payload([source]), encoding="utf-8")

    assert _sourced(source, list(HASH_VALUES)) == HASH_VALUES  # the rule sh applies to the original
    assert _sourced(payload_path, list(HASH_VALUES)) == HASH_VALUES
    assert remote_cli._dotenv_values(source) == HASH_VALUES


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_uv_reads_the_uploaded_hash_values_as_sh_does(tmp_path):
    source = tmp_path / "project.env"
    source.write_text(HASHES, encoding="utf-8")
    payload_path = tmp_path / "payload.env"
    payload_path.write_text(remote._dotenv_payload([source]), encoding="utf-8")
    code = "import json, os; print(json.dumps({k: os.environ.get(k) for k in %r}))" % (list(HASH_VALUES),)
    env = dict(os.environ, UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never")

    def read(path):
        completed = subprocess.run(
            ["uv", "run", "--no-project", "--python", sys.executable, "--env-file", str(path), "--",
             sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env, check=True,
        )
        import json

        return json.loads(completed.stdout.strip().splitlines()[-1])

    assert read(payload_path) == HASH_VALUES
    # uv reads the original file alike, except that it takes `LEADING=#abc` for
    # an empty value with a comment (Windows workers used to receive that).
    assert {**read(source), "LEADING": "#abc"} == HASH_VALUES
