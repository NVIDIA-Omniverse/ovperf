# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import shlex

from ovperf.command_display import display_command, trim_command_text

_FETCH = (
    "import errno, json, os, shlex, socket, sys, time, urllib.error, urllib.parse, urllib.request\n"
    '_b = (os.environ.get("NVM_GTLAPI_PROXY") or "").rstrip("/")\n'
    "def _wait_for_proxy():\n"
    "    return\n"
    '_secure = _c("GetCredentialSecureInfo")\n'
    '_additional = _c("GetCredentialAdditionalSecureInfo")\n'
    'print("export AWS_ACCESS_KEY_ID=" + shlex.quote(_secure))\n'
    'print("export AWS_SECRET_ACCESS_KEY=" + shlex.quote(_additional))\n'
)
_PRELUDE = (
    'OVPERF_GTL_CREDS="$("$PYTHON_ENTRYPOINT" -c '
    + shlex.quote(_FETCH)
    + ')" && eval "$OVPERF_GTL_CREDS"'
)


def _nest(script: str, levels: int) -> str:
    for _ in range(levels):
        script = "sh -c " + shlex.quote(script)
    return script


def test_argv_is_not_mutated_and_short_commands_are_unchanged() -> None:
    argv = ["ssh", "-p", "4242", "user@host", "echo hi && OVPERF_WORKER_RUN_NAME=box-1 run"]
    before = list(argv)
    assert display_command(argv) == shlex.join(argv)
    assert argv == before


def test_credential_prelude_collapses_at_any_nesting_level() -> None:
    for levels in range(4):
        remote = _nest(f"cd /w && {_PRELUDE} && uv run ovperf", levels)
        shown = display_command(["ssh", "user@host", remote])
        assert "_wait_for_proxy" not in shown
        assert "GetCredentialSecureInfo" not in shown
        assert "\n" not in shown
        assert (
            "<omitted: GTL credential fetch (OVPERF_GTL_CREDS), "
            in shown
        )
        assert "exports AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY>" in shown
        assert "uv run ovperf" in shown


def test_bare_fetch_script_collapses() -> None:
    shown = trim_command_text("python -c '" + _FETCH + "'")
    assert shown.startswith("python -c '<omitted: GTL credential fetch script, ")
    assert "import errno" not in shown


def test_exported_names_stay_ascii_only() -> None:
    shown = trim_command_text(_FETCH.replace("AWS_ACCESS_KEY_ID=", "AWS_ACCESS_KEY_IDé="))
    assert "exports AWS_SECRET_ACCESS_KEY>" in shown
    assert "exports AWS_ACCESS_KEY_ID" not in shown


def test_omitted_env_vars_keep_name_and_report_length() -> None:
    shown = trim_command_text(
        "export TMPDIR=/r/tmp TEMP=/r/tmp TMP=/r/tmp UV_CACHE_DIR=/r/uv-cache && "
        "OVPERF_WORKER_RUN_NAME=box-1 OVPERF_BUILD_VERSION=0.1.1 run"
    )
    assert shown == (
        "export TMPDIR=/r/tmp TEMP=<omitted: 6 chars> TMP=<omitted: 6 chars> "
        "UV_CACHE_DIR=<omitted: 11 chars> && "
        "OVPERF_WORKER_RUN_NAME=box-1 OVPERF_BUILD_VERSION=0.1.1 run"
    )


def test_secret_looking_values_are_redacted_without_length() -> None:
    text = (
        "AWS_SECRET_ACCESS_KEY=abc123 export UV_AUTH_LOGIN_PASSWORD='p w' "
        'GITHUB_TOKEN="tok" uv auth login --password=hunter2 '
        '--password "$UV_AUTH_LOGIN_PASSWORD" X_API_KEY="$VAR"'
    )
    shown = trim_command_text(text)
    for secret in ("abc123", "p w", "tok", "hunter2"):
        assert secret not in shown
    assert "AWS_SECRET_ACCESS_KEY=<redacted>" in shown
    assert "UV_AUTH_LOGIN_PASSWORD=<redacted>" in shown
    assert "GITHUB_TOKEN=<redacted>" in shown
    assert "--password=<redacted>" in shown
    # References to a variable are not secrets and stay readable.
    assert '--password "$UV_AUTH_LOGIN_PASSWORD"' in shown
    assert 'X_API_KEY="$VAR"' in shown


def test_secrets_are_redacted_inside_nested_quoting() -> None:
    remote = _nest("AWS_SECRET_ACCESS_KEY=abc123 run", 3)
    shown = display_command(["ssh", "host", remote])
    assert "abc123" not in shown


def test_nested_quote_escapes_are_flattened_but_real_quotes_kept() -> None:
    inner = "echo 'hello world' && f --json '{\"a\":1}'"
    nested = shlex.join(["ssh", "h", _nest(inner, 3)])
    assert "'\"'\"'\"'\"'" in nested
    shown = trim_command_text(nested)
    assert "'\"'\"'" not in shown
    assert "echo 'hello world'" in shown
    assert "--json '{\"a\":1}'" in shown
    # The double quote closing "$d/status" must survive next to an escape run.
    detached = shlex.join(
        ["ssh", "h", "setsid sh -c " + shlex.quote('echo $? > "$d/status"') + ' "$run_dir"']
    )
    assert 'echo $? > "$d/status"\' "$run_dir"' in trim_command_text(detached)


def test_remote_directory_guard_program_is_collapsed_in_logged_commands():
    from ovperf import remote

    script = remote._remote_workspace_sync_script("/repo", owned_marker=True)
    shown = display_command(["ssh", "host-a", script])

    assert "<omitted: remote directory guard" in shown
    assert "def prepare" not in shown
    # The rest of the command, including the folder the guard checks, stays visible.
    assert "' /repo && umask 022" in shown
    assert 'tar -xzf - -C "$workdir"' in shown


def test_state_file_guard_stays_visible():
    from ovperf import remote

    shown = display_command(["ssh", "host-a", remote._remote_state_file_guard_command("/tmp/state.json")])

    assert "<omitted" not in shown
    assert "unsafe remote state file" in shown
