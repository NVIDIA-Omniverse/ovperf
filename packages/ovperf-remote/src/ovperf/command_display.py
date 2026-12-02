# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Display-only rendering of remote command lines for run logs.

The SSH/GTL backends build very long remote shell scripts (inlined env exports,
embedded Python credential-fetch programs, heredocs) and echo them into the
run's ``stdout.log`` as ``== ovperf SSH ... command line: ... ==``. Printed
verbatim, a single echo can span ~180 lines. ``display_command`` renders a
trimmed version for humans: the command that is actually executed is never
touched, only the text that is logged.

The trimming steps, all configured in this module:

* ``OMITTED_CODE_BLOBS``: known embedded programs (matched by regex) are
  collapsed to a one-line ``<omitted: ...>`` placeholder.
* Nested shell-quote escape runs (``'"'"'"'"'...``) are flattened to ``'``.
* ``OMITTED_ENV_VARS`` / ``SECRET_ENV_VAR_PATTERN``: the value of a ``NAME=value``
  assignment for a listed variable is replaced with a placeholder. Variables
  whose name looks secret-bearing are always replaced with ``<redacted>`` (no
  length leaked), as defence in depth: today the GTL secrets are fetched on the
  worker and never appear in the command, and this keeps it that way in logs
  if someone later inlines one.

To trim another variable, add its name to ``OMITTED_ENV_VARS``. To collapse
another embedded program, add a ``(label, pattern)`` entry to
``OMITTED_CODE_BLOBS``; the pattern should be anchored on text unique to that
program and tolerate runs of quote characters around it, since the blob is
rendered through several levels of shell quoting.

Because of the omissions the logged text is not runnable; the exact argv is
still recorded in the host's ``remote-command.json`` and the run result.
"""

from __future__ import annotations

import re
import shlex
from typing import Sequence

# Env vars whose *value* is noise in a logged command line. Keep short,
# diagnostic values (machine, run name, versions, commit) visible; list here
# only long or redundant ones. Matching is on the exact variable name.
OMITTED_ENV_VARS: frozenset[str] = frozenset(
    {
        # Per-run scratch dirs: same long path as TMPDIR, repeated 3 more times.
        "TEMP",
        "TMP",
        "UV_CACHE_DIR",
    }
)

# Names that look secret-bearing are always rendered as ``<redacted>``.
SECRET_ENV_VAR_PATTERN = re.compile(
    r"(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL)",
    re.IGNORECASE,
)

# The GTL backend's credential fetch script (shell or JSON output mode).
_GTL_FETCH_SCRIPT = (
    r"import errno, json, os, shlex, socket, sys, time, urllib\.error, "
    r"urllib\.parse, urllib\.request\r?\n"
    # Match the end of either the legacy top-level fetch or the callable's CLI adapter.
    r".*?\r?\n(?:_additional = _c\(\"GetCredentialAdditionalSecureInfo\"\)"
    r"|    raise SystemExit\(_error\.exit_code\) from None)\r?\n"
    r"(?:print\([^\n]*\)\r?\n?)*"
)

# Embedded programs collapsed to a placeholder, tried in order. Each pattern is
# matched with DOTALL against the already shell-quoted command text, so allow
# for arbitrary runs of quote characters around the program body.
OMITTED_CODE_BLOBS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        # ovperf_gtl_backend._credentials_prelude: the whole
        # OVPERF_GTL_CREDS="$("$PYTHON_ENTRYPOINT" -c '<script>')" && eval ...
        # step, emitted once per GTL credential per command (~90 lines each).
        "GTL credential fetch (OVPERF_GTL_CREDS)",
        re.compile(
            r"OVPERF_GTL_CREDS=\"\$\(\"\$PYTHON_ENTRYPOINT\" -c ['\"]*"
            + _GTL_FETCH_SCRIPT
            + r"['\"]*\)\" && eval \"\$OVPERF_GTL_CREDS\"",
            re.DOTALL,
        ),
    ),
    (
        # The same fetch script embedded any other way (e.g. JSON output mode).
        "GTL credential fetch script",
        re.compile(_GTL_FETCH_SCRIPT, re.DOTALL),
    ),
    (
        # ovperf.remote._remote_directory_guard_command: the Python program that
        # checks and creates each remote folder (~70 lines, in most commands).
        "remote directory guard",
        re.compile(
            r"import os, stat, sys\r?\nfrom collections import deque\r?\nsystem_uid = .*?"
            r"for path in sys\.argv\[1:\]:\r?\n    prepare\(path\)\r?\n?",
            re.DOTALL,
        ),
    ),
    (
        # Inline base64 payloads (e.g. the Windows credential script passed to
        # [Convert]::FromBase64String). Paths never form runs this long.
        "base64 payload",
        re.compile(r"[A-Za-z0-9+/]{200,}={0,2}"),
    ),
)

# Runs of nested shell-quote escaping such as '"'"'"'"'"'"'"'"' (each extra
# level of `sh -c` doubles it). In the log these are flattened to a single ';
# the exact executed argv is kept in remote-command.json / the run result.
_QUOTE_ESCAPE_RUN = re.compile(r"[\'\"]{5,}")

_EXPORTED_NAME = re.compile(r'print\("export ([A-Za-z_]\w*)=', re.ASCII)

# A shell word as it appears after ``NAME=``: a double/single-quoted string or a
# bare run of non-separator characters. Conservative on purpose; anything it
# does not match is left as-is.
_VALUE = r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s;&|'\"()]+)"
_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9_$])([A-Za-z_][A-Za-z0-9_]*)=(" + _VALUE + r")"
)


def _collapse_blob(label: str, match: re.Match[str]) -> str:
    text = match.group(0)
    exported = _EXPORTED_NAME.findall(text)
    detail = f" -> exports {', '.join(exported)}" if exported else ""
    return f"<omitted: {label}, {len(text)} chars{detail}>"


def _trim_assignment(match: re.Match[str]) -> str:
    name, value = match.group(1), match.group(2)
    if SECRET_ENV_VAR_PATTERN.search(name):
        # Shell references such as "$UV_AUTH_LOGIN_PASSWORD" are not secrets.
        if value.strip("\"'").startswith("$"):
            return match.group(0)
        return f"{name}=<redacted>"
    if name in OMITTED_ENV_VARS:
        return f"{name}=<omitted: {len(value)} chars>"
    return match.group(0)


def _flatten_quote_run(match: re.Match[str]) -> str:
    run = match.group(0)
    # The escape idiom '"'"' always starts and ends with a single quote; any
    # double quotes outside that span belong to the surrounding script (e.g.
    # the closing quote of "$d/status"), so keep them.
    first, last = run.find("'"), run.rfind("'")
    if first < 0:
        return run
    core = run[first : last + 1]
    if '"' not in core:
        return run
    return run[:first] + "'" + run[last + 1 :]


def trim_command_text(text: str) -> str:
    """Return ``text`` (a rendered command line) with noisy parts trimmed."""
    for label, pattern in OMITTED_CODE_BLOBS:
        text = pattern.sub(lambda m, label=label: _collapse_blob(label, m), text)
    text = _QUOTE_ESCAPE_RUN.sub(_flatten_quote_run, text)
    return _ASSIGNMENT.sub(_trim_assignment, text)


def display_command(argv: Sequence[str]) -> str:
    """Render ``argv`` for a log line. Display only; never execute the result."""
    return trim_command_text(shlex.join(argv))
