# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import copy
import contextlib
import dataclasses
import glob
import hashlib
import inspect
import io
import json
import logging
import math
import os
import posixpath
import queue
import re
import shutil
import signal
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Mapping, Sequence, TextIO

import pytest

from . import _git_metadata_helpers
from ._assignment_plugin import (
    ASSIGNMENT_FILE_ENV,
    ASSIGNMENT_FILE_NAME,
    PLUGIN_MODULE as ASSIGNMENT_PLUGIN_MODULE,
    PLUGIN_NAMES as ASSIGNMENT_PLUGIN_NAMES,
    AssignmentPlugin,
    assignment_text,
    mismatch_from_output,
    mismatch_payload,
    plugin_source,
)
from .command_display import display_command
from .executors import (
    StepName,
    emit_phase,
    get_executor,
    register_executor,
)
from .git_metadata import (
    BUILD_COMMIT_ENV,
    BUILD_DIRTY_ENV,
    BUILD_VERSION_ENV,
    GitMetadata,
    resolve_measured_git_metadata,
    resolve_ovperf_build,
)
from . import hardware as hardware_module
from .hardware import unknown_hardware_fingerprint
from .ovlib_versions import canonical_ovlib_versions_json
from .github_source import (
    NoMatch,
    ResolutionError,
    SourceError,
    canonical_github_sources_json,
    parse_github_sources,
)
from .native_ovphysx_selection import (
    NativeOvphysxSelection,
    is_native_ovphysx_request,
    parse_native_ovphysx_selection,
    resolve_native_ovphysx_selection,
    validate_native_selection_request,
)
from .plugin import (
    TEST_EVENT_PREFIX,
    TEST_EVENT_SUFFIX,
    WORKER_HOST_ENV,
    WORKER_JOB_DEADLINE_ENV,
    WORKER_RUN_NAME_ENV,
    WORKER_TRANSPORT_ENV,
    OvPerfPlugin,
)
from .handoff_checkpoint import HandoffGate, HandoffCommitted, HandoffOwnershipLost, _atomic_write_json
from .recording import safe_name
from .report import history_report_path, utc_now_iso, write_json
from .run_failures import collect_failed_tests, format_failed_test_lines

RUNTIME_CACHE_DIR_ENV = "OVPERF_SCENE_OPTIMIZER_RUNTIME_CACHE_DIR"

_REMOTE_REPORT_FILE = "ovperf-report.json"
_GTL_QUEUE_STATE_FILE = "queue-state.json"
_GTL_QUEUE_ATTEMPT_DIR = "queue-state.d"
_INVALID_GTL_ATTEMPT = "GTL reattach queue checkpoint has invalid attempt"
_WORKSPACE_ARCHIVE_FILE = "workspace.tar.gz"


# `--group perf` installs the perf-running deps the worker needs: botocore (to
# fetch s3:// scenes for render tests). Workers whose assigned_nodeids include
# an agentic suite also receive `--group agentic` (see _is_agentic_nodeid).
DEFAULT_REMOTE_OVPERF_COMMAND = "uv run --no-dev --group perf ovperf"
_DEFAULT_REMOTE_OVPERF_COMMAND_AGENTIC = "uv run --no-dev --group perf --group agentic ovperf"
# At the job deadline, `timeout` sends SIGABRT to the job's whole process group.
# ovrtx's crash reporter catches it and writes a minidump of every thread, a
# crash text file and the carb.tasking state next to the ovrtx log, which the
# harness points at the test's artifacts (_apply_ovrtx_crash_settings), so a hung
# run shows where it was stuck. Anything still running 10 s later is killed.
REMOTE_DEADLINE_TIMEOUT_ARGS = '--signal=ABRT --kill-after=10 "${ovperf_remaining}s"'
DEFAULT_REMOTE_REPORT_ROOT = "/tmp/ovperf-remote-runs"
DEFAULT_REMOTE_WORKDIR_PREFIX = "/tmp/ovperf-remote-workspace"
WINDOWS_REMOTE_TEMP_BASE_SUBDIR = "ovperf"
WINDOWS_LEGACY_REMOTE_REPORT_ROOT = "C:/ovperf-remote-runs"
# When the remote $HOME is discovered at connect (and no explicit
# OVPERF_REMOTE_WORKDIR / OVPERF_REMOTE_REPORT_ROOT override is set), per-job
# data is based under <home>/<this>/ instead of /tmp (which can be a small
# tmpfs on booked hosts).
REMOTE_HOME_BASE_SUBDIR = ".ovperf"
REMOTE_SCENE_OPTIMIZER_RUNTIME_CACHE_SUBDIR = ".cache/ovperf/scene-optimizer-runtime"

# When an SSH run ends, each worker loses the folders this run created there:
# the scratch (tmp, uv-cache) of every job, and the workspace and report folder
# of every job that passed (a failed job's are kept for diagnosis). Folders of
# other runs and other programs are never touched. OVPERF_REMOTE_TMP_CLEANUP=0
# keeps everything. OVPERF_REMOTE_TMP_CLEANUP_PREFIXES additionally sweeps the
# SSH user's own `/tmp/<prefix>*` entries, whoever created them; it is off
# unless set.
REMOTE_TMP_CLEANUP_ENV = "OVPERF_REMOTE_TMP_CLEANUP"
REMOTE_TMP_CLEANUP_PREFIXES_ENV = "OVPERF_REMOTE_TMP_CLEANUP_PREFIXES"
DEFAULT_REMOTE_TMP_CLEANUP_PREFIXES: tuple[str, ...] = ()
DEFAULT_REMOTE_NODE_VERSION = "v26.1.0"
DEFAULT_REMOTE_CODEX_VERSION = "0.158.0"
DEFAULT_REMOTE_CLAUDE_VERSION = "2.1.156"
DEFAULT_REMOTE_OPENCODE_VERSION = "latest"
DEFAULT_REMOTE_PI_VERSION = "0.84.2"
WINDOWS_REMOTE_UV_INSTALLER_URL = "https://astral.sh/uv/install.ps1"
WINDOWS_REMOTE_UV_PATH = r"%USERPROFILE%\.local\bin\uv.exe"
_AUTH_FILENAME = "auth.json"
_CLAUDE_HOME_FILENAME = ".claude.json"
DEFAULT_CODEX_AUTH_FILENAMES = (_AUTH_FILENAME, "config.toml")
DEFAULT_CLAUDE_CONFIG_FILENAMES = (".credentials.json", "settings.json")
DEFAULT_CLAUDE_HOME_FILENAMES = (_CLAUDE_HOME_FILENAME,)
DEFAULT_OPENCODE_CONFIG_FILENAMES = ("opencode.json", "opencode.jsonc", "tui.json")
DEFAULT_OPENCODE_DATA_FILENAMES = (_AUTH_FILENAME,)
DEFAULT_REMOTE_DOTENV_FILENAMES = (".env",)
# Folders beside the working folder whose .env discovery also reads. Empty:
# discovery (OVPERF_REMOTE_DOTENV_FILES=auto) reads only the working folder.
DEFAULT_REMOTE_DOTENV_SIBLINGS: tuple[str, ...] = ()
REMOTE_ORCHESTRATION_ENV_VARS = ("OVPERF_SSH_HOSTS", "OVPERF_SSH_HOSTS_FILE")
DISABLE_DOTENV_CONFIG_ENV = "OVPERF_DISABLE_DOTENV_CONFIG"
REMOTE_GPU_PREFLIGHT_POLL_INTERVAL_SECONDS = 15.0
REMOTE_GPU_PREFLIGHT_PROBE_TIMEOUT_SECONDS = 10.0
REMOTE_GPU_DIAGNOSTIC_MAX_BYTES = 32_000
REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER = "\n...[truncated by ovperf]\n"
SSH_AFFINITY_NODEID_MARKERS = ("agentic", "codex", "prompt")
SCENE_OPTIMIZATION_NODEID_MARKER = "test_scene_optimization_prompt.py::"
_AGENTIC_NODEID_MARKERS = (
    "test_scene_optimization_prompt.py",
    "test_omniperf_bootstrap_prompt.py",
    "test_agentic_model_preflight.py",
)


def _is_agentic_nodeid(nodeid: str) -> bool:
    return any(marker in nodeid for marker in _AGENTIC_NODEID_MARKERS)
DEFAULT_SSH_TIMEOUT_SECONDS = 14_400.0
DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS = 900.0
REMOTE_SSH_STARTUP_ALLOWANCE_SECONDS = 60.0
REMOTE_SSH_TRANSPORT_GUARD_SECONDS = 60.0
REMOTE_JOB_READY_PREFIX = "OVPERF_REMOTE_JOB_READY="
SSH_TIMEOUT_TERMINATION_GRACE_SECONDS = 1.0
SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS = 1.0
_CLAUDE_CONFIG_SUBDIR = ".claude"
_XDG_CONFIG_SUBDIR = ".config"
_COLLECT_STDERR_FILENAME = "collect-stderr.txt"
_PARALLEL_MARKER_ARITY_ERROR = "parallel marker expects exactly one integer value"
_POWERSHELL_LAUNCHER = """\
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
try {
    $source = [Console]::In.ReadToEnd()
    $script = [ScriptBlock]::Create($source)
    & $script
    if ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }
    exit 0
} catch {
    [Console]::Error.WriteLine(
        'OVPERF_LAUNCHER_ERROR: ' + $_.Exception.GetType().Name + ': ' +
        $_.Exception.Message
    )
    exit 1
}
"""
WORKSPACE_SYNC_UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024
WORKSPACE_SYNC_PROGRESS_INTERVAL_SECONDS = 5.0
REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES = 15 * 1024 * 1024
REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST = "_ovperf_archive_excluded_files.tsv"
REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_PREVIEW_LIMIT = 50
REMOTE_REPORT_ARTIFACT_KEEP_PATTERNS = (
    "*.json",
    "*.jsonl",
    "*.ansi",
    "*.tty",
    "*transcript*",
    "*last_message*",
    "*last-message*",
    "stdout.txt",
    "stderr.txt",
    "*_stdout.txt",
    "*_stderr.txt",
    "ovrtx_render_settings.txt",
    # A test's host topology diagram(s) (host-topology.svg, or one per peer/cell),
    # which the status page's run detail opens; any test may record one.
    "host-topology*.svg",
    "ovrtx.log",
    # ovrtx's own log and crash report, per process, under ovrtx-crash/ (see
    # REMOTE_DEADLINE_TIMEOUT_ARGS): the minidump bundle carries every thread's stack.
    "ovrtx-*.log",
    "*.dmp.zip",
    "crash_*.txt",
    "motion.usda",
    "cuda-pool.usda",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.exr",
    "*.webp",
    "*.bmp",
    "*.tif",
    "*.tiff",
    # Nsight Systems captures are the whole point of a --capture run and
    # routinely exceed the generic per-file size cap, so keep them regardless.
    "*.nsys-rep",
    # Recipes that collect thousands of small files per run (per-instance
    # trees, say) pack them into one archive each so the report
    # carries one object instead of thousands; those bundles are artifacts.
    "*.bundle.tar.gz",
)
WORKSPACE_ARCHIVE_EXCLUDED_NAMES = frozenset(
    {
        ".coverage",
        ".git",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        # Local S3 download caches (e.g. scene assets under tests/perf/scenes/_s3).
        # The remote downloads what it needs from S3 itself, so these are never
        # worth transferring.
        "_s3",
        "__pycache__",
        "isaacsim-venv",
        "node_modules",
        "ovperf-report-json-backups",
        "ovperf-results",
        "ovperf-service-results",
        "ovperf-service-results-archive",
        "perf-reports",
        "pip-cache",
        "uv-python",
    }
)
REMOTE_REPORT_ARCHIVE_EXCLUDE_PATTERNS = (
    "./.*-private",
    "./.*-private/*",
    "*/.*-private",
    "*/.*-private/*",
    "./.venv",
    "./.venv/*",
    "*/.venv",
    "*/.venv/*",
    "./isaacsim-venv",
    "./isaacsim-venv/*",
    "*/isaacsim-venv",
    "*/isaacsim-venv/*",
    "./isaacsim-py310-uv-venv",
    "./isaacsim-py310-uv-venv/*",
    "*/isaacsim-py310-uv-venv",
    "*/isaacsim-py310-uv-venv/*",
    "./node_modules",
    "./node_modules/*",
    "*/node_modules",
    "*/node_modules/*",
    "./pip-cache",
    "./pip-cache/*",
    "*/pip-cache",
    "*/pip-cache/*",
    "./tmp",
    "./tmp/*",
    "*/switchyard_codex_home/.tmp",
    "*/switchyard_codex_home/.tmp/*",
    "*/switchyard_codex_home/tmp",
    "*/switchyard_codex_home/tmp/*",
    "./uv-cache",
    "./uv-cache/*",
    "./uv-python",
    "./uv-python/*",
    "*/uv-python",
    "*/uv-python/*",
    "./runtime",
    "./runtime/*",
    "*/runtime",
    "*/runtime/*",
    "./runtimes",
    "./runtimes/*",
    "*/runtimes",
    "*/runtimes/*",
    "./xdg-cache",
    "./xdg-cache/*",
    "*/xdg-cache",
    "*/xdg-cache/*",
    "./xdg-data",
    "./xdg-data/*",
    "*/xdg-data",
    "*/xdg-data/*",
    "./tmp-xdg-cache",
    "./tmp-xdg-cache/*",
    "*/tmp-xdg-cache",
    "*/tmp-xdg-cache/*",
    "./tmp-xdg-data",
    "./tmp-xdg-data/*",
    "*/tmp-xdg-data",
    "*/tmp-xdg-data/*",
    "*/extscache",
    "*/extscache/*",
    "*/nested_outputs/python",
    "*/nested_outputs/python/*",
    "*.7z",
    "*.a",
    "*.bin",
    "*.dae",
    "*.dll",
    "*.dylib",
    "*.exe",
    "*.gif",
    "*.jpeg",
    "*.jpg",
    "*.o",
    "*.obj",
    "*.png",
    "*.py",
    "*.pyc",
    "*.pyd",
    "*.so",
    "*.so.*",
    "*.tar",
    "*.tar.gz",
    "*.tex",
    "*.tgz",
    "*.whl",
    "*.zip",
    "*.usd",
    "*.usdc",
    "*.usda",
)
_dict_to_git_metadata = _git_metadata_helpers.dict_to_git_metadata
_primary_git_metadata = _git_metadata_helpers.primary_git_metadata
_same_git_metadata = _git_metadata_helpers.same_git_metadata
_single_git_metadata = _git_metadata_helpers.single_git_metadata
_unique_git_metadata = _git_metadata_helpers.unique_git_metadata

# The preflight is two concatenated parts so the service dashboard's
# repro-script generator can embed just the uv bootstrap without the agent-CLI
# machinery, while the remote path keeps shipping the whole thing.
REMOTE_PREFLIGHT_UV_SCRIPT = r"""#!/bin/sh
set -eu

remote_workdir=${1:?remote workdir is required}
install_agent_tools=${7:-true}
local_bin="$HOME/.local/bin"

mkdir -p "$local_bin"
export PATH="$local_bin:$PATH"

download_file() {
  url=$1
  destination=$2
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$destination"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$destination" "$url"
  else
    echo "ovperf preflight: curl or wget is required to install missing tools" >&2
    exit 15
  fi
}

echo "ovperf preflight: remote workdir=$remote_workdir"
mkdir -p "$remote_workdir"
if [ ! -f "$remote_workdir/pyproject.toml" ]; then
  echo "ovperf preflight: remote workdir is missing synced ovperf project: $remote_workdir/pyproject.toml" >&2
  exit 10
fi

if ! command -v uv >/dev/null 2>&1; then
  tmp_dir=$(mktemp -d)
  trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM
  uv_install_script="$tmp_dir/uv-install.sh"
  echo "ovperf preflight: installing uv into $local_bin"
  download_file "https://astral.sh/uv/install.sh" "$uv_install_script"
  env UV_INSTALL_DIR="$local_bin" INSTALLER_NO_MODIFY_PATH=1 sh "$uv_install_script"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ovperf preflight: uv is unavailable after install" >&2
  exit 14
fi

echo "ovperf preflight: uv=$(command -v uv)"
uv --version

if [ "$install_agent_tools" != true ]; then
  echo "ovperf preflight: skipping agent CLI tool install (not required for this run)"
  exit 0
fi
"""

_REMOTE_PREFLIGHT_AGENT_TOOLS_SCRIPT = r"""
node_version=${2:-v26.1.0}
codex_version=${3:-__OVPERF_DEFAULT_CODEX_VERSION__}
claude_version=${4:-2.1.156}
opencode_version=${5:-latest}
pi_version=${6:-__OVPERF_DEFAULT_PI_VERSION__}
tools_dir=${OVPERF_REMOTE_TOOLS_DIR:-"$HOME/.local/share/ovperf/tools"}
npm_prefix="$tools_dir/npm"

mkdir -p "$tools_dir" "$npm_prefix"
export PATH="$local_bin:$npm_prefix/bin:$tools_dir/node-current/bin:$PATH"

codex_version_matches() {
  case "$1" in
    *"$codex_version"*) return 0 ;;
    *) return 1 ;;
  esac
}

claude_version_matches() {
  case "$1" in
    *"$claude_version"*) return 0 ;;
    *) return 1 ;;
  esac
}

opencode_version_matches() {
  case "$opencode_version" in
    ""|latest) return 1 ;;
  esac
  case "$1" in
    *"$opencode_version"*) return 0 ;;
    *) return 1 ;;
  esac
}

pi_version_matches() {
  case "$1" in
    *"$pi_version"*) return 0 ;;
    *) return 1 ;;
  esac
}

codex_ready=false
if command -v codex >/dev/null 2>&1; then
  echo "ovperf preflight: codex=$(command -v codex)"
  if codex_output=$(codex --version 2>&1); then
    printf '%s\n' "$codex_output"
    if codex_version_matches "$codex_output"; then
      codex_ready=true
    else
      echo "ovperf preflight: existing codex version does not match $codex_version; reinstalling" >&2
    fi
  else
    printf '%s\n' "$codex_output"
    echo "ovperf preflight: existing codex failed version check; reinstalling" >&2
  fi
fi

claude_ready=false
if command -v claude >/dev/null 2>&1; then
  echo "ovperf preflight: claude=$(command -v claude)"
  if claude_output=$(claude --version 2>&1); then
    printf '%s\n' "$claude_output"
    if claude_version_matches "$claude_output"; then
      claude_ready=true
    else
      echo "ovperf preflight: existing claude version does not match $claude_version; reinstalling" >&2
    fi
  else
    printf '%s\n' "$claude_output"
    echo "ovperf preflight: existing claude failed version check; reinstalling" >&2
  fi
fi

opencode_ready=false
if command -v opencode >/dev/null 2>&1; then
  echo "ovperf preflight: opencode=$(command -v opencode)"
  if opencode_output=$(opencode --version 2>&1); then
    printf '%s\n' "$opencode_output"
    if opencode_version_matches "$opencode_output"; then
      opencode_ready=true
    elif [ "$opencode_version" = "latest" ]; then
      echo "ovperf preflight: refreshing opencode latest install" >&2
    else
      echo "ovperf preflight: existing opencode version does not match $opencode_version; reinstalling" >&2
    fi
  else
    printf '%s\n' "$opencode_output"
    echo "ovperf preflight: existing opencode failed version check; reinstalling" >&2
  fi
fi

pi_ready=false
if command -v pi >/dev/null 2>&1; then
  echo "ovperf preflight: pi=$(command -v pi)"
  if pi_output=$(pi --version 2>&1); then
    printf '%s\n' "$pi_output"
    if pi_version_matches "$pi_output"; then
      pi_ready=true
    else
      echo "ovperf preflight: existing pi version does not match $pi_version; reinstalling" >&2
    fi
  else
    printf '%s\n' "$pi_output"
    echo "ovperf preflight: existing pi failed version check; reinstalling" >&2
  fi
fi

if [ "$codex_ready" = true ] && [ "$claude_ready" = true ] && [ "$opencode_ready" = true ] && [ "$pi_ready" = true ]; then
  exit 0
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  arch=$(uname -m)
  case "$arch" in
    x86_64) node_arch=linux-x64 ;;
    aarch64|arm64) node_arch=linux-arm64 ;;
    *)
      echo "ovperf preflight: unsupported architecture for Node install: $arch" >&2
      exit 11
      ;;
  esac
  node_dir="$tools_dir/node-$node_version-$node_arch"
  if [ ! -x "$node_dir/bin/node" ]; then
    tmp_dir=$(mktemp -d)
    trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM
    node_archive="node-$node_version-$node_arch.tar.gz"
    node_url="https://nodejs.org/dist/$node_version/$node_archive"
    echo "ovperf preflight: installing Node from $node_url"
    download_file "$node_url" "$tmp_dir/node.tar.gz"
    tar -xzf "$tmp_dir/node.tar.gz" -C "$tools_dir"
  fi
  ln -sfn "$node_dir" "$tools_dir/node-current"
  export PATH="$tools_dir/node-current/bin:$PATH"
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "ovperf preflight: npm is unavailable after Node check" >&2
  exit 12
fi

export PATH="$local_bin:$npm_prefix/bin:$PATH"

if [ "$codex_ready" != true ]; then
  echo "ovperf preflight: installing Codex CLI @openai/codex@$codex_version"
  npm install -g --prefix "$npm_prefix" "@openai/codex@$codex_version"
  if [ -x "$npm_prefix/bin/codex" ]; then
    ln -sfn "$npm_prefix/bin/codex" "$local_bin/codex"
  fi

  if ! command -v codex >/dev/null 2>&1; then
    echo "ovperf preflight: codex is unavailable after install" >&2
    exit 13
  fi

  echo "ovperf preflight: codex=$(command -v codex)"
  if ! codex_output=$(codex --version 2>&1); then
    printf '%s\n' "$codex_output"
    echo "ovperf preflight: codex failed version check after install" >&2
    exit 13
  fi
  printf '%s\n' "$codex_output"
  if ! codex_version_matches "$codex_output"; then
    echo "ovperf preflight: codex version mismatch after install; expected $codex_version" >&2
    exit 16
  fi
fi

if [ "$claude_ready" != true ]; then
  echo "ovperf preflight: installing Claude Code @anthropic-ai/claude-code@$claude_version"
  npm install -g --prefix "$npm_prefix" "@anthropic-ai/claude-code@$claude_version"
  if [ -x "$npm_prefix/bin/claude" ]; then
    ln -sfn "$npm_prefix/bin/claude" "$local_bin/claude"
  fi

  if ! command -v claude >/dev/null 2>&1; then
    echo "ovperf preflight: claude is unavailable after install" >&2
    exit 17
  fi

  echo "ovperf preflight: claude=$(command -v claude)"
  if ! claude_output=$(claude --version 2>&1); then
    printf '%s\n' "$claude_output"
    echo "ovperf preflight: claude failed version check after install" >&2
    exit 17
  fi
  printf '%s\n' "$claude_output"
  if ! claude_version_matches "$claude_output"; then
    echo "ovperf preflight: claude version mismatch after install; expected $claude_version" >&2
    exit 18
  fi
fi

if [ "$opencode_ready" != true ]; then
  echo "ovperf preflight: installing OpenCode opencode-ai@$opencode_version"
  npm install -g --prefix "$npm_prefix" "opencode-ai@$opencode_version"
  if [ -x "$npm_prefix/bin/opencode" ]; then
    ln -sfn "$npm_prefix/bin/opencode" "$local_bin/opencode"
  fi

  if ! command -v opencode >/dev/null 2>&1; then
    echo "ovperf preflight: opencode is unavailable after install" >&2
    exit 19
  fi

  echo "ovperf preflight: opencode=$(command -v opencode)"
  if ! opencode_output=$(opencode --version 2>&1); then
    printf '%s\n' "$opencode_output"
    echo "ovperf preflight: opencode failed version check after install" >&2
    exit 19
  fi
  printf '%s\n' "$opencode_output"
  if [ "$opencode_version" != "latest" ] && ! opencode_version_matches "$opencode_output"; then
    echo "ovperf preflight: opencode version mismatch after install; expected $opencode_version" >&2
    exit 20
  fi
fi

if [ "$pi_ready" != true ]; then
  echo "ovperf preflight: installing Pi @earendil-works/pi-coding-agent@$pi_version"
  npm install -g --prefix "$npm_prefix" "@earendil-works/pi-coding-agent@$pi_version"
  if [ -x "$npm_prefix/bin/pi" ]; then
    ln -sfn "$npm_prefix/bin/pi" "$local_bin/pi"
  fi

  if ! command -v pi >/dev/null 2>&1; then
    echo "ovperf preflight: pi is unavailable after install" >&2
    exit 25
  fi

  echo "ovperf preflight: pi=$(command -v pi)"
  if ! pi_output=$(pi --version 2>&1); then
    printf '%s\n' "$pi_output"
    echo "ovperf preflight: pi failed version check after install" >&2
    exit 25
  fi
  printf '%s\n' "$pi_output"
  if ! pi_version_matches "$pi_output"; then
    echo "ovperf preflight: pi version mismatch after install; expected $pi_version" >&2
    exit 26
  fi
fi
"""

REMOTE_PREFLIGHT_SCRIPT = (
    REMOTE_PREFLIGHT_UV_SCRIPT + _REMOTE_PREFLIGHT_AGENT_TOOLS_SCRIPT
).replace("__OVPERF_DEFAULT_CODEX_VERSION__", DEFAULT_REMOTE_CODEX_VERSION).replace(
    "__OVPERF_DEFAULT_PI_VERSION__", DEFAULT_REMOTE_PI_VERSION
)

REMOTE_GPU_PREFLIGHT_SCRIPT = r"""#!/bin/sh
set -eu

echo "OVPERF_GPU_PREFLIGHT_REACHABLE=1"
boot_id=""
if [ -r /proc/sys/kernel/random/boot_id ]; then
  boot_id=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || true)
fi
echo "OVPERF_GPU_PREFLIGHT_BOOT_ID=$boot_id"

echo "ovperf GPU preflight: checking nvidia-smi"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ovperf GPU preflight: nvidia-smi was not found" >&2
  exit 21
fi

nvidia_smi=$(command -v nvidia-smi)
echo "ovperf GPU preflight: nvidia-smi=$nvidia_smi"

tmp_file=$(mktemp)
trap 'rm -f "$tmp_file"' EXIT HUP INT TERM

if "$nvidia_smi" --query-gpu=index,name,driver_version --format=csv,noheader,nounits >"$tmp_file"; then
  status=0
else
  status=$?
  echo "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=$status"
  cat "$tmp_file"
  echo "ovperf GPU preflight: nvidia-smi exited with status $status" >&2
  exit 22
fi
echo "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=$status"

cat "$tmp_file"
if ! grep -q '[^[:space:]]' "$tmp_file"; then
  echo "ovperf GPU preflight: nvidia-smi returned no GPU rows" >&2
  exit 23
fi

valid_rows=$(
  awk -F, '
    {
      driver = $3
      gsub(/^[ \t]+|[ \t]+$/, "", driver)
      if (driver != "" && driver != "[Not Supported]") {
        valid += 1
      }
    }
    END { print valid + 0 }
  ' "$tmp_file"
)
if [ "$valid_rows" -lt 1 ]; then
  echo "ovperf GPU preflight: nvidia-smi returned no GPU rows with driver information" >&2
  exit 24
fi

echo "ovperf GPU preflight: detected $valid_rows GPU row(s) with driver information"
"""

REMOTE_GPU_DIAGNOSTICS_SCRIPT = r"""#!/bin/sh
set +e

diagnostics=$(mktemp)
ascii_diagnostics=$(mktemp)
trap 'rm -f "$diagnostics" "$ascii_diagnostics"' EXIT HUP INT TERM

show_source() {
  label=$1
  shift
  printf '== %s ==\n' "$label" >>"$diagnostics"
  "$@" >>"$diagnostics" 2>&1
  status=$?
  if [ "$status" -ne 0 ]; then
    printf 'unavailable (status %s)\n' "$status" >>"$diagnostics"
  fi
}

loaded_nvidia_modules() {
  command -v lsmod >/dev/null 2>&1 || return 127
  lsmod | awk '$1 ~ /^nvidia/ { found = 1; print } END { exit !found }'
}

nvidia_pci_bindings() {
  found=0
  for device in /sys/bus/pci/drivers/nvidia/*:*; do
    [ -e "$device" ] || continue
    found=1
    printf '%s -> ' "$device"
    readlink "$device" 2>/dev/null
  done
  [ "$found" -eq 1 ]
}

nvidia_kernel_messages() {
  command -v dmesg >/dev/null 2>&1 || return 127
  dmesg 2>&1 | grep -Ei 'nvidia|nvrm'
}

show_source "kernel version" uname -a
show_source "NVIDIA driver version" cat /proc/driver/nvidia/version
show_source "loaded NVIDIA modules" loaded_nvidia_modules
show_source "NVIDIA PCI driver bindings" nvidia_pci_bindings
show_source "NVIDIA kernel messages" nvidia_kernel_messages

LC_ALL=C tr -cd '\11\12\15\40-\176' <"$diagnostics" >"$ascii_diagnostics"
marker='...[truncated by ovperf]'
marker_bytes=$(printf '\n%s\n' "$marker" | wc -c)
raw_bytes=$(wc -c <"$diagnostics")
ascii_bytes=$(wc -c <"$ascii_diagnostics")
if [ "$raw_bytes" -eq "$ascii_bytes" ] && [ "$ascii_bytes" -le 32000 ]; then
  cat "$ascii_diagnostics"
else
  head -c $((32000 - marker_bytes)) "$ascii_diagnostics"
  printf '\n%s\n' "$marker"
fi
"""


@dataclass(frozen=True)
class RemoteRunConfig:
    hosts: tuple[str, ...]
    report_dir: Path
    executor_type: str = "ssh"
    # Opaque executor-specific spec forwarded verbatim to the executor; ovperf
    # core never interprets its contents (see SshExecutor/DummyExecutor ignore it).
    executor_config: Any = None
    include_localhost: bool = True
    report_file: Path | None = None
    remote_workdir: str | None = None
    remote_report_root: str = DEFAULT_REMOTE_REPORT_ROOT
    remote_ovperf_command: str = DEFAULT_REMOTE_OVPERF_COMMAND
    # Optional shell snippet run on the worker before the ovperf command, in the
    # same shell, so it can `export` extra environment (e.g. an executor fetching
    # cloud credentials on the box). A non-zero exit aborts the run.
    remote_env_prelude: str | None = None
    ssh_command: str = "ssh"
    ssh_options: tuple[str, ...] = ()
    ssh_timeout_seconds: float = DEFAULT_SSH_TIMEOUT_SECONDS
    ssh_collect_timeout_seconds: float = DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS
    codex_auth_files: tuple[Path, ...] = ()
    claude_auth_files: tuple[Path, ...] = ()
    opencode_auth_files: tuple[Path, ...] = ()
    dotenv_files: tuple[Path, ...] = ()
    gpu_enabled: bool = True
    gpu_sample_interval: float = 0.1
    measured_repo: str | None = None
    measured_commit: str | None = None
    history_dir: Path | None = None
    run_id: str | None = None
    # Nsight capture mode ("off", "nsys" or "nsys-split") propagated verbatim to
    # the worker's ovperf so the profiled run happens on the worker (where nsys
    # and the ovlibs live).
    capture: str = "off"
    capture_gpu_metrics: bool = False
    # Appended at the end to preserve the legacy positional field order (see
    # test_remote_run_config_preserves_legacy_positional_field_order). Optional
    # shell snippet run on the worker before `remote_env_prelude` (and thus
    # before the venv build), in the same shell, so an executor can `export`
    # credentials its own package-index login needs (e.g. a backend fetching
    # them on the box). With it, uv's credential store is the job's private
    # folder from the next step on, so a login the executor runs in
    # `remote_env_prelude` never touches the account's own store. ovperf.remote
    # itself logs in to no index. A non-zero exit aborts the run.
    remote_pre_auth_prelude: str | None = None
    # When set, the worker runs the ovperf phases *detached* (setsid, writing
    # pid/status/log under the remote report dir) and the orchestrator polls for
    # completion instead of holding the ssh channel open for the whole render.
    # This is what lets a `count==1` GTL render survive `ovperf service detach`
    # + restart and be reattached. Off by default: the SSH backend and any
    # resume-disabled GTL run keep the historical inline-streaming RUN.
    detached_run: bool = False
    # When set, this is a reattach to an already-running detached render: skip
    # every remote setup phase (a workspace re-sync would clobber the live
    # render; preflight/auth/dotenv are unneeded) and poll the existing render
    # to completion + collect. Implies detached_run.
    reattach: bool = False
    # Exact OV library versions selected for this run. Appended to preserve the
    # legacy positional constructor order and forwarded to every worker phase.
    ovlib_versions: dict[str, str] | None = None
    # Non-POSIX transport dispatch. Appended after all legacy fields so adding
    # it does not change positional construction. PowerShell is intentionally
    # GTL-only until direct SSH has a server-side process supervisor for
    # channel-loss cleanup.
    remote_shell: str | None = None
    # Windows-only benchmark power policy. Appended to retain every prior
    # positional field. The transport supports one explicit canonical value.
    windows_power_plan: str | None = None
    # None keeps the worker's default/environment; explicit CLI flags override it.
    capture_cpu_sampling: bool | None = None
    # GTL collects only measured-result metadata until the machine is idle.
    defer_report_artifacts: bool = False
    # GTL caps remote phases before its task lease needs report/profile time.
    remote_run_deadline_epoch_seconds: int | None = None
    handoff_gate: HandoffGate | None = dataclasses.field(default=None, repr=False, compare=False)
    handoff_run_id: str | None = None
    handoff_recovery: Mapping[str, Any] | None = dataclasses.field(default=None, repr=False, compare=False)
    handoff_poll: Callable[[], None] | None = dataclasses.field(default=None, repr=False, compare=False)
    # Keyword-only, so positional construction keeps its historical order.
    # Reboot a worker with `sudo reboot now` when its first GPU check fails on
    # the worker itself, then retry until the collect timeout; never after an
    # SSH (transport) failure. None (the default) leaves it to the executor
    # that runs the job: on when it declares `gpu_preflight_reboot_default =
    # True` (it books each worker for the run alone), off otherwise, as for
    # SSH hosts the user names. run_remote_perf_tests settles it before the
    # executor acquires; a None that reaches the transport means off.
    gpu_preflight_reboot: bool | None = dataclasses.field(default=None, kw_only=True)
    # Whether jobs may get the agent CLIs installed (when their steps include
    # PROVISION). The SSH executor turns it off for jobs of non-agentic suites.
    agent_provisioning: bool = dataclasses.field(default=True, kw_only=True)
    ovphysx_sdk_selection: NativeOvphysxSelection | None = None
    # The job's GitHub sources ({repository: JobSource}); frozen once on the controller and forwarded to every worker.
    github_sources: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class SshTarget:
    """Connection parameters for reaching a single target over SSH.

    Each target carries everything needed to build an ``ssh`` invocation, so a
    backend can hand back a target with non-default connection parameters (a
    different port, user, or identity file) without relying on a single global
    SSH configuration. The built-in SSH backend constructs targets from the run
    config, leaving ``port``/``user``/``identity_file`` unset so the produced
    command matches the historical behavior.
    """

    host: str
    ssh_command: str = "ssh"
    options: tuple[str, ...] = ()
    port: int | None = None
    user: str | None = None
    identity_file: str | None = None

    def destination(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return self.host

    def command(self, remote_script: str) -> tuple[str, ...]:
        program = tuple(shlex.split(self.ssh_command))
        if not program:
            raise ValueError("ssh command must not be empty")
        connection_options: list[str] = list(self.options)
        if self.port is not None:
            connection_options += ["-p", str(self.port)]
        if self.identity_file is not None:
            connection_options += ["-i", self.identity_file]
        destination = self.destination()
        _validate_ssh_host(destination)
        return (*program, *connection_options, destination, remote_script)


    def scp_command(
        self,
        remote_path: str,
        local_path: str,
        *,
        upload: bool,
    ) -> tuple[str, ...]:
        program = list(shlex.split(self.ssh_command))
        if not program:
            raise ValueError("ssh command must not be empty")
        _replace_ssh_program_with_scp(program)

        options: list[str] = []
        index = 0
        while index < len(self.options):
            option = self.options[index]
            if option == "-p":
                if index + 1 >= len(self.options):
                    raise ValueError("ssh -p option requires a port")
                options.extend(("-P", self.options[index + 1]))
                index += 2
                continue
            options.append(option)
            index += 1
        if self.port is not None:
            options.extend(("-P", str(self.port)))
        if self.identity_file is not None:
            options.extend(("-i", self.identity_file))

        destination = self.destination()
        _validate_ssh_host(destination)
        remote = f"{destination}:{remote_path}"
        if upload:
            return (*program, *options, local_path, remote)
        return (*program, *options, remote, local_path)


def _replace_ssh_program_with_scp(program: list[str]) -> None:
    for index in range(len(program) - 1, -1, -1):
        raw = program[index]
        basename = raw.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if basename in {"ssh", "ssh.exe"}:
            replacement = "scp.exe" if basename.endswith(".exe") else "scp"
            program[index] = raw[: len(raw) - len(basename)] + replacement
            return
    raise ValueError("ssh command must contain an ssh or ssh.exe program")


@dataclass(frozen=True)
class RemoteCommandResult:
    command: tuple[str, ...]
    returncode: int
    duration: float
    stdout: str
    stderr: str
    handshake_error: str | None = None
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None
    remote_execution_complete: bool = True


@dataclass(frozen=True)
class RemoteDotenvUploadResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None


@dataclass(frozen=True)
class RemoteAssignmentUploadResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None


@dataclass(frozen=True)
class RemoteCodexAuthUploadResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None


@dataclass(frozen=True)
class RemoteClaudeAuthUploadResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None


@dataclass(frozen=True)
class RemoteOpencodeAuthUploadResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None


@dataclass(frozen=True)
class RemoteWorkspaceSyncResult:
    command: tuple[str, ...]
    returncode: int
    archive_path: str | None
    stdout_path: str
    stderr_path: str
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None


@dataclass(frozen=True)
class RemotePreflightResult:
    command: tuple[str, ...]
    returncode: int
    script_path: str
    stdout_path: str
    stderr_path: str
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None


@dataclass(frozen=True)
class RemoteGpuPreflightResult:
    command: tuple[str, ...]
    returncode: int
    duration: float
    script_path: str
    stdout_path: str
    stderr_path: str
    failure_reason: str | None
    nvidia_smi_returncode: int | None = None
    boot_id: str | None = None
    failure_kind: str | None = None
    reachable: bool = False
    driver_diagnostics_path: str | None = None
    driver_diagnostics_truncated: bool = False


@dataclass(frozen=True)
class RemoteRebootResult:
    command: tuple[str, ...]
    returncode: int
    duration: float
    stdout_path: str
    stderr_path: str


@dataclass(frozen=True)
class RemoteHostGpuPreflightSetupResult:
    attempts: tuple[RemoteGpuPreflightResult, ...]
    reboot: RemoteRebootResult | None
    reboot_proof: str | None = None
    recovery_deadline: float | None = None
    recovery_elapsed: float = 0.0
    recovery_wait: float = 0.0
    recovery_exhausted: bool = False
    quarantine_eligible: bool = False
    last_transport_failure: str | None = None
    last_gpu_failure: str | None = None


@dataclass(frozen=True)
class RemoteHostSharedSetupResult:
    gpu_setup: RemoteHostGpuPreflightSetupResult
    preflight: RemotePreflightResult
    codex_auth_upload: RemoteCodexAuthUploadResult
    claude_auth_upload: RemoteClaudeAuthUploadResult
    opencode_auth_upload: RemoteOpencodeAuthUploadResult
    failure: str | None = None
    # The run's private folder on this host for the agent login files the user
    # named (None when none was named), and which logins it holds.
    agent_home: str | None = None
    agent_logins: tuple[str, ...] = ()


class RemoteHostSharedSetup:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.gpu_result: RemoteHostGpuPreflightSetupResult | None = None
        self.result: RemoteHostSharedSetupResult | None = None
        # Whether self.result included agent provisioning (tools and logins).
        self.provisioned = False
        # The run's agent home on this host, set before the first login file is
        # uploaded: from then on the run owns the folder and removes it when it
        # ends, however far the setup got.
        self.agent_home: str | None = None


# Success-valued stubs for the setup phases a reattach skips (the render is
# already running; re-doing them is pointless or harmful). Every stub reports
# returncode 0 / no failure, so the setup failure-return checks in
# _run_remote_host_attempt are naturally no-ops on reattach and only the real
# remote calls need guarding. Frozen dataclasses, so module-level singletons are
# safe to share.
_REATTACH_SKIPPED_GPU_SETUP = RemoteHostGpuPreflightSetupResult(
    attempts=(), reboot=None
)
_REATTACH_SKIPPED_WORKSPACE_SYNC = RemoteWorkspaceSyncResult(
    command=(), returncode=0, archive_path=None, stdout_path="", stderr_path=""
)
_REATTACH_SKIPPED_PREFLIGHT = RemotePreflightResult(
    command=(), returncode=0, script_path="", stdout_path="", stderr_path=""
)
_REATTACH_SKIPPED_CODEX = RemoteCodexAuthUploadResult(
    command=(), returncode=0, stderr_path=None
)
_REATTACH_SKIPPED_CLAUDE = RemoteClaudeAuthUploadResult(
    command=(), returncode=0, stderr_path=None
)
_REATTACH_SKIPPED_OPENCODE = RemoteOpencodeAuthUploadResult(
    command=(), returncode=0, stderr_path=None
)
_REATTACH_SKIPPED_DOTENV = RemoteDotenvUploadResult(
    command=(), returncode=0, stderr_path=None
)
_NO_ASSIGNMENT_UPLOAD = RemoteAssignmentUploadResult(
    command=(), returncode=0, stderr_path=None
)
_REATTACH_SKIPPED_HOST_SETUP = RemoteHostSharedSetupResult(
    gpu_setup=_REATTACH_SKIPPED_GPU_SETUP,
    preflight=_REATTACH_SKIPPED_PREFLIGHT,
    codex_auth_upload=_REATTACH_SKIPPED_CODEX,
    claude_auth_upload=_REATTACH_SKIPPED_CLAUDE,
    opencode_auth_upload=_REATTACH_SKIPPED_OPENCODE,
    failure=None,
)


@dataclass(frozen=True)
class WorkerRun:
    host: str
    run_name: str
    transport: str


@dataclass(frozen=True)
class CollectedPytestTest:
    nodeid: str
    parallel: int = 1


@dataclass(frozen=True)
class PytestCollectionResult:
    tests: tuple[CollectedPytestTest, ...]
    exitstatus: int
    stdout: str
    stderr: str
    # Why the controller refused a collection that pytest itself accepted.
    error: str | None = None

    @property
    def nodeids(self) -> tuple[str, ...]:
        return tuple(test.nodeid for test in self.tests)


@dataclass(frozen=True)
class WorkerJob:
    worker: WorkerRun
    assigned_nodeids: tuple[str, ...]
    pytest_args: tuple[str, ...]
    assignment_index: int
    parallel_limit: int = 1
    artifact_run_name: str | None = None
    isolate_remote_workdir: bool = False
    shared_setup: RemoteHostSharedSetup | None = None
    reattach: bool = False
    # The controller's whole collection. ``pytest_args`` are the run's own
    # arguments; the job runs ``assigned_nodeids`` out of this list.
    collected_nodeids: tuple[str, ...] = ()


class RemoteShutdownRequested(Exception):
    def __init__(self, exit_code: int) -> None:
        super().__init__("remote shutdown requested")
        self.exit_code = exit_code


class RemoteDetachRequested(Exception):
    """Raised when the service asks this child to DETACH (via SIGUSR1) rather than
    cancel — the booking is kept alive and its reconnection material persisted so
    a restarted service can reattach, instead of releasing the machine."""

    def __init__(self, exit_code: int) -> None:
        super().__init__("remote detach requested")
        self.exit_code = exit_code


_ACTIVE_SSH_PROCESSES: set[subprocess.Popen[Any]] = set()
_ACTIVE_SSH_PROCESSES_LOCK = threading.RLock()
_ABORTED_SSH_HOSTS: set[str] = set()
_REMOTE_SHUTDOWN_REQUESTED = threading.Event()
_REMOTE_DETACH_REQUESTED = threading.Event()
_REMOTE_TEARDOWN_IN_PROGRESS = threading.Event()
_REMOTE_HOST_SHARED_SETUP_CONTEXT = threading.local()
_JOB_ASSIGNMENT_CONTEXT = threading.local()


def _teardown_executor(
    executor, worker_runs, *, config: RemoteRunConfig, allow_detach: bool = True
) -> None:
    """Tear down acquired targets: DETACH (keep the booking + persist reconnection
    material) when a detach was requested and the executor supports it, else
    RELEASE (cancel/sweep). An executor with no ``detach`` (ssh/dummy — nothing to
    reattach) releases on both paths."""
    gate = getattr(config, "handoff_gate", None)
    if gate is not None:
        gate._check_owner()
        request = gate.request()
        if request is not None and request["phase"] != "aborted":
            if request["phase"] != "committed":
                raise HandoffOwnershipLost("unfinished handoff retains backend claims")
            detach = getattr(executor, "detach", None)
            if not callable(detach):
                raise HandoffOwnershipLost("backend cannot transfer its ownership")
            detach(worker_runs, config=config)
            return
    if allow_detach and _REMOTE_DETACH_REQUESTED.is_set():
        detach = getattr(executor, "detach", None)
        if callable(detach):
            detach(worker_runs, config=config)
            return
    executor.release(worker_runs, config=config)


def _validate_remote_shell(config: RemoteRunConfig) -> None:
    if config.remote_shell not in {None, "powershell"}:
        raise ValueError(
            "remote_shell must be None or 'powershell', got "
            f"{config.remote_shell!r}"
        )
    if config.remote_shell == "powershell" and config.executor_type != "gtl":
        raise ValueError(
            "remote_shell='powershell' requires executor_type='gtl'; direct "
            "Windows SSH needs a server-side process supervisor"
        )
    if config.windows_power_plan is not None and not isinstance(
        config.windows_power_plan, str
    ):
        raise ValueError("windows_power_plan must be a string or None")
    if config.windows_power_plan not in {None, "high_performance"}:
        raise ValueError(
            "windows_power_plan must be None or 'high_performance', got "
            f"{config.windows_power_plan!r}"
        )
    if (
        config.windows_power_plan is not None
        and config.remote_shell != "powershell"
    ):
        raise ValueError(
            "windows_power_plan requires remote_shell='powershell'"
        )


def _require_project_folder(config: RemoteRunConfig) -> None:
    """SSH workers receive the current folder and run it with uv, which needs its pyproject.toml."""
    if (getattr(config, "executor_type", None) == "ssh" and config.hosts and config.handoff_recovery is None
            and not (Path.cwd() / "pyproject.toml").is_file()):
        raise ValueError(
            "SSH runs copy the current folder to each worker and need its pyproject.toml; "
            f"none in {Path.cwd()}. Run from your project folder."
        )


def run_remote_perf_tests(
    config: RemoteRunConfig,
    pytest_args: Sequence[str],
) -> int:
    # Before anything is collected, uploaded or contacted.
    _require_project_folder(config)
    try:
        with _remote_signal_handlers():
            return _run_remote_perf_tests(config, pytest_args)
    except RemoteDetachRequested as exc:
        # Detached: the booking is kept alive (reconnection material persisted by
        # the teardown finally). A distinct exit code lets the parent record the
        # run as `detaching` rather than a failure.
        _terminate_active_ssh_processes()
        return exc.exit_code
    except RemoteShutdownRequested as exc:
        _terminate_active_ssh_processes()
        return exc.exit_code
    except HandoffOwnershipLost:
        _terminate_active_ssh_processes()
        return 75


def _with_executor_reboot_default(config: RemoteRunConfig, executor: Any) -> RemoteRunConfig:
    """Settle a GPU-check reboot setting the user left open, from the executor that runs the job.

    An executor whose workers may be rebooted after a failed GPU check (it
    books each for the run alone) declares ``gpu_preflight_reboot_default =
    True``; without the attribute the default is off. Callers settle this just
    before ``executor.acquire``, because an executor may run its jobs with the
    configuration it was handed there.
    """
    if getattr(config, "gpu_preflight_reboot", None) is not None:
        return config
    if not getattr(executor, "gpu_preflight_reboot_default", False):
        return config
    return dataclasses.replace(config, gpu_preflight_reboot=True)


def _assignment_plugin_switch_off(pytest_args: Sequence[str]) -> str | None:
    """The run argument that would switch off the plugin selecting each job's tests, if any.

    Read as pytest reads it: ``-p VALUE`` and ``-pVALUE``, anywhere in the arguments.
    """
    blocked = {f"no:{name}" for name in ASSIGNMENT_PLUGIN_NAMES}
    for index, argument in enumerate(pytest_args):
        if argument == "-p":
            value = pytest_args[index + 1] if index + 1 < len(pytest_args) else ""
        elif argument.startswith("-p"):
            value = argument[2:]
        else:
            continue
        if value.strip() in blocked:
            return f"-p {value.strip()}"
    return None


def _run_remote_perf_tests(
    config: RemoteRunConfig,
    pytest_args: Sequence[str],
) -> int:
    switch_off = _assignment_plugin_switch_off(pytest_args)
    if switch_off is not None:
        # Before anything is booked: every job would run the whole suite.
        print(f"ovperf: error: {switch_off} switches off the plugin that selects each job's tests; "
              "remove it from the run's arguments", file=sys.stderr)
        return 2
    config = _service_handoff_config(config)
    try:
        config = _freeze_github_sources_config(config)
    except (NoMatch, ResolutionError, SourceError, HandoffOwnershipLost) as exc:
        print(f"ovperf: error: GitHub source selection failed: {exc}", file=sys.stderr)
        try:
            _atomic_write_json(config.report_dir / "github-sources-error.json", {
                "stage": "github-sources",
                "kind": "no-match" if isinstance(exc, NoMatch) else "recovery" if isinstance(exc, HandoffOwnershipLost) else "resolution",
                "error": str(exc)})
        except OSError:
            print("ovperf: GitHub source failure evidence could not be written", file=sys.stderr)
        if isinstance(exc, HandoffOwnershipLost):
            raise
        return 2
    try:
        config = _freeze_native_config(config, pytest_args)
    except (ValueError, HandoffOwnershipLost) as exc:
        stage = "native-selection-recovery" if isinstance(exc, HandoffOwnershipLost) else "native-selection"
        print(f"ovperf: error: {stage}: {exc}", file=sys.stderr)
        try:
            _atomic_write_json(config.report_dir / "ovphysx-selection-error.json", {"stage": stage, "error": str(exc)})
        except OSError:
            print("ovperf: native selection failure evidence could not be written", file=sys.stderr)
        if isinstance(exc, HandoffOwnershipLost):
            raise
        return 2
    acquired_workers = None
    if config.handoff_recovery is not None:
        from .handoff_checkpoint import report_recovery_stage
        operation_id = config.handoff_recovery["operation_id"]
        with config.handoff_gate.recovery_activity(config.handoff_run_id, operation_id=operation_id):
            stage = "backend_acquisition"
            try:
                report_recovery_stage(stage)
                executor = get_executor(config.executor_type)
                config = _with_executor_reboot_default(config, executor)
                acquired_workers = tuple(executor.acquire(config))
                if not acquired_workers:
                    raise ValueError("backend recovered no workers")
                stage = "recovery_acknowledgment"
                report_recovery_stage(stage)
                config.handoff_gate.acknowledge_recovery(config.handoff_run_id, operation_id=operation_id)
            except Exception as exc:
                from .handoff_checkpoint import failure_category
                print(f"Handoff recovery failed: stage={stage} category={failure_category(exc)}", file=sys.stderr, flush=True)
                # A failed reclaim is never permission to release the old claims.
                raise HandoffOwnershipLost("remote recovery is incomplete") from exc
    with _handoff_activity(config):
        return _run_admitted_remote_perf_tests(config, pytest_args, acquired_workers=acquired_workers)


def _freeze_github_sources_config(config: RemoteRunConfig) -> RemoteRunConfig:
    """The job's GitHub sources resolved once, before any worker phase; a GTL reattach restores the frozen commits
    from its checkpoint instead of resolving again (a release published meanwhile must not change the run)."""
    if not config.github_sources:
        return config
    if _gtl_queue_reattach_requested(config):
        try:
            path = _gtl_queue_state_path(config)
            saved = _load_gtl_queue_state(path).get("github_sources") if path is not None else None
            if saved is None:
                raise ValueError("reattachment checkpoint has no frozen GitHub sources")
            restored = parse_github_sources(saved, "checkpoint github_sources")
        except (OSError, ValueError) as exc:
            raise HandoffOwnershipLost(str(exc)) from exc
        if {k: v.selector for k, v in restored.items()} != {k: v.selector for k, v in config.github_sources.items()}:
            raise HandoffOwnershipLost("reattachment GitHub sources differ from the checkpoint")
        return dataclasses.replace(config, github_sources=restored)
    from .runner import freeze_github_sources
    return dataclasses.replace(config, github_sources=freeze_github_sources(config.github_sources))


def _github_sources_payload(sources: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return json.loads(canonical_github_sources_json(sources)) if sources else None


def _freeze_native_config(config: RemoteRunConfig, pytest_args: Sequence[str] = ()) -> RemoteRunConfig:
    selection = config.ovphysx_sdk_selection
    if selection is None and not is_native_ovphysx_request(config.ovlib_versions, pytest_args):
        return config
    if _gtl_queue_reattach_requested(config):
        try:
            path = _gtl_queue_state_path(config)
            if path is None:
                raise ValueError("native reattachment requires a frozen selection checkpoint")
            saved = _load_gtl_queue_state(path).get("ovphysx_sdk_selection")
            if saved is None:
                raise ValueError("native reattachment checkpoint has no frozen SDK selection; drain pre-upgrade native runs before adoption")
            restored = parse_native_ovphysx_selection(json.dumps(saved))
            if selection is not None and selection != restored:
                raise ValueError("native reattachment selection differs from checkpoint")
            validate_native_selection_request(restored, config.ovlib_versions)
            selection = restored
        except ValueError as exc:
            raise HandoffOwnershipLost(str(exc)) from exc
    elif selection is None:
        selection = resolve_native_ovphysx_selection(config.ovlib_versions)
    else:
        selection = parse_native_ovphysx_selection(selection.to_json())
    validate_native_selection_request(selection, config.ovlib_versions)
    return dataclasses.replace(config, ovphysx_sdk_selection=selection)


def _service_handoff_config(config):
    if config.handoff_gate is not None:
        return config
    root = os.environ.get("OVPERF_HANDOFF_ROOT")
    if root is None:
        return config
    try:
        run_id = os.environ["OVPERF_SERVICE_RUN_ID"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", run_id):
            raise ValueError("invalid run identity")
        generation = int(os.environ["OVPERF_HANDOFF_GENERATION"])
        recovery = json.loads(os.environ["OVPERF_HANDOFF_RECOVERY"]) if os.environ.get("OVPERF_HANDOFF_RECOVERY") else None
        if recovery is not None and (not isinstance(recovery, dict)
                or not isinstance(recovery.get("operation_id"), str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", recovery["operation_id"])
                or type(recovery.get("generation")) is not int or not 0 < recovery["generation"] < generation
                or type(recovery.get("revision")) is not int or recovery["revision"] < 1):
            raise ValueError("invalid recovery identity")
        gate = HandoffGate(Path(root), generation=generation)
        gate._check_owner()
        return dataclasses.replace(config, handoff_gate=gate, handoff_run_id=run_id, handoff_recovery=recovery)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise HandoffOwnershipLost("invalid service handoff configuration") from exc


def _run_admitted_remote_perf_tests(config, pytest_args, *, acquired_workers=None):
    _validate_remote_shell(config)
    report_dir = config.report_dir.resolve()
    report_file = (config.report_file or report_dir / _REMOTE_REPORT_FILE).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    if config.ovphysx_sdk_selection is not None:
        _atomic_write_json(report_dir / "ovphysx-sdk-selection.json", json.loads(config.ovphysx_sdk_selection.to_json()))
    if config.github_sources:
        _atomic_write_json(report_dir / "github-sources.json", _github_sources_payload(config.github_sources))

    queue_state_path = _gtl_queue_state_path(config)
    run_id = config.run_id or _default_run_id()
    checkpoint_health = [True]
    if queue_state_path is not None and not _gtl_queue_reattach_requested(config):
        _initialize_gtl_queue_state(queue_state_path, run_id, None, ovphysx_sdk_selection=config.ovphysx_sdk_selection,
                                    github_sources=config.github_sources)
    executor = get_executor(config.executor_type)
    config = _with_executor_reboot_default(config, executor)
    worker_runs: tuple[WorkerRun, ...] = ()
    ownership_lost = False
    try:
        emit_phase("acquiring_machine")
        worker_runs = tuple(executor.acquire(config)) if acquired_workers is None else acquired_workers
        if not worker_runs:
            raise ValueError(
                "SSH distribution requires at least one local or SSH worker"
            )
        unsupported = sorted({worker.transport for worker in worker_runs} - {"local", "ssh"})
        if unsupported:
            # The scheduler starts only local and ssh jobs; other workers would
            # take tests and never run them.
            raise ValueError(
                f"executor {config.executor_type!r} returned workers with unsupported transport "
                f"{', '.join(map(repr, unsupported))}; use 'local' or 'ssh'"
            )
        _write_handoff_capability(config, executor, worker_runs)
        if queue_state_path is not None and _gtl_queue_reattach_requested(config):
            queue_state = _load_gtl_queue_state(queue_state_path)
            run_id = queue_state["run_id"]
            if config.run_id is not None and config.run_id != run_id:
                raise ValueError("GTL reattach run_id differs from queue checkpoint")
        return _report_admitted_remote_perf_tests(
            config, pytest_args, executor=executor, worker_runs=worker_runs,
            report_dir=report_dir, report_file=report_file, queue_state_path=queue_state_path,
            run_id=run_id, checkpoint_health=checkpoint_health,
        )
    except HandoffCommitted:
        _REMOTE_DETACH_REQUESTED.set()
        raise RemoteDetachRequested(128 + int(getattr(signal, "SIGUSR1", 10))) from None
    except HandoffOwnershipLost:
        ownership_lost = True
        raise
    finally:
        # Release acquired targets on success, failure, and interruption. For
        # the SSH backend this removes the run's folders on each host; a backend
        # that books machines shuts down / cancels them so none is left booked. release() is
        # best-effort teardown; log any failure (it would otherwise propagate out
        # of this finally and replace the run's exit code with an opaque 1).
        # While it runs, shutdown signals are absorbed instead of raised so an
        # operator's repeat Ctrl+C cannot abort the release mid-way.
        if not ownership_lost:
            _release_admitted_remote_workers(executor, worker_runs, config=config, checkpoint_health=checkpoint_health)


def _write_handoff_capability(config, executor, worker_runs):
    if config.handoff_gate is not None:
        supported = getattr(executor, "handoff_supported", lambda *a, **kw: False)(worker_runs, config=config)
        _atomic_write_json(config.handoff_gate.root / "runs" / config.handoff_run_id / "handoff-capability.json",
            {"schema_version": 1, "generation": config.handoff_gate.generation, "pid": os.getpid(),
             "backend": config.executor_type, "supported": supported})


def _release_admitted_remote_workers(executor, worker_runs, *, config, checkpoint_health):
    _REMOTE_TEARDOWN_IN_PROGRESS.set()
    try:
        _detaching = _REMOTE_DETACH_REQUESTED.is_set()
        emit_phase("releasing_machine")
        print(
            "== ovperf detaching (keeping booking) =="
            if _detaching
            else "== ovperf releasing acquired targets ==",
            file=sys.stdout,
            flush=True,
        )
        try:
            _teardown_executor(
                executor, worker_runs, config=config,
                allow_detach=checkpoint_health[0],
            )
        except Exception:
            print(
                "== ovperf executor teardown FAILED ==\n"
                + traceback.format_exc(),
                file=sys.stderr,
                flush=True,
            )
            raise
        print(
            "== ovperf released acquired targets ==",
            file=sys.stdout,
            flush=True,
        )
    finally:
        _REMOTE_TEARDOWN_IN_PROGRESS.clear()


def _report_admitted_remote_perf_tests(
    config, pytest_args, *, executor, worker_runs, report_dir, report_file,
    queue_state_path, run_id, checkpoint_health,
):
    _log_distribution_start(
        worker_runs=worker_runs,
        report_dir=report_dir,
        run_id=run_id,
    )
    emit_phase("collecting_tests")
    if config.handoff_recovery is not None:
        # Accepted assignments survive changes to the replacement's catalog.
        # The saved queue, not a new discovery pass, defines this run's work.
        _, snapshot = _read_handoff_recovery(config)
        collection = PytestCollectionResult(tests=tuple(CollectedPytestTest(**entry)
            for entry in snapshot["queue"]["collection"]), exitstatus=0, stdout="", stderr="")
    else:
        collection = _collect_pytest_nodeids(pytest_args)
    collection = _refuse_duplicate_nodeids(collection)
    _log_collection_result(collection)
    run_git = _resolve_run_git_metadata(config)
    if collection.exitstatus != 0:
        assignments = {worker.run_name: () for worker in worker_runs}
        remote_results: list[dict[str, Any]] = []
        if queue_state_path is not None and _gtl_queue_reattach_requested(config):
            remote_results, assignments = _restored_gtl_completed_results(
                queue_state_path, worker_runs, report_dir
            )
        remote_results.append(
            _failed_collection_result(report_dir=report_dir, collection=collection)
        )
    else:
        _log_pending_test_queue(collection.nodeids)
        remote_results, assignments = _run_worker_jobs(
            worker_runs,
            collected_tests=collection.tests,
            pytest_args=pytest_args,
            config=config,
            report_dir=report_dir,
            run_id=run_id,
            checkpoint_health=checkpoint_health,
        )
    flattened_tests: list[dict[str, Any]] = []

    for result in remote_results:
        for worker, remote_report, artifact_prefix in _flattenable_worker_reports(
            worker_runs,
            result,
        ):
            flattened_tests.extend(
                _flatten_worker_tests(
                    remote_report,
                    host=worker.host,
                    run_name=worker.run_name,
                    transport=worker.transport,
                    artifact_prefix=artifact_prefix,
                )
            )

    _fill_missing_test_git_metadata(flattened_tests, run_git)
    _append_delmia_insertion_scaling_metrics(flattened_tests)
    _append_delmia_incremental_scaling_exponents(flattened_tests)
    _append_delmia_tensor_parity_metrics(flattened_tests)
    payload = _aggregate_report_payload(
        run_id=run_id,
        collection=collection,
        worker_runs=worker_runs,
        assignments=assignments,
        remote_results=remote_results,
        flattened_tests=flattened_tests,
        run_git=run_git,
        executor_type=config.executor_type,
        ovlib_versions=config.ovlib_versions,
        ovphysx_sdk_selection=config.ovphysx_sdk_selection,
        github_sources=config.github_sources,
    )
    exitstatus = int(payload["exitstatus"])
    _write_aggregate_report(
        report_file,
        payload,
        history_dir=config.history_dir,
    )
    # Every assigned worker has left measured work. Profile processing cannot
    # contaminate a later assignment on the same machine.
    finalize = getattr(executor, "finalize_profiles", None)
    if finalize is not None and collection.exitstatus == 0:
        try:
            finalize(worker_runs, config=config, results=remote_results, payload=payload)
        except Exception as exc:
            print(f"== ovperf profile finalization failed: {type(exc).__name__}: {exc}; retry with the backend ==", file=sys.stderr, flush=True)
    summary = payload.get("summary", {})
    print(
        f"== ovperf run exit status {exitstatus} "
        f"(passed={summary.get('passed', '?')}, "
        f"failed={summary.get('failed', '?')}, "
        f"skipped={summary.get('skipped', '?')}) ==",
        file=sys.stdout,
        flush=True,
    )
    _print_failed_test_lines(
        remote_results=remote_results,
        flattened_tests=flattened_tests,
        report_dir=report_dir,
        capture=config.capture,
    )
    return exitstatus


@contextlib.contextmanager
def _remote_signal_handlers():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    _REMOTE_SHUTDOWN_REQUESTED.clear()
    _REMOTE_DETACH_REQUESTED.clear()
    _REMOTE_TEARDOWN_IN_PROGRESS.clear()
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    _detach_signal = getattr(signal, "SIGUSR1", None)
    previous_detach = (
        signal.getsignal(_detach_signal) if _detach_signal is not None else None
    )

    def request_shutdown(signal_number: int, _frame: Any) -> None:
        _REMOTE_SHUTDOWN_REQUESTED.set()
        _terminate_active_ssh_processes()
        if _REMOTE_TEARDOWN_IN_PROGRESS.is_set():
            # Teardown (backend.release) is executing; raising here would abort
            # it mid-way and leave remote machines booked until the scheduler's
            # own task timeout. The run is already unwinding — absorb the
            # signal. Outside teardown every signal raises, so a raise swallowed
            # by in-process pytest never makes the run uninterruptible.
            return
        raise RemoteShutdownRequested(128 + signal_number)

    def request_detach(signal_number: int, _frame: Any) -> None:
        # DETACH (SIGUSR1): keep the booking alive and persist reconnection
        # material instead of releasing. The teardown `finally` picks
        # backend.detach() over backend.release() when this flag is set.
        _REMOTE_DETACH_REQUESTED.set()
        _terminate_active_ssh_processes()
        if _REMOTE_TEARDOWN_IN_PROGRESS.is_set():
            return
        raise RemoteDetachRequested(128 + signal_number)

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    if _detach_signal is not None:
        signal.signal(_detach_signal, request_detach)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        if _detach_signal is not None and previous_detach is not None:
            signal.signal(_detach_signal, previous_detach)


def _register_ssh_process(process: subprocess.Popen[Any]) -> None:
    should_terminate = False
    with _ACTIVE_SSH_PROCESSES_LOCK:
        _ACTIVE_SSH_PROCESSES.add(process)
        should_terminate = (
            _REMOTE_SHUTDOWN_REQUESTED.is_set()
            or _REMOTE_DETACH_REQUESTED.is_set()
            or _is_aborted_ssh_process(process)
        )
    if should_terminate:
        _terminate_process_tree(process)


def _unregister_ssh_process(process: subprocess.Popen[Any]) -> None:
    with _ACTIVE_SSH_PROCESSES_LOCK:
        _ACTIVE_SSH_PROCESSES.discard(process)


def _is_aborted_ssh_process(process: subprocess.Popen[Any]) -> bool:
    arguments = process.args if isinstance(process.args, (list, tuple)) else ()
    return any(argument in _ABORTED_SSH_HOSTS for argument in arguments if isinstance(argument, str))


def abort_ssh_host(host: str) -> int:
    """Stop every tracked SSH command to ``host`` now and end any later one at once; return how many were running.

    The per-host counterpart of the shutdown signal, for a backend that learns one machine is gone (its booking was
    cancelled) while the process's other workers are fine: a signal would end them all. Undo it with
    :func:`restore_ssh_host`. Only commands run with tracking are affected.
    """
    with _ACTIVE_SSH_PROCESSES_LOCK:
        _ABORTED_SSH_HOSTS.add(host)
        processes = [process for process in _ACTIVE_SSH_PROCESSES
                     if process.poll() is None and _is_aborted_ssh_process(process)]
    for process in processes:
        _terminate_process_tree(process)
    return len(processes)


def restore_ssh_host(host: str) -> None:
    with _ACTIVE_SSH_PROCESSES_LOCK:
        _ABORTED_SSH_HOSTS.discard(host)


def _terminate_active_ssh_processes() -> None:
    with _ACTIVE_SSH_PROCESSES_LOCK:
        processes = [
            process
            for process in _ACTIVE_SSH_PROCESSES
            if process.poll() is None
        ]
    for process in processes:
        _terminate_process_tree(process)


def _aggregate_hardware_fingerprint(
    remote_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Hardware of the machine that actually ran the tests.

    In a distributed run the orchestrator only coordinates — the workers run the
    workload and each report their own hardware in their per-host report. Use a
    worker's fingerprint (the first that reported one), not the orchestrator's,
    so the dashboard groups by the machine under test rather than the (often
    virtualized) coordinator host. A localhost worker reports the orchestrator's
    hardware itself, so localhost-inclusive runs still attribute correctly. We
    never substitute the orchestrator's hardware: if no worker reported hardware
    (every worker failed before producing a report or a usable probe) the machine
    under test is recorded as explicitly unknown rather than mislabelled as the
    coordinator host.
    """
    for result in remote_results:
        fingerprint = result.get("hardware_fingerprint")
        if isinstance(fingerprint, dict) and fingerprint:
            return fingerprint
    return unknown_hardware_fingerprint()


def _print_failed_test_lines(
    *,
    remote_results: Sequence[dict[str, Any]],
    flattened_tests: Sequence[dict[str, Any]],
    report_dir: Path,
    capture: str | None,
) -> None:
    """Name each failed test (and its pass) after the run exit status line.

    Best-effort: the summary line above stays the authoritative, parseable
    result, so a failure here is logged and never changes the exit status.
    """
    try:
        failures = collect_failed_tests(
            remote_results=remote_results,
            flattened_tests=flattened_tests,
            report_dir=report_dir,
            capture=capture,
        )
        for line in format_failed_test_lines(failures):
            print(line, file=sys.stdout, flush=True)
    except Exception as exc:  # pragma: no cover - defensive reporting path
        logging.getLogger(__name__).warning(
            "could not summarize failed tests: %s: %s", type(exc).__name__, exc
        )


def _aggregate_report_payload(
    *,
    run_id: str,
    collection: PytestCollectionResult,
    worker_runs: Sequence[WorkerRun],
    assignments: Mapping[str, Sequence[str]],
    remote_results: Sequence[dict[str, Any]],
    flattened_tests: list[dict[str, Any]],
    run_git: GitMetadata,
    executor_type: str = "ssh",
    ovlib_versions: Mapping[str, str] | None = None,
    ovphysx_sdk_selection: NativeOvphysxSelection | None = None,
    github_sources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    test_summary = Counter(
        str(test.get("outcome", "failed")) for test in flattened_tests
    )
    remote_summary = Counter(str(result["outcome"]) for result in remote_results)
    exitstatus = (
        0
        if all(result["outcome"] in {"passed", "skipped"} for result in remote_results)
        else 1
    )
    worker_distribution = [
        {
            "host": worker.host,
            "run_name": worker.run_name,
            "transport": worker.transport,
            "assigned": len(assignments.get(worker.run_name, ())),
        }
        for worker in worker_runs
    ]
    primary_git = _primary_git_metadata(run_git, flattened_tests)
    payload = {
        "schema_version": 2,
        "created_at": utc_now_iso(),
        "mode": executor_type,
        "executor_type": executor_type,
        "exitstatus": exitstatus,
        "rootpath": Path.cwd().resolve().as_posix(),
        "commit_sha": primary_git.commit_sha,
        "measured_git": primary_git.as_dict(),
        "measured_repositories": _unique_git_metadata(
            [
                run_git,
                *(
                    _dict_to_git_metadata(test.get("measured_git"))
                    for test in flattened_tests
                ),
            ]
        ),
        "hardware_fingerprint": _aggregate_hardware_fingerprint(remote_results),
        "run_id": run_id,
        "distribution": {
            "strategy": "adaptive_with_ssh_affinity",
            "collected": len(collection.nodeids),
            "workers": worker_distribution,
        },
        "summary": {
            "total": len(flattened_tests),
            "passed": test_summary.get("passed", 0),
            "failed": test_summary.get("failed", 0),
            "skipped": test_summary.get("skipped", 0),
        },
        "remote_summary": {
            "total": len(remote_results),
            "passed": remote_summary.get("passed", 0),
            "failed": remote_summary.get("failed", 0),
            "skipped": remote_summary.get("skipped", 0),
        },
        "remote_runs": [
            _public_remote_result(result) for result in remote_results
        ],
        "tests": flattened_tests,
    }
    if ovlib_versions is not None:
        payload["ovlib_versions"] = dict(ovlib_versions)
    if ovphysx_sdk_selection is not None:
        payload["ovphysx_sdk_selection"] = json.loads(ovphysx_sdk_selection.to_json())
    if github_sources:
        payload["github_sources"] = _github_sources_payload(github_sources)
    return payload


def _write_aggregate_report(
    report_file: Path,
    payload: dict[str, Any],
    *,
    history_dir: Path | None,
) -> None:
    if history_dir:
        payload["history_path"] = history_report_path(
            history_dir.resolve(),
            payload,
        ).as_posix()
    write_json(report_file, payload)
    if history_dir:
        try:
            write_json(Path(str(payload["history_path"])), payload)
        except OSError as exc:
            # The report is already written; a history copy that cannot be
            # stored is a warning, not a failed run.
            print(f"ovperf: warning: history copy not written to {history_dir}: {exc.strerror or exc}",
                  file=sys.stderr, flush=True)


def _resolve_run_git_metadata(config: RemoteRunConfig) -> GitMetadata:
    return resolve_measured_git_metadata(
        config.measured_repo,
        fallback_root=Path.cwd().resolve(),
        commit_sha=config.measured_commit,
    )


def _gtl_queue_reattach_requested(config=None) -> bool:
    return bool(getattr(config, "handoff_recovery", None)) or os.environ.get("OVPERF_GTL_REATTACH", "").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _gtl_queue_state_path(config: RemoteRunConfig) -> Path | None:
    if config.handoff_gate is not None:
        return config.handoff_gate.root / "runs" / config.handoff_run_id / _GTL_QUEUE_STATE_FILE
    if config.executor_type != "gtl":
        return None
    journal = os.environ.get("OVPERF_GTL_JOURNAL_PATH", "").strip()
    if not journal:
        if _gtl_queue_reattach_requested(config):
            raise ValueError("GTL reattach requires OVPERF_GTL_JOURNAL_PATH")
        return None
    return Path(journal).parent / _GTL_QUEUE_STATE_FILE


def _load_gtl_queue_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"GTL reattach queue checkpoint is unavailable: {path}") from exc
    if (
        not isinstance(state, dict)
        or type(state.get("schema_version")) is not int
        or state["schema_version"] not in {1, 2}
        or not isinstance(state.get("run_id"), str)
        or not state["run_id"]
        or (state.get("collection") is not None and not isinstance(state["collection"], list))
        or (state["schema_version"] == 1 and not isinstance(state.get("attempts"), list))
    ):
        raise ValueError("GTL reattach queue checkpoint is invalid")
    if state["schema_version"] == 2:
        if "attempts" in state:
            raise ValueError("GTL reattach queue checkpoint is invalid")
        state["attempts"] = _load_gtl_queue_attempts(path, state["collection"])
    if state["collection"] is None and state["attempts"]:
        raise ValueError("GTL reattach queue checkpoint has attempts before collection")
    return state


def _load_gtl_queue_attempts(path: Path, collection) -> list[dict[str, Any]]:
    attempt_dir = path.parent / _GTL_QUEUE_ATTEMPT_DIR
    if collection is not None:
        try:
            count = json.loads((attempt_dir / "attempt-count").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("GTL reattach queue checkpoint is missing attempt count") from exc
        if (
            not isinstance(count, dict)
            or type(count.get("attempt_count")) is not int
            or count["attempt_count"] < 0
        ):
            raise ValueError("GTL reattach queue checkpoint has invalid attempt count")
    else:
        count = {"attempt_count": 0}
    attempts = []
    for attempt_path in attempt_dir.glob("*.json"):
        attempt = _read_gtl_queue_attempt(attempt_path)
        attempts.append(attempt)
    if len(attempts) != count["attempt_count"]:
        raise ValueError("GTL reattach queue checkpoint attempt count mismatch")
    return sorted(
        attempts, key=lambda item: (item["worker_run_name"], item["assignment_index"])
    )


def _read_gtl_queue_attempt(attempt_path: Path) -> dict[str, Any]:
    try:
        attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(_INVALID_GTL_ATTEMPT) from exc
    if (
        not isinstance(attempt, dict)
        or attempt.get("artifact_run_name") != attempt_path.stem
        or not isinstance(attempt.get("worker_run_name"), str)
        or type(attempt.get("assignment_index")) is not int
    ):
        raise ValueError(_INVALID_GTL_ATTEMPT)
    return attempt


def _restored_gtl_completed_results(
    path: Path, worker_runs: Sequence[WorkerRun], report_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, ...]]]:
    state = _load_gtl_queue_state(path)
    results_by_worker: dict[str, list[tuple[int, dict[str, Any]]]] = {
        worker.run_name: [] for worker in worker_runs
    }
    assignments: dict[str, list[str]] = {worker.run_name: [] for worker in worker_runs}
    for attempt in state["attempts"]:
        if not isinstance(attempt, dict):
            raise ValueError(_INVALID_GTL_ATTEMPT)
        worker_name = attempt.get("worker_run_name")
        index = attempt.get("assignment_index")
        nodeid = attempt.get("nodeid")
        if (
            worker_name not in assignments
            or type(index) is not int
            or not isinstance(nodeid, str)
        ):
            raise ValueError(_INVALID_GTL_ATTEMPT)
        assignments[worker_name].append(nodeid)
        if attempt.get("state") == "completed":
            result = attempt.get("result")
            if not isinstance(result, dict):
                raise ValueError("GTL reattach completed assignment has no result")
            result = dict(result)
            result["_artifact_run_name"] = attempt.get("artifact_run_name")
            results_by_worker[worker_name].append((index, result))
    results = (
        _merged_worker_results(
            worker_runs, results_by_worker=results_by_worker, report_dir=report_dir
        )
        if any(results_by_worker.values()) else []
    )
    return results, {name: tuple(nodeids) for name, nodeids in assignments.items()}


def _write_gtl_queue_state(path: Path, state: Mapping[str, Any]) -> None:
    _atomic_write_json(path, dict(state))


def _initialize_gtl_queue_state(
    path: Path, run_id: str, collection: list[dict[str, Any]] | None,
    *, ovphysx_sdk_selection: NativeOvphysxSelection | None = None,
    github_sources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    attempt_dir = path.parent / _GTL_QUEUE_ATTEMPT_DIR
    if attempt_dir.exists():
        shutil.rmtree(attempt_dir)
    state = {"schema_version": 2, "run_id": run_id, "collection": collection}
    if ovphysx_sdk_selection is not None:
        state["ovphysx_sdk_selection"] = json.loads(ovphysx_sdk_selection.to_json())
    if github_sources:
        state["github_sources"] = _github_sources_payload(github_sources)
    if collection is not None:
        _write_gtl_queue_state(attempt_dir / "attempt-count", {"attempt_count": 0})
    _write_gtl_queue_state(path, state)
    return state


def _write_gtl_queue_attempt(path: Path, attempt: Mapping[str, Any]) -> None:
    artifact = attempt["artifact_run_name"]
    if (
        not isinstance(artifact, str)
        or not artifact
        or artifact in {".", ".."}
        or Path(artifact).name != artifact
        or "\\" in artifact
    ):
        raise ValueError("GTL queue checkpoint has invalid artifact name")
    _write_gtl_queue_state(path.parent / _GTL_QUEUE_ATTEMPT_DIR / f"{artifact}.json", attempt)


def _run_worker_jobs(
    worker_runs: Sequence[WorkerRun],
    **kwargs,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, ...]]]:
    with _handoff_activity(kwargs["config"]):
        return _run_admitted_worker_jobs(worker_runs, **kwargs)


def _run_admitted_worker_jobs(
    worker_runs: Sequence[WorkerRun],
    *,
    collected_tests: Sequence[CollectedPytestTest],
    pytest_args: Sequence[str],
    config: RemoteRunConfig,
    report_dir: Path,
    run_id: str,
    checkpoint_health: list[bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, ...]]]:
    return _WorkerJobScheduler(
        worker_runs, collected_tests=collected_tests, pytest_args=pytest_args,
        config=config, report_dir=report_dir, run_id=run_id,
        checkpoint_health=checkpoint_health,
    ).run()


class _WorkerJobScheduler:
    def __init__(self, worker_runs, *, collected_tests, pytest_args, config, report_dir, run_id, checkpoint_health):
        self.worker_runs = worker_runs
        self.collected_tests = collected_tests
        self.pytest_args = pytest_args
        self.config = config
        self.report_dir = report_dir
        self.run_id = run_id
        self.checkpoint_health = checkpoint_health
        if self.checkpoint_health is None:
            self.checkpoint_health = [True]
        self.pending = list(self.collected_tests)
        self.all_nodeids = tuple(test.nodeid for test in self.collected_tests)
        self.ssh_workers = tuple(worker for worker in self.worker_runs if worker.transport == "ssh")
        self.shared_setups = {
            worker.host: RemoteHostSharedSetup()
            for worker in self.ssh_workers
        }
        self.assignments: dict[str, list[str]] = {
            worker.run_name: [] for worker in self.worker_runs
        }
        self.results_by_worker: dict[str, list[tuple[int, dict[str, Any]]]] = {
            worker.run_name: [] for worker in self.worker_runs
        }
        self.worker_by_name = {worker.run_name: worker for worker in self.worker_runs}
        self.reserved_artifact_run_names = {worker.run_name for worker in self.worker_runs}
        self.completed: queue.Queue[tuple[str, int, dict[str, Any]]] = queue.Queue()
        self.running_ssh: dict[tuple[str, int], threading.Thread] = {}
        self.active_ssh_jobs: dict[str, dict[int, WorkerJob]] = {}
        self.disabled_ssh_workers: set[str] = set()
        self.scheduler_lock = threading.RLock()
        self.scheduler_errors: list[
            tuple[type[BaseException] | None, BaseException | None, TracebackType | None]
        ] = []
        self.queue_state_path = _gtl_queue_state_path(self.config)
        self.collection_state = [
            {"nodeid": test.nodeid, "parallel": test.parallel}
            for test in self.collected_tests
        ]
        self.queue_state: dict[str, Any] | None = None
        self.attempts_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        self.resumed_jobs: list[WorkerJob] = []
        self.missing_nodeids: list[str] = []

    def _prepare_queue(self):
        if self.queue_state_path is None:
            return None
        if not _gtl_queue_reattach_requested(self.config):
            self.queue_state = _initialize_gtl_queue_state(
                self.queue_state_path, self.run_id, self.collection_state, ovphysx_sdk_selection=self.config.ovphysx_sdk_selection,
                github_sources=self.config.github_sources,
            )
            self.queue_state["attempts"] = []
            return None
        self.queue_state = _load_gtl_queue_state(self.queue_state_path)
        if self.queue_state["run_id"] != self.run_id:
            raise ValueError("GTL reattach run_id differs from queue checkpoint")
        saved_collection = self.queue_state["collection"]
        self.missing_nodeids = self._missing_saved_nodeids(saved_collection)
        seen_artifacts = set()
        for attempt in self.queue_state["attempts"]:
            self._restore_attempt(attempt, seen_artifacts)
        if self.missing_nodeids:
            return self._missing_collection_result()
        if saved_collection != self.collection_state:
            self._update_collection_checkpoint(saved_collection)
        return None

    def _missing_saved_nodeids(self, saved_collection):
        if saved_collection is not None:
            if any(
                not isinstance(item, dict) or not isinstance(item.get("nodeid"), str)
                for item in saved_collection
            ):
                raise ValueError("GTL reattach collection checkpoint is invalid")
            self.missing_nodeids = list((
                Counter(item["nodeid"] for item in saved_collection)
                - Counter(self.all_nodeids)
            ).elements())
        return self.missing_nodeids

    def _validate_saved_attempt(self, attempt, seen_artifacts):
        if not isinstance(attempt, dict):
            raise ValueError(_INVALID_GTL_ATTEMPT)
        worker_name = attempt.get("worker_run_name")
        worker = (
            self.worker_by_name.get(worker_name)
            if isinstance(worker_name, str)
            else None
        )
        nodeid = attempt.get("nodeid")
        index = attempt.get("assignment_index")
        artifact = attempt.get("artifact_run_name")
        parallel = attempt.get("parallel_limit")
        isolate = attempt.get("isolate_remote_workdir")
        state = attempt.get("state")
        if (
            worker is None
            or not isinstance(nodeid, str)
            or not nodeid
            or type(index) is not int
            or index != len(self.assignments[worker_name]) + 1
            or not isinstance(artifact, str)
            or not artifact
            or artifact in {".", ".."}
            or Path(artifact).name != artifact
            or "\\" in artifact
            or artifact in seen_artifacts
            or type(parallel) is not int
            or parallel < 1
            or type(isolate) is not bool
            or not isinstance(state, str)
            or state not in {"active", "completed"}
        ):
            raise ValueError(_INVALID_GTL_ATTEMPT)
        return worker

    def _restore_attempt(self, attempt, seen_artifacts):
        worker = self._validate_saved_attempt(attempt, seen_artifacts)
        worker_name = attempt["worker_run_name"]
        nodeid = attempt["nodeid"]
        index = attempt["assignment_index"]
        artifact = attempt["artifact_run_name"]
        parallel = attempt["parallel_limit"]
        isolate = attempt["isolate_remote_workdir"]
        state = attempt["state"]
        pending_index = next(
            (i for i, test in enumerate(self.pending) if test.nodeid == nodeid), None
        )
        if pending_index is None and nodeid not in self.missing_nodeids:
            raise ValueError("GTL reattach assignment is absent from collection")
        if pending_index is not None:
            self.pending.pop(pending_index)
        self.assignments[worker_name].append(nodeid)
        seen_artifacts.add(artifact)
        self.reserved_artifact_run_names.add(artifact)
        self.attempts_by_key[(worker_name, index)] = attempt
        if state == "completed":
            result = attempt.get("result")
            if not isinstance(result, dict):
                raise ValueError(
                    "GTL reattach completed assignment has no result"
                )
            result = dict(result)
            result["_artifact_run_name"] = artifact
            self.results_by_worker[worker_name].append((index, result))
            if not _worker_result_allows_more_jobs(result):
                self.disabled_ssh_workers.add(worker_name)
        else:
            if worker.transport != "ssh" or "result" in attempt:
                raise ValueError(
                    "GTL reattach queue checkpoint has invalid active attempt"
                )
            if nodeid not in self.missing_nodeids:
                self.resumed_jobs.append(
                    WorkerJob(
                        worker=worker,
                        assigned_nodeids=(nodeid,),
                        pytest_args=tuple(self.pytest_args),
                        assignment_index=index,
                        parallel_limit=parallel,
                        artifact_run_name=artifact,
                        isolate_remote_workdir=isolate,
                        shared_setup=self.shared_setups.get(worker.host),
                        reattach=True,
                        collected_nodeids=self.all_nodeids,
                    )
                )

    def _missing_collection_result(self):
        worker = self.worker_runs[0]
        reason = "GTL reattach collection is missing saved nodeids: " + ", ".join(self.missing_nodeids)
        failure = _skipped_worker_result(
            worker=worker, report_dir=self.report_dir, reason=reason
        )
        failure.update(outcome="failed", exitstatus=1, errors=[reason])
        self.results_by_worker[worker.run_name].append(
            (len(self.assignments[worker.run_name]) + 1, failure)
        )
        return (
            _merged_worker_results(
                self.worker_runs, results_by_worker=self.results_by_worker,
                report_dir=self.report_dir,
            ),
            {name: tuple(nodeids) for name, nodeids in self.assignments.items()},
        )

    def _update_collection_checkpoint(self, saved_collection):
        self.queue_state["collection"] = self.collection_state
        try:
            if saved_collection is None:
                _write_gtl_queue_state(
                    self.queue_state_path.parent / _GTL_QUEUE_ATTEMPT_DIR / "attempt-count",
                    {"attempt_count": 0},
                )
            _write_gtl_queue_state(
                self.queue_state_path,
                self.queue_state if self.queue_state["schema_version"] == 1 else
                {key: value for key, value in self.queue_state.items() if key != "attempts"},
            )
        except OSError as exc:
            self.checkpoint_health[0] = False
            with contextlib.suppress(OSError):
                self.queue_state_path.unlink(missing_ok=True)
            print(f"== ovperf GTL checkpoint unavailable: {exc} ==", file=sys.stderr, flush=True)

    def persist_attempt(self, attempt: dict[str, Any], *, reserved: bool = False) -> None:
        if self.queue_state_path is None or self.queue_state is None or not self.checkpoint_health[0]:
            return
        try:
            if self.queue_state["schema_version"] == 1:
                _write_gtl_queue_state(self.queue_state_path, self.queue_state)
            else:
                _write_gtl_queue_attempt(self.queue_state_path, attempt)
                if reserved:
                    _write_gtl_queue_state(
                        self.queue_state_path.parent / _GTL_QUEUE_ATTEMPT_DIR / "attempt-count",
                        {"attempt_count": len(self.queue_state["attempts"])},
                    )
        except OSError as exc:
            self.checkpoint_health[0] = False
            with contextlib.suppress(OSError):
                self.queue_state_path.unlink(missing_ok=True)
            print(f"== ovperf GTL checkpoint unavailable: {exc} ==", file=sys.stderr, flush=True)


    def reserve_job(self, worker: WorkerRun) -> WorkerJob | None:
        with _handoff_activity(self.config), self.scheduler_lock:
            if _REMOTE_DETACH_REQUESTED.is_set():
                return None
            if worker.transport == "ssh" and worker.run_name in self.disabled_ssh_workers:
                return None
            active_jobs = tuple(
                self.active_ssh_jobs.get(worker.run_name, {}).values()
                if worker.transport == "ssh"
                else ()
            )
            collected_test = _pop_next_test_for_worker(
                self.pending,
                worker=worker,
                ssh_workers=self.ssh_workers,
                active_jobs=active_jobs,
            )
            if collected_test is None:
                return None
            nodeid = collected_test.nodeid
            self.assignments[worker.run_name].append(nodeid)
            assignment_index = len(self.assignments[worker.run_name])
            artifact_run_name = _worker_job_artifact_run_name(
                worker,
                assignment_index=assignment_index,
                reserved_run_names=self.reserved_artifact_run_names,
            )
            self.reserved_artifact_run_names.add(artifact_run_name)
            isolate = (
                worker.transport == "ssh"
                and (collected_test.parallel > 1 or assignment_index > 1)
            )
            if self.queue_state is not None and self.queue_state_path is not None:
                attempt = {
                    "worker_run_name": worker.run_name,
                    "nodeid": nodeid,
                    "assignment_index": assignment_index,
                    "artifact_run_name": artifact_run_name,
                    "parallel_limit": collected_test.parallel,
                    "isolate_remote_workdir": isolate,
                    "state": "active",
                }
                self.queue_state["attempts"].append(attempt)
                self.attempts_by_key[(worker.run_name, assignment_index)] = attempt
                self.persist_attempt(attempt, reserved=True)
        _log_worker_assignment(
            worker,
            (nodeid,),
            start_position=assignment_index,
        )
        return WorkerJob(
            worker=worker,
            assigned_nodeids=(nodeid,),
            pytest_args=tuple(self.pytest_args),
            assignment_index=assignment_index,
            parallel_limit=collected_test.parallel,
            artifact_run_name=artifact_run_name,
            isolate_remote_workdir=isolate,
            shared_setup=(
                self.shared_setups.get(worker.host)
                if worker.transport == "ssh"
                else None
            ),
            collected_nodeids=self.all_nodeids,
        )


    def record_result(self,
        worker_name: str,
        assignment_index: int,
        result: dict[str, Any],
    ) -> None:
        with _handoff_activity(self.config), self.scheduler_lock:
            if _REMOTE_DETACH_REQUESTED.is_set():
                return
            self.results_by_worker[worker_name].append((assignment_index, result))
            if self.queue_state is not None and self.queue_state_path is not None:
                attempt = self.attempts_by_key[(worker_name, assignment_index)]
                attempt["state"] = "completed"
                attempt["result"] = result
                self.persist_attempt(attempt)


    def start_ssh_job(self, job: WorkerJob) -> None:
        _log_worker_launch(job.worker)
        job_key = (job.worker.run_name, job.assignment_index)
        thread = threading.Thread(
            target=_run_threaded_worker_job,
            kwargs={
                "job": job,
                "assignment_index": job.assignment_index,
                "config": self.config,
                "report_dir": self.report_dir,
                "run_id": self.run_id,
                "completed": self.completed,
                "record_result": self.record_result,
            },
            name=f"ovperf-{job.worker.transport}-{job.artifact_run_name or job.worker.run_name}",
            daemon=True,
        )
        with self.scheduler_lock:
            self.running_ssh[job_key] = thread
            self.active_ssh_jobs.setdefault(job.worker.run_name, {})[
                job.assignment_index
            ] = job
        thread.start()


    def start_available_ssh_jobs(self, worker: WorkerRun) -> None:
        while True:
            next_job = self.reserve_job(worker)
            if next_job is None:
                return
            self.start_ssh_job(next_job)


    def run_ssh_scheduler(self) -> None:
        try:
            self.drain_ssh_scheduler()
        except BaseException:
            # Deliver the original exception and raising frames to the coordinator.
            self.scheduler_errors.append(sys.exc_info())


    def drain_ssh_scheduler(self) -> None:
        while True:
            with self.scheduler_lock:
                if not self.running_ssh:
                    return
            worker_name, assignment_index, result = self.completed.get()
            job_key = (worker_name, assignment_index)
            with self.scheduler_lock:
                thread = self.running_ssh.pop(job_key)
                worker_active_jobs = self.active_ssh_jobs.get(worker_name)
                if worker_active_jobs is not None:
                    worker_active_jobs.pop(assignment_index, None)
                    if not worker_active_jobs:
                        self.active_ssh_jobs.pop(worker_name, None)
            thread.join()
            if isinstance(result, BaseException):
                raise result
            worker = self.worker_by_name[worker_name]
            if not _worker_result_allows_more_jobs(result):
                with self.scheduler_lock:
                    self.disabled_ssh_workers.add(worker_name)
                continue
            self.start_available_ssh_jobs(worker)


    def run_local_jobs(self, initial_job: WorkerJob) -> None:
        job: WorkerJob | None = initial_job
        while job is not None:
            result = _run_worker_job(
                job,
                config=self.config,
                report_dir=self.report_dir,
                run_id=self.run_id,
                record_result=self.record_result,
            )
            if not _worker_result_allows_more_jobs(result):
                return
            job = self.reserve_job(job.worker)


    def _start_jobs(self):
        for job in self.resumed_jobs:
            self.start_ssh_job(job)
        initial_jobs = [
            job for worker in self.worker_runs if (job := self.reserve_job(worker)) is not None
        ]
        worker_order = {worker.run_name: index for index, worker in enumerate(self.worker_runs)}
        initial_jobs.sort(
            key=lambda job: (
                job.worker.transport != "ssh",
                worker_order[job.worker.run_name],
            )
        )
        local_jobs = [job for job in initial_jobs if job.worker.transport == "local"]
        for job in initial_jobs:
            if job.worker.transport == "ssh":
                self.start_ssh_job(job)
        for worker in self.worker_runs:
            if worker.transport == "ssh":
                self.start_available_ssh_jobs(worker)

        return local_jobs

    def run(self):
        prepared_result = self._prepare_queue()
        if prepared_result is not None:
            return prepared_result
        local_jobs = self._start_jobs()
        ssh_scheduler = None
        with self.scheduler_lock:
            has_running_ssh = bool(self.running_ssh)
        if has_running_ssh:
            ssh_scheduler = threading.Thread(
                target=self.run_ssh_scheduler,
                name="ovperf-ssh-scheduler",
                daemon=True,
            )
            ssh_scheduler.start()

        for job in local_jobs:
            self.run_local_jobs(job)

        if ssh_scheduler is not None:
            if self.config.handoff_gate is None:
                ssh_scheduler.join()
            else:
                with self.config.handoff_gate.remote_wait():
                    while ssh_scheduler.is_alive():
                        _checkpoint_remote_handoff(self.config, self.worker_runs)
                        ssh_scheduler.join(0.1)
        if self.scheduler_errors:
            _, error, traceback = self.scheduler_errors.pop(0)
            assert error is not None
            raise error.with_traceback(traceback)

        return (
            _merged_worker_results(
                self.worker_runs,
                results_by_worker=self.results_by_worker,
                report_dir=self.report_dir,
            ),
            {
                run_name: tuple(assigned)
                for run_name, assigned in self.assignments.items()
            },
        )


def _run_threaded_worker_job(
    *,
    job: WorkerJob,
    assignment_index: int,
    config: RemoteRunConfig,
    report_dir: Path,
    run_id: str,
    completed: queue.Queue[tuple[str, int, dict[str, Any]]],
    record_result=None,
) -> None:
    # Every started job reports exactly once, or the scheduler would wait forever.
    try:
        result = _run_worker_job(job, config=config, report_dir=report_dir, run_id=run_id, record_result=record_result)
        if not isinstance(result, dict):
            raise TypeError(f"executor returned {type(result).__name__}, not a result mapping")
        result["_artifact_run_name"] = job.artifact_run_name or job.worker.run_name
    except (HandoffCommitted, HandoffOwnershipLost) as exc:
        completed.put((job.worker.run_name, assignment_index, exc))
        return
    except Exception as exc:  # noqa: BLE001 - becomes this job's failed result
        result = _failed_worker_exception_result(worker=job.worker, report_dir=report_dir, exc=exc)
        result["_artifact_run_name"] = job.artifact_run_name or job.worker.run_name
        if record_result is not None:
            try:
                record_result(job.worker.run_name, assignment_index, result)
            except Exception as record_error:  # noqa: BLE001 - the queue message still goes out
                print(f"ovperf: could not record a failed job result: {record_error}", file=sys.stderr, flush=True)
    except BaseException as exc:
        completed.put((job.worker.run_name, assignment_index, exc))
        raise
    completed.put((job.worker.run_name, assignment_index, result))


def _worker_result_allows_more_jobs(result: Mapping[str, Any]) -> bool:
    if result.get("connection_lost") is True:
        return False
    return result.get("outcome") != "failed" or isinstance(
        result.get("remote_report"),
        dict,
    )


def _verify_ssh_identity_files(root, files):
    for name, digest in files.items():
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("invalid SSH identity path")
        path = root / name
        if path.stat().st_mode & 0o077 or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("SSH identity changed")


def _checkpoint_ssh_options(options, root, *, validate_only):
    files, keys, known = {}, 0, False
    index = 0
    while index < len(options):
        flag = options[index]
        if flag not in {"-F", "-i", "-p", "-l", "-o"} or index + 1 >= len(options):
            raise OSError("SSH handoff has unsupported connection options")
        value = options[index+1]
        source, name, value = _ssh_handoff_option_source(flag, value, keys)
        options[index+1] = value
        if flag == "-i":
            keys += 1
        if name == "ssh-known-hosts":
            known = True
        if source is not None:
            files[name] = _pin_ssh_identity(source, name, flag, root, validate_only=validate_only)
            options[index+1] = ("UserKnownHostsFile=" if flag == "-o" else "") + str(root / name)
        index += 2
    if not keys or not known:
        raise OSError("SSH handoff requires an explicit private key and known-hosts file")
    return files


def _pin_ssh_identity(source, name, flag, root, *, validate_only):
    from .handoff_checkpoint import _atomic_write_bytes
    if flag == "-i" and source.stat().st_mode & 0o077:
        raise OSError("SSH private key is not owner-only")
    content = source.read_bytes()
    if not content:
        raise OSError("SSH identity material is empty")
    if not validate_only:
        _atomic_write_bytes(root / name, content)
    return hashlib.sha256(content).hexdigest()


def _ssh_handoff_option_source(flag, value, keys):
    allowed = {"batchmode", "identitiesonly", "stricthostkeychecking", "connecttimeout", "serveraliveinterval",
               "serveralivecountmax", "forwardagent", "clearallforwardings", "port", "user", "userknownhostsfile", "identityagent"}
    source, name = None, None
    if flag == "-F" and value != "/dev/null":
        raise OSError("SSH handoff cannot retain an implicit configuration")
    if flag == "-i":
        source, name = Path(value).expanduser(), f"ssh-key-{keys}"
    if flag != "-o":
        return source, name, value
    option, separator, argument = value.partition("=")
    if not separator or option.lower() not in allowed:
        raise OSError("SSH handoff has unsupported connection options")
    if option.lower() == "identityagent" and argument.lower() != "none":
        raise OSError("SSH handoff cannot retain an agent socket")
    if option.lower() == "forwardagent" and argument.lower() != "no":
        raise OSError("SSH handoff cannot retain an agent socket")
    if option.lower() == "stricthostkeychecking":
        value = "StrictHostKeyChecking=yes"
    if option.lower() == "userknownhostsfile":
        source, name = Path(argument).expanduser(), "ssh-known-hosts"
    return source, name, value


class SshExecutor:
    """Built-in executor that runs jobs over SSH (and localhost in-process).

    Remote hosts are reached with the shared SSH transport; a localhost target
    is run in-process, preserving the historical ``include_localhost`` behavior.
    There is no separate ``local`` executor.
    """

    name: str = "ssh"
    steps: tuple[StepName, ...] = (
        StepName.PROVISION,
        StepName.SYNC,
        StepName.RUN,
        StepName.COLLECT,
    )

    def acquire(self, config: RemoteRunConfig) -> tuple[WorkerRun, ...]:
        self._handoff_config = None
        self._handoff_runtime = None
        self._take_owned_paths()
        self._take_owned_paths("_owned_secrets")
        if config.handoff_recovery is not None:
            backend, snapshot = _read_handoff_recovery(config)
            try:
                if backend["backend"] != "ssh" or backend["hosts"] != list(config.hosts):
                    raise ValueError("SSH target changed")
                root = config.handoff_gate.root / "runs" / config.handoff_run_id
                _verify_ssh_identity_files(root, backend["files"])
                self._handoff_runtime = tempfile.TemporaryDirectory(prefix="ovperf-ssh-recovery-")
                from .handoff_checkpoint import _atomic_write_bytes
                runtime = Path(self._handoff_runtime.name)
                options = list(backend["ssh_options"])
                for name in backend["files"]:
                    _atomic_write_bytes(runtime / name, (root / name).read_bytes())
                    options = [value.replace(str(root / name), str(runtime / name)) for value in options]
                self._handoff_config = dataclasses.replace(config, ssh_options=tuple(options))
                _verify_handoff_workers(self._handoff_config, snapshot,
                    {worker["run_name"]: worker["host"] for worker in snapshot["workers"]})
                return tuple(WorkerRun(**worker) for worker in snapshot["workers"])
            except (KeyError, ValueError, OSError, TypeError) as exc:
                raise HandoffOwnershipLost("SSH planned identity cannot be recovered") from exc
        include_localhost = config.include_localhost
        if include_localhost and config.hosts and config.capture and config.capture != "off":
            # The local worker runs pytest in-process and cannot capture, so a
            # capture run uses the SSH workers only. Without SSH workers the
            # local jobs fail before running (see _run_local_worker).
            print(f"== ovperf local worker skipped: --capture {config.capture} runs on SSH workers ==",
                  file=sys.stdout, flush=True)
            include_localhost = False
        return _worker_runs(
            config.hosts,
            include_localhost=include_localhost,
        )

    def handoff_supported(self, workers, *, config):
        try:
            self.checkpoint_handoff(workers, config=config, _validate_only=True)
            return config.remote_shell != "powershell"
        except (OSError, ValueError, TypeError, IndexError):
            return False

    def checkpoint_handoff(self, workers, *, config, _validate_only=False):
        config = getattr(self, "_handoff_config", None) or config
        request = ({"phase":"preparing", "operation_id":"probe", "generation":0, "revision":0}
                   if _validate_only else config.handoff_gate.request())
        if request is None or request["phase"] != "preparing":
            raise HandoffOwnershipLost("SSH checkpoint has no preparing operation")
        # Implicit controller SSH configuration, agent sockets and proxy commands
        # cannot be certified as portable credentials. Explicit key-based SSH is
        # pinned into the private state root and retains the known host identity.
        options = list(config.ssh_options)
        if (config.ssh_command != "ssh" or config.include_localhost or any(w.transport != "ssh" for w in workers)
                or not any(options[i:i+2] == ["-F", "/dev/null"] for i in range(len(options)))):
            raise OSError("SSH handoff requires explicit portable connection settings")
        root = (config.handoff_gate.root / "runs" / config.handoff_run_id) if config.handoff_gate else Path(".")
        files = _checkpoint_ssh_options(options, root, validate_only=_validate_only)
        options.extend(("-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "StrictHostKeyChecking=yes"))
        return {"schema_version": 1, **{k: request[k] for k in ("operation_id", "generation", "revision")},
                "backend": "ssh", "hosts": list(config.hosts), "ssh_options": options, "files": files}

    def detach(self, workers, *, config):
        if config.handoff_gate is None:
            self.release(workers, config=config)
            return
        request = config.handoff_gate.request()
        if request is None or request["phase"] == "aborted":
            self.release(workers, config=config)
            return
        if request["phase"] != "committed":
            raise HandoffOwnershipLost("SSH requires a committed planned transfer")

    def release(
        self, workers: Sequence[WorkerRun], *, config: RemoteRunConfig
    ) -> None:
        # First, and whatever OVPERF_REMOTE_TMP_CLEANUP says: the folders that
        # hold this run's login and .env files. Then what else this run created
        # on each host, then the optional /tmp prefix sweep (nothing of this
        # run uses the workers by release time).
        release_config = getattr(self, "_handoff_config", None) or config
        secrets = self._take_owned_paths("_owned_secrets")
        hosts = {worker.run_name: worker.host for worker in workers}
        for run_name, agent_homes in _checkpointed_agent_homes(release_config).items():
            if run_name in hosts:
                secrets.setdefault(hosts[run_name], []).extend(agent_homes)
        _cleanup_remote_agent_homes(release_config, secrets)
        _cleanup_remote_owned_paths(release_config, self._take_owned_paths())
        _cleanup_remote_tmp(release_config, tuple(workers))

    def _take_owned_paths(self, kind: str = "_owned_paths") -> dict[str, list[str]]:
        lock = self.__dict__.setdefault("_owned_lock", threading.Lock())
        with lock:
            owned = self.__dict__.get(kind, {})
            self.__dict__[kind] = {}
        return owned

    def _own(self, host: str, kind: str, paths: Sequence[Any]) -> None:
        lock = self.__dict__.setdefault("_owned_lock", threading.Lock())
        with lock:
            owned = self.__dict__.setdefault(kind, {})
            owned.setdefault(host, []).extend(
                path for path in paths if isinstance(path, str) and path.startswith("/")
            )

    def _record_owned_paths(self, job: WorkerJob, config: RemoteRunConfig, result: Any) -> None:
        if job.worker.transport != "ssh" or not isinstance(result, dict):
            return
        paths = [result.get("remote_temp_dir"), result.get("remote_uv_cache_dir")]
        # Folders with credentials go at the end of the run whatever
        # OVPERF_REMOTE_TMP_CLEANUP says: the run's agent home (named login
        # files) and the private folder of a job that uploaded a .env.
        secrets = [result.get("remote_agent_home_dir")]
        report_dir = result.get("remote_report_dir")
        if isinstance(report_dir, str) and report_dir.startswith("/"):
            # The job's private folder (uploaded .env, index login) goes whatever
            # the outcome, also when the launch failed after the upload.
            private_dir = _remote_private_dir(remote_report_dir=report_dir, remote_dotenv_path=None)
            (secrets if result.get("dotenv_upload_command") else paths).append(private_dir)
        if result.get("outcome") == "passed" and isinstance(result.get("remote_report"), dict):
            paths.append(result.get("remote_report_dir"))
            # A workdir the user named is theirs; default and per-job ones are ours.
            if not config.remote_workdir or job.isolate_remote_workdir:
                paths.append(result.get("remote_workdir"))
        self._own(job.worker.host, "_owned_paths", paths)
        self._own(job.worker.host, "_owned_secrets", secrets)

    def run_job(
        self,
        job: WorkerJob,
        *,
        config: RemoteRunConfig,
        report_dir: Path,
        run_id: str,
    ) -> dict[str, Any]:
        if config.handoff_gate is not None and self.handoff_supported((job.worker,), config=config):
            config = dataclasses.replace(getattr(self, "_handoff_config", None) or config,
                                         detached_run=True, reattach=bool(config.handoff_recovery and job.reattach))
        try:
            if job.worker.transport == "local":
                local_kwargs: dict[str, Any] = {}
                if (
                    job.artifact_run_name
                    and job.artifact_run_name != job.worker.run_name
                ):
                    local_kwargs["artifact_run_name"] = job.artifact_run_name
                return _run_local_worker(
                    config=config,
                    worker=job.worker,
                    report_dir=report_dir,
                    pytest_args=job.pytest_args,
                    **local_kwargs,
                )
            try:
                result = self._run_remote_job(job, config=config, report_dir=report_dir, run_id=run_id)
            finally:
                # The run's agent home is owned from before its first upload,
                # so it is removed also when this job was interrupted.
                self._own(job.worker.host, "_owned_secrets", [getattr(job.shared_setup, "agent_home", None)])
            self._record_owned_paths(job, config, result)
            return result
        except (RemoteShutdownRequested, HandoffOwnershipLost):
            raise
        except Exception as exc:  # pragma: no cover - defensive reporting path
            return _failed_worker_exception_result(
                worker=job.worker,
                report_dir=report_dir,
                exc=exc,
            )


    def _run_remote_job(self, job, *, config, report_dir, run_id):
        remote_kwargs: dict[str, Any] = {}
        if job.artifact_run_name and (
            job.artifact_run_name != job.worker.run_name
            or job.isolate_remote_workdir
        ):
            remote_kwargs["artifact_run_name"] = job.artifact_run_name
        if job.isolate_remote_workdir and config.remote_workdir:
            remote_kwargs["isolate_remote_workdir"] = True
        if any(
            SCENE_OPTIMIZATION_NODEID_MARKER in nodeid
            for nodeid in job.assigned_nodeids
        ):
            remote_kwargs["deadline_handshake"] = True
        if (
            config.remote_ovperf_command == DEFAULT_REMOTE_OVPERF_COMMAND
            and any(_is_agentic_nodeid(n) for n in job.assigned_nodeids)
        ):
            config = dataclasses.replace(
                config,
                remote_ovperf_command=_DEFAULT_REMOTE_OVPERF_COMMAND_AGENTIC,
            )
        if config.handoff_gate is None and config.reattach and job.assignment_index > 1:
            # Direct SSH's historical reattach setting only applies to its
            # first assignment. GTL supplies the exact per-job flag itself.
            config = dataclasses.replace(config, reattach=False)
        # Agent CLIs are installed only for jobs that run an agentic suite; a
        # plain benchmark gets uv (and the login files the user named).
        if not any(_is_agentic_nodeid(nodeid) for nodeid in job.assigned_nodeids):
            config = dataclasses.replace(config, agent_provisioning=False)
        with _remote_host_shared_setup_context(job.shared_setup):
            return _run_remote_host(
                config=config,
                host=job.worker.host,
                run_name=job.worker.run_name,
                run_id=run_id,
                report_dir=report_dir,
                pytest_args=job.pytest_args,
                **remote_kwargs,
            )


class DummyExecutor:
    """Built-in test executor that runs no real work.

    It acquires a single fake target and synthesizes a contract-conformant
    result (one passed test per assigned nodeid), so the full run/aggregation
    path can be exercised end to end without any real infrastructure.
    """

    name: str = "dummy"
    steps: tuple[StepName, ...] = ()

    def acquire(self, config: RemoteRunConfig) -> tuple[WorkerRun, ...]:
        return (WorkerRun(host="dummy", run_name="dummy", transport="local"),)

    def release(
        self, workers: Sequence[WorkerRun], *, config: RemoteRunConfig
    ) -> None:
        return None

    def run_job(
        self,
        job: WorkerJob,
        *,
        config: RemoteRunConfig,
        report_dir: Path,
        run_id: str,
    ) -> dict[str, Any]:
        tests = [
            {"nodeid": nodeid, "outcome": "passed", "duration": 0.0}
            for nodeid in job.assigned_nodeids
        ]
        remote_report = {
            "schema_version": 2,
            "exitstatus": 0,
            "tests": tests,
            "summary": {
                "total": len(tests),
                "passed": len(tests),
                "failed": 0,
                "skipped": 0,
            },
            "hardware_fingerprint": {"hash": "dummy"},
        }
        return {
            "host": job.worker.host,
            "run_name": job.worker.run_name,
            "transport": job.worker.transport,
            "outcome": "passed",
            "exitstatus": 0,
            "duration": 0.0,
            "errors": [],
            "remote_report": remote_report,
            "hardware_fingerprint": {"hash": "dummy"},
        }


register_executor(SshExecutor())
register_executor(DummyExecutor())


def _run_worker_job(
    job: WorkerJob,
    *,
    config: RemoteRunConfig,
    report_dir: Path,
    run_id: str,
    record_result=None,
) -> dict[str, Any]:
    with _handoff_activity(config):
        executor = get_executor(config.executor_type)
        result: dict[str, Any] | None = None
        preserved = False
        try:
            with _job_assignment_context(job):
                result = executor.run_job(job, config=config, report_dir=report_dir, run_id=run_id)
            _check_job_ran_assignment(job, result)
            result["_artifact_run_name"] = job.artifact_run_name or job.worker.run_name
            if record_result is not None:
                record_result(job.worker.run_name, job.assignment_index, result)
            return result
        except (HandoffCommitted, HandoffOwnershipLost):
            preserved = True
            raise
        finally:
            # A transfer retains local staging and remote ownership. Ordinary
            # failures keep the historical bounded-disk cleanup contract.
            if not preserved and (result is None or result.get("outcome") == "failed"):
                _delete_worker_workspace_archive(job, report_dir)


def _check_job_ran_assignment(job: WorkerJob, result: Any) -> None:
    """Fail a passed job whose report does not list exactly the tests it was assigned.

    This holds whatever ran the job: an executor with its own transport, or a
    worker where the assignment plugin did not take part.
    """
    if not isinstance(result, dict) or result.get("outcome") != "passed":
        return
    report = result.get("remote_report")
    tests = report.get("tests") if isinstance(report, dict) else None
    ran = Counter(
        str(test.get("nodeid")) for test in (tests if isinstance(tests, list) else ()) if isinstance(test, dict)
    )
    assigned = Counter(job.assigned_nodeids)
    errors = []
    if ran - assigned:
        errors.append("job ran tests it was not assigned: " + _nodeid_list(sorted((ran - assigned).elements())))
    if assigned - ran:
        errors.append("assigned test did not run: " + _nodeid_list(sorted((assigned - ran).elements())))
    if errors:
        result.update(outcome="failed", exitstatus=result.get("exitstatus") or 1,
                      errors=[*result.get("errors", ()), *errors])


def _handoff_activity(config):
    return config.handoff_gate.activity() if config.handoff_gate is not None else contextlib.nullcontext()


def _checkpoint_remote_execution(config, workers):
    """Freeze the complete attempt ledger and exact active remote paths.

    Called after the shared admission fence has stopped setup, attempt budgets
    and collection. Remote execution itself continues independently.
    """
    gate = config.handoff_gate
    request = gate.request()
    path = _gtl_queue_state_path(config)
    if request is None or request["phase"] != "preparing" or path is None:
        raise OSError("remote checkpoint requires a current fence")
    try:
        saved = _load_gtl_queue_state(path)
        names = {worker.run_name for worker in workers}
        if len(names) != len(workers) or any(worker.transport != "ssh" for worker in workers):
            raise ValueError("remote worker cohort is not transferable")
        manifests = {}
        for attempt in saved["attempts"]:
            if attempt["worker_run_name"] not in names:
                raise ValueError("attempt belongs to an unknown worker")
            if attempt["state"] == "completed":
                continue
            name = attempt["artifact_run_name"]
            manifest = _read_active_handoff_manifest(config, name)
            manifests[name] = manifest
            _atomic_write_json(path.parent / "reattach-manifests" / (name + ".json"), manifest)
        snapshot = {"schema_version": 1, **{k: request[k] for k in ("operation_id", "generation", "revision")},
                    "workers": [dataclasses.asdict(worker) for worker in workers], "queue": saved, "manifests": manifests}
        private_files = {}
        for private in sorted(path.parent.glob("profile-attempt-*.json")):
            private_files[private.name] = json.loads(private.read_text())
        for name in ("profile-dispatch.json", "analysis-request.json"):
            private = path.parent / name
            if private.exists():
                private_files[name] = json.loads(private.read_text())
        if private_files:
            snapshot["private_files"] = private_files
        snapshot_path = path.parent / "handoff-queue.json"
        _atomic_write_json(snapshot_path, snapshot)
        return {"queue_sha256": "sha256:" + hashlib.sha256(snapshot_path.read_bytes()).hexdigest()}
    except (ValueError, KeyError, TypeError) as exc:
        raise OSError("remote attempt checkpoint is incomplete") from exc


def _read_active_handoff_manifest(config, name):
    manifest = json.loads((config.report_dir / "remotes" / name / "_ovperf_remote/remote-command.json").read_text())
    if (not isinstance(manifest, dict) or manifest.get("detached") is not True
            or any(not isinstance(manifest.get(k), str) or not manifest[k] for k in
                   ("remote_workdir", "remote_report_dir", "remote_temp_dir", "remote_uv_cache_dir"))
            or any(type(manifest.get(k)) not in (int, float) or not math.isfinite(manifest[k])
                   for k in ("run_started_at", "run_deadline"))
            or manifest["run_deadline"] <= manifest["run_started_at"]):
        raise ValueError("active assignment has no durable continuation/deadline")
    return manifest


def _checkpoint_remote_handoff(config, workers, *, executor=None):
    gate = config.handoff_gate
    if gate is None:
        return
    with gate._locked():
        _checkpoint_admitted_remote_handoff(config, workers, executor=executor)


def _checkpoint_admitted_remote_handoff(config, workers, *, executor=None):
    gate = config.handoff_gate
    request = gate.request()
    if request is None or request["phase"] == "aborted":
        return
    if request["generation"] != gate.generation:
        raise HandoffOwnershipLost("remote coordinator generation changed")
    path = gate.root / "runs" / config.handoff_run_id / "handoff-checkpoint.json"
    try:
        ack = json.loads(path.read_text())
    except (OSError, ValueError):
        ack = {}
    acknowledged = isinstance(ack, dict) and ack.get("pid") == os.getpid() and all(
        ack.get(field) == request[field] for field in ("operation_id", "generation", "revision"))
    if request["phase"] == "committed":
        if not acknowledged:
            raise HandoffOwnershipLost("committed transfer has no matching coordinator acknowledgment")
        raise HandoffCommitted()
    if acknowledged:
        return
    try:
        checkpoint = getattr(executor or get_executor(config.executor_type), "checkpoint_handoff", None)
        if checkpoint is None:
            return
        backend = checkpoint(workers, config=config)
        if (not isinstance(backend, dict) or backend.get("schema_version") != 1
                or backend.get("backend") != config.executor_type
                or any(backend.get(k) != request[k] for k in ("operation_id", "generation", "revision"))):
            raise ValueError("backend checkpoint identity does not match the operation")
        evidence = {"backend": backend, **_checkpoint_remote_execution(config, workers)}
        gate.acknowledge(config.handoff_run_id, evidence, expected=request)
    except HandoffOwnershipLost:
        raise
    except (OSError, ValueError):
        # The live coordinator keeps all ownership and retries. The source's
        # bounded prepare will abort without cancelling if no durable ack arrives.
        return


def _verify_handoff_workers(config, snapshot, hosts):
    """Prove the original command still exists before reopening admission.

    Booking/allocation identity alone cannot certify a live coordinator. This
    probe only reads the original supervisor; it never launches or collects.
    """
    from .handoff_checkpoint import report_recovery_stage
    report_recovery_stage("worker_verification")
    for attempt in snapshot["queue"]["attempts"]:
        if attempt["state"] == "completed":
            continue
        manifest = snapshot["manifests"][attempt["artifact_run_name"]]
        host = hosts[attempt["worker_run_name"]]
        report = manifest["remote_report_dir"]
        if config.remote_shell == "powershell":
            poll = _run_powershell_operation(config, host=host,
                remote_script=_windows_detached_poll_script(report, 2**63 - 1),
                operation_root=report, phase="handoff_verify", timeout=10)
            raw = poll.stdout.encode("utf-8")
        else:
            command = _ssh_remote_command(config, host=host,
                remote_script=_remote_detached_poll_script(report, 2**63 - 1))
            poll = _run_tracked_ssh_subprocess(command, timeout=10, text=False)
            raw = poll.stdout or b""
        _, marker, control = raw.rpartition(_DETACHED_CTRL_MARKER.encode())
        status, _, alive = _parse_detached_ctrl(control)
        if poll.returncode or not marker or (status is None and (not alive or time.time() >= manifest["run_deadline"])):
            raise OSError("original remote execution could not be verified")


def _read_handoff_recovery(config):
    """Verify the original checked acknowledgment before touching a backend."""
    from .handoff_checkpoint import report_recovery_stage
    report_recovery_stage("checkpoint_read")
    expected = config.handoff_recovery
    if config.handoff_gate is None or not isinstance(expected, Mapping):
        raise HandoffOwnershipLost("planned recovery identity is missing")
    root = config.handoff_gate.root / "runs" / config.handoff_run_id
    try:
        ack = json.loads((root / "handoff-checkpoint.json").read_text())
        raw = (root / "handoff-queue.json").read_bytes()
        snapshot = json.loads(raw)
        if (not isinstance(ack, dict) or ack.get("schema_version") != 1 or ack.get("kind") != "remote"
                or not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1
                or any(ack.get(k) != expected[k] or snapshot.get(k) != expected[k]
                       for k in ("operation_id", "generation", "revision"))
                or ack["evidence"]["queue_sha256"] != "sha256:" + hashlib.sha256(raw).hexdigest()
                or _load_gtl_queue_state(root / _GTL_QUEUE_STATE_FILE) != snapshot["queue"]):
            raise ValueError("checkpoint changed")
        _verify_handoff_continuation_files(root, snapshot)
        backend = ack["evidence"]["backend"]
        if (not isinstance(backend, dict) or backend.get("schema_version") != 1
                or backend.get("backend") != config.executor_type
                or any(backend.get(k) != expected[k] for k in ("operation_id", "generation", "revision"))):
            raise ValueError("backend checkpoint identity changed")
        return backend, snapshot
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HandoffOwnershipLost("planned remote checkpoint cannot be verified") from exc


def _verify_handoff_continuation_files(root, snapshot):
    for name, manifest in snapshot["manifests"].items():
        if Path(name).name != name or name in {".", ".."} or "\\" in name:
            raise ValueError("invalid assignment")
        if json.loads((root / "reattach-manifests" / (name + ".json")).read_text()) != manifest:
            raise ValueError("manifest changed")
    for name, value in snapshot.get("private_files", {}).items():
        if (name not in {"profile-dispatch.json", "analysis-request.json"}
                and not re.fullmatch(r"profile-attempt-\d+\.json", name, flags=re.ASCII)):
            raise ValueError("invalid private continuation file")
        if json.loads((root / name).read_text()) != value:
            raise ValueError("private continuation checkpoint changed")


def _delete_worker_workspace_archive(job: WorkerJob, report_dir: Path) -> None:
    """Remove the local workspace.tar.gz for a worker, if present."""
    archive_path = (
        report_dir
        / "remotes"
        / (job.artifact_run_name or job.worker.run_name)
        / "_ovperf_remote"
        / _WORKSPACE_ARCHIVE_FILE
    )
    archive_path.unlink(missing_ok=True)


@contextlib.contextmanager
def _remote_host_shared_setup_context(setup: RemoteHostSharedSetup | None):
    previous = getattr(_REMOTE_HOST_SHARED_SETUP_CONTEXT, "setup", None)
    if setup is None:
        yield
        return
    _REMOTE_HOST_SHARED_SETUP_CONTEXT.setup = setup
    try:
        yield
    finally:
        if previous is None:
            try:
                delattr(_REMOTE_HOST_SHARED_SETUP_CONTEXT, "setup")
            except AttributeError:
                pass
        else:
            _REMOTE_HOST_SHARED_SETUP_CONTEXT.setup = previous


def _current_remote_host_shared_setup() -> RemoteHostSharedSetup | None:
    setup = getattr(_REMOTE_HOST_SHARED_SETUP_CONTEXT, "setup", None)
    return setup if isinstance(setup, RemoteHostSharedSetup) else None


@contextlib.contextmanager
def _job_assignment_context(job: WorkerJob | None):
    """Hand the job's assignment to the transport, whatever executor calls it.

    Executors pass ``job.pytest_args`` to ``_run_remote_host`` (or the local
    worker) as before; the node IDs to run travel beside them in this thread.
    ``None`` clears it, for code that must not see the enclosing job's.
    """
    previous = getattr(_JOB_ASSIGNMENT_CONTEXT, "assignment", None)
    _JOB_ASSIGNMENT_CONTEXT.assignment = (
        (tuple(job.assigned_nodeids), tuple(job.collected_nodeids))
        if job is not None and job.assigned_nodeids and job.collected_nodeids
        else None
    )
    try:
        yield
    finally:
        _JOB_ASSIGNMENT_CONTEXT.assignment = previous


def _current_job_assignment() -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The (assigned, collected) node IDs of the job this thread is running, if any."""
    return getattr(_JOB_ASSIGNMENT_CONTEXT, "assignment", None)


def _pop_next_test_for_worker(
    pending: list[CollectedPytestTest],
    *,
    worker: WorkerRun,
    ssh_workers: Sequence[WorkerRun],
    active_jobs: Sequence[WorkerJob],
) -> CollectedPytestTest | None:
    for index, collected_test in enumerate(pending):
        if _worker_can_run_test(
            worker,
            collected_test,
            ssh_workers=ssh_workers,
            active_jobs=active_jobs,
        ):
            return pending.pop(index)
    return None


def _worker_can_run_test(
    worker: WorkerRun,
    collected_test: CollectedPytestTest,
    *,
    ssh_workers: Sequence[WorkerRun],
    active_jobs: Sequence[WorkerJob],
) -> bool:
    if (
        ssh_workers
        and _nodeid_prefers_ssh(collected_test.nodeid)
        and worker.transport != "ssh"
    ):
        return False
    if worker.transport == "ssh":
        return _ssh_parallel_limit_allows_job(collected_test, active_jobs)
    return True


def _ssh_parallel_limit_allows_job(
    collected_test: CollectedPytestTest,
    active_jobs: Sequence[WorkerJob],
) -> bool:
    if not active_jobs:
        return True
    limit = min(
        [collected_test.parallel, *(job.parallel_limit for job in active_jobs)]
    )
    return len(active_jobs) + 1 <= limit


def _worker_job_artifact_run_name(
    worker: WorkerRun,
    *,
    assignment_index: int,
    reserved_run_names: set[str],
) -> str:
    if assignment_index <= 1:
        return worker.run_name
    suffix = assignment_index
    while True:
        candidate = f"{worker.run_name}-{suffix}"
        if candidate not in reserved_run_names:
            return candidate
        suffix += 1


def _merged_worker_results(
    worker_runs: Sequence[WorkerRun],
    *,
    results_by_worker: Mapping[str, Sequence[tuple[int, dict[str, Any]]]],
    report_dir: Path,
) -> list[dict[str, Any]]:
    merged = []
    for worker in worker_runs:
        numbered_results = sorted(
            results_by_worker.get(worker.run_name, ()),
            key=lambda item: item[0],
        )
        if not numbered_results:
            merged.append(
                _skipped_worker_result(
                    worker=worker,
                    report_dir=report_dir,
                    reason="no tests assigned to worker",
                )
            )
            continue
        worker_results = [result for _index, result in numbered_results]
        if len(worker_results) == 1:
            merged.append(worker_results[0])
            continue
        merged.append(
            _merged_worker_result(
                worker,
                worker_results=worker_results,
                report_dir=report_dir,
            )
        )
    return merged


def _merged_worker_result(
    worker: WorkerRun,
    *,
    worker_results: Sequence[dict[str, Any]],
    report_dir: Path,
) -> dict[str, Any]:
    first = dict(worker_results[0])
    errors = [
        error
        for result in worker_results
        for error in result.get("errors", [])
    ]
    outcomes = {str(result.get("outcome") or "failed") for result in worker_results}
    exitstatus = next(
        (
            int(result.get("exitstatus") or 1)
            for result in worker_results
            if int(result.get("exitstatus") or 0) != 0
        ),
        0,
    )
    remote_report = _merged_worker_remote_report(worker_results, exitstatus=exitstatus)
    report_path = first.get("report_path")
    if remote_report is not None:
        report_file = report_dir / _worker_artifact_prefix(worker) / _REMOTE_REPORT_FILE
        report_file.parent.mkdir(parents=True, exist_ok=True)
        previous_report_bytes = None
        try:
            if report_file.is_file() and not report_file.is_symlink() and report_file.stat().st_size <= 8 * 1024**2:
                previous_report_bytes = report_file.read_bytes()
        except OSError as exc:
            logging.getLogger(__name__).warning("could not read capture owning report before merge: %s", exc)
        write_json(report_file, remote_report)
        if previous_report_bytes is not None:
            from .capture import rebind_capture_evidence
            rebind_capture_evidence(report_file, previous_report_bytes)
        report_path = _report_path(report_dir, report_file)

    first.update(
        {
            "host": worker.host,
            "run_name": worker.run_name,
            "transport": worker.transport,
            "outcome": "failed" if "failed" in outcomes else "passed",
            "exitstatus": exitstatus,
            "duration": sum(float(result.get("duration") or 0.0) for result in worker_results),
            "local_report_dir": _report_path(
                report_dir,
                report_dir / _worker_artifact_prefix(worker),
            ),
            "report_path": report_path,
            "hardware_fingerprint": next(
                (
                    result.get("hardware_fingerprint")
                    for result in worker_results
                    if result.get("hardware_fingerprint") is not None
                ),
                None,
            ),
            "errors": errors,
            "remote_report": remote_report,
            "_job_results": list(worker_results),
        }
    )
    return first


def _merged_worker_remote_report(
    worker_results: Sequence[dict[str, Any]],
    *,
    exitstatus: int,
) -> dict[str, Any] | None:
    reports = [
        (result.get("remote_report"), str(result.get("local_report_dir") or ""))
        for result in worker_results
        if isinstance(result.get("remote_report"), dict)
    ]
    if not reports:
        return None
    merged = copy.deepcopy(reports[0][0])
    merged_report_dir = reports[0][1]
    tests = []
    for report, report_dir in reports:
        report_tests = report.get("tests")
        if isinstance(report_tests, list):
            for test in report_tests:
                if not isinstance(test, dict):
                    continue
                copied = copy.deepcopy(test)
                _rebase_artifact_paths(
                    copied,
                    from_dir=report_dir,
                    to_dir=merged_report_dir,
                )
                tests.append(copied)
    summary = Counter(str(test.get("outcome", "failed")) for test in tests)
    merged["exitstatus"] = exitstatus
    merged["summary"] = {
        "total": len(tests),
        "passed": summary.get("passed", 0),
        "failed": summary.get("failed", 0),
        "skipped": summary.get("skipped", 0),
    }
    merged["tests"] = tests
    return merged


def _flattenable_worker_reports(
    worker_runs: Sequence[WorkerRun],
    result: dict[str, Any],
) -> list[tuple[WorkerRun, dict[str, Any], str]]:
    worker = _worker_for_result(worker_runs, result)
    job_results = result.get("_job_results")
    if isinstance(job_results, list) and job_results:
        flattened = []
        for job_result in job_results:
            if not isinstance(job_result, dict):
                continue
            remote_report = job_result.get("remote_report")
            if not isinstance(remote_report, dict):
                continue
            artifact_run_name = str(
                job_result.get("_artifact_run_name") or worker.run_name
            )
            artifact_worker = WorkerRun(
                host=worker.host,
                run_name=artifact_run_name,
                transport=worker.transport,
            )
            flattened.append(
                (worker, remote_report, _worker_artifact_prefix(artifact_worker))
            )
        return flattened

    remote_report = result.get("remote_report")
    if not isinstance(remote_report, dict):
        return []
    artifact_run_name = str(result.get("_artifact_run_name") or worker.run_name)
    artifact_worker = WorkerRun(
        host=worker.host,
        run_name=artifact_run_name,
        transport=worker.transport,
    )
    return [(worker, remote_report, _worker_artifact_prefix(artifact_worker))]


def _worker_for_result(
    worker_runs: Sequence[WorkerRun],
    result: dict[str, Any],
) -> WorkerRun:
    run_name = str(result.get("run_name") or "")
    for worker in worker_runs:
        if worker.run_name == run_name:
            return worker
    return WorkerRun(
        host=str(result.get("host") or run_name or "unknown"),
        run_name=run_name or "unknown",
        transport=str(result.get("transport") or "unknown"),
    )


def _run_local_worker(
    *,
    config: RemoteRunConfig,
    worker: WorkerRun,
    report_dir: Path,
    pytest_args: Sequence[str],
    artifact_run_name: str | None = None,
) -> dict[str, Any]:
    local_host_dir = report_dir / "local" / (artifact_run_name or worker.run_name)
    metadata_dir = local_host_dir / "_ovperf_local"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    report_file = local_host_dir / _REMOTE_REPORT_FILE
    _discard_stale_outputs(local_host_dir)
    command_path = metadata_dir / "local-command.json"
    assignment = _current_job_assignment()
    mismatch: dict[str, Any] = {}
    command_path.write_text(
        json.dumps(
            {
                "host": worker.host,
                "transport": worker.transport,
                "pytest_args": list(pytest_args),
                **({"assigned_nodeids": list(assignment[0])} if assignment else {}),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    emit_phase("running_tests")
    print(f"== ovperf local worker: {worker.host} ==", file=sys.stdout, flush=True)
    run_git = _resolve_run_git_metadata(config)
    plugin = OvPerfPlugin(
        report_dir=local_host_dir,
        report_file=report_file,
        gpu_enabled=config.gpu_enabled,
        gpu_sample_interval=config.gpu_sample_interval,
        measured_repo=(
            run_git.repository if run_git.commit_sha else config.measured_repo
        ),
        measured_commit=run_git.commit_sha or config.measured_commit,
        history_dir=None,
    )
    started = time.perf_counter()
    errors = []
    local_report: dict[str, Any] | None = None
    if config.capture and config.capture != "off":
        # The local worker runs pytest in-process, without Nsight Systems: fail
        # the job instead of passing it without the requested capture.
        exitstatus = 1
        errors.append(
            f"--capture {config.capture} is not supported on the local worker; "
            "use SSH workers (--no-localhost)"
        )
    else:
        # The same selection a remote job loads from its uploaded files.
        selection = AssignmentPlugin(*assignment) if assignment else None
        # The tests run in this thread; they must not take this job's assignment for their own.
        with _worker_event_environment(worker), _job_assignment_context(None):
            exitstatus = int(pytest.main(
                list(pytest_args), plugins=[plugin] if selection is None else [plugin, selection]))
        local_report, report_error = _read_remote_report(report_file)
        if exitstatus != 0:
            errors.append(f"local ovperf exited with {exitstatus}")
        if report_error:
            errors.append(report_error)
        errors.extend(_remote_report_errors(local_report, run_returncode=exitstatus))
        if selection is not None:
            mismatch = mismatch_payload(selection.missing, selection.extra)
            errors.extend(_assignment_mismatch_errors(worker.host, mismatch))
    duration = time.perf_counter() - started
    outcome = "passed" if not errors else "failed"

    return {
        **_assignment_result_fields(assignment, mismatch),
        "host": worker.host,
        "run_name": worker.run_name,
        "transport": worker.transport,
        "outcome": outcome,
        "exitstatus": exitstatus,
        "duration": duration,
        "remote_workdir": None,
        "remote_report_dir": None,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": (
            _report_path(report_dir, report_file)
            if report_file.is_file()
            else None
        ),
        "stdout_path": None,
        "stderr_path": None,
        "command_path": _report_path(report_dir, command_path),
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": (
            local_report.get("hardware_fingerprint")
            if isinstance(local_report, dict)
            else None
        ),
        "errors": errors,
        "remote_report": local_report,
    }


def _assignment_result_fields(
    assignment: tuple[Sequence[str], Sequence[str]] | None,
    mismatch: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """What a job's result says about its assignment (nothing for a job without one)."""
    if assignment is None:
        return {}
    mismatch = mismatch or {}
    return {
        "assigned_nodeids": list(assignment[0]),
        "assignment_missing": list(mismatch.get("missing") or ()),
        "assignment_extra": list(mismatch.get("extra") or ()),
    }


def _discard_stale_outputs(destination: Path) -> None:
    """Remove a worker report and exclusion list left by an earlier run."""
    for name in (_REMOTE_REPORT_FILE, REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST):
        try:
            (destination / name).unlink(missing_ok=True)
        except IsADirectoryError:
            pass


@contextlib.contextmanager
def _worker_event_environment(worker: WorkerRun):
    assignments = {
        WORKER_HOST_ENV: worker.host,
        WORKER_RUN_NAME_ENV: worker.run_name,
        WORKER_TRANSPORT_ENV: worker.transport,
    }
    previous = {name: os.environ.get(name) for name in assignments}
    os.environ.update(assignments)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_remote_host(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    artifact_run_name: str | None = None,
    isolate_remote_workdir: bool = False,
    run_id: str,
    report_dir: Path,
    pytest_args: Sequence[str],
    steps: tuple[StepName, ...] | None = None,
    deadline_handshake: bool = False,
) -> dict[str, Any]:
    _validate_remote_shell(config)
    result = _run_remote_host_attempt(
        config=config,
        host=host,
        run_name=run_name,
        artifact_run_name=artifact_run_name,
        isolate_remote_workdir=isolate_remote_workdir,
        run_id=run_id,
        report_dir=report_dir,
        pytest_args=pytest_args,
        steps=steps,
        deadline_handshake=deadline_handshake,
    )
    if (
        result.get("gpu_preflight_recovery_exhausted") is True
        or result.get("connection_lost") is True
        or (
            config.remote_shell == "powershell"
            and result.get("remote_cleanup_confirmed") is False
        )
    ):
        return result
    # A run that gets far enough reports the worker's own hardware. When it
    # fails before producing a report the fingerprint is missing, so probe the
    # target directly instead of letting aggregation fall back to the
    # orchestrator's hardware (e.g. a scheduler host, not the booked machine).
    existing = result.get("hardware_fingerprint")
    if not (isinstance(existing, dict) and existing):
        probed_hardware = _probe_remote_hardware_fingerprint(config, host)
        if probed_hardware:
            result["hardware_fingerprint"] = probed_hardware
    return result


def _ensure_remote_host_shared_setup(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    remote_workdir: str,
    remote_report_dir: str,
    report_dir: Path,
    metadata_dir: Path,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
    steps: tuple[StepName, ...] | None = None,
) -> RemoteHostSharedSetupResult:
    setup = _current_remote_host_shared_setup()
    if setup is None:
        return _run_remote_host_shared_setup(
            config=config,
            host=host,
            run_name=run_name,
            remote_workdir=remote_workdir,
            remote_report_dir=remote_report_dir,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            gpu_setup=gpu_setup,
            steps=steps,
        )
    provision = _agent_provisioning(config, steps)
    with setup.lock:
        # A provisioned setup also serves plain jobs; a plain one is redone with
        # provisioning when the first job on this host that needs it arrives.
        if setup.result is None or (provision and not setup.provisioned):
            setup.result = _run_remote_host_shared_setup(
                config=config,
                host=host,
                run_name=run_name,
                remote_workdir=remote_workdir,
                remote_report_dir=remote_report_dir,
                report_dir=report_dir,
                metadata_dir=metadata_dir,
                gpu_setup=gpu_setup,
                steps=steps,
            )
            setup.provisioned = provision
        return setup.result


def _ensure_remote_host_gpu_preflight_setup(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteHostGpuPreflightSetupResult:
    if config.remote_shell is not None:
        return RemoteHostGpuPreflightSetupResult(attempts=(), reboot=None)
    setup = _current_remote_host_shared_setup()
    if setup is None:
        return _run_remote_host_gpu_preflight_setup(
            config=config,
            host=host,
            run_name=run_name,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
        )
    with setup.lock:
        if setup.gpu_result is None:
            setup.gpu_result = _run_remote_host_gpu_preflight_setup(
                config=config,
                host=host,
                run_name=run_name,
                report_dir=report_dir,
                metadata_dir=metadata_dir,
            )
        return setup.gpu_result


def _run_remote_host_gpu_preflight_setup(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteHostGpuPreflightSetupResult:
    gpu_preflight_attempts: list[RemoteGpuPreflightResult] = []
    reboot: RemoteRebootResult | None = None

    if config.gpu_enabled:
        _log_remote_gpu_preflight_start(host=host, run_name=run_name, attempt=1)
        first_preflight = _run_remote_gpu_preflight(
            config=config,
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=1,
        )
        gpu_preflight_attempts.append(first_preflight)
        _log_remote_gpu_preflight_result(
            host=host,
            result=first_preflight,
            attempt=1,
        )

        if first_preflight.returncode != 0 or first_preflight.failure_kind is not None:
            if _gpu_preflight_reboot_allowed(config, first_preflight):
                return _recover_remote_host_gpu_preflight(
                    config=config,
                    host=host,
                    run_name=run_name,
                    report_dir=report_dir,
                    metadata_dir=metadata_dir,
                    first_preflight=first_preflight,
                    gpu_preflight_attempts=gpu_preflight_attempts,
                )
            # No reboot: fail the job now with the GPU check's own reason.
            _log_remote_gpu_preflight_final_failure(host=host, result=first_preflight, rebooted=False)
            return RemoteHostGpuPreflightSetupResult(
                attempts=tuple(gpu_preflight_attempts),
                reboot=None,
                recovery_exhausted=True,
                quarantine_eligible=_gpu_preflight_quarantine_eligible(first_preflight),
                last_transport_failure=(
                    first_preflight.failure_reason
                    if first_preflight.failure_kind == "transport"
                    else None
                ),
                last_gpu_failure=(
                    first_preflight.failure_reason
                    if first_preflight.failure_kind not in {None, "transport"}
                    else None
                ),
            )
    return RemoteHostGpuPreflightSetupResult(
        attempts=tuple(gpu_preflight_attempts),
        reboot=reboot,
    )


def _gpu_preflight_reboot_enabled(config: RemoteRunConfig) -> bool:
    # The user's setting, or the executor's default settled before it
    # acquired (_with_executor_reboot_default). Unset means off, so a direct
    # caller of the transport never reboots a machine by accident.
    return bool(getattr(config, "gpu_preflight_reboot", None))


def _gpu_preflight_reboot_allowed(
    config: RemoteRunConfig,
    first_preflight: RemoteGpuPreflightResult,
) -> bool:
    """Reboot only when reboot is on and the worker itself reported the failure.

    Reboot is on when the user turned it on, or by default for an executor that
    declares it books each worker for the run alone. An SSH failure (a timeout, a refused
    connection, a missing local ssh client) says nothing about the worker's
    GPU, so it never leads to a reboot.
    """
    return (
        _gpu_preflight_reboot_enabled(config)
        and first_preflight.reachable
        and first_preflight.failure_kind not in {None, "transport"}
    )


def _recover_remote_host_gpu_preflight(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    report_dir: Path,
    metadata_dir: Path,
    first_preflight: RemoteGpuPreflightResult,
    gpu_preflight_attempts: list[RemoteGpuPreflightResult],
) -> RemoteHostGpuPreflightSetupResult:
    _log_remote_gpu_preflight_reboot_start(
        host=host,
        run_name=run_name,
        reason=first_preflight.failure_reason,
    )
    reboot = _reboot_remote_host(
        config=config,
        host=host,
        report_dir=report_dir,
        metadata_dir=metadata_dir,
    )
    _log_remote_gpu_preflight_reboot_result(host=host, result=reboot)
    _log_remote_gpu_preflight_retry_start(host=host, run_name=run_name)

    recovery_deadline = _remote_command_timeout(max(0.0, config.ssh_collect_timeout_seconds))
    started = time.monotonic()
    deadline = started + recovery_deadline
    recovery_wait = 0.0
    saw_disconnect = False
    last_transport_failure = (
        first_preflight.failure_reason
        if first_preflight.failure_kind == "transport"
        else None
    )
    last_gpu_failure = (
        first_preflight.failure_reason
        if first_preflight.failure_kind not in {None, "transport"}
        else None
    )
    quarantine_eligible = _gpu_preflight_quarantine_eligible(first_preflight)
    reboot_proof: str | None = None

    attempt = 2
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        probe_timeout = min(REMOTE_GPU_PREFLIGHT_PROBE_TIMEOUT_SECONDS, remaining)
        probe_config = dataclasses.replace(
            config,
            ssh_collect_timeout_seconds=probe_timeout,
        )
        _log_remote_gpu_preflight_start(
            host=host,
            run_name=run_name,
            attempt=attempt,
        )
        preflight = _run_remote_gpu_preflight(
            config=probe_config,
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            attempt=attempt,
        )
        probe_finished = time.monotonic()
        if preflight.failure_kind == "transport":
            saw_disconnect = True
            last_transport_failure = preflight.failure_reason
        elif preflight.failure_kind is not None:
            last_gpu_failure = preflight.failure_reason

        reboot_proof = _preflight_reboot_proof(first_preflight, preflight, saw_disconnect, reboot_proof)
        preflight = _confirmed_recovery_preflight(
            first_preflight, preflight, reboot_proof, probe_finished, deadline
        )

        gpu_preflight_attempts.append(preflight)
        _log_remote_gpu_preflight_result(
            host=host,
            result=preflight,
            attempt=attempt,
        )
        if preflight.returncode == 0 and preflight.failure_kind is None:
            return RemoteHostGpuPreflightSetupResult(
                attempts=tuple(gpu_preflight_attempts),
                reboot=reboot,
                reboot_proof=reboot_proof,
                recovery_deadline=recovery_deadline,
                recovery_elapsed=max(0.0, probe_finished - started),
                recovery_wait=recovery_wait,
                quarantine_eligible=quarantine_eligible,
                last_transport_failure=last_transport_failure,
                last_gpu_failure=last_gpu_failure,
            )

        remaining = deadline - probe_finished
        if remaining <= 0:
            break
        sleep_seconds = min(REMOTE_GPU_PREFLIGHT_POLL_INTERVAL_SECONDS, remaining)
        _log_remote_gpu_preflight_reboot_wait(host=host, seconds=sleep_seconds)
        time.sleep(sleep_seconds)
        recovery_wait += sleep_seconds
        attempt += 1

    latest = gpu_preflight_attempts[-1]
    _log_remote_gpu_preflight_final_failure(host=host, result=latest)
    return RemoteHostGpuPreflightSetupResult(
        attempts=tuple(gpu_preflight_attempts),
        reboot=reboot,
        recovery_deadline=recovery_deadline,
        recovery_elapsed=max(0.0, time.monotonic() - started),
        recovery_wait=recovery_wait,
        recovery_exhausted=True,
        reboot_proof=reboot_proof,
        quarantine_eligible=quarantine_eligible,
        last_transport_failure=last_transport_failure,
        last_gpu_failure=last_gpu_failure,
    )


def _preflight_reboot_proof(first_preflight, preflight, saw_disconnect, reboot_proof):
    if reboot_proof is not None:
        return reboot_proof
    if (
        preflight.reachable
        and first_preflight.boot_id is not None
        and preflight.boot_id is not None
        and preflight.boot_id != first_preflight.boot_id
    ):
        reboot_proof = "boot_id_changed"
    elif (
        preflight.reachable
        and (first_preflight.boot_id is None or preflight.boot_id is None)
        and saw_disconnect
    ):
        reboot_proof = "disconnect_reconnect"
    return reboot_proof


def _confirmed_recovery_preflight(first_preflight, preflight, reboot_proof, probe_finished, deadline):
    if preflight.failure_kind is None and (
        reboot_proof is None
        or (
            first_preflight.boot_id is not None
            and preflight.boot_id == first_preflight.boot_id
        )
    ):
        preflight = dataclasses.replace(
            preflight,
            failure_kind="boot_unconfirmed",
            failure_reason="reboot completion could not be confirmed",
        )
    if probe_finished >= deadline and preflight.failure_kind is None:
        preflight = dataclasses.replace(
            preflight,
            failure_kind="recovery_timeout",
            failure_reason="GPU preflight completed after the recovery deadline",
        )

    return preflight


def _run_remote_host_shared_setup(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    remote_workdir: str,
    remote_report_dir: str,
    report_dir: Path,
    metadata_dir: Path,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
    steps: tuple[StepName, ...] | None = None,
) -> RemoteHostSharedSetupResult:

    # The agent CLI tools are only installed for jobs of agentic suites
    # (config.agent_provisioning) whose steps include PROVISION. steps=None
    # (direct callers) keeps the historical "every step" meaning.
    install_agent_tools = _agent_provisioning(config, steps)

    _log_remote_preflight_start(host=host, run_name=run_name)
    preflight = _run_remote_preflight(
        config=config,
        host=host,
        remote_workdir=remote_workdir,
        remote_report_dir=remote_report_dir,
        report_dir=report_dir,
        metadata_dir=metadata_dir,
        install_agent_tools=install_agent_tools,
    )
    _log_remote_preflight_result(host=host, result=preflight)
    preflight_failed = preflight.returncode != 0
    if config.remote_shell == "powershell":
        preflight_failed = preflight_failed or (
            preflight.connection_lost
            or not preflight.remote_cleanup_confirmed
        )
    if preflight_failed:
        return _remote_host_shared_setup_result(
            gpu_setup=gpu_setup,
            preflight=preflight,
            failure="preflight",
        )

    # Render-only backends (no PROVISION step) skip agent auth uploads. Other
    # jobs upload only the login files the user named (none by default).
    if steps is not None and StepName.PROVISION not in steps:
        return _remote_host_shared_setup_result(
            gpu_setup=gpu_setup,
            preflight=preflight,
        )

    shared = _current_remote_host_shared_setup()
    previous = shared.result if shared is not None else None
    if isinstance(previous, RemoteHostSharedSetupResult) and previous.failure is None and previous.agent_home:
        # Redone to install the agent tools: the run's logins are already here.
        return dataclasses.replace(previous, gpu_setup=gpu_setup, preflight=preflight)

    # One folder per run and host, beside the jobs' report folders and never
    # collected. The account's own tool folders are not touched.
    agent_home = posixpath.join(posixpath.dirname(remote_report_dir.rstrip("/")), AGENT_HOME_DIRNAME)
    agent_logins = _agent_logins(config)
    if agent_logins and shared is not None and config.remote_shell is None:
        shared.agent_home = agent_home
    uploads: dict[str, Any] = {}
    for kind, files, log_start, upload, log_result in (
        ("codex", config.codex_auth_files, _log_remote_codex_auth_upload_start,
         _upload_remote_codex_auth, _log_remote_codex_auth_upload_result),
        ("claude", config.claude_auth_files, _log_remote_claude_auth_upload_start,
         _upload_remote_claude_auth, _log_remote_claude_auth_upload_result),
        ("opencode", config.opencode_auth_files, _log_remote_opencode_auth_upload_start,
         _upload_remote_opencode_auth, _log_remote_opencode_auth_upload_result),
    ):
        log_start(host=host, run_name=run_name, **{f"{kind}_auth_files": files})
        result = upload(
            config=config,
            host=host,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
            agent_home=agent_home,
        )
        log_result(host=host, result=result)
        uploads[f"{kind}_auth_upload"] = result
        if result.returncode != 0:
            # Nothing of a failed or partial upload stays; if this removal
            # fails too, the end of the run removes the folder.
            if agent_logins:
                _remove_remote_agent_home(config, host, agent_home)
            return _remote_host_shared_setup_result(
                gpu_setup=gpu_setup,
                preflight=preflight,
                failure=f"{kind}_auth_upload",
                agent_home=agent_home if agent_logins else None,
                **uploads,
            )

    return _remote_host_shared_setup_result(
        gpu_setup=gpu_setup,
        preflight=preflight,
        agent_home=agent_home if agent_logins else None,
        agent_logins=agent_logins,
        **uploads,
    )


AGENT_HOME_DIRNAME = ".agent-home"


def _agent_logins(config: RemoteRunConfig) -> tuple[str, ...]:
    """Which parts of a run's agent home the login files named in ``config`` fill."""
    opencode = [arcname for _, arcname in _opencode_auth_archive_members(config.opencode_auth_files)]
    present = {
        "codex": bool(config.codex_auth_files),
        "claude": bool(config.claude_auth_files),
        "opencode-config": any(name.startswith(_XDG_CONFIG_SUBDIR + "/") for name in opencode),
        "opencode-data": any(not name.startswith(_XDG_CONFIG_SUBDIR + "/") for name in opencode),
    }
    return tuple(name for name, named in present.items() if named)


def _remove_remote_agent_home(config: RemoteRunConfig, host: str, agent_home: str) -> None:
    """Remove a run's agent home after a failed upload (best effort; the end of the run tries again)."""
    try:
        command = _ssh_remote_command(
            config, host=host,
            remote_script=_remote_owned_cleanup_script([agent_home], run_folders=[posixpath.dirname(agent_home)]),
        )
        _run_ssh_command(command, timeout=config.ssh_collect_timeout_seconds)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"ovperf: could not remove the uploaded login files on {host}: {exc}", file=sys.stderr, flush=True)


def _agent_provisioning(config: RemoteRunConfig, steps: tuple[StepName, ...] | None) -> bool:
    return (steps is None or StepName.PROVISION in steps) and bool(getattr(config, "agent_provisioning", True))


def _remote_host_shared_setup_result(
    *,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
    preflight: RemotePreflightResult | None = None,
    codex_auth_upload: RemoteCodexAuthUploadResult | None = None,
    claude_auth_upload: RemoteClaudeAuthUploadResult | None = None,
    opencode_auth_upload: RemoteOpencodeAuthUploadResult | None = None,
    failure: str | None = None,
    agent_home: str | None = None,
    agent_logins: tuple[str, ...] = (),
) -> RemoteHostSharedSetupResult:
    return RemoteHostSharedSetupResult(
        gpu_setup=gpu_setup,
        preflight=preflight or RemotePreflightResult(
            command=(),
            returncode=0,
            script_path="",
            stdout_path="",
            stderr_path="",
        ),
        codex_auth_upload=codex_auth_upload
        or RemoteCodexAuthUploadResult(command=(), returncode=0, stderr_path=None),
        claude_auth_upload=claude_auth_upload
        or RemoteClaudeAuthUploadResult(command=(), returncode=0, stderr_path=None),
        opencode_auth_upload=opencode_auth_upload
        or RemoteOpencodeAuthUploadResult(command=(), returncode=0, stderr_path=None),
        failure=failure,
        agent_home=agent_home,
        agent_logins=agent_logins,
    )


def _read_persisted_remote_command(metadata_dir: Path, config=None) -> dict[str, Any] | None:
    """The remote-command.json the original RUN wrote (remote paths etc.), or None.

    Used by a reattach to recover the exact remote workdir/report dir the
    detached render is using, since those embed a fresh per-invocation uuid that
    re-derivation would not reproduce.

    GTL requires the exact assignment's state-root copy, durable across
    report-dir retention. Direct SSH may use its report-dir copy.
    """
    journal = os.environ.get("OVPERF_GTL_JOURNAL_PATH", "").strip()
    if getattr(config, "handoff_gate", None) is not None or journal:
        state_dir = (config.handoff_gate.root / "runs" / config.handoff_run_id
                     if getattr(config, "handoff_gate", None) is not None else Path(journal).parent)
        artifact_name = metadata_dir.parent.name
        candidate = state_dir / "reattach-manifests" / f"{artifact_name}.json"
    else:
        candidate = metadata_dir / "remote-command.json"
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _run_remote_host_attempt(
    *,
    config: RemoteRunConfig,
    host: str,
    run_name: str,
    artifact_run_name: str | None = None,
    isolate_remote_workdir: bool = False,
    run_id: str,
    report_dir: Path,
    pytest_args: Sequence[str],
    steps: tuple[StepName, ...] | None = None,
    deadline_handshake: bool = False,
) -> dict[str, Any]:
    attempt = _RemoteHostAttempt(
        config=config,
        host=host,
        run_name=run_name,
        artifact_run_name=artifact_run_name,
        isolate_remote_workdir=isolate_remote_workdir,
        run_id=run_id,
        report_dir=report_dir,
        pytest_args=pytest_args,
        steps=steps,
        deadline_handshake=deadline_handshake,
    )
    result = attempt.run()
    # Every result names the run's agent home on the host, also a failed one:
    # the executor's release and a controller that takes the run over read it.
    result["remote_agent_home_dir"] = attempt.remote_agent_home
    return result


class _RemoteHostAttempt:
    def __init__(self, *, config, host, run_name, artifact_run_name, isolate_remote_workdir, run_id, report_dir, pytest_args, steps, deadline_handshake):
        self.config = config
        self.host = host
        self.run_name = run_name
        self.artifact_run_name = artifact_run_name
        self.isolate_remote_workdir = isolate_remote_workdir
        self.run_id = run_id
        self.report_dir = report_dir
        self.pytest_args = pytest_args
        self.steps = steps
        self.deadline_handshake = deadline_handshake
        self.local_host_dir = self.report_dir / "remotes" / (self.artifact_run_name or self.run_name)
        self.metadata_dir = self.local_host_dir / "_ovperf_remote"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

        # Reattach resumes an already-running detached render: skip every remote
        # setup phase (guarded below with success-valued stubs) and poll it to
        # completion. A re-sync would clobber the live render, so this is not
        # optional hardening — it is required for correctness.
        #
        # The GTL executor sets this for the exact active WorkerJob restored from
        # the queue checkpoint, regardless of its assignment index.
        self.reattach = self.config.reattach

        # The node IDs this job runs, handed over by _run_worker_job. A direct
        # caller has none: its pytest arguments then run as they are.
        self.assignment = _current_job_assignment()
        self.assignment_upload = _NO_ASSIGNMENT_UPLOAD
        self.remote_assignment_dir: str | None = None
        self.assignment_mismatch: dict[str, Any] | None = None
        # The run's agent home on this host and the logins it holds, from the shared host setup.
        self.remote_agent_home: str | None = None
        self.agent_logins: tuple[str, ...] = ()

        print(
            f"== ovperf preparing SSH worker: {self.host} ({self.run_name}) ==",
            file=sys.stdout,
            flush=True,
        )

    def _discover_remote_home(self):
        # GTL HOME can cross world-writable task ancestry; use a fresh private
        # /tmp base for its Linux defaults. Other Linux hosts prefer HOME; Windows uses TEMP.
        # Explicit OVPERF_REMOTE_WORKDIR / _REPORT_ROOT overrides are respected,
        # except for the retired drive-root Windows default that can still arrive
        # from a staging config derived by an older deployed main.
        self.windows_report_root_needs_temp = self.config.remote_shell == "powershell" and (
            self.config.remote_report_root
            in {DEFAULT_REMOTE_REPORT_ROOT, WINDOWS_LEGACY_REMOTE_REPORT_ROOT}
        )
        windows_defaults_need_root = self.config.remote_shell == "powershell" and (
            self.config.remote_workdir is None or self.windows_report_root_needs_temp
        )
        if self.reattach:
            self.remote_home = None
        elif windows_defaults_need_root:
            self.remote_home = _probe_remote_windows_temp(self.config, self.host)
        elif self.config.remote_shell == "powershell":
            self.remote_home = None
        elif self.config.executor_type == "gtl" and (
            not self.config.remote_workdir
            or self.config.remote_report_root == DEFAULT_REMOTE_REPORT_ROOT
        ):
            self.remote_home = _create_remote_gtl_private_root(self.config, self.host)
        else:
            self.remote_home = _probe_remote_home(self.config, self.host)
        if (
            self.config.remote_shell == "powershell"
            and not self.reattach
            and self.remote_home is None
            and (
                self.config.remote_workdir is None
                or self.windows_report_root_needs_temp
            )
        ):
            raise RuntimeError(
                "Windows remote execution could not discover a safe user TEMP "
                "path; set explicit writable remote workspace and report roots"
            )

    def _prepare_paths(self):
        self._discover_remote_home()
        if self.remote_home and (
            self.windows_report_root_needs_temp
            or self.config.remote_report_root == DEFAULT_REMOTE_REPORT_ROOT
        ):
            base_subdir = (
                WINDOWS_REMOTE_TEMP_BASE_SUBDIR
                if self.config.remote_shell == "powershell"
                else REMOTE_HOME_BASE_SUBDIR
            )
            self.config = dataclasses.replace(
                self.config,
                remote_report_root=posixpath.join(self.remote_home, base_subdir, "runs"),
            )
        if self.reattach and self.config.remote_shell == "powershell":
            original = _read_persisted_remote_command(self.metadata_dir, self.config)
            if not original or not original.get("remote_workdir"):
                raise HandoffOwnershipLost("Windows remote paths cannot be recovered")
            self.config = dataclasses.replace(self.config, remote_workdir=original["remote_workdir"])
        self.remote_workdir = _remote_workdir(
            self.config,
            run_id=self.run_id,
            run_name=self.run_name,
            artifact_run_name=self.artifact_run_name,
            isolate=self.isolate_remote_workdir,
            remote_home=self.remote_home,
        )
        self.remote_report_dir = _remote_report_dir(
            self.config,
            run_id=self.run_id,
            run_name=self.artifact_run_name or self.run_name,
        )
        self.remote_temp_dir = _remote_temp_dir(self.remote_report_dir)
        self.remote_uv_cache_dir = _remote_uv_cache_dir(self.remote_report_dir)
        self.remote_dotenv_path = _remote_dotenv_path(
            self.config,
            run_id=self.run_id,
            run_name=self.artifact_run_name or self.run_name,
        )
        if self.assignment is not None:
            # In the job's private folder: never collected, removed with it.
            self.remote_assignment_dir = posixpath.join(
                posixpath.dirname(self.remote_dotenv_path), "assignment")
        self._restore_paths()

    def _restore_paths(self):
        if self.reattach:
            # The remote run/report dir embeds a fresh per-invocation
            # `ovperf-<stamp>-<uuid>` (see _remote_run_dir_name), so re-deriving it
            # here yields a DIFFERENT path than the detached render is writing to.
            # Recover the original remote paths from this assignment's command
            # manifest. Polling a re-derived path could target the wrong run.
            self.persisted_paths = _read_persisted_remote_command(self.metadata_dir, self.config)
            required_paths = (
                "remote_workdir", "remote_report_dir",
                "remote_temp_dir", "remote_uv_cache_dir",
            )
            if self.persisted_paths is None or any(
                not isinstance(self.persisted_paths.get(name), str)
                or not self.persisted_paths[name]
                for name in required_paths
            ):
                raise RuntimeError(
                    f"missing remote command manifest for reattached "
                    f"assignment {self.artifact_run_name or self.run_name}"
                )
            self.remote_workdir = self.persisted_paths["remote_workdir"]
            self.remote_report_dir = self.persisted_paths["remote_report_dir"]
            self.remote_temp_dir = self.persisted_paths["remote_temp_dir"]
            self.remote_uv_cache_dir = self.persisted_paths["remote_uv_cache_dir"]
            # Where the running job reads its assignment; a job started before
            # assignments existed has none.
            assignment_dir = self.persisted_paths.get("remote_assignment_dir")
            self.remote_assignment_dir = assignment_dir if isinstance(assignment_dir, str) and assignment_dir else None
            # The running job uses the run's agent home; its result keeps naming
            # the folder so that the end of the run removes it.
            agent_home = self.persisted_paths.get("remote_agent_home_dir")
            self.remote_agent_home = agent_home if isinstance(agent_home, str) and agent_home else None

    def _prepare_gpu_setup(self):
        if self.reattach:
            self.gpu_setup = _REATTACH_SKIPPED_GPU_SETUP
        else:
            self.gpu_setup = _ensure_remote_host_gpu_preflight_setup(
                config=self.config,
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                metadata_dir=self.metadata_dir,
            )
        if self.gpu_setup.recovery_exhausted:
            return _failed_remote_gpu_preflight_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                gpu_setup=self.gpu_setup,
            )


    def _sync_workspace(self):
        if self.reattach:
            self.workspace_sync = _REATTACH_SKIPPED_WORKSPACE_SYNC
        else:
            _log_remote_workspace_sync_start(
                host=self.host,
                run_name=self.run_name,
                remote_workdir=self.remote_workdir,
            )
            workspace_sync_kwargs: dict[str, Any] = {
                "config": self.config,
                "host": self.host,
                "remote_workdir": self.remote_workdir,
                "report_dir": self.report_dir,
                "metadata_dir": self.metadata_dir,
            }
            if self.config.remote_shell == "powershell":
                workspace_sync_kwargs["remote_report_dir"] = self.remote_report_dir
            self.workspace_sync = _sync_remote_workspace(**workspace_sync_kwargs)
            _log_remote_workspace_sync_result(host=self.host, result=self.workspace_sync)
        workspace_sync_failed = self.workspace_sync.returncode != 0
        if self.config.remote_shell == "powershell":
            workspace_sync_failed = workspace_sync_failed or (
                self.workspace_sync.connection_lost
                or not self.workspace_sync.remote_cleanup_confirmed
            )
        if workspace_sync_failed:
            return _failed_remote_workspace_sync_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                workspace_sync=self.workspace_sync,
            )


    def _prepare_host_setup(self):
        if self.reattach:
            self.host_setup = _REATTACH_SKIPPED_HOST_SETUP
        else:
            self.host_setup = _ensure_remote_host_shared_setup(
                config=self.config,
                host=self.host,
                run_name=self.run_name,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                report_dir=self.report_dir,
                metadata_dir=self.metadata_dir,
                gpu_setup=self.gpu_setup,
                steps=self.steps,
            )

        self.preflight = self.host_setup.preflight
        self.codex_auth_upload = self.host_setup.codex_auth_upload
        self.claude_auth_upload = self.host_setup.claude_auth_upload
        self.opencode_auth_upload = self.host_setup.opencode_auth_upload
        if not self.reattach:
            self.remote_agent_home = self.host_setup.agent_home
            self.agent_logins = self.host_setup.agent_logins

        if self.host_setup.failure == "preflight":
            return _failed_remote_preflight_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
            )

        if self.host_setup.failure == "codex_auth_upload":
            return _failed_remote_codex_auth_upload_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
                codex_auth_upload=self.codex_auth_upload,
            )

        if self.host_setup.failure == "claude_auth_upload":
            return _failed_remote_claude_auth_upload_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
                codex_auth_upload=self.codex_auth_upload,
                claude_auth_upload=self.claude_auth_upload,
            )

        if self.host_setup.failure == "opencode_auth_upload":
            return _failed_remote_opencode_auth_upload_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
                codex_auth_upload=self.codex_auth_upload,
                claude_auth_upload=self.claude_auth_upload,
                opencode_auth_upload=self.opencode_auth_upload,
            )


    def _upload_dotenv(self):
        if self.reattach:
            self.dotenv_upload = _REATTACH_SKIPPED_DOTENV
        else:
            _log_remote_dotenv_upload_start(
                host=self.host,
                run_name=self.run_name,
                dotenv_files=self.config.dotenv_files,
                remote_dotenv_path=self.remote_dotenv_path,
            )
            self.dotenv_upload = _upload_remote_dotenv(
                config=self.config,
                host=self.host,
                payload=_dotenv_payload(self.config.dotenv_files),
                remote_dotenv_path=self.remote_dotenv_path,
                report_dir=self.report_dir,
                metadata_dir=self.metadata_dir,
            )
            _log_remote_dotenv_upload_result(host=self.host, result=self.dotenv_upload)

    def _upload_assignment(self):
        # A reattached job already has its files; after a failed .env upload the job does not start.
        if self.reattach or self.remote_assignment_dir is None or self.dotenv_upload.returncode != 0:
            return
        self.assignment_upload = _upload_remote_assignment(
            config=self.config,
            host=self.host,
            files=_assignment_files(self.assignment),
            remote_dir=self.remote_assignment_dir,
            report_dir=self.report_dir,
            metadata_dir=self.metadata_dir,
        )

    def _prepare_after_upload(self):
        # The uploaded .env and assignment are removed by the job's own script
        # when it ends; if the job never starts, remove them here.
        try:
            self._prepare_command()
            self._write_manifest()
        except BaseException:
            self._remove_uploaded_dotenv()
            raise

    def _remove_uploaded_dotenv(self):
        if self.reattach or not (self.dotenv_upload.command or self.assignment_upload.command):
            return
        private_dir = posixpath.dirname(self.remote_dotenv_path)
        try:
            if self.config.remote_shell == "powershell":
                command = _ssh_target(self.config, self.host).command(_windows_rmdir_command(private_dir))
            else:
                remove_assignment = (
                    f"rm -rf -- {shlex.quote(self.remote_assignment_dir)}; " if self.remote_assignment_dir else "")
                command = _ssh_remote_command(
                    self.config, host=self.host,
                    remote_script=(f"{remove_assignment}rm -f -- {shlex.quote(self.remote_dotenv_path)}; "
                                   f"rmdir {shlex.quote(private_dir)} 2>/dev/null; exit 0"),
                )
            _run_ssh_command(command, timeout=self.config.ssh_collect_timeout_seconds)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"ovperf: could not remove the uploaded .env on {self.host}: {exc}", file=sys.stderr, flush=True)

    def _restore_deadline(self):
        if self.reattach and self.config.handoff_gate is not None:
            self.run_started_at = self.persisted_paths.get("run_started_at")
            self.run_deadline = self.persisted_paths.get("run_deadline")
            if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (self.run_started_at, self.run_deadline))
                    or self.run_deadline <= self.run_started_at or time.time() < self.run_started_at):
                raise HandoffOwnershipLost("remote attempt deadline cannot be recovered")
            self.ssh_timeout_seconds = max(0, self.run_deadline - time.time())

    def _prepare_command(self):
        pytest_args = tuple(self.pytest_args)
        if self.remote_assignment_dir is not None:
            # The run's own arguments, with the uploaded plugin loaded first; it
            # reads the job's node IDs from the uploaded assignment file.
            pytest_args = ("-p", ASSIGNMENT_PLUGIN_MODULE, *pytest_args)
        self.remote_commands = _remote_ovperf_phases(
            self.config,
            remote_report_dir=self.remote_report_dir,
            pytest_args=pytest_args,
        )
        self.ssh_timeout_seconds = self.config.ssh_timeout_seconds * len(self.remote_commands)
        self.remote_job_budget_seconds = None
        if self.deadline_handshake:
            self.remote_job_budget_seconds = (
                self.ssh_timeout_seconds
                - REMOTE_SSH_STARTUP_ALLOWANCE_SECONDS
                - REMOTE_SSH_TRANSPORT_GUARD_SECONDS
            )
            if self.remote_job_budget_seconds <= 0:
                raise ValueError(
                    "SSH timeout must exceed the remote startup allowance and "
                    "transport guard."
                )
        self.is_windows = self.config.remote_shell == "powershell"
        self.effective_dotenv_path = (
            self.remote_dotenv_path
            if self.dotenv_upload.command and self.dotenv_upload.returncode == 0
            else None
        )
        self.run_started_at = time.time()
        self.run_deadline = self.run_started_at + self.ssh_timeout_seconds
        self._restore_deadline()
        run_script_builder = (
            _remote_run_script_windows if self.is_windows else _remote_run_script
        )
        run_script_kwargs: dict[str, Any] = {
            "worker_host": self.host,
            "worker_run_name": self.run_name,
            "remote_workdir": self.remote_workdir,
            "remote_report_dir": self.remote_report_dir,
            "remote_commands": self.remote_commands,
            "remote_env_prelude": self.config.remote_env_prelude,
            "remote_pre_auth_prelude": self.config.remote_pre_auth_prelude,
            "remote_dotenv_path": self.effective_dotenv_path,
            "remote_job_budget_seconds": self.remote_job_budget_seconds,
            "detached": self.config.detached_run and not self.is_windows,
        }
        if self.remote_assignment_dir is not None:
            run_script_kwargs["remote_assignment_dir"] = self.remote_assignment_dir
        if self.remote_agent_home and self.agent_logins and not self.is_windows:
            run_script_kwargs["agent_home"] = self.remote_agent_home
            run_script_kwargs["agent_logins"] = self.agent_logins
        if self.is_windows:
            run_script_kwargs["windows_power_plan"] = self.config.windows_power_plan
        elif self.config.remote_run_deadline_epoch_seconds is not None or self.config.detached_run:
            run_script_kwargs["deadline_epoch_seconds"] = min(
                int(self.run_deadline), self.config.remote_run_deadline_epoch_seconds or int(self.run_deadline))
        self.remote_run_script = run_script_builder(**run_script_kwargs)
        self.ssh_command: tuple[str, ...] = ()
        if not self.is_windows:
            self.ssh_command = _ssh_remote_command(
                self.config,
                host=self.host,
                remote_script=self.remote_run_script,
            )


    def _write_manifest(self):
        self.command_path = self.metadata_dir / "remote-command.json"
        self.command_path.write_text(
            json.dumps(
                {
                    "host": self.host,
                    "transport": "ssh",
                    "detached": self.config.detached_run,
                    "run_started_at": self.run_started_at,
                    "run_deadline": self.run_deadline,
                    "workspace_sync_command": list(self.workspace_sync.command),
                    "workspace_sync_archive_path": self.workspace_sync.archive_path,
                    "workspace_sync_stdout_path": self.workspace_sync.stdout_path,
                    "workspace_sync_stderr_path": self.workspace_sync.stderr_path,
                    "preflight_command": list(self.preflight.command),
                    "preflight_script_path": self.preflight.script_path,
                    "preflight_stdout_path": self.preflight.stdout_path,
                    "preflight_stderr_path": self.preflight.stderr_path,
                    "codex_auth_upload_stderr_path": self.codex_auth_upload.stderr_path,
                    "remote_codex_auth_source_paths": [
                        path.as_posix() for path in self.config.codex_auth_files
                    ],
                    "ssh_codex_auth_upload_command": list(self.codex_auth_upload.command),
                    "claude_auth_upload_stderr_path": self.claude_auth_upload.stderr_path,
                    "remote_claude_auth_source_paths": [
                        path.as_posix() for path in self.config.claude_auth_files
                    ],
                    "ssh_claude_auth_upload_command": list(self.claude_auth_upload.command),
                    "opencode_auth_upload_stderr_path": self.opencode_auth_upload.stderr_path,
                    "remote_opencode_auth_source_paths": [
                        path.as_posix() for path in self.config.opencode_auth_files
                    ],
                    "ssh_opencode_auth_upload_command": list(self.opencode_auth_upload.command),
                    "ssh_command": list(self.ssh_command),
                    "pytest_args": list(self.pytest_args),
                    "assigned_nodeids": list(self.assignment[0]) if self.assignment else None,
                    "remote_assignment_dir": self.remote_assignment_dir,
                    "ssh_assignment_upload_command": list(self.assignment_upload.command),
                    "remote_agent_home_dir": self.remote_agent_home,
                    "remote_commands": [list(phase) for phase in self.remote_commands],
                    "remote_dotenv_path": (
                        self.remote_dotenv_path if self.dotenv_upload.command else None
                    ),
                    "remote_dotenv_source_paths": [
                        path.as_posix() for path in self.config.dotenv_files
                    ],
                    "remote_workdir": self.remote_workdir,
                    "remote_report_dir": self.remote_report_dir,
                    "remote_temp_dir": self.remote_temp_dir,
                    "remote_uv_cache_dir": self.remote_uv_cache_dir,
                    "ssh_dotenv_upload_command": list(self.dotenv_upload.command),
                    "ssh_collect_timeout_seconds": self.config.ssh_collect_timeout_seconds,
                    "ssh_timeout_seconds": self.config.ssh_timeout_seconds,
                    "ssh_effective_timeout_seconds": self.ssh_timeout_seconds,
                    "ssh_deadline_handshake": self.deadline_handshake,
                    "ssh_startup_allowance_seconds": (
                        REMOTE_SSH_STARTUP_ALLOWANCE_SECONDS
                        if self.deadline_handshake
                        else None
                    ),
                    "ssh_transport_guard_seconds": (
                        REMOTE_SSH_TRANSPORT_GUARD_SECONDS
                        if self.deadline_handshake
                        else None
                    ),
                    "remote_job_budget_seconds": self.remote_job_budget_seconds,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )


    def _dotenv_failure(self):
        if self.dotenv_upload.returncode != 0:
            return _failed_remote_host_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                command_path=self.command_path,
                remote_commands=self.remote_commands,
                ssh_command=self.ssh_command,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
                auth_uploads=(self.codex_auth_upload, self.claude_auth_upload,
                              self.opencode_auth_upload, self.dotenv_upload),
                errors=[f"remote dotenv upload exited with {self.dotenv_upload.returncode}"],
            )

    def _assignment_failure(self):
        upload = self.assignment_upload
        if upload.returncode != 0:
            result = _failed_remote_host_result(
                host=self.host,
                run_name=self.run_name,
                report_dir=self.report_dir,
                local_host_dir=self.local_host_dir,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
                command_path=self.command_path,
                remote_commands=self.remote_commands,
                ssh_command=self.ssh_command,
                workspace_sync=self.workspace_sync,
                preflight=self.preflight,
                auth_uploads=(self.codex_auth_upload, self.claude_auth_upload,
                              self.opencode_auth_upload, self.dotenv_upload),
                errors=[f"remote assignment upload exited with {upload.returncode}"],
            )
            result.update(
                self._assignment_result(),
                exitstatus=upload.returncode,
                connection_lost=upload.connection_lost,
                remote_cleanup_confirmed=upload.remote_cleanup_confirmed,
                failed_phase=upload.failed_phase,
            )
            return result

    def _assignment_result(self, mismatch=None):
        if self.assignment is None:
            return {}
        return {
            **_assignment_result_fields(self.assignment, mismatch),
            "assignment_upload_stderr_path": self.assignment_upload.stderr_path,
            "assignment_upload_command": list(self.assignment_upload.command),
        }


    def _execute_command(self):
        # `uv run` resolves and installs dependencies before ovperf starts; the
        # remote plugin's first test event flips this to running_tests.
        emit_phase("installing_dependencies")
        print(f"== ovperf running SSH command: {self.host} ==", file=sys.stdout, flush=True)
        # ssh_timeout_seconds budgets one ovperf invocation; a capture run executes
        # two full phases (bench, then capture) in this one ssh session.
        if self.config.detached_run:
            self.run_result = _run_detached_ssh_job(self.config, host=self.host, launch_command=self.ssh_command,
                remote_report_dir=self.remote_report_dir, timeout=self.ssh_timeout_seconds, launch=not self.reattach,
                **({"windows_script": self.remote_run_script, "deadline": self.run_deadline} if self.is_windows else {}))
            self.ssh_command = self.run_result.command
        elif self.is_windows:
            self.run_result = _run_powershell_operation(
                self.config,
                host=self.host,
                remote_script=self.remote_run_script,
                operation_root=self.remote_report_dir,
                phase="run",
                timeout=self.ssh_timeout_seconds,
                ready_marker=REMOTE_JOB_READY_PREFIX if self.deadline_handshake else None,
                startup_timeout=(
                    REMOTE_SSH_STARTUP_ALLOWANCE_SECONDS
                    if self.deadline_handshake
                    else None
                ),
            )
            self.ssh_command = self.run_result.command
        elif self.deadline_handshake:
            self.run_result = _run_ssh_command(
                self.ssh_command,
                timeout=self.ssh_timeout_seconds,
                ready_marker=REMOTE_JOB_READY_PREFIX,
                startup_timeout=REMOTE_SSH_STARTUP_ALLOWANCE_SECONDS,
            )
        else:
            self.run_result = _run_ssh_command(self.ssh_command, timeout=self.ssh_timeout_seconds)

    def _cleanup_windows_private_state(self):
        if not self.is_windows:
            return
        private_cleanup_seen = WINDOWS_PRIVATE_CLEANUP_MARKER in self.run_result.stderr
        if not self.run_result.connection_lost and self.run_result.remote_execution_complete and not private_cleanup_seen:
            private_dir = _remote_private_dir_windows(
                remote_report_dir=self.remote_report_dir,
                remote_dotenv_path=self.effective_dotenv_path,
            )
            cleanup = _run_ssh_command(
                _ssh_target(self.config, self.host).command(
                    _windows_rmdir_command(private_dir)
                ),
                timeout=self.config.ssh_collect_timeout_seconds,
            )
            cleanup_lost = _transport_connection_lost(cleanup)
            cleanup_confirmed = (
                (self.config.detached_run or self.run_result.remote_cleanup_confirmed) and cleanup.returncode == 0
            )
            cleanup_failure_returncode = cleanup.returncode if cleanup.returncode != 0 else 1
            self.run_result = dataclasses.replace(
                self.run_result,
                returncode=(
                    self.run_result.returncode
                    if self.run_result.returncode != 0
                    else cleanup_failure_returncode
                ),
                connection_lost=cleanup_lost,
                remote_cleanup_confirmed=cleanup_confirmed,
                failed_phase=self.run_result.failed_phase or "run.private_cleanup",
                stderr=(
                    self.run_result.stderr
                    + ("\n" if self.run_result.stderr else "")
                    + (
                        "Windows private-state cleanup marker was absent; "
                        f"fallback cleanup exited with {cleanup.returncode}."
                    )
                ),
            )

    def _write_output(self):
        print(
            f"== ovperf SSH command line: {display_command(self.ssh_command)} ==",
            file=sys.stdout,
            flush=True,
        )
        self.power_plan_metadata = None
        if self.is_windows:
            self.power_plan_metadata = _windows_power_plan_result_metadata(
                requested=self.config.windows_power_plan,
                stderr=self.run_result.stderr,
                connection_lost=self.run_result.connection_lost,
            )
            command_metadata = json.loads(self.command_path.read_text(encoding="utf-8"))
            command_metadata["ssh_command"] = list(self.ssh_command)
            command_metadata["windows_private_cleanup_confirmed"] = (
                self.run_result.remote_cleanup_confirmed
            )
            if self.power_plan_metadata is not None:
                command_metadata["windows_power_plan"] = self.power_plan_metadata
            self.command_path.write_text(
                json.dumps(command_metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        self.stdout_path = self.metadata_dir / "ssh-stdout.txt"
        self.stderr_path = self.metadata_dir / "ssh-stderr.txt"
        self.stdout_path.write_text(self.run_result.stdout, encoding="utf-8")
        self.stderr_path.write_text(self.run_result.stderr, encoding="utf-8")


    def _collect_report(self):
        self.remote_report_path = self.local_host_dir / _REMOTE_REPORT_FILE
        # A report left in a reused --report-dir by an earlier run must never
        # stand in for this job's: only what this collection extracts is read.
        _discard_stale_outputs(self.local_host_dir)
        if self.is_windows and (
            self.run_result.connection_lost or not self.run_result.remote_cleanup_confirmed
        ):
            self.collect = RemoteCollectResult(
                command=(),
                returncode=0,
                stderr_path=None,
                archive_path=None,
                connection_lost=self.run_result.connection_lost,
                remote_cleanup_confirmed=False,
                failed_phase=self.run_result.failed_phase or "run.private_cleanup",
            )
            self.remote_report = None
            self.report_error = (
                "Remote report collection skipped because Windows transport or "
                "private-state cleanup was not confirmed."
            )
        else:
            emit_phase("collecting_results")
            print(
                f"== ovperf collecting SSH report: {self.host} ==",
                file=sys.stdout,
                flush=True,
            )
            collect_kwargs: dict[str, Any] = {
                "config": self.config,
                "host": self.host,
                "remote_report_dir": self.remote_report_dir,
                "report_dir": self.report_dir,
                "destination": self.local_host_dir,
                "metadata_dir": self.metadata_dir,
            }
            if self.is_windows:
                collect_kwargs["remote_workdir"] = self.remote_workdir
            if self.config.defer_report_artifacts:
                collect_kwargs["metadata_only"] = True
            _start_remote_collection_budget(self.config.ssh_collect_timeout_seconds)
            self.collect = _collect_remote_report(**collect_kwargs)
            self.remote_report, self.report_error = _read_remote_report(self.remote_report_path)


    def _cleanup_scratch(self):
        self.scratch_cleanup: tuple[RemoteCommandResult, ...] = ()
        self.scratch_cleanup_stdout_path: Path | None = None
        self.scratch_cleanup_stderr_path: Path | None = None
        if (
            self.is_windows
            and self.run_result.remote_cleanup_confirmed
            and self.collect.remote_cleanup_confirmed
            and not self.run_result.connection_lost
            and not self.collect.connection_lost
            # The remote report folder is the only copy until it is collected.
            and self.collect.returncode == 0
            and self.remote_report is not None
        ):
            print(
                f"== ovperf cleaning Windows SSH scratch: {self.host} ==",
                file=sys.stdout,
                flush=True,
            )
            self.scratch_cleanup = _cleanup_remote_windows_scratch(
                self.config,
                host=self.host,
                remote_workdir=self.remote_workdir,
                remote_report_dir=self.remote_report_dir,
            )
            self.scratch_cleanup_stdout_path = self.metadata_dir / "scratch-cleanup-stdout.txt"
            self.scratch_cleanup_stderr_path = self.metadata_dir / "scratch-cleanup-stderr.txt"
            self.scratch_cleanup_stdout_path.write_text(
                "\n".join(result.stdout for result in self.scratch_cleanup),
                encoding="utf-8",
            )
            self.scratch_cleanup_stderr_path.write_text(
                "\n".join(result.stderr for result in self.scratch_cleanup),
                encoding="utf-8",
            )
        self.scratch_cleanup_returncode = next(
            (result.returncode for result in self.scratch_cleanup if result.returncode != 0),
            0,
        )
        self.scratch_cleanup_connection_lost = any(
            result.connection_lost for result in self.scratch_cleanup
        )
        self.scratch_cleanup_confirmed = not self.scratch_cleanup or (
            len(self.scratch_cleanup) == 2
            and all(result.remote_cleanup_confirmed for result in self.scratch_cleanup)
        )


    def _result_errors(self):
        self.errors = []
        if self.run_result.handshake_error:
            self.errors.append(self.run_result.handshake_error)
        elif self.run_result.returncode != 0:
            self.errors.append(f"remote ovperf exited with {self.run_result.returncode}")
        if self.collect.returncode != 0:
            self.errors.append(f"remote report collection exited with {self.collect.returncode}")
        if self.report_error:
            self.errors.append(self.report_error)
        if self.scratch_cleanup_returncode != 0:
            self.errors.append(
                f"Windows remote scratch cleanup exited with {self.scratch_cleanup_returncode}"
            )
        elif not self.scratch_cleanup_confirmed:
            self.errors.append("Windows remote scratch cleanup was not confirmed")
        self.errors.extend(_remote_report_errors(self.remote_report, run_returncode=self.run_result.returncode))
        # The assignment plugin's marker line: on stderr of an inline job, in the log of a detached one.
        self.assignment_mismatch = mismatch_from_output(self.run_result.stderr) or mismatch_from_output(
            self.run_result.stdout)
        if self.assignment_mismatch:
            self.errors.extend(_assignment_mismatch_errors(self.host, self.assignment_mismatch))
        self.outcome = "passed" if not self.errors else "failed"


    def _result(self):
        result = {
            "host": self.host,
            "run_name": self.run_name,
            "transport": "ssh",
            "outcome": self.outcome,
            "exitstatus": self.run_result.returncode,
            "duration": self.run_result.duration,
            "remote_workdir": self.remote_workdir,
            "remote_report_dir": self.remote_report_dir,
            "remote_temp_dir": self.remote_temp_dir,
            "remote_uv_cache_dir": self.remote_uv_cache_dir,
            "local_report_dir": _report_path(self.report_dir, self.local_host_dir),
            "report_path": (
                _report_path(self.report_dir, self.remote_report_path)
                if self.remote_report_path.is_file()
                else None
            ),
            "stdout_path": _report_path(self.report_dir, self.stdout_path),
            "stderr_path": _report_path(self.report_dir, self.stderr_path),
            "command_path": _report_path(self.report_dir, self.command_path),
            "workspace_sync_command": list(self.workspace_sync.command),
            "workspace_sync_archive_path": self.workspace_sync.archive_path,
            "workspace_sync_stdout_path": self.workspace_sync.stdout_path,
            "workspace_sync_stderr_path": self.workspace_sync.stderr_path,
            "preflight_command": list(self.preflight.command),
            "preflight_script_path": self.preflight.script_path,
            "preflight_stdout_path": self.preflight.stdout_path,
            "preflight_stderr_path": self.preflight.stderr_path,
            "codex_auth_upload_stderr_path": self.codex_auth_upload.stderr_path,
            "claude_auth_upload_stderr_path": self.claude_auth_upload.stderr_path,
            "opencode_auth_upload_stderr_path": self.opencode_auth_upload.stderr_path,
            "collect_stderr_path": self.collect.stderr_path,
            "archive_path": self.collect.archive_path,
            "archive_excluded_files_path": self.collect.excluded_files_path,
            "archive_excluded_files_count": self.collect.excluded_files_count,
            "archive_excluded_files": list(self.collect.excluded_files),
            "dotenv_upload_stderr_path": self.dotenv_upload.stderr_path,
            "remote_commands": [list(phase) for phase in self.remote_commands],
            "ssh_command": list(self.ssh_command),
            "collect_command": list(self.collect.command),
            "scratch_cleanup_commands": [
                list(cleanup.command) for cleanup in self.scratch_cleanup
            ],
            "scratch_cleanup_stdout_path": (
                _report_path(self.report_dir, self.scratch_cleanup_stdout_path)
                if self.scratch_cleanup_stdout_path is not None
                else None
            ),
            "scratch_cleanup_stderr_path": (
                _report_path(self.report_dir, self.scratch_cleanup_stderr_path)
                if self.scratch_cleanup_stderr_path is not None
                else None
            ),
            "codex_auth_upload_command": list(self.codex_auth_upload.command),
            "claude_auth_upload_command": list(self.claude_auth_upload.command),
            "opencode_auth_upload_command": list(self.opencode_auth_upload.command),
            "dotenv_upload_command": list(self.dotenv_upload.command),
            "connection_lost": (
                self.run_result.connection_lost
                or self.collect.connection_lost
                or self.scratch_cleanup_connection_lost
            ),
            "remote_cleanup_confirmed": (
                self.run_result.remote_cleanup_confirmed
                and self.collect.remote_cleanup_confirmed
                and self.scratch_cleanup_confirmed
            ),
            "failed_phase": (
                self.run_result.failed_phase
                or self.collect.failed_phase
                or ("scratch_cleanup" if not self.scratch_cleanup_confirmed else None)
            ),
            "hardware_fingerprint": (
                self.remote_report.get("hardware_fingerprint")
                if isinstance(self.remote_report, dict)
                else None
            ),
            "errors": self.errors,
            "remote_report": self.remote_report,
        }
        result.update(self._assignment_result(self.assignment_mismatch))
        if self.power_plan_metadata is not None:
            result["windows_power_plan"] = self.power_plan_metadata
            result["power_plan_cleanup_confirmed"] = self.power_plan_metadata[
                "cleanup_confirmed"
            ]
        if self.host_setup.gpu_setup.attempts:
            _add_gpu_preflight_metadata(
                result,
                gpu_setup=self.host_setup.gpu_setup,
            )
        return result

    def run(self):
        self._prepare_paths()
        for setup in (self._prepare_gpu_setup, self._sync_workspace, self._prepare_host_setup):
            failure = setup()
            if failure is not None:
                return failure
        self._upload_dotenv()
        self._upload_assignment()
        self._prepare_after_upload()
        failure = self._dotenv_failure() or self._assignment_failure()
        if failure is not None:
            self._remove_uploaded_dotenv()
            return failure
        self._execute_command()
        self._cleanup_windows_private_state()
        self._write_output()
        self._collect_report()
        self._cleanup_scratch()
        self._result_errors()
        return self._result()


def _normalized_group_name(name: str) -> str:
    # Group names compare like package names (PEP 735), as uv compares them.
    return re.sub(r"[-_.]+", "-", name).lower()


def _project_dependency_groups(root: Path) -> frozenset[str] | None:
    """Normalized names in the project's [dependency-groups] table, or None when unknown."""
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: read the table's keys directly.
        match = re.search(r"(?ms)^\[dependency-groups\][ \t]*(?:#[^\n]*)?$(.*?)(?=^[ \t]*\[|\Z)", text)
        if match is None:
            # Another layout (an inline table, dotted keys): keep the command.
            return None if "dependency-groups" in text else frozenset()
        return frozenset(
            _normalized_group_name(name)
            for name in re.findall(r'(?m)^[ \t]*"?([A-Za-z0-9][A-Za-z0-9._-]*)"?[ \t]*=', match.group(1))
        )
    try:
        groups = tomllib.loads(text).get("dependency-groups")
    except tomllib.TOMLDecodeError:
        return None
    if not isinstance(groups, dict):
        return frozenset()
    return frozenset(_normalized_group_name(str(name)) for name in groups)


def _remote_command_for_project(command: str, root: Path) -> str:
    """The default worker command without dependency groups the project lacks.

    The defaults ask uv for the ovperf workspace's ``perf`` (and ``agentic``)
    groups; uv refuses a group the synced project does not define, so the
    defaults drop those groups for other projects. A custom command is kept.
    """
    if command not in {DEFAULT_REMOTE_OVPERF_COMMAND, _DEFAULT_REMOTE_OVPERF_COMMAND_AGENTIC}:
        return command
    groups = _project_dependency_groups(root)
    if groups is None:
        return command
    tokens = shlex.split(command)
    kept: list[str] = []
    index = 0
    while index < len(tokens):
        if (tokens[index] == "--group" and index + 1 < len(tokens)
                and _normalized_group_name(tokens[index + 1]) not in groups):
            index += 2
            continue
        kept.append(tokens[index])
        index += 1
    return shlex.join(kept)


def _remote_ovperf_command(
    config: RemoteRunConfig,
    *,
    remote_report_dir: str,
    pytest_args: Sequence[str],
    capture: str | None = None,
    run_git: GitMetadata | None = None,
) -> tuple[str, ...]:
    command = tuple(shlex.split(_remote_command_for_project(config.remote_ovperf_command, Path.cwd().resolve())))
    if not command:
        raise ValueError("remote ovperf command must not be empty")
    args = [
        *command,
        "--report-dir",
        remote_report_dir,
        "--no-history",
        "--gpu-sample-interval",
        f"{config.gpu_sample_interval:g}",
    ]
    if not config.gpu_enabled:
        args.append("--no-gpu")
    _append_remote_capture_options(args, config, capture)
    if run_git is None:
        run_git = _resolve_run_git_metadata(config)
    if run_git.commit_sha:
        if run_git.repository:
            args.extend(["--measured-repo", run_git.repository])
        args.extend(["--measured-commit", run_git.commit_sha])
    versions = config.ovphysx_sdk_selection.ovlib_versions if config.ovphysx_sdk_selection else config.ovlib_versions
    if versions is not None:
        args.extend(
            [
                "--ovlib-versions",
                canonical_ovlib_versions_json(versions),
            ]
        )
    if config.ovphysx_sdk_selection is not None:
        args.extend(["--ovphysx-sdk-selection", config.ovphysx_sdk_selection.to_json()])
    if config.github_sources:
        args.extend(["--github-sources", canonical_github_sources_json(config.github_sources)])
    if pytest_args:
        args.extend(["--", *pytest_args])
    return tuple(args)


def _append_remote_capture_options(args, config, capture):
    if capture:
        # A capture phase wraps its pytest session in nsys and self-nests the
        # Nsight output under the report dir's nsys/ subtree, which is collected
        # back like any other artifact.
        args.extend(["--capture", capture])
        if config.capture_gpu_metrics:
            # GPU hardware metrics need root; the worker's ovperf runs its
            # capture under the box's passwordless sudo.
            args.append("--capture-gpu-metrics")
        if config.capture_cpu_sampling is not None:
            args.append("--capture-cpu-sampling" if config.capture_cpu_sampling else "--no-capture-cpu-sampling")


def _remote_ovperf_phases(
    config: RemoteRunConfig,
    *,
    remote_report_dir: str,
    pytest_args: Sequence[str],
) -> tuple[tuple[str, ...], ...]:
    """The ordered ovperf invocations the worker runs, mirroring the CI perf job.

    The worker always runs a clean benchmark pass whose report is the
    authoritative result at the top of the report dir. When capture is
    requested we add a second, explicit ``--capture`` pass: it self-nests its
    Nsight output under the report dir's ``nsys/`` subtree, so the clean numbers
    are never overwritten, and the ovlib wheels the benchmark pass installed on
    the fresh worker are already present when capture setup needs them.
    """
    # Resolved once so both phases are stamped with the same measured commit
    # (resolution can shell out to git or the network).
    run_git = _resolve_run_git_metadata(config)
    bench = _remote_ovperf_command(
        config,
        remote_report_dir=remote_report_dir,
        pytest_args=pytest_args,
        run_git=run_git,
    )
    phases = [bench]
    if config.capture and config.capture != "off":
        phases.append(_remote_ovperf_command(
            config,
            remote_report_dir=remote_report_dir,
            pytest_args=pytest_args,
            capture=config.capture,
            run_git=run_git,
        ))
    return tuple(phases)


def _remote_phases_command(
    worker_environment: str,
    remote_commands: Sequence[Sequence[str]],
    *,
    deadline_epoch_seconds: int | None = None,
) -> str:
    """One shell command running every ovperf phase, in order, unconditionally.

    Each phase carries the worker-identity env inline. A later phase still runs
    when an earlier one fails — a capture pass is most valuable exactly when the
    benchmark regressed — and the command's exit status is the first failing
    phase's, so a failed bench or a failed capture is reported, never silently
    skipped or swallowed.
    """
    phases = []
    for phase in remote_commands:
        command = f"{worker_environment} {shlex.join(phase)}"
        if deadline_epoch_seconds is not None:
            command = (
                f"ovperf_remaining=$(({int(deadline_epoch_seconds)} - $(date +%s))); "
                'if [ "$ovperf_remaining" -gt 0 ]; then '
                f"timeout {REMOTE_DEADLINE_TIMEOUT_ARGS} "
                f"sh -c {shlex.quote(command)}; else (exit 124); fi"
            )
        phases.append(command)
    if not phases:
        raise ValueError("remote run requires at least one ovperf phase")
    if len(phases) == 1:
        return phases[0]
    steps = ["ovperf_run_status=0"]
    for phase in phases:
        steps.append(
            f"{phase} || {{ ovperf_phase_status=$?; "
            '[ "$ovperf_run_status" -ne 0 ] || '
            "ovperf_run_status=$ovperf_phase_status; }"
        )
    steps.append('(exit "$ovperf_run_status")')
    return "{ " + "; ".join(steps) + "; }"



WINDOWS_PRIVATE_CLEANUP_MARKER = "OVPERF_WINDOWS_PRIVATE_CLEANUP=ok"
WINDOWS_POWER_PLAN_HIGH_PERFORMANCE = "high_performance"
WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
WINDOWS_POWER_PLAN_SAVED_MARKER = "OVPERF_WINDOWS_POWER_PLAN_SAVED="
WINDOWS_POWER_PLAN_ACTIVE_MARKER = "OVPERF_WINDOWS_POWER_PLAN_ACTIVE="
WINDOWS_POWER_PLAN_RESTORED_MARKER = "OVPERF_WINDOWS_POWER_PLAN_RESTORED="
_WINDOWS_POWER_SCHEME_GUID_PATTERN = (
    r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
)


def _windows_power_plan_marker_guid(stderr: str, marker: str) -> str | None:
    matches = re.findall(
        rf"(?im)^{re.escape(marker)}({_WINDOWS_POWER_SCHEME_GUID_PATTERN})\r?$",
        stderr,
    )
    if len(matches) != 1:
        return None
    return matches[0].lower()


def _windows_power_plan_result_metadata(
    *,
    requested: str | None,
    stderr: str,
    connection_lost: bool,
) -> dict[str, Any] | None:
    if requested is None:
        return None
    saved_guid = _windows_power_plan_marker_guid(
        stderr, WINDOWS_POWER_PLAN_SAVED_MARKER
    )
    active_guid = _windows_power_plan_marker_guid(
        stderr, WINDOWS_POWER_PLAN_ACTIVE_MARKER
    )
    restored_guid = _windows_power_plan_marker_guid(
        stderr, WINDOWS_POWER_PLAN_RESTORED_MARKER
    )
    cleanup_confirmed = (
        not connection_lost
        and saved_guid is not None
        and restored_guid == saved_guid
    )
    return {
        "requested": requested,
        "saved_guid": saved_guid,
        "active_guid": active_guid,
        "restored_guid": restored_guid,
        "cleanup_confirmed": cleanup_confirmed,
    }


def _windows_power_plan_scripts(
    power_plan: str | None,
) -> tuple[str, str, str]:
    if power_plan is None:
        return "", "", ""
    if power_plan != WINDOWS_POWER_PLAN_HIGH_PERFORMANCE:
        raise ValueError(f"unsupported Windows power plan: {power_plan!r}")

    preamble = f"""\
function Get-OvperfActivePowerSchemeGuid {{
    $ovperfPowerCfgOutput = @(& powercfg /getactivescheme)
    $ovperfPowerCfgStatus = $LASTEXITCODE
    if ($null -eq $ovperfPowerCfgStatus -or $ovperfPowerCfgStatus -ne 0) {{
        throw 'powercfg /getactivescheme failed'
    }}
    $ovperfPowerCfgText = [string]::Join("`n", [string[]]$ovperfPowerCfgOutput)
    $ovperfPowerCfgMatches = [regex]::Matches(
        $ovperfPowerCfgText,
        '(?i)(?<![0-9a-f]){_WINDOWS_POWER_SCHEME_GUID_PATTERN}(?![0-9a-f])'
    )
    if ($ovperfPowerCfgMatches.Count -ne 1) {{
        throw 'powercfg /getactivescheme did not return exactly one GUID'
    }}
    return $ovperfPowerCfgMatches[0].Value.ToLowerInvariant()
}}
$ovperfPowerPlanRequested = {_powershell_literal(power_plan)}
$ovperfPowerPlanSavedGuid = $null
$ovperfPowerPlanActiveGuid = $null
$ovperfPowerPlanRestoredGuid = $null
$ovperfPowerPlanCleanupConfirmed = $false
"""
    setup = f"""\
$ovperfPowerPlanSavedGuid = Get-OvperfActivePowerSchemeGuid
[Console]::Error.WriteLine(
    '{WINDOWS_POWER_PLAN_SAVED_MARKER}' + $ovperfPowerPlanSavedGuid
)
& powercfg /setactive SCHEME_MIN
if ($null -eq $LASTEXITCODE -or $LASTEXITCODE -ne 0) {{
    throw 'powercfg /setactive SCHEME_MIN failed'
}}
$ovperfPowerPlanActiveGuid = Get-OvperfActivePowerSchemeGuid
if (-not [string]::Equals(
    $ovperfPowerPlanActiveGuid,
    '{WINDOWS_HIGH_PERFORMANCE_SCHEME_GUID}',
    [StringComparison]::OrdinalIgnoreCase
)) {{
    throw 'High Performance power scheme activation could not be verified'
}}
[Console]::Error.WriteLine(
    '{WINDOWS_POWER_PLAN_ACTIVE_MARKER}' + $ovperfPowerPlanActiveGuid
)
"""
    cleanup = f"""\
    try {{
        if ($null -eq $ovperfPowerPlanSavedGuid) {{
            throw 'the initial Windows power scheme GUID was not captured'
        }}
        & powercfg /setactive $ovperfPowerPlanSavedGuid
        if ($null -eq $LASTEXITCODE -or $LASTEXITCODE -ne 0) {{
            throw 'restoring the initial Windows power scheme failed'
        }}
        $ovperfPowerPlanRestoredGuid = Get-OvperfActivePowerSchemeGuid
        if (-not [string]::Equals(
            $ovperfPowerPlanRestoredGuid,
            $ovperfPowerPlanSavedGuid,
            [StringComparison]::OrdinalIgnoreCase
        )) {{
            throw 'restoring the initial Windows power scheme could not be verified'
        }}
        $ovperfPowerPlanCleanupConfirmed = $true
        [Console]::Error.WriteLine(
            '{WINDOWS_POWER_PLAN_RESTORED_MARKER}' + $ovperfPowerPlanRestoredGuid
        )
    }} catch {{
        $ovperfCleanupStatus = 1
        [Console]::Error.WriteLine(
            'ovperf Windows power-plan cleanup failed: ' +
            $_.Exception.GetType().Name
        )
    }}
"""
    return preamble, setup, cleanup


def _remote_worker_environment_windows(
    *,
    worker_host: str,
    worker_run_name: str,
) -> dict[str, str]:
    return {
        WORKER_HOST_ENV: worker_host,
        WORKER_RUN_NAME_ENV: worker_run_name,
        WORKER_TRANSPORT_ENV: "ssh",
        **dict(_launcher_build_assignments()),
    }


def _powershell_native_command(command: Sequence[str]) -> str:
    if not command:
        raise ValueError("Windows native command must not be empty")
    return "& " + " ".join(
        _powershell_native_argument(str(argument)) for argument in command
    )


def _powershell_native_argument(value: str) -> str:
    r"""Render one lossless Windows PowerShell 5.1 native argument.

    The legacy native binder joins parsed arguments into one
    ProcessStartInfo.Arguments string and removes unescaped double quotes.
    Escape each literal quote for the underlying Windows argv parser, doubling
    any immediately preceding backslashes so the original value is preserved.
    PowerShell itself does not interpret these backslashes as escapes.
    """
    sections = value.split('"')
    for index, section in enumerate(sections[:-1]):
        backslashes = len(section) - len(section.rstrip("\\"))
        sections[index] = section + "\\" * (backslashes + 1)
    return _powershell_literal('"'.join(sections))


def _windows_phase_command(
    phase: Sequence[str],
    *,
    remote_dotenv_path: str | None,
) -> tuple[str, ...]:
    command = tuple(str(argument) for argument in phase)
    if not command:
        raise ValueError("remote run requires non-empty ovperf phases")
    if remote_dotenv_path is None:
        return command
    if len(command) < 2 or command[0] != "uv" or command[1] != "run":
        raise ValueError("Windows dotenv injection requires a 'uv run' command")
    return (*command[:2], "--env-file", remote_dotenv_path, *command[2:])


def _remote_phases_command_windows(
    worker_environment: Mapping[str, str],
    remote_commands: Sequence[Sequence[str]],
    *,
    remote_dotenv_path: str | None = None,
) -> str:
    """Run every Windows ovperf phase and preserve the first native failure."""
    if not remote_commands:
        raise ValueError("remote run requires at least one ovperf phase")
    lines = ["$ovperfRunStatus = 0"]
    for name, value in worker_environment.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            raise ValueError(f"unsafe Windows worker environment name: {name!r}")
        lines.append(f"$env:{name} = {_powershell_literal(value)}")
    for phase in remote_commands:
        command = _windows_phase_command(
            phase,
            remote_dotenv_path=remote_dotenv_path,
        )
        lines.extend(
            [
                "$ovperfPhaseStatus = 0",
                "try {",
                f"    {_powershell_native_command(command)}",
                "    if ($null -ne $LASTEXITCODE) {",
                "        $ovperfPhaseStatus = [int]$LASTEXITCODE",
                "    }",
                "} catch {",
                "    $ovperfPhaseStatus = 1",
                "    [Console]::Error.WriteLine("
                "'ovperf Windows phase failed: ' + "
                "$_.Exception.GetType().Name)",
                "}",
                "if ($ovperfPhaseStatus -ne 0 -and $ovperfRunStatus -eq 0) {",
                "    $ovperfRunStatus = $ovperfPhaseStatus",
                "}",
            ]
        )
    return "\n".join(lines)


def _remote_job_ready_handshake_windows(job_budget_seconds: float) -> str:
    if job_budget_seconds <= 0:
        raise ValueError("remote job budget must be positive")
    code = (
        "import time; "
        f"print(time.monotonic() + {job_budget_seconds!r})"
    )
    return "\n".join(
        [
            f"$ovperfDeadline = & uv run --no-project python -I -c "
            f"{_powershell_literal(code)}",
            "if ($LASTEXITCODE -ne 0) { "
            "throw 'ovperf Windows deadline initialization failed' }",
            f"$env:{WORKER_JOB_DEADLINE_ENV} = [string]$ovperfDeadline",
            f"[Console]::Out.WriteLine("
            f"{_powershell_literal(REMOTE_JOB_READY_PREFIX)} + $ovperfDeadline)",
        ]
    )


def _remote_private_dir(
    *,
    remote_report_dir: str,
    remote_dotenv_path: str | None,
) -> str:
    """The job's private folder beside its report folder (never collected)."""
    if remote_dotenv_path is not None:
        return posixpath.dirname(remote_dotenv_path)
    report_parent = posixpath.dirname(remote_report_dir)
    report_name = posixpath.basename(remote_report_dir.rstrip("/"))
    return posixpath.join(report_parent, f".{report_name}-private")


_remote_private_dir_windows = _remote_private_dir


def _windows_assignment_environment(remote_assignment_dir: str | None) -> list[str]:
    """PowerShell lines that make the uploaded plugin importable and name the job's assignment file."""
    if not remote_assignment_dir:
        return []
    folder = _powershell_literal(remote_assignment_dir)
    assignment_file = _powershell_literal(posixpath.join(remote_assignment_dir, ASSIGNMENT_FILE_NAME))
    return [
        f"$env:{ASSIGNMENT_FILE_ENV} = {assignment_file}",
        "if ([string]::IsNullOrEmpty($env:PYTHONPATH)) { "
        f"$env:PYTHONPATH = {folder} }} else {{ "
        f"$env:PYTHONPATH = {folder} + [IO.Path]::PathSeparator + $env:PYTHONPATH }}",
    ]


def _remote_run_script_windows(
    *,
    worker_host: str,
    worker_run_name: str,
    remote_workdir: str,
    remote_report_dir: str,
    remote_commands: Sequence[Sequence[str]],
    remote_env_prelude: str | None = None,
    remote_pre_auth_prelude: str | None = None,
    remote_dotenv_path: str | None = None,
    remote_job_budget_seconds: float | None = None,
    windows_power_plan: str | None = None,
    detached: bool = False,
    remote_assignment_dir: str | None = None,
) -> str:
    """PowerShell equivalent of the POSIX worker setup and phase runner."""
    if detached:
        raise ValueError(
            "the inline Windows run script does not detach; detached Windows runs use "
            "_windows_detached_launch_script"
        )
    power_plan_preamble, power_plan_setup, power_plan_cleanup = (
        _windows_power_plan_scripts(windows_power_plan)
    )
    private_dir = _remote_private_dir_windows(
        remote_report_dir=remote_report_dir,
        remote_dotenv_path=remote_dotenv_path,
    )
    uv_credentials_dir = posixpath.join(private_dir, "uv-credentials")
    temp_dir = _remote_temp_dir(remote_report_dir)
    uv_cache_dir = _remote_uv_cache_dir(remote_report_dir)
    phases = _remote_phases_command_windows(
        _remote_worker_environment_windows(
            worker_host=worker_host,
            worker_run_name=worker_run_name,
        ),
        remote_commands,
        remote_dotenv_path=remote_dotenv_path,
    )
    setup_lines = [
        f"$ovperfUvCredentialsDir = {_powershell_literal(uv_credentials_dir)}",
        f"$ovperfWorkdir = {_powershell_literal(remote_workdir)}",
        f"$ovperfReportDir = {_powershell_literal(remote_report_dir)}",
        f"$ovperfPrivateDir = {_powershell_literal(private_dir)}",
        "$ovperfUserProfile = [Environment]::GetFolderPath('UserProfile')",
        "$ovperfLocalBin = Join-Path $ovperfUserProfile '.local\\bin'",
        "$ovperfUvPath = Join-Path $ovperfLocalBin 'uv.exe'",
        "if (-not (Test-Path -LiteralPath $ovperfUvPath -PathType Leaf)) { "
        "throw 'ovperf Windows run: preflight uv.exe is unavailable' }",
        "$env:PATH = $ovperfLocalBin + [IO.Path]::PathSeparator + "
        "[string]$env:PATH",
        "$ovperfDotenvPath = "
        + (
            _powershell_literal(remote_dotenv_path)
            if remote_dotenv_path is not None
            else "$null"
        ),
        f"$env:TMPDIR = {_powershell_literal(temp_dir)}",
        f"$env:TEMP = {_powershell_literal(temp_dir)}",
        f"$env:TMP = {_powershell_literal(temp_dir)}",
        f"$env:UV_CACHE_DIR = {_powershell_literal(uv_cache_dir)}",
        "$env:UV_CREDENTIALS_DIR = $ovperfUvCredentialsDir",
        f"$env:{DISABLE_DOTENV_CONFIG_ENV} = '1'",
        *_windows_assignment_environment(remote_assignment_dir),
        *(
            f"Remove-Item Env:{name} -ErrorAction SilentlyContinue"
            for name in REMOTE_ORCHESTRATION_ENV_VARS
        ),
        "Set-Location -LiteralPath $ovperfWorkdir",
        "New-Item -ItemType Directory -Force -Path "
        "$ovperfReportDir, $env:TMP, $env:UV_CACHE_DIR, "
        "$env:UV_CREDENTIALS_DIR | Out-Null",
    ]
    # ovperf.remote logs in to no package index. The pre-auth prelude is where
    # an executor does: UV_CREDENTIALS_DIR is the job's private folder by now,
    # and the index credentials leave the environment right after it.
    drop_index_credentials = [
        "Remove-Item Env:UV_AUTH_LOGIN_USERNAME -ErrorAction SilentlyContinue",
        "Remove-Item Env:UV_AUTH_LOGIN_PASSWORD -ErrorAction SilentlyContinue",
    ]
    auth_lines = drop_index_credentials
    if remote_pre_auth_prelude:
        auth_lines = [
            "try {",
            remote_pre_auth_prelude,
            "if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {",
            "    throw 'ovperf Windows pre-auth failed'",
            "}",
            "} finally {",
            *(f"    {line}" for line in drop_index_credentials),
            "}",
        ]
    env_lines: list[str] = []
    if remote_env_prelude:
        env_lines.append(remote_env_prelude)
        env_lines.extend(
            [
                "if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {",
                "    throw 'ovperf Windows environment setup failed'",
                "}",
            ]
        )
    if remote_job_budget_seconds is not None:
        env_lines.append(
            _remote_job_ready_handshake_windows(remote_job_budget_seconds)
        )
    body = "\n".join(
        line
        for line in [power_plan_setup, *setup_lines, *auth_lines, *env_lines, phases]
        if line
    )
    return f"""\
$ErrorActionPreference = 'Stop'
{power_plan_preamble}$ovperfStatus = 0
$ovperfCleanupStatus = 0
try {{
{body}
    $ovperfStatus = $ovperfRunStatus
}} catch {{
    if ($ovperfStatus -eq 0) {{
        if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {{
            $ovperfStatus = [int]$LASTEXITCODE
        }} else {{
            $ovperfStatus = 1
        }}
    }}
    [Console]::Error.WriteLine(
        'ovperf Windows setup/run failed: ' + $_.Exception.GetType().Name
    )
}} finally {{
    Remove-Item Env:UV_AUTH_LOGIN_USERNAME -ErrorAction SilentlyContinue
    Remove-Item Env:UV_AUTH_LOGIN_PASSWORD -ErrorAction SilentlyContinue
{power_plan_cleanup}    try {{
        if ($null -ne $ovperfDotenvPath) {{
            Remove-Item -LiteralPath $ovperfDotenvPath -Force -ErrorAction SilentlyContinue
        }}
        if ($null -ne $ovperfUvCredentialsDir) {{
            Remove-Item -LiteralPath $ovperfUvCredentialsDir -Recurse -Force -ErrorAction SilentlyContinue
        }}
        if ($null -ne $ovperfPrivateDir) {{
            Remove-Item -LiteralPath $ovperfPrivateDir -Recurse -Force -ErrorAction SilentlyContinue
        }}
        if (($null -ne $ovperfDotenvPath -and
             (Test-Path -LiteralPath $ovperfDotenvPath)) -or
            ($null -ne $ovperfUvCredentialsDir -and (Test-Path -LiteralPath $ovperfUvCredentialsDir)) -or
            ($null -ne $ovperfPrivateDir -and (Test-Path -LiteralPath $ovperfPrivateDir))) {{
            throw 'private state remains'
        }}
        [Console]::Error.WriteLine('{WINDOWS_PRIVATE_CLEANUP_MARKER}')
    }} catch {{
        $ovperfCleanupStatus = 1
        [Console]::Error.WriteLine(
            'ovperf Windows private cleanup failed: ' +
            $_.Exception.GetType().Name
        )
    }}
    if ($ovperfStatus -eq 0 -and $ovperfCleanupStatus -ne 0) {{
        $ovperfStatus = $ovperfCleanupStatus
    }}
}}
exit $ovperfStatus
"""


def _remote_run_script(
    *,
    worker_host: str,
    worker_run_name: str,
    remote_workdir: str,
    remote_report_dir: str,
    remote_commands: Sequence[Sequence[str]],
    remote_env_prelude: str | None = None,
    remote_pre_auth_prelude: str | None = None,
    remote_dotenv_path: str | None = None,
    remote_job_budget_seconds: float | None = None,
    deadline_epoch_seconds: int | None = None,
    detached: bool = False,
    remote_assignment_dir: str | None = None,
    agent_home: str | None = None,
    agent_logins: Sequence[str] = (),
) -> str:
    worker_environment = _remote_worker_environment_command(
        worker_host=worker_host,
        worker_run_name=worker_run_name,
    )
    command = _remote_phases_command(worker_environment, remote_commands,
                                     deadline_epoch_seconds=deadline_epoch_seconds)
    if remote_job_budget_seconds is not None:
        command = (
            f"{_remote_job_ready_handshake_command(remote_job_budget_seconds)} "
            f"&& {command}"
        )
    if remote_env_prelude:
        # Run the backend-supplied prelude in the same shell so its exports
        # reach the ovperf command; a non-zero exit short-circuits the run.
        command = f"{remote_env_prelude} && {command}"
    setup_preflight_path = _remote_preflight_path_command()
    unset_orchestration = _unset_remote_orchestration_env_command()
    disable_dotenv_config = _disable_dotenv_config_command()
    temp_environment = _remote_temp_environment_command(remote_report_dir)
    # The executor's pre-auth prelude runs after the dotenv is loaded when
    # there is one (so any file-supplied user/pass are overridden by the fetched
    # secret). It runs without a dotenv too: the exported UV_AUTH_LOGIN_* then
    # also reach the test process, which needs them for e.g. the OVPhysX SDK
    # download.
    #
    # ovperf.remote logs in to no package index. An executor that does (in its
    # `remote_env_prelude`, which runs next) supplies the credentials with the
    # pre-auth prelude; `uv auth login` then stores them in the job's private
    # folder (0700, next to the report folder and never collected) instead of
    # the account's shared uv credential store, and the folder is removed when
    # the job ends. Without a pre-auth prelude uv keeps the account's own
    # store, whatever a .env holds.
    private_dir = _remote_private_dir(
        remote_report_dir=remote_report_dir, remote_dotenv_path=remote_dotenv_path,
    )
    uv_credentials_dir = posixpath.join(private_dir, "uv-credentials")
    pre_auth = ""
    if remote_pre_auth_prelude:
        pre_auth = (
            f"{remote_pre_auth_prelude} && "
            '{ if [ -n "${UV_AUTH_LOGIN_USERNAME:-}" ] && [ -n "${UV_AUTH_LOGIN_PASSWORD:-}" ]; then '
            f"{_remote_directory_guard_command(uv_credentials_dir)} && "
            f"UV_CREDENTIALS_DIR={shlex.quote(uv_credentials_dir)} && export UV_CREDENTIALS_DIR; fi; }} && "
        )
    run_body = f"{pre_auth}{command}"
    if deadline_epoch_seconds is not None:
        run_body = (
            f"{{ ovperf_remaining=$(({int(deadline_epoch_seconds)} - $(date +%s))); "
            'if [ "$ovperf_remaining" -gt 0 ]; then '
            f"timeout {REMOTE_DEADLINE_TIMEOUT_ARGS} "
            f"sh -c {shlex.quote(run_body)}; else (exit 124); fi; }}"
        )
    cleanup_private = f"rm -rf -- {shlex.quote(uv_credentials_dir)}; "
    # Make the uploaded plugin importable and tell it where the job's assignment
    # is. The folder goes in front of any PYTHONPATH the account or the .env set.
    assignment_environment = ""
    if remote_assignment_dir:
        assignment_file = posixpath.join(remote_assignment_dir, ASSIGNMENT_FILE_NAME)
        assignment_environment = (
            f"export {ASSIGNMENT_FILE_ENV}={shlex.quote(assignment_file)} "
            f'PYTHONPATH={shlex.quote(remote_assignment_dir)}"${{PYTHONPATH:+:$PYTHONPATH}}" && '
        )
        cleanup_private = f"rm -rf -- {shlex.quote(remote_assignment_dir)}; {cleanup_private}"
    agent_environment = ""
    if agent_home and agent_logins:
        agent_environment = f"{_agent_home_environment_command(agent_home, agent_logins)} && "
    if remote_dotenv_path:
        cleanup_private += f"rm -f {shlex.quote(remote_dotenv_path)}; "
    cleanup_private += f"rmdir {shlex.quote(private_dir)} 2>/dev/null || true"
    load_dotenv = (
        f"set -a && . {shlex.quote(remote_dotenv_path)} && set +a && "
        if remote_dotenv_path
        else ""
    )
    inline_body = (
        f"status=0; "
        f"cd {shlex.quote(remote_workdir)} && "
        f"mkdir -p {shlex.quote(remote_report_dir)} && "
        f"{setup_preflight_path} && "
        f"{load_dotenv}{unset_orchestration} && "
        f"{disable_dotenv_config} && {temp_environment} && "
        f"{assignment_environment}{agent_environment}"
        f"{run_body} || status=$?; "
        f"{cleanup_private}; exit \"$status\""
    )
    if detached:
        return _remote_detached_launch_script(inline_body, remote_report_dir)
    return inline_body


def _agent_home_environment_command(agent_home: str, agent_logins: Sequence[str]) -> str:
    """Point the job's agent tools at the logins the run uploaded for them.

    Each exported variable means something to one tool only. HOME and
    XDG_CONFIG_HOME are never changed. XDG_DATA_HOME, which OpenCode needs for
    its auth.json, is set only by the `opencode` wrapper in the agent home: the
    worker's own opencode is looked up here, before the wrapper's folder goes
    first on PATH, and the wrapper starts exactly that program.
    """
    variables = {"codex": ("CODEX_HOME", "codex"), "claude": ("CLAUDE_CONFIG_DIR", "claude"),
                 "opencode-config": ("OPENCODE_CONFIG_DIR", "opencode-config")}
    exports = [
        f"{name}={shlex.quote(posixpath.join(agent_home, folder))}"
        for login, (name, folder) in variables.items() if login in agent_logins
    ]
    steps = ["export " + " ".join(exports)] if exports else []
    if "opencode-data" in agent_logins:
        bin_dir = shlex.quote(posixpath.join(agent_home, "bin"))
        steps.append(
            f'{{ if {OPENCODE_PROGRAM_ENV}=$(command -v opencode) && [ -n "${OPENCODE_PROGRAM_ENV}" ]; then '
            f'{OPENCODE_JOB_DATA_HOME_ENV}="${{XDG_DATA_HOME-}}" && '
            f'export {OPENCODE_PROGRAM_ENV} {OPENCODE_JOB_DATA_HOME_ENV} PATH={bin_dir}:"$PATH"; '
            'else echo "ovperf: opencode is not on PATH; the uploaded OpenCode login is not used" >&2; fi; }'
        )
    return " && ".join(steps)


# Detached-run state lives under the remote report dir (which COLLECT already
# tars back), so pid/status/log survive the ssh channel closing and come home
# with the results. The control marker is an ASCII record-separator so it can't
# collide with ordinary log text when the orchestrator parses a poll's output.
_DETACHED_RUN_SUBDIR = ".ovperf_run"
_DETACHED_CTRL_MARKER = "\x1eOVPERF_DETACHED_CTRL "
_DETACHED_LAUNCH_TIMEOUT_SECONDS = 120.0
_DETACHED_POLL_INTERVAL_SECONDS = 10.0
_DETACHED_POLL_SSH_TIMEOUT_SECONDS = 90.0
# A live pid that vanishes without writing a status file is only treated as a
# crash after this many consecutive polls, so a normal exit (status written a
# beat after the pid goes) is never misread as a failure.
_DETACHED_DEATH_STRIKES = 2


def _remote_detached_run_dir(remote_report_dir: str) -> str:
    return f"{remote_report_dir.rstrip('/')}/{_DETACHED_RUN_SUBDIR}"


def _remote_detached_launch_script(inline_body: str, remote_report_dir: str) -> str:
    """Wrap the inline RUN body so the phases run detached and survivably.

    The phases are written to ``run.sh`` and launched under ``setsid`` in a new
    session (immune to the SIGHUP fired when the ssh channel closes), streaming
    to ``log`` and recording the launched shell's own pid then, on exit, its
    status. Idempotent: if a status file exists (finished) or the recorded pid
    is still alive (running), it relaunches nothing — so the reattach path can
    re-run this exact script and simply resume polling.
    """
    run_dir = _remote_detached_run_dir(remote_report_dir)
    q = shlex.quote(run_dir)
    return (
        f"{_remote_directory_guard_command(run_dir)} || exit 1; "
        f"{_remote_state_file_guard_command(*(posixpath.join(run_dir, name) for name in ('run.sh', 'pid', 'status', 'log')))} || exit 1; "
        "run_umask=$(umask); umask 077; "
        f"run_dir={q}; mkdir -p \"$run_dir\" || exit 1; "
        f"if [ ! -f \"$run_dir/status\" ] && "
        f"{{ [ ! -f \"$run_dir/pid\" ] || "
        f"! kill -0 \"$(cat \"$run_dir/pid\" 2>/dev/null)\" 2>/dev/null; }}; then "
        f"cat > \"$run_dir/run.sh\" <<'OVPERF_RUN_EOF'\n"
        f"{inline_body}\n"
        f"OVPERF_RUN_EOF\n"
        # The outer setsid must have ALL three std fds detached from the ssh
        # channel (not just the inner run.sh redirect), or the launching ssh
        # blocks until the render's fds close — i.e. it never returns early and
        # times out. Redirect stdin/stdout/stderr of the backgrounded setsid to
        # /dev/null so ssh closes the channel immediately after the echo below.
        f"setsid sh -c 'd=\"$0\"; echo $$ > \"$d/pid\"; "
        f"(umask \"$1\"; sh \"$d/run.sh\") >> \"$d/log\" 2>&1 </dev/null; "
        f"echo $? > \"$d/status\"' \"$run_dir\" \"$run_umask\" </dev/null >/dev/null 2>&1 & "
        f"fi; echo OVPERF_DETACHED_LAUNCHED"
    )


def _remote_detached_poll_script(remote_report_dir: str, offset: int) -> str:
    """Snapshot completion, then emit exactly the advertised log byte range."""
    q = shlex.quote(_remote_detached_run_dir(remote_report_dir))
    offset = max(0, offset)
    return (
        f'run_dir={q}; '
        'st=NONE; [ -f "$run_dir/status" ] && st=$(cat "$run_dir/status" 2>/dev/null); '
        'sz=0; [ -f "$run_dir/log" ] && sz=$(wc -c < "$run_dir/log" 2>/dev/null | tr -d " "); '
        f'if [ "$sz" -gt {offset} ]; then tail -c +{offset + 1} "$run_dir/log" | head -c "$((sz - {offset}))"; fi; '
        'al=0; [ -f "$run_dir/pid" ] && kill -0 "$(cat "$run_dir/pid" 2>/dev/null)" 2>/dev/null && al=1; '
        f"printf '{_DETACHED_CTRL_MARKER}status=%s logsize=%s alive=%s\\n' "
        '\"$st\" \"$sz\" \"$al\"'
    )


def _parse_detached_ctrl(ctrl: bytes) -> tuple[int | None, int, bool]:
    """Parse the ``status=.. logsize=.. alive=..`` control tail of a poll."""
    status: int | None = None
    logsize = 0
    alive = False
    for field in ctrl.decode("ascii", "replace").split():
        key, _, value = field.partition("=")
        if key == "status" and value not in ("", "NONE"):
            try:
                status = int(value)
            except ValueError:
                status = None
        elif key == "logsize":
            try:
                logsize = int(value)
            except ValueError:
                logsize = 0
        elif key == "alive":
            alive = value == "1"
    return status, logsize, alive


def _windows_detached_launch_script(body, report_dir, deadline):
    """WMI owns the supervisor independently of the SSH session's job object."""
    if any(char in report_dir for char in ('"', '%', '!', '\r', '\n')):
        raise ValueError("unsafe Windows supervisor path")
    run_dir = _remote_detached_run_dir(report_dir)
    supervisor = f'''
$ErrorActionPreference = 'Stop'
$dir = {_powershell_literal(run_dir)}
$status = 1
try {{
    $command = 'powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + (Join-Path $dir 'run.ps1') + '" >"' + (Join-Path $dir 'log') + '" 2>&1'
    $child = Start-Process -FilePath $env:ComSpec -ArgumentList @('/d', '/s', '/c', ('"' + $command + '"')) -PassThru
    [IO.File]::WriteAllText((Join-Path $dir 'pid'), [string]$child.Id)
    [IO.File]::WriteAllText((Join-Path $dir 'started'), [string]$child.StartTime.ToUniversalTime().Ticks)
    $remaining = [Math]::Max(0, {float(deadline)} - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds())
    if ($child.WaitForExit([int][Math]::Min(2147483647, $remaining * 1000))) {{
        $status = $child.ExitCode
    }} else {{
        & taskkill.exe /PID $child.Id /T /F | Out-Null
        $status = 124
    }}
}} finally {{
    [IO.File]::WriteAllText((Join-Path $dir 'status.tmp'), [string]$status)
    Move-Item -LiteralPath (Join-Path $dir 'status.tmp') -Destination (Join-Path $dir 'status') -Force
}}
'''
    encoded = base64.b64encode(supervisor.encode('utf-16-le')).decode('ascii')
    script = base64.b64encode(body.encode('utf-8')).decode('ascii')
    return f'''
$ErrorActionPreference = 'Stop'
$dir = {_powershell_literal(run_dir)}
New-Item -ItemType Directory -Force -Path $dir | Out-Null
# A previous launch, including an ambiguous one, is never launched again.
$claim = [IO.File]::Open((Join-Path $dir 'launch.claim'), 'CreateNew', 'Write', 'None')
$claim.Dispose()
[IO.File]::WriteAllBytes((Join-Path $dir 'run.ps1'), [Convert]::FromBase64String('{script}'))
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{CommandLine='powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {encoded}'}}
if ($result.ReturnValue -ne 0) {{ throw 'supervisor launch failed' }}
[Console]::Out.WriteLine('OVPERF_DETACHED_LAUNCHED')
'''


def _windows_detached_poll_script(report_dir, offset):
    return f'''
$dir = {_powershell_literal(_remote_detached_run_dir(report_dir))}
$status = 'NONE'
if (Test-Path -LiteralPath (Join-Path $dir 'status')) {{ $status = [IO.File]::ReadAllText((Join-Path $dir 'status')) }}
$size = 0
$log = Join-Path $dir 'log'
if (Test-Path -LiteralPath $log) {{
    $stream = [IO.File]::Open($log, 'Open', 'Read', 'ReadWrite')
    try {{
        $size = $stream.Length
        $null = $stream.Seek({max(0, offset)}, 'Begin')
        $remaining = [Math]::Max(0, $size - {max(0, offset)})
        $buffer = New-Object byte[] 65536
        $output = [Console]::OpenStandardOutput()
        while ($remaining -gt 0) {{
            $count = $stream.Read($buffer, 0, [int][Math]::Min($remaining, $buffer.Length))
            if ($count -eq 0) {{ throw 'supervisor log shortened during poll' }}
            $output.Write($buffer, 0, $count)
            $remaining -= $count
        }}
    }} finally {{ $stream.Dispose() }}
}}
$alive = 0
if ((Test-Path -LiteralPath (Join-Path $dir 'pid')) -and (Test-Path -LiteralPath (Join-Path $dir 'started'))) {{
    $child = Get-Process -Id ([int][IO.File]::ReadAllText((Join-Path $dir 'pid'))) -ErrorAction SilentlyContinue
    if ($child -and ([string]$child.StartTime.ToUniversalTime().Ticks -eq [IO.File]::ReadAllText((Join-Path $dir 'started')))) {{ $alive = 1 }}
}}
[Console]::Out.WriteLine('{_DETACHED_CTRL_MARKER}status=' + $status + ' logsize=' + $size + ' alive=' + $alive)
'''


def _launch_detached_ssh_job(
    config, *, host, command, remote_report_dir, timeout, windows_script, deadline,
) -> RemoteCommandResult:
    if config.remote_shell == "powershell":
        if windows_script is None or deadline is None:
            raise ValueError("Windows supervisor needs its script and original deadline")
        return _run_powershell_operation(
            config, host=host,
            remote_script=_windows_detached_launch_script(windows_script, remote_report_dir, deadline),
            operation_root=remote_report_dir, phase="handoff_launch",
            timeout=min(timeout, _DETACHED_LAUNCH_TIMEOUT_SECONDS),
        )
    return _run_ssh_command(command, timeout=min(timeout, _DETACHED_LAUNCH_TIMEOUT_SECONDS))


def _detached_poll_output(config, host, remote_report_dir, offset) -> bytes:
    try:
        poll_timeout = 10 if config.handoff_gate is not None else _DETACHED_POLL_SSH_TIMEOUT_SECONDS
        if config.remote_shell == "powershell":
            poll = _run_powershell_operation(config, host=host,
                remote_script=_windows_detached_poll_script(remote_report_dir, offset),
                operation_root=remote_report_dir, phase="handoff_poll", timeout=poll_timeout)
            return poll.stdout.encode("utf-8")
        else:
            poll_cmd = _ssh_remote_command(config, host=host,
                remote_script=_remote_detached_poll_script(remote_report_dir, offset))
            poll = _run_tracked_ssh_subprocess(poll_cmd, timeout=poll_timeout, text=False)
            return poll.stdout or b""
    except (subprocess.SubprocessError, OSError):
        return b""


def _record_detached_output(log_bytes, stdout_parts, output_observer) -> None:
    if not log_bytes:
        return
    text = log_bytes.decode("utf-8", "replace")
    stdout_parts.append(text)
    if output_observer is not None:
        try:
            output_observer(text)
        except Exception:
            pass  # observing output must not change the remote result
    sys.stdout.write(text)
    sys.stdout.flush()


def _detached_liveness(seen_alive, strikes, alive, marker) -> tuple[bool, int]:
    if alive:
        return True, 0
    if seen_alive and marker:
        return seen_alive, strikes + 1
    return seen_alive, strikes


def _detached_finished_result(config, command, started, status, stdout_parts) -> RemoteCommandResult:
    stdout = "".join(stdout_parts)
    return RemoteCommandResult(
        command=command, returncode=status, duration=time.perf_counter() - started,
        stdout=stdout, stderr=stdout if config.remote_shell == "powershell" else "",
        remote_cleanup_confirmed=(config.remote_shell != "powershell"
                                  or WINDOWS_PRIVATE_CLEANUP_MARKER in stdout),
    )


def _detached_failed_result(command, started, stdout_parts, returncode, stderr) -> RemoteCommandResult:
    return RemoteCommandResult(
        command=command, returncode=returncode, duration=time.perf_counter() - started,
        stdout="".join(stdout_parts), stderr=stderr,
        remote_cleanup_confirmed=False, remote_execution_complete=False,
    )


def _wait_detached_ssh_job(
    config, *, host, command, remote_report_dir, timeout, started, launch,
    sleep, output_observer, stdout_parts,
) -> RemoteCommandResult:
    offset = 0
    # A fresh launch (launch=True) hasn't recorded its pid yet on the first
    # poll(s), so we must see alive=1 once before a dead+no-status poll counts as
    # a crash. On reattach (launch=False) the render is *expected* to be already
    # running, so a dead process with no status is a genuine "target absent" from
    # the first poll — seed seen_alive so the bounded crash-strike fallback fires
    # in seconds instead of waiting out the whole render timeout.
    seen_alive = not launch
    strikes = 0
    poll_deadline = started + timeout
    while True:
        if config.handoff_poll is not None:
            config.handoff_poll()
        raw = _detached_poll_output(config, host, remote_report_dir, offset)
        log_bytes, marker, ctrl = raw.rpartition(_DETACHED_CTRL_MARKER.encode())
        if marker:
            status, logsize, alive = _parse_detached_ctrl(ctrl)
            _record_detached_output(log_bytes, stdout_parts, output_observer)
            offset = max(offset, logsize)
        else:
            # Poll round-trip failed / no marker: retry without advancing the
            # offset or counting a crash strike.
            status, alive = None, False
        if status is not None:
            return _detached_finished_result(config, command, started, status, stdout_parts)
        seen_alive, strikes = _detached_liveness(seen_alive, strikes, alive, bool(marker))
        if strikes >= _DETACHED_DEATH_STRIKES:
            return _detached_failed_result(command, started, stdout_parts, 1,
                "detached remote job exited without recording a status")
        if time.perf_counter() >= poll_deadline:
            return _detached_failed_result(command, started, stdout_parts, 124,
                f"detached remote job timed out after {timeout:g} seconds.")
        sleep(_DETACHED_POLL_INTERVAL_SECONDS)

def _run_detached_ssh_job(
    config: RemoteRunConfig,
    *,
    host: str,
    launch_command: Sequence[str],
    remote_report_dir: str,
    timeout: float,
    launch: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    output_observer: Callable[[str], None] | None = None,
    windows_script: str | None = None,
    deadline: float | None = None,
) -> RemoteCommandResult:
    """Launch (idempotently) then poll a detached remote render to completion.

    Returns the same :class:`RemoteCommandResult` shape as an inline RUN, so the
    COLLECT / report-parse path downstream is identical. ``launch=False`` skips
    the launch ssh entirely (the reattach case, where the render is already
    running and only needs polling).
    """
    started = time.perf_counter()
    command = tuple(launch_command)
    stdout_parts: list[str] = []
    if launch:
        launch_result = _launch_detached_ssh_job(
            config, host=host, command=command, remote_report_dir=remote_report_dir,
            timeout=timeout, windows_script=windows_script, deadline=deadline,
        )
        if config.remote_shell == "powershell":
            command = launch_result.command
        if launch_result.returncode != 0:
            return RemoteCommandResult(
                command=command, returncode=launch_result.returncode,
                duration=time.perf_counter() - started, stdout=launch_result.stdout,
                stderr=((launch_result.stderr or "") + "\ndetached remote launch failed").strip(),
            )
    with config.handoff_gate.remote_wait() if config.handoff_gate is not None else contextlib.nullcontext():
        return _wait_detached_ssh_job(
            config, host=host, command=command, remote_report_dir=remote_report_dir,
            timeout=timeout, started=started, launch=launch, sleep=sleep,
            output_observer=output_observer, stdout_parts=stdout_parts,
        )

def _remote_job_ready_handshake_command(job_budget_seconds: float) -> str:
    if job_budget_seconds <= 0:
        raise ValueError("remote job budget must be positive")
    deadline_code = f"import time; print(time.monotonic() + {job_budget_seconds!r})"
    ready_format = shlex.quote(REMOTE_JOB_READY_PREFIX + '%s\\n')
    return (
        f"{WORKER_JOB_DEADLINE_ENV}=$(python3 -I -c {shlex.quote(deadline_code)}) && "
        f"export {WORKER_JOB_DEADLINE_ENV} && "
        f"printf {ready_format} "
        f'"${{{WORKER_JOB_DEADLINE_ENV}}}"'
    )


def _remote_state_file_guard_command(*paths: str) -> str:
    source = '''import os, stat, sys
for path in sys.argv[1:]:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        continue
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022 or info.st_nlink != 1:
        raise ValueError("unsafe remote state file")
'''
    return shlex.join(["python3", "-I", "-c", source, *paths])


def _remote_directory_guard_command(*paths: str) -> str:
    # Preserve trusted HOME/project ancestors while guarding temporary names and leaves.
    source = '''import os, stat, sys
from collections import deque
system_uid = os.stat("/").st_uid
home = os.path.abspath(os.path.expanduser("~"))
real_home = os.path.realpath(home)
def describe(walked, info):
    return "%s (uid %d, mode %s; HOME=%s, uid %d)" % ("/" + "/".join(walked), info.st_uid, oct(info.st_mode & 0o7777), home, os.getuid())
def prepare(path):
    if ".." in path.split("/"):
        raise ValueError("unsafe remote directory: " + path)
    path = os.path.abspath(path)
    if os.path.realpath(path) in ("/", real_home):
        raise ValueError("unsafe remote directory: " + path)
    home_prefix = next((prefix for prefix in (home, real_home) if path.startswith(prefix + "/")), None)
    home_path = home_prefix is not None
    home_depth = len(home_prefix.strip("/").split("/")) if home_path else 0
    parts = deque((part, index < home_depth) for index, part in enumerate(path.strip("/").split("/")))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    protected, links, walked = False, 0, []
    try:
        while parts:
            part, home_component = parts.popleft()
            if part in ("", "."):
                continue
            walked.append(part)
            leaf = not parts
            parent = os.fstat(fd)
            try:
                os.mkdir(part, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
            entry = os.stat(part, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISLNK(entry.st_mode):
                shared_parent = parent.st_uid == system_uid and parent.st_mode & stat.S_ISVTX
                if (leaf or (protected and not home_component)
                    or entry.st_uid not in (system_uid, os.getuid())
                    or parent.st_uid not in (system_uid, os.getuid())
                    or (parent.st_mode & 0o022 and not shared_parent)):
                    raise ValueError("unsafe remote directory symlink: " + describe(walked, entry))
                target = os.readlink(part, dir_fd=fd)
                links += 1
                if links > 40:
                    raise ValueError("unsafe remote directory symlink loop: " + describe(walked, entry))
                if os.path.isabs(target):
                    os.close(fd)
                    fd = os.open("/", flags)
                    protected = False
                walked.pop()
                if os.path.isabs(target):
                    walked.clear()
                parts.extendleft((part, home_component) for part in reversed(target.split("/")))
                continue
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            info = os.fstat(fd)
            if info.st_uid != os.getuid() and (leaf or info.st_uid != system_uid):
                raise ValueError("foreign-owned remote directory: " + describe(walked, info))
            shared_root = not leaf and info.st_uid == system_uid and info.st_mode & stat.S_ISVTX
            strict = leaf or (protected and not home_path)
            # HOME and its ancestors are the platform's layout (some schedulers hand each task a root-owned,
            # world-writable scratchpad above the task's HOME); the guard still owns every component below HOME.
            trusted_home_ancestor = home_component and not leaf
            if (info.st_mode & 0o002 or (strict and info.st_mode & 0o020)) and not shared_root and not trusted_home_ancestor:
                raise ValueError("writable remote directory: " + describe(walked, info))
            protected = protected or bool(info.st_mode & stat.S_ISVTX)
    finally:
        os.close(fd)
for path in sys.argv[1:]:
    prepare(path)
'''
    # -I: helper programs never import modules from the folder they run in.
    return shlex.join(["python3", "-I", "-c", source, *paths])


def _remote_temp_environment_command(remote_report_dir: str) -> str:
    temp_dir = _remote_temp_dir(remote_report_dir)
    uv_cache_dir = _remote_uv_cache_dir(remote_report_dir)
    assignments = {
        "TMPDIR": temp_dir,
        "TEMP": temp_dir,
        "TMP": temp_dir,
        "UV_CACHE_DIR": uv_cache_dir,
    }
    exports = " ".join(
        f"{name}={shlex.quote(value)}" for name, value in assignments.items()
    )
    scene_optimizer_runtime_cache = (
        f'"${{{RUNTIME_CACHE_DIR_ENV}:-$HOME/'
        f'{REMOTE_SCENE_OPTIMIZER_RUNTIME_CACHE_SUBDIR}}}"'
    )
    return (
        f"{_remote_directory_guard_command(temp_dir, uv_cache_dir)} && "
        f"scene_optimizer_runtime_cache={scene_optimizer_runtime_cache} && "
        f"mkdir -p {shlex.quote(temp_dir)} {shlex.quote(uv_cache_dir)} "
        '"$scene_optimizer_runtime_cache" && '
        f"export {exports} && "
        f'export {RUNTIME_CACHE_DIR_ENV}="$scene_optimizer_runtime_cache"'
    )


def _remote_temp_dir(remote_report_dir: str) -> str:
    return posixpath.join(remote_report_dir, "tmp")


def _remote_uv_cache_dir(remote_report_dir: str) -> str:
    return posixpath.join(remote_report_dir, "uv-cache")


def _remote_worker_environment_command(
    *,
    worker_host: str,
    worker_run_name: str,
) -> str:
    assignments = {
        WORKER_HOST_ENV: worker_host,
        WORKER_RUN_NAME_ENV: worker_run_name,
        WORKER_TRANSPORT_ENV: "ssh",
        # Stamp the launcher's ovperf identity into the worker. The synced
        # workspace has no .git, so the worker reports this (the code it
        # actually runs) instead of deriving its own commit.
        **dict(_launcher_build_assignments()),
    }
    return " ".join(
        f"{name}={shlex.quote(value)}" for name, value in assignments.items()
    )


@lru_cache(maxsize=1)
def _launcher_build_assignments() -> tuple[tuple[str, str], ...]:
    """``OVPERF_BUILD_*`` env assignments for the launcher's own ovperf build.

    Cached: git state is stable for the lifetime of an orchestration run, so we
    resolve it once rather than per booked worker.
    """
    build = resolve_ovperf_build()
    items: list[tuple[str, str]] = []
    if build.version:
        items.append((BUILD_VERSION_ENV, build.version))
    if build.commit_sha:
        items.append((BUILD_COMMIT_ENV, build.commit_sha))
    if build.dirty is not None:
        items.append((BUILD_DIRTY_ENV, "1" if build.dirty else "0"))
    return tuple(items)


def _unset_remote_orchestration_env_command() -> str:
    return "unset " + " ".join(
        shlex.quote(name) for name in REMOTE_ORCHESTRATION_ENV_VARS
    )


def _disable_dotenv_config_command() -> str:
    return f"export {shlex.quote(DISABLE_DOTENV_CONFIG_ENV)}=1"


def _remote_preflight_path_command() -> str:
    return (
        '{ '
        'OVPERF_REMOTE_TOOLS_DIR="${OVPERF_REMOTE_TOOLS_DIR:-$HOME/.local/share/ovperf/tools}"; '
        'export OVPERF_REMOTE_TOOLS_DIR; '
        'export PATH="$HOME/.local/bin:$OVPERF_REMOTE_TOOLS_DIR/npm/bin:'
        '$OVPERF_REMOTE_TOOLS_DIR/node-current/bin:$PATH"; '
        '}'
    )


@dataclass(frozen=True)
class RemoteCollectResult:
    command: tuple[str, ...]
    returncode: int
    stderr_path: str | None
    archive_path: str | None
    excluded_files_path: str | None = None
    excluded_files_count: int = 0
    excluded_files: tuple[dict[str, Any], ...] = ()
    connection_lost: bool = False
    remote_cleanup_confirmed: bool = True
    failed_phase: str | None = None


def _sync_remote_workspace(
    *,
    config: RemoteRunConfig,
    host: str,
    remote_workdir: str,
    remote_report_dir: str | None = None,
    report_dir: Path,
    metadata_dir: Path,
    deadline: float | None = None,
) -> RemoteWorkspaceSyncResult:
    if getattr(config, "remote_shell", None) == "powershell":
        if remote_report_dir is None:
            raise ValueError("Windows workspace sync requires remote_report_dir")
        return _sync_remote_workspace_windows(
            config=config,
            host=host,
            remote_workdir=remote_workdir,
            remote_report_dir=remote_report_dir,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
        )
    stdout_path = metadata_dir / "workspace-sync-stdout.txt"
    stderr_path = metadata_dir / "workspace-sync-stderr.txt"
    archive_path = metadata_dir / _WORKSPACE_ARCHIVE_FILE
    archive_kwargs: dict[str, Any] = {"horde": True} if getattr(config, "executor_type", None) == "horde" else {}
    if identities := _ssh_identity_paths(config):
        # The key handed to ssh must never travel to the worker with the project.
        archive_kwargs["secret_paths"] = identities
    _create_workspace_archive(Path.cwd().resolve(), archive_path, **archive_kwargs)
    reported_archive_path = _report_path(report_dir, archive_path)
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=_remote_workspace_sync_script(remote_workdir, owned_marker=True),
    )
    print(
        f"== ovperf SSH workspace sync command line: {display_command(command)} ==",
        file=sys.stdout,
        flush=True,
    )
    try:
        timeout = (min(config.ssh_collect_timeout_seconds, deadline - time.monotonic())
                   if deadline is not None else config.ssh_collect_timeout_seconds)
        if timeout <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        completed = _stream_archive_over_ssh(
            command,
            archive_path=archive_path,
            timeout=timeout,
            host=host,
        )
        stdout = _stderr_text(completed.stdout)
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        stdout = _stderr_text(exc.stdout)
        stderr = _stderr_text(exc.stderr)
        returncode = 124
        timeout_message = ("Remote workspace sync deadline expired before upload."
                           if timeout <= 0 else f"Remote workspace sync timed out after {timeout:g} seconds.")
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    finally:
        # The workspace archive is a one-shot upload artifact — streamed above and
        # never read again (a retried run builds its own). Remove it regardless of
        # outcome: a successful run's report tree is cleaned by retention, but a
        # failed run is retained for debugging, and leaving a multi-GB tarball
        # behind on every failed sync fills the results volume (which is exactly
        # how it silently wedged: 0 bytes free => later runs can't even start).
        archive_path.unlink(missing_ok=True)
    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteWorkspaceSyncResult(
        command=command,
        returncode=returncode,
        archive_path=reported_archive_path,
        stdout_path=_report_path(report_dir, stdout_path),
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _cleanup_windows_workspace_archive(
    config: RemoteRunConfig, *, host: str, remote_archive: str,
    operation: RemoteCommandResult, partial: bool = False,
) -> RemoteCommandResult:
    cleanup = _run_ssh_command(
        _ssh_target(config, host).command(_windows_delete_command(remote_archive)),
        timeout=config.ssh_collect_timeout_seconds,
    )
    if cleanup.returncode != 0:
        kind = "partial workspace" if partial else "workspace"
        warning = f"Windows {kind} archive cleanup exited with {cleanup.returncode}."
        operation = dataclasses.replace(
            operation, stderr=_append_stderr(operation.stderr, warning),
            returncode=operation.returncode or cleanup.returncode,
            connection_lost=_transport_connection_lost(cleanup),
            remote_cleanup_confirmed=False,
            failed_phase=operation.failed_phase or "workspace_cleanup",
        )
    return operation


def _sync_remote_workspace_windows(
    *,
    config: RemoteRunConfig,
    host: str,
    remote_workdir: str,
    remote_report_dir: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteWorkspaceSyncResult:
    stdout_path = metadata_dir / "workspace-sync-stdout.txt"
    stderr_path = metadata_dir / "workspace-sync-stderr.txt"
    archive_path = metadata_dir / _WORKSPACE_ARCHIVE_FILE
    recorded_archive_path = _report_path(report_dir, archive_path)
    remote_archive = (
        f"{remote_workdir}.ovperf-upload-{uuid.uuid4().hex}.tar.gz"
    )
    _cmd_windows_path(remote_archive)
    remote_archive_parent = posixpath.dirname(remote_archive)
    if remote_archive_parent and not re.fullmatch(r"[A-Za-z]:", remote_archive_parent):
        _cmd_windows_path(remote_archive_parent)
        parent_setup = _run_ssh_command(
            _ssh_target(config, host).command(
                _windows_mkdir_command(remote_archive_parent)
            ),
            timeout=config.ssh_collect_timeout_seconds,
        )
        if parent_setup.returncode != 0:
            connection_lost = _transport_connection_lost(parent_setup)
            stdout_path.write_text(parent_setup.stdout, encoding="utf-8")
            stderr_path.write_text(parent_setup.stderr, encoding="utf-8")
            return RemoteWorkspaceSyncResult(
                command=parent_setup.command,
                returncode=parent_setup.returncode,
                archive_path=None,
                stdout_path=_report_path(report_dir, stdout_path),
                stderr_path=_report_path(report_dir, stderr_path),
                connection_lost=connection_lost,
                remote_cleanup_confirmed=not connection_lost,
                failed_phase="workspace_upload_parent",
            )
    identities = _ssh_identity_paths(config)
    _create_workspace_archive(Path.cwd().resolve(), archive_path, link_free=True,
                              **({"secret_paths": identities} if identities else {}))
    upload_command = _ssh_target(config, host).scp_command(
        remote_archive,
        str(archive_path),
        upload=True,
    )
    upload = _run_scp_command(
        upload_command,
        timeout=config.ssh_collect_timeout_seconds,
        phase="workspace_upload",
    )
    operation = upload
    try:
        if upload.returncode != 0 and not upload.connection_lost:
            operation = _cleanup_windows_workspace_archive(
                config, host=host, remote_archive=remote_archive,
                operation=operation, partial=True,
            )
        if upload.returncode == 0:
            script = f"""\
$archive = {_powershell_literal(remote_archive)}
$workdir = {_powershell_literal(remote_workdir)}
try {{
    if ([string]::IsNullOrWhiteSpace($workdir) -or $workdir -in @('/', '.', '..')) {{
        throw 'ovperf workspace sync: unsafe remote workdir'
    }}
    New-Item -ItemType Directory -Force -Path $workdir | Out-Null
    $marker = Join-Path $workdir '{WORKSPACE_OWNER_MARKER}'
    if (-not (Test-Path -LiteralPath $marker) -and (Get-ChildItem -LiteralPath $workdir -Force | Select-Object -First 1)) {{
        throw 'ovperf workspace sync: refusing to replace files in a folder ovperf did not create'
    }}
    Get-ChildItem -LiteralPath $workdir -Force | Where-Object {{ $_.Name -ne '{WORKSPACE_OWNER_MARKER}' }} | Remove-Item -Recurse -Force
    New-Item -ItemType File -Force -Path $marker | Out-Null
    & tar -xzf $archive -C $workdir
    if ($LASTEXITCODE -ne 0) {{
        throw "ovperf workspace sync: tar exited $LASTEXITCODE"
    }}
    if (-not (Test-Path -LiteralPath (Join-Path $workdir 'pyproject.toml'))) {{
        throw 'ovperf workspace sync: pyproject.toml is missing after extraction'
    }}
}} finally {{
    Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
}}
"""
            operation = _run_powershell_operation(
                config,
                host=host,
                remote_script=script,
                operation_root=remote_report_dir,
                phase="workspace_extract",
                timeout=config.ssh_collect_timeout_seconds,
            )
            if not operation.connection_lost:
                operation = _cleanup_windows_workspace_archive(
                    config, host=host, remote_archive=remote_archive, operation=operation,
                )
    finally:
        archive_path.unlink(missing_ok=True)
    stdout_path.write_text(operation.stdout, encoding="utf-8")
    stderr_path.write_text(operation.stderr, encoding="utf-8")
    return RemoteWorkspaceSyncResult(
        command=operation.command,
        returncode=operation.returncode,
        archive_path=recorded_archive_path,
        stdout_path=_report_path(report_dir, stdout_path),
        stderr_path=_report_path(report_dir, stderr_path),
        connection_lost=operation.connection_lost,
        remote_cleanup_confirmed=operation.remote_cleanup_confirmed,
        failed_phase=operation.failed_phase,
    )


def _default_remote_workdir(
    *,
    run_id: str,
    run_name: str,
    remote_home: str | None = None,
    remote_shell: str | None = None,
) -> str:
    # Base under the booked user's HOME (Linux) or TEMP (Windows). Windows
    # deliberately has no C:/ fallback because a scheduled task account may not
    # write drive root.
    if remote_home:
        base_subdir = (
            WINDOWS_REMOTE_TEMP_BASE_SUBDIR
            if remote_shell == "powershell"
            else REMOTE_HOME_BASE_SUBDIR
        )
        prefix = posixpath.join(remote_home, base_subdir, "workspace")
    elif remote_shell == "powershell":
        raise ValueError("Windows default remote workdir requires a user TEMP path")
    else:
        prefix = DEFAULT_REMOTE_WORKDIR_PREFIX
    return f"{prefix}-{safe_name(run_id)}-{safe_name(run_name)}"


def _remote_workdir(
    config: RemoteRunConfig,
    *,
    run_id: str,
    run_name: str,
    artifact_run_name: str | None = None,
    isolate: bool = False,
    remote_home: str | None = None,
) -> str:
    effective_run_name = artifact_run_name or run_name
    if not config.remote_workdir:
        return _default_remote_workdir(
            run_id=run_id,
            run_name=effective_run_name,
            remote_home=remote_home,
            remote_shell=config.remote_shell,
        )
    if isolate:
        remote_workdir = config.remote_workdir.rstrip("/") or "/"
        return posixpath.join(remote_workdir, safe_name(effective_run_name))
    return config.remote_workdir


WORKSPACE_OWNER_MARKER = ".ovperf-workspace"


def _remote_workspace_sync_script(
    remote_workdir: str, *, required_file: str = "pyproject.toml", owned_marker: bool = False,
) -> str:
    """Replace the remote folder's contents with the archive read from stdin.

    With ``owned_marker`` the folder must be new, empty or marked as created by
    ovperf (``.ovperf-workspace``); a folder with other files is refused before
    anything is deleted, so naming an existing project as the workdir is safe.
    """
    if owned_marker:
        marker = shlex.quote(posixpath.join(remote_workdir, WORKSPACE_OWNER_MARKER))
        claim = (
            f'{{ [ -e {marker} ] || [ -z "$(ls -A "$workdir")" ] || '
            '{ echo "ovperf workspace sync: refusing to replace the files in $workdir: ovperf did not '
            f'create it (no {WORKSPACE_OWNER_MARKER} marker); name a new or empty folder" >&2; exit 17; }}; }} && '
            f"find \"$workdir\" -mindepth 1 -maxdepth 1 ! -name {WORKSPACE_OWNER_MARKER} -exec rm -rf -- {{}} + && "
            f": > {marker} && "
        )
    else:
        claim = 'find "$workdir" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} + && '
    return (
        f"workdir={shlex.quote(remote_workdir)}; "
        f"required={shlex.quote(posixpath.join(remote_workdir, required_file))}; "
        'case "$workdir" in ""|"/"|"."|"..") '
        'echo "ovperf workspace sync: refusing unsafe remote workdir: $workdir" >&2; '
        "exit 16;; esac; "
        'home_dir=${HOME:-}; '
        'if [ -n "$home_dir" ] && [ "$workdir" = "$home_dir" ]; then '
        'echo "ovperf workspace sync: refusing remote home as workdir: $workdir" >&2; '
        "exit 16; fi; "
        f"{_remote_directory_guard_command(remote_workdir)} && "
        'umask 022 && mkdir -p "$workdir" && '
        f"{claim}"
        'tar -xzf - -C "$workdir" && '
        'test -f "$required"'
    )


def _workspace_excluded_names() -> frozenset[str]:
    """Names excluded from the workspace archive, plus any from the environment.

    ``OVPERF_WORKSPACE_EXCLUDE`` (comma/colon/space separated path-component
    names) extends the built-in set — e.g. ``OVPERF_WORKSPACE_EXCLUDE=scenes``
    skips large asset dirs for a fast remote smoke test.
    """
    extra = os.environ.get("OVPERF_WORKSPACE_EXCLUDE", "")
    names = {part.strip() for part in re.split(r"[,:\s]+", extra) if part.strip()}
    return WORKSPACE_ARCHIVE_EXCLUDED_NAMES | names


def _git_tracked_files(root: Path) -> list[str] | None:
    """Repo-relative paths of the files git tracks under ``root`` (``-z`` so paths
    with odd characters split safely), or ``None`` when ``root`` is not a git work
    tree or git is unavailable — in which case the caller falls back to a full walk.
    """
    try:
        # Fixed argv with no shell; tracked paths remain relative to root.
        completed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    raw = completed.stdout.decode("utf-8", "surrogateescape")
    return [path for path in raw.split("\0") if path]


# Key and credential files that a workspace upload never carries unless git
# tracks them (a full walk of an untracked folder; backends that ask for it
# leave them out of tracked files too).
WORKSPACE_SECRET_NAMES = frozenset({
    ".ssh", ".aws", ".kube", ".gnupg", ".codex", ".claude", ".opencode",
    ".netrc", ".pgpass", ".git-credentials", ".pypirc", _AUTH_FILENAME, "credentials.json",
})
WORKSPACE_SECRET_SUFFIXES = (".env", ".pem", ".key", ".p12", ".pfx")
WORKSPACE_SECRET_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")


_IDENTITY_FILE_OPTION = re.compile(r"\s*identityfile\s*(?:=\s*|\s+)(\S.*?)\s*", re.IGNORECASE)


def _ssh_identity_paths(config: RemoteRunConfig) -> tuple[Path, ...]:
    """Identity files named in the SSH command or options (-i FILE, -o IdentityFile=FILE)."""
    options = tuple(getattr(config, "ssh_options", ()) or ())
    try:
        arguments = [*shlex.split(getattr(config, "ssh_command", "") or "")[1:], *options]
    except ValueError:
        arguments = list(options)
    values: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {"-i", "-o"} and index + 1 < len(arguments):
            value = arguments[index + 1]
            index += 1
            if argument == "-o":
                match = _IDENTITY_FILE_OPTION.fullmatch(value)
                value = match.group(1) if match else ""
            values.append(value)
        elif argument.startswith("-i") and len(argument) > 2:
            values.append(argument[2:])
        elif argument.startswith("-o") and len(argument) > 2:
            match = _IDENTITY_FILE_OPTION.fullmatch(argument[2:])
            if match:
                values.append(match.group(1))
        index += 1
    paths: dict[Path, None] = {}
    for value in values:
        value = value.strip().strip("\"'")
        if value:
            paths[Path(value).expanduser().absolute()] = None
    return tuple(paths)


def _workspace_source_archive_filter(
    info: tarfile.TarInfo, *, root: Path, excluded: frozenset[str],
    link_free: bool, horde: bool, secret_paths: Sequence[Path],
    exclude_secrets: bool = False,
) -> tarfile.TarInfo | None:
    if secret_paths or horde or exclude_secrets:
        source = (root / info.name).resolve()
        # Files named as secrets (the SSH identity, backend state) never go,
        # tracked or not; name patterns apply where every file would go.
        if any(source == path or source.is_relative_to(path) for path in secret_paths):
            return None
        if (horde or exclude_secrets) and (source.name.endswith(WORKSPACE_SECRET_SUFFIXES)
                                           or source.name.startswith(WORKSPACE_SECRET_PREFIXES)):
            return None
    if link_free:
        parts = tuple(part for part in info.name.split("/") if part and part != ".")
        if parts and root.joinpath(*parts).is_symlink():
            return None
    return _workspace_archive_filter(info, excluded, link_free=link_free)


def _add_tracked_workspace_files(archive, root, tracked, *, link_free, filter):
    # Deleted paths and gitlinks can appear in ls-files without a local file.
    for rel in tracked:
        source = root / rel
        if link_free and source.is_symlink():
            continue
        if not (source.is_file() or source.is_symlink()):
            continue
        archive.add(source, arcname=f"./{rel}", recursive=False, filter=filter)


def _create_workspace_archive(
    root: Path,
    archive_path: Path,
    *,
    link_free: bool = False,
    horde: bool = False,
    secret_paths: Sequence[Path] = (),
) -> None:
    """Archive the project folder for a worker, leaving out ``secret_paths``."""
    if os.environ.get(WORKSPACE_CAPTURE_MISSING_ENV) == "1":
        raise OSError("workspace selection recovery requires recorded capture evidence before a new archive")
    excluded = _workspace_excluded_names()
    secret_paths = tuple(Path(path).expanduser().resolve() for path in secret_paths) + (tuple(
        Path(value).expanduser().resolve() for value in (
            os.environ.get("HORDE_SSH_IDENTITY_FILE"), os.environ.get("OVPERF_HORDE_JOURNAL_PATH"),
            os.environ.get("OVPERF_SERVICE_STATE_DIR"), "/etc/ovperf/ovperf-service.env",
        ) if value) if horde else ())
    if horde:
        link_free = True
    tracked = _git_tracked_files(root)
    # Outside a git checkout every file under the folder would go, so key and
    # credential files are left out; tracked files are the user's own choice.
    exclude_secrets = horde or tracked is None
    if exclude_secrets:
        excluded |= WORKSPACE_SECRET_NAMES

    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return _workspace_source_archive_filter(
            info, root=root, excluded=excluded, link_free=link_free,
            horde=horde, secret_paths=secret_paths, exclude_secrets=exclude_secrets,
        )

    overlay = _workspace_overlay_dir()
    with tarfile.open(archive_path, "w:gz", dereference=link_free) as archive:
        if tracked is None:
            # Not a git checkout: fall back to a full walk minus the exclude set.
            archive.add(root, arcname=".", filter=_filter)
        else:
            # Workers rebuild their venv; only tracked files belong in the upload.
            _add_tracked_workspace_files(archive, root, tracked, link_free=link_free, filter=_filter)
        if overlay is not None:
            # The service's applied workspace files (see
            # ovperf.service_config_source): added AFTER the tree at the same
            # relative paths, so extraction (`tar -x`, later members win)
            # replaces the tree's copies on the host.
            record = _add_workspace_overlay(archive, overlay, filter=_filter)
            _write_workspace_overlay_record(archive_path.parent / WORKSPACE_OVERLAY_RECORD, record)


# The service points launched runs at the directory holding the workspace
# files it applied with the last config reload; the runner overlays them onto
# the synced workspace and records what it added beside the sync logs.
WORKSPACE_OVERLAY_DIR_ENV = "OVPERF_WORKSPACE_OVERLAY_DIR"
WORKSPACE_OVERLAY_COMMIT_ENV = "OVPERF_WORKSPACE_OVERLAY_COMMIT"
WORKSPACE_CAPTURE_MISSING_ENV = "OVPERF_WORKSPACE_CAPTURE_MISSING"
WORKSPACE_OVERLAY_RECORD = "workspace-overlay.json"


def _workspace_overlay_dir() -> Path | None:
    value = (os.environ.get(WORKSPACE_OVERLAY_DIR_ENV) or "").strip()
    if not value:
        return None
    return Path(value)


def _workspace_overlay_skip_reason(
    archive: tarfile.TarFile,
    source: Path,
    rel: str,
    filter: Callable[[tarfile.TarInfo], tarfile.TarInfo | None],
) -> str | None:
    if source.is_symlink() or not source.is_file():
        return "not a regular file"
    if any(part in ("", ".", "..") for part in rel.split("/")):
        return "unsafe path"
    if filter(archive.gettarinfo(str(source), arcname=f"./{rel}")) is None:
        return "excluded by the workspace filter"
    return None


def _add_workspace_overlay(
    archive: tarfile.TarFile,
    overlay: Path,
    *,
    filter: Callable[[tarfile.TarInfo], tarfile.TarInfo | None],
) -> dict[str, Any]:
    """Add every regular file under ``overlay`` to ``archive`` at its relative path.

    Symbolic links, non-regular files and names that would extract outside
    the workspace are skipped and reported in the returned record.
    """
    record: dict[str, Any] = {
        "overlay_dir": str(overlay),
        "commit_sha": (os.environ.get(WORKSPACE_OVERLAY_COMMIT_ENV) or "").strip() or None,
        "files": [],
        "skipped": [],
    }
    if not overlay.is_dir():
        record["error"] = "overlay directory is missing"
        print(f"== ovperf workspace overlay: {overlay} is missing; the tree's copies are used ==",
              file=sys.stdout, flush=True)
        return record
    for current, dirnames, filenames in os.walk(overlay, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            source = Path(current) / name
            rel = source.relative_to(overlay).as_posix()
            reason = _workspace_overlay_skip_reason(archive, source, rel, filter)
            if reason is not None:
                record["skipped"].append({"path": rel, "reason": reason})
                continue
            archive.add(source, arcname=f"./{rel}", recursive=False, filter=filter)
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    digest.update(chunk)
            record["files"].append({"path": rel, "sha256": digest.hexdigest(), "size": source.stat().st_size})
    print(
        f"== ovperf workspace overlay: {len(record['files'])} file(s) from {overlay}"
        + (f" (commit {record['commit_sha'][:12]})" if record["commit_sha"] else "")
        + (f", {len(record['skipped'])} skipped" if record["skipped"] else "")
        + " ==",
        file=sys.stdout,
        flush=True,
    )
    return record


def _write_workspace_overlay_record(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:  # the record is evidence, never a reason to fail the sync
        print(f"== ovperf workspace overlay: could not write {path}: {exc} ==", file=sys.stdout, flush=True)


def _workspace_archive_filter(
    info: tarfile.TarInfo,
    excluded: frozenset[str] = WORKSPACE_ARCHIVE_EXCLUDED_NAMES,
    *,
    link_free: bool = False,
) -> tarfile.TarInfo | None:
    parts = tuple(part for part in info.name.split("/") if part and part != ".")
    if not parts:
        return info
    if any(part in excluded for part in parts):
        return None
    basename = parts[-1]
    if basename == ".env" or (
        basename.startswith(".env.") and basename != ".env.example"
    ):
        return None
    if link_free and (info.issym() or info.islnk()):
        return None
    if not (info.isfile() or info.isdir() or info.issym() or info.islnk()):
        return None
    return info


def _remote_preflight_script_windows(remote_workdir: str) -> str:
    """Return the user-local uv bootstrap for a clean Windows task."""
    return f"""\
$ErrorActionPreference = 'Stop'
$ovperfWorkdir = {_powershell_literal(remote_workdir)}
$ovperfUserProfile = [Environment]::GetFolderPath('UserProfile')
if ([string]::IsNullOrWhiteSpace($ovperfUserProfile)) {{
    throw 'ovperf Windows preflight: user profile is unavailable'
}}
$ovperfLocalBin = Join-Path $ovperfUserProfile '.local\\bin'
$ovperfUvPath = Join-Path $ovperfLocalBin 'uv.exe'
New-Item -ItemType Directory -Force -Path $ovperfLocalBin | Out-Null
$env:PATH = $ovperfLocalBin + [IO.Path]::PathSeparator + [string]$env:PATH

if (-not (Test-Path -LiteralPath (Join-Path $ovperfWorkdir 'pyproject.toml'))) {{
    throw 'ovperf Windows preflight: synced pyproject.toml is missing'
}}

if (-not (Test-Path -LiteralPath $ovperfUvPath -PathType Leaf)) {{
    $ovperfInstallerRoot = Join-Path (
        [IO.Path]::GetTempPath()
    ) ('ovperf-uv-' + [Guid]::NewGuid().ToString('N'))
    $ovperfInstallerPath = Join-Path $ovperfInstallerRoot 'install.ps1'
    $ovperfSecurityProtocol = [Net.ServicePointManager]::SecurityProtocol
    try {{
        New-Item -ItemType Directory -Force -Path $ovperfInstallerRoot | Out-Null
        [Net.ServicePointManager]::SecurityProtocol = (
            $ovperfSecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        )
        Write-Output 'ovperf Windows preflight: installing user-local uv'
        $ovperfDownloadParameters = @{{
            UseBasicParsing = $true
            Uri = {_powershell_literal(WINDOWS_REMOTE_UV_INSTALLER_URL)}
            OutFile = $ovperfInstallerPath
        }}
        Invoke-WebRequest @ovperfDownloadParameters
        $env:UV_UNMANAGED_INSTALL = $ovperfLocalBin
        $env:UV_NO_MODIFY_PATH = '1'
        & $ovperfInstallerPath
        if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {{
            throw "ovperf Windows preflight: uv installer exited $LASTEXITCODE"
        }}
    }} finally {{
        Remove-Item Env:UV_UNMANAGED_INSTALL -ErrorAction SilentlyContinue
        Remove-Item Env:UV_NO_MODIFY_PATH -ErrorAction SilentlyContinue
        [Net.ServicePointManager]::SecurityProtocol = $ovperfSecurityProtocol
        Remove-Item -LiteralPath $ovperfInstallerRoot -Recurse -Force -ErrorAction SilentlyContinue
    }}
}}

if (-not (Test-Path -LiteralPath $ovperfUvPath -PathType Leaf)) {{
    throw 'ovperf Windows preflight: uv.exe is unavailable after install'
}}
Write-Output ('ovperf Windows preflight: uv=' + $ovperfUvPath)
& $ovperfUvPath --version
if ($LASTEXITCODE -ne 0) {{
    throw "ovperf Windows preflight: uv --version exited $LASTEXITCODE"
}}
"""


def _run_remote_preflight(
    *,
    config: RemoteRunConfig,
    host: str,
    remote_workdir: str,
    remote_report_dir: str | None = None,
    report_dir: Path,
    metadata_dir: Path,
    install_agent_tools: bool = True,
) -> RemotePreflightResult:
    if config.remote_shell == "powershell":
        if remote_report_dir is None:
            raise ValueError("Windows preflight requires remote_report_dir")
        script_path = metadata_dir / "remote-preflight.ps1"
        stdout_path = metadata_dir / "preflight-stdout.txt"
        stderr_path = metadata_dir / "preflight-stderr.txt"
        script = _remote_preflight_script_windows(remote_workdir)
        script_path.write_text(script, encoding="utf-8")
        completed = _run_powershell_operation(
            config,
            host=host,
            remote_script=script,
            operation_root=remote_report_dir,
            phase="preflight",
            timeout=config.ssh_collect_timeout_seconds,
        )
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        return RemotePreflightResult(
            command=completed.command,
            returncode=completed.returncode,
            script_path=_report_path(report_dir, script_path),
            stdout_path=_report_path(report_dir, stdout_path),
            stderr_path=_report_path(report_dir, stderr_path),
            connection_lost=completed.connection_lost,
            remote_cleanup_confirmed=completed.remote_cleanup_confirmed,
            failed_phase=completed.failed_phase,
        )
    script_path = metadata_dir / "remote-preflight.sh"
    stdout_path = metadata_dir / "preflight-stdout.txt"
    stderr_path = metadata_dir / "preflight-stderr.txt"
    script_path.write_text(REMOTE_PREFLIGHT_SCRIPT, encoding="utf-8")
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=(
            "sh -s -- "
            f"{shlex.quote(remote_workdir)} "
            f"{shlex.quote(DEFAULT_REMOTE_NODE_VERSION)} "
            f"{shlex.quote(DEFAULT_REMOTE_CODEX_VERSION)} "
            f"{shlex.quote(DEFAULT_REMOTE_CLAUDE_VERSION)} "
            f"{shlex.quote(DEFAULT_REMOTE_OPENCODE_VERSION)} "
            f"{shlex.quote(DEFAULT_REMOTE_PI_VERSION)} "
            f"{shlex.quote('true' if install_agent_tools else 'false')}"
        ),
    )
    print(
        f"== ovperf SSH preflight command line: {display_command(command)} ==",
        file=sys.stdout,
        flush=True,
    )
    completed = _run_ssh_command(
        command,
        timeout=config.ssh_collect_timeout_seconds,
        input_text=REMOTE_PREFLIGHT_SCRIPT,
    )
    stdout = completed.stdout
    stderr = completed.stderr
    returncode = completed.returncode
    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemotePreflightResult(
        command=command,
        returncode=returncode,
        script_path=_report_path(report_dir, script_path),
        stdout_path=_report_path(report_dir, stdout_path),
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _run_remote_gpu_preflight(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
    attempt: int,
) -> RemoteGpuPreflightResult:
    suffix = "" if attempt == 1 else f"-attempt-{attempt}"
    script_path = metadata_dir / f"remote-gpu-preflight{suffix}.sh"
    stdout_path = metadata_dir / f"gpu-preflight{suffix}-stdout.txt"
    stderr_path = metadata_dir / f"gpu-preflight{suffix}-stderr.txt"
    script_path.write_text(REMOTE_GPU_PREFLIGHT_SCRIPT, encoding="utf-8")
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script="sh -s",
    )
    print(
        f"== ovperf SSH GPU preflight command line: {display_command(command)} ==",
        file=sys.stdout,
        flush=True,
    )
    completed = _run_ssh_command(
        command,
        timeout=config.ssh_collect_timeout_seconds,
        input_text=REMOTE_GPU_PREFLIGHT_SCRIPT,
    )
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    reachable = (
        _gpu_preflight_marker(completed.stdout, "OVPERF_GPU_PREFLIGHT_REACHABLE=")
        == "1"
    )
    boot_id = _gpu_preflight_marker(
        completed.stdout,
        "OVPERF_GPU_PREFLIGHT_BOOT_ID=",
    )
    native_status = _gpu_preflight_native_status(completed.stdout)
    result = RemoteGpuPreflightResult(
        command=command,
        returncode=completed.returncode,
        duration=completed.duration,
        script_path=_report_path(report_dir, script_path),
        stdout_path=_report_path(report_dir, stdout_path),
        stderr_path=_report_path(report_dir, stderr_path),
        failure_reason=_gpu_preflight_failure_reason(
            completed.returncode,
            stderr=completed.stderr,
            reachable=reachable,
        ),
        nvidia_smi_returncode=native_status,
        boot_id=boot_id or None,
        failure_kind=_gpu_preflight_failure_kind(
            completed.returncode,
            reachable=reachable,
        ),
        reachable=reachable,
    )
    if attempt == 1 and result.reachable and result.failure_kind is not None:
        diagnostics_path, truncated, diagnostics_duration = (
            _capture_remote_gpu_diagnostics(
                config=config,
                host=host,
                report_dir=report_dir,
                metadata_dir=metadata_dir,
            )
        )
        result = dataclasses.replace(
            result,
            duration=result.duration + diagnostics_duration,
            driver_diagnostics_path=diagnostics_path,
            driver_diagnostics_truncated=truncated,
        )
    return result


def _gpu_preflight_marker(stdout: str, prefix: str) -> str | None:
    for line in stdout.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def _gpu_preflight_native_status(stdout: str) -> int | None:
    value = _gpu_preflight_marker(
        stdout,
        "OVPERF_GPU_PREFLIGHT_NVIDIA_SMI_STATUS=",
    )
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _gpu_preflight_failure_kind(
    returncode: int,
    *,
    reachable: bool,
) -> str | None:
    if not reachable:
        return "transport"
    if returncode == 0:
        return None
    if returncode in {124, 255}:
        return "transport"
    return {
        21: "missing_tool",
        22: "native_failure",
        23: "no_gpu_rows",
        24: "missing_driver_info",
    }.get(returncode, "probe_failure")


def _gpu_preflight_quarantine_eligible(result: RemoteGpuPreflightResult) -> bool:
    if not result.reachable:
        return False
    if result.failure_kind in {"no_gpu_rows", "missing_driver_info"}:
        return True
    return (
        result.failure_kind == "native_failure"
        and result.nvidia_smi_returncode is not None
        and result.nvidia_smi_returncode != 0
    )


def _capture_remote_gpu_diagnostics(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
) -> tuple[str | None, bool, float]:
    output_path = metadata_dir / "gpu-preflight-driver-diagnostics.txt"
    try:
        command = _ssh_remote_command(config, host=host, remote_script="sh -s")
        completed = _run_ssh_command(
            command,
            timeout=config.ssh_collect_timeout_seconds,
            input_text=REMOTE_GPU_DIAGNOSTICS_SCRIPT,
        )
        parts = [completed.stdout.rstrip()]
        if completed.stderr.strip():
            parts.append(f"== diagnostics stderr ==\n{completed.stderr.rstrip()}")
        if completed.returncode != 0:
            parts.append(
                f"diagnostics command exited with {completed.returncode}; unavailable"
            )
        text, truncated = _bounded_gpu_diagnostics(
            "\n".join(part for part in parts if part) + "\n"
        )
        output_path.write_text(text, encoding="utf-8")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, False, 0.0
    return _report_path(report_dir, output_path), truncated, completed.duration


def _bounded_gpu_diagnostics(text: str) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    remotely_truncated = text.endswith(REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER)
    if len(encoded) <= REMOTE_GPU_DIAGNOSTIC_MAX_BYTES:
        return text, remotely_truncated
    marker = REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER.encode("utf-8")
    excerpt = encoded[: REMOTE_GPU_DIAGNOSTIC_MAX_BYTES - len(marker)]
    return (
        excerpt.decode("utf-8", errors="ignore")
        + REMOTE_GPU_DIAGNOSTIC_TRUNCATION_MARKER,
        True,
    )


def _gpu_preflight_failure_reason(
    returncode: int,
    *,
    stderr: str,
    reachable: bool | None = None,
) -> str | None:
    if returncode == 0 and reachable is not False:
        return None
    stderr_tail = next(
        (line.strip() for line in reversed(stderr.splitlines()) if line.strip()),
        "",
    )
    if reachable is False or returncode in {124, 255}:
        if returncode == 0:
            return "SSH GPU preflight did not confirm remote reachability"
        if returncode == 124:
            return "SSH GPU preflight transport timed out"
        if stderr_tail:
            return f"SSH GPU preflight transport failed: {stderr_tail}"
        return f"SSH GPU preflight transport exited with {returncode}"
    probe_failures = {
        21: "nvidia-smi was not found",
        22: "nvidia-smi exited with a non-zero status",
        23: "nvidia-smi returned no GPU rows",
        24: "nvidia-smi returned no GPU rows with driver information",
    }
    if returncode in probe_failures:
        return probe_failures[returncode]
    if stderr_tail:
        return f"GPU preflight probe failed: {stderr_tail}"
    return f"GPU preflight probe exited with {returncode}"


def _reboot_remote_host(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteRebootResult:
    stdout_path = metadata_dir / "gpu-preflight-reboot-stdout.txt"
    stderr_path = metadata_dir / "gpu-preflight-reboot-stderr.txt"
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script="sudo reboot now",
    )
    print(
        f"== ovperf SSH reboot command line: {display_command(command)} ==",
        file=sys.stdout,
        flush=True,
    )
    completed = _run_ssh_command(
        command,
        timeout=config.ssh_collect_timeout_seconds,
    )
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    return RemoteRebootResult(
        command=command,
        returncode=completed.returncode,
        duration=completed.duration,
        stdout_path=_report_path(report_dir, stdout_path),
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _upload_remote_codex_auth(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
    agent_home: str,
) -> RemoteCodexAuthUploadResult:
    if not config.codex_auth_files:
        return RemoteCodexAuthUploadResult(command=(), returncode=0, stderr_path=None)

    stderr_path = metadata_dir / "codex-auth-upload-stderr.txt"
    try:
        payload = _codex_auth_archive_payload(config.codex_auth_files)
    except OSError as exc:
        stderr = f"Could not read local Codex auth file: {exc}"
        stderr_path.write_text(stderr, encoding="utf-8")
        return RemoteCodexAuthUploadResult(
            command=(),
            returncode=1,
            stderr_path=_report_path(report_dir, stderr_path),
        )

    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=_agent_home_upload_script(agent_home, _remote_codex_auth_upload_script(agent_home)),
    )
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=config.ssh_collect_timeout_seconds,
        )
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        stderr = _stderr_text(exc.stderr)
        returncode = 124
        timeout_message = (
            "Remote Codex auth upload timed out after "
            f"{config.ssh_collect_timeout_seconds:g} seconds."
        )
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteCodexAuthUploadResult(
        command=command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _codex_auth_archive_payload(paths: Sequence[Path]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz", dereference=False) as archive:
        for path in paths:
            source = path.expanduser().resolve()
            info = archive.gettarinfo(source, arcname=source.name)
            info.mode = 0o600
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with source.open("rb") as file:
                archive.addfile(info, file)
    return stream.getvalue()


def _agent_home_upload_script(agent_home: str, script: str) -> str:
    """An upload into the run's agent home: the run folder and the home are private folders of the SSH user."""
    return f"{_remote_directory_guard_command(posixpath.dirname(agent_home), agent_home)} && {script}"


def _remote_codex_auth_upload_script(agent_home: str) -> str:
    # Only below the run's agent home: the account's own ~/.codex is never read or written.
    codex_home = shlex.quote(posixpath.join(agent_home, "codex"))
    return (
        "umask 077; "
        f"mkdir -p {codex_home} && "
        f"tar -xzf - -C {codex_home} && "
        f"chmod 700 {codex_home} && "
        f"find {codex_home} -type f -exec chmod 600 {{}} +"
    )


def _upload_remote_claude_auth(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
    agent_home: str,
) -> RemoteClaudeAuthUploadResult:
    if not config.claude_auth_files:
        return RemoteClaudeAuthUploadResult(command=(), returncode=0, stderr_path=None)

    stderr_path = metadata_dir / "claude-auth-upload-stderr.txt"
    try:
        payload = _claude_auth_archive_payload(config.claude_auth_files)
    except OSError as exc:
        stderr = f"Could not read local Claude auth file: {exc}"
        stderr_path.write_text(stderr, encoding="utf-8")
        return RemoteClaudeAuthUploadResult(
            command=(),
            returncode=1,
            stderr_path=_report_path(report_dir, stderr_path),
        )

    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=_agent_home_upload_script(agent_home, _remote_claude_auth_upload_script(agent_home)),
    )
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=config.ssh_collect_timeout_seconds,
        )
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        stderr = _stderr_text(exc.stderr)
        returncode = 124
        timeout_message = (
            "Remote Claude auth upload timed out after "
            f"{config.ssh_collect_timeout_seconds:g} seconds."
        )
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteClaudeAuthUploadResult(
        command=command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _claude_auth_archive_payload(paths: Sequence[Path]) -> bytes:
    source_env = os.environ
    claude_config_dir = _default_claude_config_dir(source_env).resolve()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz", dereference=False) as archive:
        for path in paths:
            source = path.expanduser().resolve()
            info = archive.gettarinfo(
                source,
                arcname=_claude_auth_archive_name(source, claude_config_dir),
            )
            info.mode = 0o600
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with source.open("rb") as file:
                archive.addfile(info, file)
    return stream.getvalue()


def _claude_auth_archive_name(source: Path, claude_config_dir: Path) -> str:
    if source.name == _CLAUDE_HOME_FILENAME:
        return _CLAUDE_HOME_FILENAME
    try:
        relative = source.relative_to(claude_config_dir)
    except ValueError:
        relative = Path(source.name)
    return posixpath.join(_CLAUDE_CONFIG_SUBDIR, relative.as_posix())


def _agent_home_unpack_command(agent_home: str) -> str:
    """Unpack the archive on standard input into a scratch folder inside the agent home, removed on exit."""
    return (
        "umask 077; "
        f"tmp_dir=$(mktemp -d {shlex.quote(posixpath.join(agent_home, '.upload.XXXXXX'))}) && "
        'trap \'rm -rf "$tmp_dir"\' EXIT HUP INT TERM && '
        'tar -xzf - -C "$tmp_dir"'
    )


def _remote_claude_auth_upload_script(agent_home: str) -> str:
    # Only below the run's agent home: the account's own ~/.claude and
    # ~/.claude.json are never read or written. `.claude.json` goes into the
    # folder the job's CLAUDE_CONFIG_DIR names.
    claude_dir = shlex.quote(posixpath.join(agent_home, "claude"))
    return (
        f"{_agent_home_unpack_command(agent_home)} && "
        f"mkdir -p {claude_dir} && "
        f'{{ if [ -d "$tmp_dir/.claude" ]; then cp -R "$tmp_dir/.claude/." {claude_dir}/; fi; }} && '
        f'{{ if [ -f "$tmp_dir/.claude.json" ]; then cp "$tmp_dir/.claude.json" {claude_dir}/.claude.json; fi; }} && '
        f"find {claude_dir} -type d -exec chmod 700 {{}} + && "
        f"find {claude_dir} -type f -exec chmod 600 {{}} +"
    )


def _upload_remote_opencode_auth(
    *,
    config: RemoteRunConfig,
    host: str,
    report_dir: Path,
    metadata_dir: Path,
    agent_home: str,
) -> RemoteOpencodeAuthUploadResult:
    if not config.opencode_auth_files:
        return RemoteOpencodeAuthUploadResult(command=(), returncode=0, stderr_path=None)

    stderr_path = metadata_dir / "opencode-auth-upload-stderr.txt"
    try:
        payload = _opencode_auth_archive_payload(config.opencode_auth_files)
    except OSError as exc:
        stderr = f"Could not read local OpenCode auth/config file: {exc}"
        stderr_path.write_text(stderr, encoding="utf-8")
        return RemoteOpencodeAuthUploadResult(
            command=(),
            returncode=1,
            stderr_path=_report_path(report_dir, stderr_path),
        )

    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=_agent_home_upload_script(agent_home, _remote_opencode_auth_upload_script(agent_home)),
    )
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=config.ssh_collect_timeout_seconds,
        )
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        stderr = _stderr_text(exc.stderr)
        returncode = 124
        timeout_message = (
            "Remote OpenCode auth/config upload timed out after "
            f"{config.ssh_collect_timeout_seconds:g} seconds."
        )
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteOpencodeAuthUploadResult(
        command=command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
    )


def _opencode_auth_archive_members(paths: Sequence[Path]) -> list[tuple[Path, str]]:
    """Each named OpenCode file with its place in the upload archive, one file per place."""
    source_env = os.environ
    opencode_config_dir = _default_opencode_config_dir(source_env).resolve()
    opencode_data_dir = _default_opencode_data_dir(source_env).resolve()
    explicit_config_path = _resolved_env_path(source_env, "OPENCODE_CONFIG")
    explicit_tui_config_path = _resolved_env_path(source_env, "OPENCODE_TUI_CONFIG")
    sources = [path.expanduser().resolve() for path in paths]
    priority_paths = [
        path
        for path in (explicit_config_path, explicit_tui_config_path)
        if path is not None and path in sources
    ]
    ordered_sources = [
        *priority_paths,
        *(path for path in sources if path not in priority_paths),
    ]
    members: dict[str, Path] = {}
    for source in ordered_sources:
        arcname = _opencode_auth_archive_name(
            source,
            opencode_config_dir=opencode_config_dir,
            opencode_data_dir=opencode_data_dir,
            explicit_config_path=explicit_config_path,
            explicit_tui_config_path=explicit_tui_config_path,
        )
        members.setdefault(arcname, source)
    return [(source, arcname) for arcname, source in members.items()]


def _opencode_auth_archive_payload(paths: Sequence[Path]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz", dereference=False) as archive:
        for source, arcname in _opencode_auth_archive_members(paths):
            info = archive.gettarinfo(
                source,
                arcname=arcname,
            )
            info.mode = 0o600
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with source.open("rb") as file:
                archive.addfile(info, file)
    return stream.getvalue()


def _opencode_auth_archive_name(
    source: Path,
    *,
    opencode_config_dir: Path,
    opencode_data_dir: Path,
    explicit_config_path: Path | None = None,
    explicit_tui_config_path: Path | None = None,
) -> str:
    if explicit_config_path is not None and source == explicit_config_path:
        return posixpath.join(_XDG_CONFIG_SUBDIR, "opencode", "opencode.json")
    if explicit_tui_config_path is not None and source == explicit_tui_config_path:
        return posixpath.join(_XDG_CONFIG_SUBDIR, "opencode", "tui.json")

    try:
        relative = source.relative_to(opencode_data_dir)
    except ValueError:
        relative = None
    if relative is not None or source.name in DEFAULT_OPENCODE_DATA_FILENAMES:
        return posixpath.join(
            ".local",
            "share",
            "opencode",
            (relative or Path(source.name)).as_posix(),
        )

    try:
        relative = source.relative_to(opencode_config_dir)
    except ValueError:
        relative = Path(source.name)
    return posixpath.join(_XDG_CONFIG_SUBDIR, "opencode", relative.as_posix())


def _resolved_env_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name)
    return Path(value).expanduser().resolve() if value else None


OPENCODE_PROGRAM_ENV = "OVPERF_REMOTE_OPENCODE"
OPENCODE_JOB_DATA_HOME_ENV = "OVPERF_REMOTE_OPENCODE_XDG_DATA_HOME"


def _opencode_wrapper_source(agent_home: str) -> str:
    """The `opencode` the job finds first on PATH when the run uploaded an OpenCode auth.json.

    OpenCode reads that file from $XDG_DATA_HOME/opencode. The variable means
    something to every program, so only this wrapper sets it, for the one
    program it starts: the worker's own opencode, found by the job script
    before it changed PATH. A caller that set its own XDG_DATA_HOME keeps it.
    """
    data_home = shlex.quote(posixpath.join(agent_home, "data"))
    return (
        "#!/bin/sh\n"
        "# Written by ovperf-remote for one run and removed with the agent home of that run.\n"
        f'if [ "${{XDG_DATA_HOME-}}" = "${{{OPENCODE_JOB_DATA_HOME_ENV}-}}" ]; then\n'
        f"    XDG_DATA_HOME={data_home}\n"
        "    export XDG_DATA_HOME\n"
        "fi\n"
        f'exec "${{{OPENCODE_PROGRAM_ENV}:?no opencode was on PATH when the job started}}" "$@"\n'
    )


def _remote_opencode_auth_upload_script(agent_home: str) -> str:
    # Only below the run's agent home: the account's own OpenCode config and
    # login are never read or written.
    config_dir = shlex.quote(posixpath.join(agent_home, "opencode-config"))
    data_dir = shlex.quote(posixpath.join(agent_home, "data", "opencode"))
    bin_dir = shlex.quote(posixpath.join(agent_home, "bin"))
    wrapper = shlex.quote(posixpath.join(agent_home, "bin", "opencode"))
    return (
        f"{_agent_home_unpack_command(agent_home)} && "
        '{ if [ -d "$tmp_dir/.config/opencode" ]; then '
        f'mkdir -p {config_dir} && cp -R "$tmp_dir/.config/opencode/." {config_dir}/ && '
        f"find {config_dir} -type f -exec chmod 600 {{}} +; "
        "fi; } && "
        '{ if [ -d "$tmp_dir/.local/share/opencode" ]; then '
        f'mkdir -p {data_dir} {bin_dir} && cp -R "$tmp_dir/.local/share/opencode/." {data_dir}/ && '
        f"find {data_dir} -type f -exec chmod 600 {{}} + && "
        f"printf '%s' {shlex.quote(_opencode_wrapper_source(agent_home))} > {wrapper} && chmod 700 {wrapper}; "
        "fi; } && "
        f"find {shlex.quote(agent_home)} -type d -exec chmod 700 {{}} +"
    )


def _assignment_files(assignment: tuple[Sequence[str], Sequence[str]]) -> dict[str, bytes]:
    """The two files a job's worker receives: its node IDs and the plugin that applies them."""
    assigned, collected = assignment
    return {
        ASSIGNMENT_FILE_NAME: assignment_text(assigned, collected).encode("utf-8"),
        f"{ASSIGNMENT_PLUGIN_MODULE}.py": plugin_source().encode("utf-8"),
    }


def _files_archive_payload(files: Mapping[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o600
            info.mtime = int(time.time())
            archive.addfile(info, io.BytesIO(content))
    return stream.getvalue()


def _upload_remote_assignment(
    *,
    config: RemoteRunConfig,
    host: str,
    files: Mapping[str, bytes],
    remote_dir: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteAssignmentUploadResult:
    """Put a job's assignment files into its private folder on the worker.

    The files travel on standard input (scp on Windows), so their size does not
    count against the length of the job's command.
    """
    upload = (
        _upload_remote_assignment_windows
        if config.remote_shell == "powershell"
        else _upload_remote_assignment_posix
    )
    result, stderr = upload(config=config, host=host, files=files, remote_dir=remote_dir)
    stderr_path = metadata_dir / "assignment-upload-stderr.txt"
    stderr_path.write_text(stderr, encoding="utf-8")
    return dataclasses.replace(result, stderr_path=_report_path(report_dir, stderr_path))


def _upload_remote_assignment_posix(
    *,
    config: RemoteRunConfig,
    host: str,
    files: Mapping[str, bytes],
    remote_dir: str,
) -> tuple[RemoteAssignmentUploadResult, str]:
    """One ssh command with the files as an archive on standard input; returns the result and its stderr."""
    uploaded = " ".join(shlex.quote(posixpath.join(remote_dir, name)) for name in files)
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=(
            f"{_remote_directory_guard_command(posixpath.dirname(remote_dir), remote_dir)} && "
            f"umask 077 && tar -xzf - -C {shlex.quote(remote_dir)} && chmod 600 {uploaded}"
        ),
    )
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            input=_files_archive_payload(files),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=config.ssh_collect_timeout_seconds,
        )
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        stderr = _append_stderr(
            _stderr_text(exc.stderr),
            f"Remote assignment upload timed out after {config.ssh_collect_timeout_seconds:g} seconds.",
        )
    return RemoteAssignmentUploadResult(command=command, returncode=returncode, stderr_path=None), stderr


def _upload_remote_assignment_windows(
    *,
    config: RemoteRunConfig,
    host: str,
    files: Mapping[str, bytes],
    remote_dir: str,
) -> tuple[RemoteAssignmentUploadResult, str]:
    """One mkdir, then one scp per file; returns the result and its stderr."""
    timeout = config.ssh_collect_timeout_seconds
    target = _ssh_target(config, host)
    upload = _run_ssh_command(target.command(_windows_mkdir_command(remote_dir)), timeout=timeout)
    if upload.returncode != 0:
        lost = _transport_connection_lost(upload)
        return RemoteAssignmentUploadResult(
            command=upload.command, returncode=upload.returncode, stderr_path=None,
            connection_lost=lost, remote_cleanup_confirmed=not lost, failed_phase="assignment_upload.bootstrap",
        ), upload.stderr
    with tempfile.TemporaryDirectory(prefix="ovperf-assignment-") as temp_dir:
        for name, content in files.items():
            local_file = Path(temp_dir) / name
            local_file.write_bytes(content)
            upload = _run_scp_command(
                target.scp_command(posixpath.join(remote_dir, name), str(local_file), upload=True),
                timeout=timeout, phase="assignment_upload",
            )
            if upload.returncode != 0:
                break
    stderr = upload.stderr
    connection_lost = upload.connection_lost
    cleanup_confirmed = upload.remote_cleanup_confirmed
    failed_phase = upload.failed_phase
    if upload.returncode != 0 and not upload.connection_lost:
        cleanup = _run_ssh_command(target.command(_windows_rmdir_command(remote_dir)), timeout=timeout)
        if cleanup.returncode != 0:
            stderr = _append_stderr(stderr, f"Windows assignment cleanup exited with {cleanup.returncode}.")
            connection_lost = _transport_connection_lost(cleanup)
            cleanup_confirmed = False
            failed_phase = failed_phase or "assignment_upload.cleanup"
    return RemoteAssignmentUploadResult(
        command=upload.command, returncode=upload.returncode, stderr_path=None,
        connection_lost=connection_lost, remote_cleanup_confirmed=cleanup_confirmed, failed_phase=failed_phase,
    ), stderr


def _upload_remote_dotenv(
    *,
    config: RemoteRunConfig,
    host: str,
    payload: str,
    remote_dotenv_path: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteDotenvUploadResult:
    if not payload:
        return RemoteDotenvUploadResult(command=(), returncode=0, stderr_path=None)
    if config.remote_shell == "powershell":
        return _upload_remote_dotenv_windows(
            config=config,
            host=host,
            payload=payload,
            remote_dotenv_path=remote_dotenv_path,
            report_dir=report_dir,
            metadata_dir=metadata_dir,
        )

    stderr_path = metadata_dir / "dotenv-upload-stderr.txt"
    write_source = '''import os, shutil, stat, sys
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
try:
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_nlink != 1:
        raise ValueError("unsafe remote dotenv file")
    os.ftruncate(fd, 0)
    with os.fdopen(fd, "wb", closefd=False) as output:
        shutil.copyfileobj(sys.stdin.buffer, output)
finally:
    os.close(fd)
'''
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=(
            f"{_remote_directory_guard_command(posixpath.dirname(remote_dotenv_path))} && "
            f"umask 077 && mkdir -p {shlex.quote(posixpath.dirname(remote_dotenv_path))} "
            f"&& chmod 700 {shlex.quote(posixpath.dirname(remote_dotenv_path))} "
            f"&& python3 -I -c {shlex.quote(write_source)} {shlex.quote(remote_dotenv_path)} "
            f"&& chmod 600 {shlex.quote(remote_dotenv_path)}"
        ),
    )
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=config.ssh_collect_timeout_seconds,
        )
        stderr = _stderr_text(completed.stderr)
        returncode = int(completed.returncode)
    except subprocess.TimeoutExpired as exc:
        stderr = _stderr_text(exc.stderr)
        returncode = 124
        timeout_message = (
            "Remote dotenv upload timed out after "
            f"{config.ssh_collect_timeout_seconds:g} seconds."
        )
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteDotenvUploadResult(
        command=command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
    )



def _upload_remote_dotenv_windows(
    *,
    config: RemoteRunConfig,
    host: str,
    payload: str,
    remote_dotenv_path: str,
    report_dir: Path,
    metadata_dir: Path,
) -> RemoteDotenvUploadResult:
    """Upload a no-BOM dotenv file without placing its contents on an argv."""
    stderr_path = metadata_dir / "dotenv-upload-stderr.txt"
    private_dir = posixpath.dirname(remote_dotenv_path)
    bootstrap = _run_ssh_command(
        _ssh_target(config, host).command(_windows_mkdir_command(private_dir)),
        timeout=config.ssh_collect_timeout_seconds,
    )
    if bootstrap.returncode != 0:
        connection_lost = _transport_connection_lost(bootstrap)
        stderr_path.write_text(bootstrap.stderr, encoding="utf-8")
        return RemoteDotenvUploadResult(
            command=bootstrap.command,
            returncode=bootstrap.returncode,
            stderr_path=_report_path(report_dir, stderr_path),
            connection_lost=connection_lost,
            remote_cleanup_confirmed=not connection_lost,
            failed_phase="dotenv_upload.bootstrap",
        )

    with tempfile.TemporaryDirectory(prefix="ovperf-dotenv-") as temp_dir:
        # The directory cleans up after scp, which needs the file closed on Windows.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=temp_dir, delete=False
        ) as local_dotenv:
            local_dotenv.write(payload.encode("utf-8"))
            local_path = local_dotenv.name
        command = _ssh_target(config, host).scp_command(
            remote_dotenv_path,
            local_path,
            upload=True,
        )
        upload = _run_scp_command(
            command,
            timeout=config.ssh_collect_timeout_seconds,
            phase="dotenv_upload",
        )

    stderr = upload.stderr
    cleanup_confirmed = upload.remote_cleanup_confirmed
    connection_lost = upload.connection_lost
    failed_phase = upload.failed_phase
    returncode = upload.returncode
    if upload.returncode != 0 and not upload.connection_lost:
        cleanup = _run_ssh_command(
            _ssh_target(config, host).command(
                _windows_rmdir_command(private_dir)
            ),
            timeout=config.ssh_collect_timeout_seconds,
        )
        if cleanup.returncode != 0:
            cleanup_lost = _transport_connection_lost(cleanup)
            warning = (
                "Windows dotenv private-state cleanup exited with "
                f"{cleanup.returncode}."
            )
            stderr = f"{stderr}\n{warning}" if stderr else warning
            connection_lost = cleanup_lost
            cleanup_confirmed = False
            failed_phase = failed_phase or "dotenv_upload.cleanup"
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteDotenvUploadResult(
        command=upload.command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
        connection_lost=connection_lost,
        remote_cleanup_confirmed=cleanup_confirmed,
        failed_phase=failed_phase,
    )



def _collection_observation(observer, **event):
    if observer is not None:
        item = event.get('current_item')
        if item is not None and (not isinstance(item, str) or len(item) > 1000 or '\\' in item
                or item.startswith('/') or '..' in item.split('/') or re.match(r'^[A-Za-z]:', item)
                or any(ord(char) < 32 for char in item)):
            event['current_item'] = None
        try:
            observer(event)
        except Exception:
            pass  # Visibility must not change transport or extraction outcomes.


@contextlib.contextmanager
def _observe_collection_file(path, observer):
    """Observe the existing subprocess output file without changing process ownership."""
    if observer is None:
        yield
        return
    event = {'stage': 'download', 'operation': 'archive_download', 'state': 'active',
             'representation': 'compressed_archive', 'current_item': None, 'total_bytes': None}
    last = -1
    def observe():
        nonlocal last
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        if size > last:
            last = size
            _collection_observation(observer, **event, completed_bytes=size)
    stopped = threading.Event()
    def watch():
        while not stopped.wait(.2):
            observe()
    observe()
    worker = threading.Thread(target=watch, name='ovperf-collection-observer')
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
        observe()


def _extract_collected_report_archive(
    archive_path: Path, destination: Path, *, progress_observer=None,
) -> str | None:
    _extract_tar_archive(
        archive_path, destination,
        **({'progress_observer': progress_observer} if progress_observer is not None else {}),
    )
    try:
        archive_path.unlink()
    except OSError as exc:
        return f"Could not remove extracted remote report archive: {exc}"
    return None


def _download_posix_report_archive(
    config: RemoteRunConfig, command: Sequence[str], archive_path: Path,
    *, progress_observer=None,
) -> tuple[int, str]:
    try:
        with archive_path.open("wb") as archive, _observe_collection_file(archive_path, progress_observer):
            completed = _run_tracked_ssh_subprocess(
                list(command), stdout=archive, stderr=subprocess.PIPE, check=False,
                timeout=config.ssh_collect_timeout_seconds,
            )
        returncode, stderr = int(completed.returncode), _stderr_text(completed.stderr)
    except subprocess.TimeoutExpired as exc:
        returncode, stderr = 124, _stderr_text(exc.stderr)
        timeout_message = (
            "Remote report collection timed out after "
            f"{config.ssh_collect_timeout_seconds:g} seconds."
        )
        stderr = f"{stderr}\n{timeout_message}" if stderr else timeout_message
    if progress_observer is not None:
        _collection_observation(progress_observer, stage='download', operation='archive_download',
            state='completed' if returncode == 0 else 'failed', representation='compressed_archive',
            current_item=None, completed_bytes=archive_path.stat().st_size, total_bytes=None)
    return returncode, stderr


def _collect_remote_report(
    *,
    config: RemoteRunConfig,
    host: str,
    remote_report_dir: str,
    report_dir: Path,
    destination: Path,
    metadata_dir: Path,
    remote_workdir: str | None = None,
    metadata_only: bool = False,
    report_prefixes: Sequence[str | Path] = (),
    progress_observer=None,
) -> RemoteCollectResult:
    if config.remote_shell == "powershell":
        if remote_workdir is None:
            raise ValueError("Windows report collection requires remote_workdir")
        return _collect_remote_report_windows(
            config=config,
            host=host,
            remote_report_dir=remote_report_dir,
            remote_workdir=remote_workdir,
            report_dir=report_dir,
            destination=destination,
            metadata_dir=metadata_dir,
            progress_observer=progress_observer,
        )
    archive_path = metadata_dir / "remote-report.tar.gz"
    recorded_archive_path = _report_path(report_dir, archive_path)
    stderr_path = metadata_dir / _COLLECT_STDERR_FILENAME
    command = _ssh_remote_command(
        config,
        host=host,
        remote_script=(f"cd {shlex.quote(remote_report_dir)} && find . -name ovperf-report.json -type f -print0 | tar --null -T - -czf -"
                       if metadata_only else _remote_report_archive_script(
                           remote_report_dir, report_prefixes=report_prefixes)),
    )
    extraction_error = None
    returncode, stderr = _download_posix_report_archive(
        config, command, archive_path, progress_observer=progress_observer,
    )
    if returncode == 0:
        try:
            cleanup_warning = _extract_collected_report_archive(
                archive_path, destination, progress_observer=progress_observer,
            )
        except (OSError, tarfile.TarError, ValueError) as exc:
            returncode = 1
            extraction_error = f"Could not extract remote report archive: {exc}"
        else:
            stderr = _append_stderr(stderr, cleanup_warning)
            if cleanup_warning is None:
                recorded_archive_path = None
    excluded_files_path, excluded_files_count, excluded_files = (
        _remote_archive_excluded_files_payload(destination, report_dir)
    )
    stderr = _append_stderr(stderr, extraction_error)
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteCollectResult(
        command=command,
        returncode=returncode,
        stderr_path=_report_path(report_dir, stderr_path),
        archive_path=recorded_archive_path,
        excluded_files_path=excluded_files_path,
        excluded_files_count=excluded_files_count,
        excluded_files=excluded_files,
    )



_COLLECTION_SCRIPT_PYTHON = r"""
import fnmatch
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path

root = Path(__REPORT_DIR__)
path_excludes = tuple(json.loads(__PATH_EXCLUDES__))
extension_excludes = tuple(json.loads(__EXTENSION_EXCLUDES__))
artifact_keep = tuple(json.loads(__ARTIFACT_KEEP__))
max_bytes = int(__MAX_BYTES__)
manifest_name = __MANIFEST_NAME__
private_pattern = re.compile(r"^\..+-private$")

if not root.is_dir():
    raise SystemExit("ovperf collector: report directory is missing")

selected = []
excluded = []
for candidate in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
    relative = candidate.relative_to(root)
    if any(private_pattern.fullmatch(part) for part in relative.parts):
        continue
    if candidate.is_symlink() and candidate.suffix == ".qdstrm":
        excluded.append(("symlink", 0, relative.as_posix()))
        continue
    if not candidate.is_file():
        continue
    relative_text = relative.as_posix()
    basename = relative.name
    try:
        size = candidate.stat().st_size
        with candidate.open("rb") as stream:
            stream.read(1)
    except OSError:
        excluded.append(("unreadable", -1, relative_text))
        continue
    is_artifact = bool(relative.parts and relative.parts[0] == "artifacts")
    path_excluded = any(
        fnmatch.fnmatch(relative_text, pattern.removeprefix("./"))
        for pattern in path_excludes
    )
    extension_excluded = any(
        fnmatch.fnmatch(basename, pattern) for pattern in extension_excludes
    )
    artifact_kept = any(
        fnmatch.fnmatch(basename, pattern) for pattern in artifact_keep
    )
    if path_excluded:
        excluded.append(("path_pattern", size, relative_text))
    elif is_artifact and not artifact_kept:
        excluded.append(("artifact_filter", size, relative_text))
    elif not is_artifact and extension_excluded:
        excluded.append(("extension_pattern", size, relative_text))
    elif not is_artifact and size > max_bytes:
        excluded.append(("too_large", size, relative_text))
    else:
        selected.append((candidate, relative_text))

manifest = root / manifest_name
with manifest.open("w", encoding="utf-8", newline="") as stream:
    stream.write("reason\tsize_bytes\tpath\n")
    for reason, size, relative_text in excluded:
        safe_path = relative_text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
        stream.write(f"{reason}\t{size}\t{safe_path}\n")
selected.append((manifest, manifest_name))

handle, archive_name = tempfile.mkstemp(prefix="ovperf-report-", suffix=".tar.gz")
os.close(handle)
archive_path = Path(archive_name)
try:
    with tarfile.open(archive_path, "w:gz", dereference=False) as archive:
        for candidate, relative_text in selected:
            archive.add(candidate, arcname=relative_text, recursive=False)
except BaseException:
    archive_path.unlink(missing_ok=True)
    raise
print(archive_path.as_posix())
"""


def _collection_script_python(remote_report_dir: str) -> str:
    path_excludes = [
        pattern
        for pattern in REMOTE_REPORT_ARCHIVE_EXCLUDE_PATTERNS
        if not _is_extension_exclude_pattern(pattern)
    ]
    extension_excludes = [
        pattern
        for pattern in REMOTE_REPORT_ARCHIVE_EXCLUDE_PATTERNS
        if _is_extension_exclude_pattern(pattern)
    ]
    return (
        _COLLECTION_SCRIPT_PYTHON
        .replace("__REPORT_DIR__", repr(remote_report_dir))
        .replace("__PATH_EXCLUDES__", repr(json.dumps(path_excludes)))
        .replace("__EXTENSION_EXCLUDES__", repr(json.dumps(extension_excludes)))
        .replace(
            "__ARTIFACT_KEEP__",
            repr(json.dumps(REMOTE_REPORT_ARTIFACT_KEEP_PATTERNS)),
        )
        .replace("__MAX_BYTES__", str(REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES))
        .replace(
            "__MANIFEST_NAME__",
            repr(REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST),
        )
    )


def _windows_collector_archive_path(stdout: str) -> str:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(
            "Windows collector must emit exactly one non-empty archive path "
            f"line; got {len(lines)}."
        )
    try:
        _cmd_windows_path(lines[0])
    except ValueError as exc:
        raise ValueError(f"Windows collector emitted an unsafe archive path: {exc}") from exc
    return lines[0]


def _download_windows_report_archive(
    config: RemoteRunConfig, *, host: str, remote_archive: str,
    local_archive: Path, destination: Path, collector: RemoteCommandResult,
    progress_observer=None,
) -> tuple[RemoteCommandResult, bool, str | None]:
    download_command = _ssh_target(config, host).scp_command(
        remote_archive, str(local_archive), upload=False,
    )
    with _observe_collection_file(local_archive, progress_observer):
        download = _run_scp_command(
            download_command, timeout=config.ssh_collect_timeout_seconds,
            phase="collect_download",
        )
    if progress_observer is not None:
        _collection_observation(progress_observer, stage='download', operation='archive_download',
            state='completed' if download.returncode == 0 else 'failed', representation='compressed_archive',
            current_item=None, completed_bytes=local_archive.stat().st_size if local_archive.exists() else 0,
            total_bytes=None)
    collector = dataclasses.replace(collector, stderr=_append_stderr(collector.stderr, download.stderr))
    if download.returncode != 0:
        return dataclasses.replace(
            collector, returncode=collector.returncode or download.returncode,
            connection_lost=download.connection_lost,
            remote_cleanup_confirmed=download.remote_cleanup_confirmed,
            failed_phase=collector.failed_phase or download.failed_phase,
        ), False, None
    try:
        warning = _extract_collected_report_archive(
            local_archive, destination, progress_observer=progress_observer,
        )
    except (OSError, tarfile.TarError, ValueError) as exc:
        return dataclasses.replace(
            collector, returncode=collector.returncode or 1,
            failed_phase=collector.failed_phase or "collect_extract",
        ), False, f"Could not extract remote report archive: {exc}"
    return dataclasses.replace(collector, stderr=_append_stderr(collector.stderr, warning)), warning is None, None


def _cleanup_windows_report_archive(
    config: RemoteRunConfig, *, host: str, remote_archive: str,
    remote_report_dir: str, collector: RemoteCommandResult,
) -> RemoteCommandResult:
    cleanup_script = (
        "$archive = "
        f"{_powershell_literal(remote_archive)}\n"
        "Remove-Item -LiteralPath $archive -Force "
        "-ErrorAction SilentlyContinue\n"
        "if (Test-Path -LiteralPath $archive) { "
        "throw 'remote collector archive remains' }"
    )
    cleanup = _run_powershell_operation(
        config, host=host, remote_script=cleanup_script,
        operation_root=remote_report_dir, phase="collect_cleanup",
        timeout=config.ssh_collect_timeout_seconds,
    )
    collector = dataclasses.replace(collector, stderr=_append_stderr(collector.stderr, cleanup.stderr))
    if cleanup.returncode != 0 or not cleanup.remote_cleanup_confirmed:
        return dataclasses.replace(
            collector, returncode=collector.returncode or cleanup.returncode or 1,
            connection_lost=cleanup.connection_lost, remote_cleanup_confirmed=False,
            failed_phase=collector.failed_phase or "collect_cleanup",
        )
    return dataclasses.replace(collector, remote_cleanup_confirmed=True)


def _collect_remote_report_windows(
    *,
    config: RemoteRunConfig,
    host: str,
    remote_report_dir: str,
    remote_workdir: str,
    report_dir: Path,
    destination: Path,
    metadata_dir: Path,
    progress_observer=None,
) -> RemoteCollectResult:
    local_archive = metadata_dir / "remote-report.tar.gz"
    recorded_archive_path: str | None = _report_path(report_dir, local_archive)
    stderr_path = metadata_dir / _COLLECT_STDERR_FILENAME
    # Intentional: bypass remote_shell dispatch because stdin carries the Python
    # collector. An explicit cmd.exe wrapper makes the one-line native command
    # work whether OpenSSH's configured default shell is cmd or PowerShell.
    _cmd_windows_path(remote_workdir)
    # -I: the workspace is the working folder, so its modules must not
    # replace the ones the collector imports.
    remote_command = _windows_remote_uv_command(
        "--directory", remote_workdir, "run", "--no-project", "python", "-I", "-"
    )
    command = _ssh_target(config, host).command(remote_command)
    collector = _run_ssh_command(
        command,
        timeout=config.ssh_collect_timeout_seconds,
        input_text=_collection_script_python(remote_report_dir),
    )
    connection_lost = _transport_connection_lost(collector)
    collector = dataclasses.replace(
        collector, connection_lost=connection_lost,
        remote_cleanup_confirmed=not connection_lost,
        failed_phase="collect" if collector.returncode != 0 else None,
    )
    remote_archive: str | None = None
    extraction_error: str | None = None

    if collector.returncode == 0:
        try:
            remote_archive = _windows_collector_archive_path(collector.stdout)
        except ValueError as exc:
            collector = dataclasses.replace(
                collector, returncode=1, failed_phase="collect_parse",
                remote_cleanup_confirmed=False, stderr=_append_stderr(collector.stderr, str(exc)),
            )
    if remote_archive is not None and not collector.connection_lost:
        collector, removed, extraction_error = _download_windows_report_archive(
            config, host=host, remote_archive=remote_archive,
            local_archive=local_archive, destination=destination, collector=collector,
            progress_observer=progress_observer,
        )
        if removed:
            recorded_archive_path = None
        if not collector.connection_lost:
            collector = _cleanup_windows_report_archive(
                config, host=host, remote_archive=remote_archive,
                remote_report_dir=remote_report_dir, collector=collector,
            )
    stderr = _append_stderr(collector.stderr, extraction_error)
    excluded_files_path, excluded_files_count, excluded_files = (
        _remote_archive_excluded_files_payload(destination, report_dir)
    )
    stderr_path.write_text(stderr, encoding="utf-8")
    return RemoteCollectResult(
        command=command,
        returncode=collector.returncode,
        stderr_path=_report_path(report_dir, stderr_path),
        archive_path=recorded_archive_path,
        excluded_files_path=excluded_files_path,
        excluded_files_count=excluded_files_count,
        excluded_files=excluded_files,
        connection_lost=collector.connection_lost,
        remote_cleanup_confirmed=collector.remote_cleanup_confirmed,
        failed_phase=collector.failed_phase,
    )



def _is_extension_exclude_pattern(pattern: str) -> bool:
    # e.g. "*.png", "*.so.*" — a file-extension glob (no path separator).
    # Directory patterns like "./uv-cache" or "*/node_modules/*" are not.
    return pattern.startswith("*.") and "/" not in pattern


def _remote_report_archive_script(
    remote_report_dir: str, *, report_prefixes: Sequence[str | Path] = (),
) -> str:
    # Generated runtime/cache trees and undeclared artifacts can dwarf the report,
    # so exclude them before they cross SSH. The artifacts tree keeps only durable
    # results and bypasses the generic size cap so full transcripts/renders survive.
    prefixes = [Path(prefix) for prefix in report_prefixes]
    if any(prefix.is_absolute() or ".." in prefix.parts or not prefix.parts for prefix in prefixes):
        raise ValueError("unsafe nested report prefix")
    report_roots = [".", *(f"./{prefix.as_posix()}" for prefix in prefixes)]
    # find/tar patterns need literal path escaping in addition to shell quoting.
    root_patterns = [glob.escape(root.replace("\\", "\\\\")) for root in report_roots]
    path_excludes = [
        pattern
        for pattern in REMOTE_REPORT_ARCHIVE_EXCLUDE_PATTERNS
        if not _is_extension_exclude_pattern(pattern)
    ]
    path_excludes += [
        root + pattern[1:]
        for root in root_patterns[1:]
        for pattern in path_excludes
        if pattern.startswith("./")
    ]
    extension_excludes = [
        pattern
        for pattern in REMOTE_REPORT_ARCHIVE_EXCLUDE_PATTERNS
        if _is_extension_exclude_pattern(pattern)
    ]
    exclude_args = " ".join(
        f"--exclude={shlex.quote(pattern)}"
        for pattern in (*path_excludes, "*\n*")
    )
    name_tests = " -o ".join(
        f"-name {shlex.quote(pattern)}" for pattern in extension_excludes
    )
    artifact_keep_tests = "-path '*.hot-path/*' -o " + " -o ".join(
        f"-name {shlex.quote(pattern)}"
        for pattern in REMOTE_REPORT_ARTIFACT_KEEP_PATTERNS
    )
    artifact_prune = " ".join(
        f"-path {shlex.quote(root + '/artifacts')} -prune -o"
        for root in root_patterns
    )
    artifact_roots = " ".join(shlex.quote(root + "/artifacts") for root in report_roots)
    private_prune = "-type d -name '.*-private' -prune -o"
    extension_exclude_find = (
        f"find . {private_prune} {artifact_prune} -type f \\( {name_tests} \\) "
        "-print >> \"$exclude_file\" 2>/dev/null || true; "
        if name_tests
        else ""
    )
    artifact_exclude_find = (
        f"find {artifact_roots} {private_prune} \\( -type f -o \\( -type l "
        "-path '*/switchyard_codex_home/packages/app-server-daemon/*' \\) \\) "
        f"! \\( {artifact_keep_tests} \\) "
        "-print >> \"$exclude_file\" 2>/dev/null || true; "
    )
    quoted_report_dir = shlex.quote(remote_report_dir)
    return (
        "set -e; "
        f"test -d {quoted_report_dir}; "
        "exclude_file=$(mktemp); "
        "unreadable_file=$(mktemp); "
        "oversized_file=$(mktemp); "
        "trap 'rm -f \"$exclude_file\" \"$unreadable_file\" \"$oversized_file\"' "
        "EXIT HUP INT TERM; "
        f"cd {quoted_report_dir}; "
        f"find . {private_prune} -type d ! -readable -print > \"$unreadable_file\" 2>/dev/null || true; "
        f"find . {private_prune} {artifact_prune} -type f "
        f"! \\( {artifact_keep_tests} \\) "
        f"-size +{REMOTE_REPORT_ARCHIVE_MAX_FILE_BYTES}c "
        "-print > \"$oversized_file\" 2>/dev/null || true; "
        "cat \"$unreadable_file\" \"$oversized_file\" > \"$exclude_file\"; "
        f"{extension_exclude_find}"
        f"{artifact_exclude_find}"
        f"find . {private_prune} -type l -name '*.qdstrm' "
        "-print >> \"$exclude_file\" 2>/dev/null || true; "
        f"{{ printf 'reason\\tsize_bytes\\tpath\\n'; "
        "while IFS= read -r path; do "
        "[ -n \"$path\" ] || continue; "
        "printf 'unreadable\\t0\\t%s\\n' \"$path\"; "
        "done < \"$unreadable_file\"; "
        "while IFS= read -r path; do "
        "[ -n \"$path\" ] || continue; "
        "size=$(wc -c < \"$path\" | tr -d ' '); "
        "printf 'too_large\\t%s\\t%s\\n' \"$size\" \"$path\"; "
        "done < \"$oversized_file\"; "
        f"find . {private_prune} -type l -name '*.qdstrm' "
        "-printf 'symlink\\t0\\t%p\\n' 2>/dev/null || true; "
        f"}} > {shlex.quote(REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST)}; "
        f"tar {exclude_args} --no-wildcards --exclude-from=\"$exclude_file\" --ignore-failed-read -czf - ."
    )


def _remote_tmp_cleanup_enabled(env: Mapping[str, str]) -> bool:
    value = env.get(REMOTE_TMP_CLEANUP_ENV)
    if value is None:
        return True
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _remote_tmp_cleanup_prefixes(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = env.get(REMOTE_TMP_CLEANUP_PREFIXES_ENV)
    if not raw:
        return DEFAULT_REMOTE_TMP_CLEANUP_PREFIXES
    parts = tuple(part for part in re.split(r"[,\s]+", raw) if part)
    return parts or DEFAULT_REMOTE_TMP_CLEANUP_PREFIXES


def _remote_tmp_cleanup_script(prefixes: Sequence[str], *, root: str = "/tmp") -> str:
    prefixes = tuple(prefix for prefix in prefixes if prefix)
    if any(prefix in {".", ".."} or any(char in prefix for char in "/\\\x00") for prefix in prefixes):
        raise ValueError("unsafe remote cleanup prefix")
    if not posixpath.isabs(root) or ".." in root.split("/") or root.rstrip("/") == "":
        raise ValueError("unsafe remote cleanup root")
    source = '''import os, shutil, stat, sys
root = sys.argv[1]
if os.path.realpath(root) != os.path.abspath(root):
    sys.exit(0)
try:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
except OSError:
    sys.exit(0)
try:
    info = os.fstat(fd)
    if info.st_uid not in (os.stat("/").st_uid, os.getuid()):
        sys.exit(0)
    if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
        sys.exit(0)
    os.fchdir(fd)
    for name in os.listdir(fd):
        if not name.startswith(tuple(sys.argv[2:])):
            continue
        try:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if info.st_uid != os.getuid() or stat.S_ISLNK(info.st_mode):
                continue
            if stat.S_ISDIR(info.st_mode):
                shutil.rmtree(name)
            else:
                os.unlink(name, dir_fd=fd)
        except OSError:
            pass
finally:
    os.close(fd)
'''
    return shlex.join(["python3", "-I", "-c", source, root, *prefixes]) + "; exit 0"


_OWNED_CLEANUP_PYTHON = '''import os, shutil, stat, sys
home = os.path.realpath(os.path.expanduser("~"))
def safe(path):
    return (os.path.isabs(path) and ".." not in path.split("/")
            and os.path.realpath(path) not in ("/", home, os.path.dirname(home)))
for path in sys.argv[1:]:
    if not safe(path):
        continue
    try:
        info = os.lstat(path)
    except OSError:
        continue
    if stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
        continue
    try:
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(path)
        else:
            os.unlink(path)
    except OSError as error:
        print("ovperf cleanup: could not remove %s: %s" % (path, error), file=sys.stderr)
'''


def _remote_owned_cleanup_script(paths: Sequence[str], *, run_folders: Sequence[str] = ()) -> str:
    """Remove exactly ``paths`` (owned by the SSH user, not symlinks), then empty run folders."""
    unsafe = [path for path in (*paths, *run_folders) if not posixpath.isabs(path) or ".." in path.split("/")]
    if unsafe:
        raise ValueError(f"unsafe remote cleanup path: {unsafe[0]!r}")
    script = shlex.join(["python3", "-I", "-c", _OWNED_CLEANUP_PYTHON, *paths])
    for folder in run_folders:
        script += f"; rmdir {shlex.quote(folder)} 2>/dev/null"
    return script + "; exit 0"


def _cleanup_remote_owned_paths(
    config: RemoteRunConfig,
    owned: Mapping[str, Sequence[str]],
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Remove the folders this run created on each SSH host (best effort)."""
    if not _remote_tmp_cleanup_enabled(dict(os.environ if env is None else env)):
        return
    _remove_remote_owned_paths(config, owned, what="folder(s) this run created")


def _cleanup_remote_agent_homes(
    config: RemoteRunConfig,
    owned: Mapping[str, Sequence[str]],
    *,
    timeout: float | None = None,
) -> None:
    """Remove the folders that hold this run's credentials on each host (best effort).

    These are the run's agent homes (the login files the user named) and the
    private folders of jobs that uploaded a .env. Unlike the scratch cleanup
    this never depends on OVPERF_REMOTE_TMP_CLEANUP: that setting keeps scratch
    for diagnosis, never credentials.
    """
    _remove_remote_owned_paths(config, owned, what="folder(s) with this run's login and .env files", timeout=timeout)


def _owned_run_folders(paths: Sequence[str]) -> list[str]:
    """The run id folders of ``paths``; each is this run's own and goes once it is empty.

    A job's scratch is <root>/<run id>/<job>/{tmp,uv-cache}; the run's agent
    home and a job's private folder are <root>/<run id>/.<name>. Workdirs never
    name the run id folder, so a folder the user named is never a candidate.
    """
    folders = set()
    for path in paths:
        parent, name = posixpath.split(path.rstrip("/"))
        if name in {"tmp", "uv-cache"}:
            folders.add(posixpath.dirname(parent))
        elif name == AGENT_HOME_DIRNAME or (name.startswith(".") and name.endswith("-private")):
            folders.add(parent)
    return sorted(folders)


def _remove_remote_owned_paths(
    config: RemoteRunConfig,
    owned: Mapping[str, Sequence[str]],
    *,
    what: str,
    timeout: float | None = None,
) -> None:
    for host, paths in owned.items():
        unique = list(dict.fromkeys(paths))
        if not unique:
            continue
        try:
            script = _remote_owned_cleanup_script(unique, run_folders=_owned_run_folders(unique))
        except ValueError as exc:
            print(f"ovperf: cleanup on {host} skipped: {exc}", file=sys.stderr, flush=True)
            continue
        print(f"ovperf: removing {len(unique)} {what} on {host}", flush=True)
        try:
            completed = _run_tracked_ssh_subprocess(
                list(_ssh_remote_command(config, host=host, remote_script=script)),
                timeout=config.ssh_collect_timeout_seconds if timeout is None else timeout,
                text=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"ovperf: cleanup on {host} could not run: {exc}", file=sys.stderr, flush=True)
            continue
        if completed.returncode != 0 or (completed.stderr or "").strip():
            print(f"ovperf: cleanup on {host}: {_stderr_text(completed.stderr).strip()}", file=sys.stderr, flush=True)


def _checkpointed_agent_homes(config: RemoteRunConfig) -> dict[str, list[str]]:
    """The agent homes this run's checkpoint names, by worker run name.

    A controller that took the run over (a reattach, a service hand-over) did
    not create these folders itself. It finds them in the stored results of
    finished attempts and in the saved command manifests of active ones.
    """
    try:
        path = _gtl_queue_state_path(config)
        if path is None or not path.is_file():
            return {}
        state = _load_gtl_queue_state(path)
    except (OSError, ValueError, AttributeError):
        # No readable checkpoint, or a release called without a run configuration.
        return {}
    homes: dict[str, list[str]] = {}
    for attempt in state["attempts"]:
        if not isinstance(attempt, dict):
            continue
        record = attempt.get("result") if attempt.get("state") == "completed" else _saved_attempt_manifest(path, attempt)
        agent_home = record.get("remote_agent_home_dir") if isinstance(record, dict) else None
        if _is_run_agent_home(agent_home, state["run_id"]):
            homes.setdefault(str(attempt.get("worker_run_name")), []).append(agent_home)
    return homes


def _saved_attempt_manifest(queue_state_path: Path, attempt: Mapping[str, Any]) -> Any:
    """The command manifest saved for an active attempt when its run was detached or handed over, if any."""
    name = attempt.get("artifact_run_name")
    if not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}:
        return None
    try:
        return json.loads((queue_state_path.parent / "reattach-manifests" / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _is_run_agent_home(path: Any, run_id: str) -> bool:
    """Whether a path read from a checkpoint is the agent home of the run ``run_id`` and nothing else."""
    return (
        isinstance(path, str)
        and posixpath.isabs(path)
        and ".." not in path.split("/")
        and posixpath.basename(path) == AGENT_HOME_DIRNAME
        and posixpath.basename(posixpath.dirname(path)) == run_id
    )


def _cleanup_remote_tmp(
    config: RemoteRunConfig,
    worker_runs: Sequence[WorkerRun],
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    # Optional sweep of the SSH user's /tmp/<prefix>* entries, whoever created
    # them; it runs only when OVPERF_REMOTE_TMP_CLEANUP_PREFIXES names prefixes.
    resolved_env = dict(os.environ if env is None else env)
    if not _remote_tmp_cleanup_enabled(resolved_env):
        return
    prefixes = tuple(p for p in _remote_tmp_cleanup_prefixes(resolved_env) if p)
    if not prefixes:
        return
    seen: set[str] = set()
    hosts = [
        worker.host
        for worker in worker_runs
        if worker.transport == "ssh"
        and worker.host not in seen
        and not seen.add(worker.host)
    ]
    if not hosts:
        return
    try:
        script = _remote_tmp_cleanup_script(prefixes)
    except ValueError as exc:
        print(f"ovperf: /tmp cleanup skipped: {exc}", file=sys.stderr, flush=True)
        return
    for host in hosts:
        print(
            f"ovperf: cleaning /tmp/{{{','.join(prefixes)}}}* on {host}",
            flush=True,
        )
        try:
            completed = _run_tracked_ssh_subprocess(
                list(_ssh_remote_command(config, host=host, remote_script=script)),
                timeout=config.ssh_collect_timeout_seconds,
                text=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"ovperf: /tmp cleanup on {host} could not run: {exc}", file=sys.stderr, flush=True)
            continue
        if completed.returncode != 0:
            print(
                f"ovperf: /tmp cleanup on {host} exited {completed.returncode}: "
                f"{_stderr_text(completed.stderr)}",
                file=sys.stderr,
                flush=True,
            )


def _remote_archive_excluded_files_payload(
    destination: Path,
    report_dir: Path,
) -> tuple[str | None, int, tuple[dict[str, Any], ...]]:
    manifest_path = destination / REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_MANIFEST
    if not manifest_path.is_file():
        return None, 0, ()
    entries = _read_remote_archive_excluded_files_manifest(manifest_path)
    return (
        _report_path(report_dir, manifest_path),
        len(entries),
        tuple(entries[:REMOTE_REPORT_ARCHIVE_EXCLUDED_FILES_PREVIEW_LIMIT]),
    )


def _read_remote_archive_excluded_files_manifest(
    path: Path,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return entries
    for line in lines[1:]:
        reason, size_bytes, excluded_path = _remote_archive_excluded_file_columns(line)
        if reason is None or size_bytes is None or excluded_path is None:
            continue
        entries.append(
            {
                "reason": reason,
                "size_bytes": size_bytes,
                "path": excluded_path,
            }
        )
    return entries


def _remote_archive_excluded_file_columns(
    line: str,
) -> tuple[str | None, int | None, str | None]:
    columns = line.split("\t", 2)
    if len(columns) != 3:
        return None, None, None
    reason, raw_size_bytes, path = columns
    reason = reason.strip()
    path = path.strip()
    if not reason or not path:
        return None, None, None
    try:
        size_bytes = int(raw_size_bytes)
    except ValueError:
        return None, None, None
    if size_bytes < 0:
        return None, None, None
    return reason, size_bytes, path


_REMOTE_COMMAND_BUDGET = threading.local()


@contextlib.contextmanager
def _remote_command_budget(seconds: float):
    previous = getattr(_REMOTE_COMMAND_BUDGET, "deadline", None)
    _REMOTE_COMMAND_BUDGET.deadline = time.monotonic() + seconds
    try:
        yield
    finally:
        _REMOTE_COMMAND_BUDGET.deadline = previous


_SSH_CONSOLE = threading.local()


@contextlib.contextmanager
def _quiet_ssh_console():
    """Keep the output of quick probes off the console (it is still captured)."""
    previous = getattr(_SSH_CONSOLE, "quiet", False)
    _SSH_CONSOLE.quiet = True
    try:
        yield
    finally:
        _SSH_CONSOLE.quiet = previous


def _remote_command_timeout(timeout: float) -> float:
    deadline = getattr(_REMOTE_COMMAND_BUDGET, "deadline", None)
    return timeout if deadline is None else min(timeout, max(0.0, deadline - time.monotonic()))


def _start_remote_collection_budget(seconds: float) -> None:
    if getattr(_REMOTE_COMMAND_BUDGET, "deadline", None) is not None:
        _REMOTE_COMMAND_BUDGET.deadline = time.monotonic() + seconds


def _write_ssh_input(process, input_text, errors) -> None:
    if input_text is not None and process.stdin is not None:
        try:
            process.stdin.write(input_text)
            process.stdin.close()
        except (OSError, ValueError) as exc:
            errors.append(f"Could not write SSH stdin: {type(exc).__name__}: {exc}")


def _wait_for_ssh_ready(
    process, ready_event, stdout_thread, *, started, deadline, startup_timeout,
) -> tuple[bool, str | None]:
    if ready_event is None or startup_timeout is None:
        return False, None
    startup_deadline = min(deadline, started + startup_timeout)
    while not ready_event.is_set() and process.poll() is None:
        remaining = startup_deadline - time.perf_counter()
        if remaining <= 0:
            break
        ready_event.wait(min(0.05, remaining))
    if process.poll() is not None and not ready_event.is_set():
        _join_thread(stdout_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
    if ready_event.is_set():
        return False, None
    if process.poll() is None:
        _terminate_process_tree(process)
        return True, f"SSH ready handshake timed out after {startup_timeout:g} seconds."
    return False, "SSH command exited before ready handshake."


def _communicate_ssh_process(
    process, command, *, timeout, started, input_text,
    ready_marker, startup_timeout, echo,
) -> RemoteCommandResult:
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    stdin_errors: list[str] = []
    ready_event = threading.Event() if ready_marker is not None else None
    stdout_thread = threading.Thread(
        target=_tee_text_stream,
        args=(process.stdout, stdout_chunks, sys.stdout if echo else None, ready_marker, ready_event),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_tee_text_stream,
        args=(process.stderr, stderr_chunks, sys.stderr if echo else None),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    # Stdin can block beyond pipe capacity, so it shares the command deadline.
    stdin_thread = threading.Thread(
        target=_write_ssh_input, args=(process, input_text, stdin_errors), daemon=True,
    )
    stdin_thread.start()
    deadline = started + timeout
    timed_out, handshake_error = _wait_for_ssh_ready(
        process, ready_event, stdout_thread, started=started,
        deadline=deadline, startup_timeout=startup_timeout,
    )
    if not timed_out and process.poll() is None:
        try:
            process.wait(timeout=max(0.0, deadline - time.perf_counter()))
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
    _join_thread(stdout_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
    _join_thread(stderr_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
    _join_thread(stdin_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
    stderr = "".join(stderr_chunks)
    stdin_error = "\n".join(stdin_errors)
    if stdin_error:
        stderr = _append_stderr(stderr, stdin_error)
    if handshake_error:
        stderr = _append_stderr(stderr, handshake_error)
    elif timed_out:
        timeout_message = f"SSH command timed out after {timeout:g} seconds."
        stderr = _append_stderr(stderr, timeout_message)
    return RemoteCommandResult(
        command=tuple(command),
        returncode=124 if timed_out else int(process.returncode or 0),
        duration=time.perf_counter() - started,
        stdout="".join(stdout_chunks),
        stderr=stderr,
        handshake_error=handshake_error,
    )


def _run_ssh_command(
    command: Sequence[str],
    *,
    timeout: float,
    input_text: str | None = None,
    ready_marker: str | None = None,
    startup_timeout: float | None = None,
    echo: bool = True,
    track: bool = True,
) -> RemoteCommandResult:
    """Run one bounded SSH command.

    ``echo`` tees output to the console and ``track`` registers the process for
    worker shutdown/detach handling. A caller that owns the command's lifetime
    itself, rather than the worker run's signal flags, disables both.
    """
    timeout = _remote_command_timeout(timeout)
    if timeout <= 0:
        return RemoteCommandResult(command=tuple(command), returncode=124, duration=0,
                                   stdout="", stderr="Remote phase deadline exceeded")
    started = time.perf_counter()
    if (ready_marker is None) != (startup_timeout is None):
        raise ValueError("ready_marker and startup_timeout must be provided together")

    try:
        process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE if input_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Workload output is not always UTF-8; a strict decoder would stop
            # the reader thread and leave the remote command blocked.
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **_ssh_process_group_kwargs(),
        )
    except OSError as exc:
        return RemoteCommandResult(
            command=tuple(command),
            returncode=127,
            duration=time.perf_counter() - started,
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}",
        )
    try:
        if track:
            _register_ssh_process(process)
        return _communicate_ssh_process(
            process, command, timeout=timeout, started=started, input_text=input_text,
            ready_marker=ready_marker, startup_timeout=startup_timeout,
            echo=echo and not getattr(_SSH_CONSOLE, "quiet", False),
        )
    except BaseException:
        # Interrupts must not leave the SSH process group running.
        _terminate_process_tree(process)
        raise
    finally:
        if track:
            _unregister_ssh_process(process)


def _run_tracked_ssh_subprocess(
    command: Sequence[str],
    *,
    timeout: float,
    stdin: Any = None,
    input: bytes | str | None = None,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
    text: bool = False,
    check: bool = False,
    cwd: str | None = None,
    track: bool = True,
) -> subprocess.CompletedProcess[Any]:
    timeout = _remote_command_timeout(timeout)
    if timeout <= 0:
        raise subprocess.TimeoutExpired(command, timeout)
    if input is not None and stdin is not None:
        raise ValueError("stdin and input may not both be used")

    process = subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE if input is not None else stdin,
        stdout=stdout,
        stderr=stderr,
        text=text,
        **({"encoding": "utf-8", "errors": "replace"} if text else {}),
        cwd=cwd,
        **_ssh_process_group_kwargs(),
    )
    try:
        if track:
            _register_ssh_process(process)
        try:
            completed_stdout, completed_stderr = process.communicate(
                input=input,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process)
            try:
                completed_stdout, completed_stderr = process.communicate(
                    timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS,
                )
            except subprocess.TimeoutExpired as exc:
                completed_stdout = exc.stdout
                completed_stderr = exc.stderr
            raise subprocess.TimeoutExpired(
                list(command),
                timeout,
                output=completed_stdout,
                stderr=completed_stderr,
            ) from None

        completed = subprocess.CompletedProcess(
            list(command),
            int(process.returncode or 0),
            stdout=completed_stdout,
            stderr=completed_stderr,
        )
        if check and completed.returncode:
            raise subprocess.CalledProcessError(
                completed.returncode,
                completed.args,
                output=completed.stdout,
                stderr=completed.stderr,
            )
        return completed
    except BaseException:
        # Interrupts must not leave the process group running.
        _terminate_process_tree(process)
        raise
    finally:
        if track:
            _unregister_ssh_process(process)


def _stream_archive_over_ssh(
    command: Sequence[str],
    *,
    archive_path: Path,
    timeout: float,
    host: str,
) -> subprocess.CompletedProcess[bytes]:
    """Stream a local archive to ``ssh`` stdin, logging upload progress.

    Unlike :func:`_run_tracked_ssh_subprocess`, the archive is fed in chunks by
    a writer thread so the orchestrator can report how much of the (potentially
    multi-gigabyte) workspace has been uploaded, rather than appearing to hang
    for the duration of the transfer.
    """
    timeout = _remote_command_timeout(timeout)
    if timeout <= 0:
        raise subprocess.TimeoutExpired(command, timeout)
    total_bytes = archive_path.stat().st_size
    process = subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_ssh_process_group_kwargs(),
    )
    _register_ssh_process(process)
    try:
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        feed_state: dict[str, Any] = {"sent_bytes": 0, "error": ""}
        stdout_thread = threading.Thread(
            target=_drain_binary_stream,
            args=(process.stdout, stdout_chunks),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_drain_binary_stream,
            args=(process.stderr, stderr_chunks),
            daemon=True,
        )
        writer_thread = threading.Thread(
            target=_feed_archive_to_stdin,
            args=(process, archive_path, total_bytes, host, feed_state),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()
        writer_thread.start()
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
        _join_thread(writer_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
        _join_thread(stdout_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
        _join_thread(stderr_thread, timeout=SSH_TIMEOUT_OUTPUT_DRAIN_SECONDS)
        stdout_bytes = b"".join(stdout_chunks)
        stderr_bytes = b"".join(stderr_chunks)
        feed_error = feed_state.get("error") or ""
        if feed_error:
            suffix = feed_error.encode("utf-8", "replace")
            stderr_bytes = stderr_bytes + b"\n" + suffix if stderr_bytes else suffix
        if timed_out:
            raise subprocess.TimeoutExpired(
                list(command),
                timeout,
                output=stdout_bytes,
                stderr=stderr_bytes,
            )
        return subprocess.CompletedProcess(
            list(command),
            int(process.returncode or 0),
            stdout=stdout_bytes,
            stderr=stderr_bytes,
        )
    finally:
        _unregister_ssh_process(process)


def _drain_binary_stream(stream: Any, chunks: list[bytes]) -> None:
    if stream is None:
        return
    try:
        data = stream.read()
    except (OSError, ValueError):
        return
    if data:
        chunks.append(data)


def _feed_archive_to_stdin(
    process: subprocess.Popen[Any],
    archive_path: Path,
    total_bytes: int,
    host: str,
    feed_state: dict[str, Any],
) -> None:
    stdin = process.stdin
    if stdin is None:
        return
    sent_bytes = 0
    started = time.perf_counter()
    last_logged = started
    _log_remote_workspace_upload_progress(
        host=host, sent_bytes=0, total_bytes=total_bytes, elapsed=0.0
    )
    try:
        with archive_path.open("rb") as archive:
            while True:
                chunk = archive.read(WORKSPACE_SYNC_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                stdin.write(chunk)
                sent_bytes += len(chunk)
                feed_state["sent_bytes"] = sent_bytes
                now = time.perf_counter()
                if now - last_logged >= WORKSPACE_SYNC_PROGRESS_INTERVAL_SECONDS:
                    _log_remote_workspace_upload_progress(
                        host=host,
                        sent_bytes=sent_bytes,
                        total_bytes=total_bytes,
                        elapsed=now - started,
                    )
                    last_logged = now
        stdin.close()
    except (OSError, ValueError) as exc:
        feed_state["error"] = (
            f"Could not stream workspace archive: {type(exc).__name__}: {exc}"
        )
        try:
            stdin.close()
        except (OSError, ValueError):
            pass
    finally:
        _log_remote_workspace_upload_progress(
            host=host,
            sent_bytes=sent_bytes,
            total_bytes=total_bytes,
            elapsed=time.perf_counter() - started,
            final=True,
        )


def _ssh_process_group_kwargs() -> dict[str, Any]:
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {}


def _tee_text_stream(
    stream: TextIO | None,
    chunks: list[str],
    output: TextIO | None,
    ready_marker: str | None = None,
    ready_event: threading.Event | None = None,
) -> None:
    if stream is None:
        return
    try:
        for chunk in iter(stream.readline, ""):
            if ready_marker is not None and ready_marker in chunk:
                assert ready_event is not None
                ready_event.set()
            chunks.append(chunk)
            if output is not None:
                output.write(chunk)
                output.flush()
    except (OSError, ValueError):
        return


def _ssh_target(config: RemoteRunConfig, host: str) -> SshTarget:
    """Build the SSH target for ``host`` from the run config defaults."""
    return SshTarget(
        host=host,
        ssh_command=config.ssh_command,
        options=config.ssh_options,
    )


def _powershell_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _windows_remote_uv_command(*arguments: str) -> str:
    """Invoke user-scoped uv through cmd regardless of the SSH default shell."""
    quoted_arguments = []
    for argument in arguments:
        value = str(argument)
        if not re.fullmatch(r"[A-Za-z0-9 :/\\._@+\-=]+", value):
            raise ValueError(f"unsafe Windows uv argument: {value!r}")
        quoted_arguments.append(f'"{value}"')
    invocation = " ".join([f'"{WINDOWS_REMOTE_UV_PATH}"', *quoted_arguments])
    # The doubled quote after /c is cmd.exe's standard quoted-executable form.
    return f'cmd.exe /d /s /c "{invocation}"'


def _cmd_windows_path(value: str) -> str:
    """Render one canonical absolute Windows path for the default cmd.exe shell."""
    if not re.fullmatch(r"[A-Za-z]:/[A-Za-z0-9 ._/@+\-]+", value):
        raise ValueError(f"unsafe Windows transport path: {value!r}")
    if any(part in {"", ".", ".."} for part in value[3:].split("/")):
        raise ValueError(f"unsafe Windows transport path: {value!r}")
    # Keep forward-slash paths in transport metadata and SCP argv, but render
    # native separators at the cmd.exe boundary. Windows command extensions can
    # interpret ``/segment`` as an option in built-ins such as ``if``/``mkdir``.
    cmd_value = value.replace("/", "\\")
    return f'"{cmd_value}"'


def _windows_mkdir_command(path: str) -> str:
    quoted = _cmd_windows_path(path)
    return f"cmd.exe /d /c if not exist {quoted} mkdir {quoted}"


def _windows_delete_command(path: str) -> str:
    quoted = _cmd_windows_path(path)
    return f"cmd.exe /d /c if exist {quoted} del /f /q {quoted}"


def _windows_rmdir_command(path: str) -> str:
    quoted = _cmd_windows_path(path)
    return f"cmd.exe /d /c if exist {quoted} rmdir /s /q {quoted}"


def _cleanup_remote_windows_scratch(
    config: RemoteRunConfig,
    *,
    host: str,
    remote_workdir: str,
    remote_report_dir: str,
) -> tuple[RemoteCommandResult, ...]:
    """Remove one collected Windows job's workspace and report directory."""
    results = []
    for path in (remote_workdir, remote_report_dir):
        _cmd_windows_path(path)
        result = _run_ssh_command(
            _ssh_target(config, host).command(_windows_rmdir_command(path)),
            timeout=config.ssh_collect_timeout_seconds,
        )
        result = dataclasses.replace(
            result,
            connection_lost=_transport_connection_lost(result),
            remote_cleanup_confirmed=(
                result.returncode == 0 and not _transport_connection_lost(result)
            ),
            failed_phase="scratch_cleanup" if result.returncode != 0 else None,
        )
        results.append(result)
        if result.connection_lost:
            break
    return tuple(results)


def _ssh_remote_command(
    config: RemoteRunConfig,
    *,
    host: str,
    remote_script: str,
    powershell_launcher_path: str | None = None,
) -> tuple[str, ...]:
    if config.remote_shell == "powershell":
        if powershell_launcher_path is None:
            raise ValueError("PowerShell transport requires a provisioned launcher path")
        remote_script = (
            "powershell -NoProfile -NonInteractive -InputFormat None "
            "-ExecutionPolicy Bypass -File "
            + _cmd_windows_path(powershell_launcher_path)
        )
    return _ssh_target(config, host).command(remote_script)


def _ssh_stdin_script(
    config: RemoteRunConfig,
    remote_script: str,
) -> str | None:
    return remote_script if config.remote_shell == "powershell" else None


def _transport_connection_lost(result: RemoteCommandResult) -> bool:
    return (
        result.returncode in {124, 255}
        or result.handshake_error is not None
        or result.connection_lost
    )


def _run_scp_command(
    command: Sequence[str],
    *,
    timeout: float,
    phase: str,
) -> RemoteCommandResult:
    started = time.perf_counter()
    try:
        completed = _run_tracked_ssh_subprocess(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            timeout=timeout,
        )
        returncode = int(completed.returncode)
        stdout = _stderr_text(completed.stdout)
        stderr = _stderr_text(completed.stderr)
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        stdout = _stderr_text(exc.stdout)
        stderr = _stderr_text(exc.stderr)
        message = f"SCP operation timed out after {timeout:g} seconds."
        stderr = f"{stderr}\n{message}" if stderr else message
    except OSError as exc:
        returncode = 127
        stdout = ""
        stderr = f"{type(exc).__name__}: {exc}"
    return RemoteCommandResult(
        command=tuple(command),
        returncode=returncode,
        duration=time.perf_counter() - started,
        stdout=stdout,
        stderr=stderr,
        connection_lost=returncode in {124, 255},
        remote_cleanup_confirmed=returncode not in {124, 255},
        failed_phase=phase if returncode != 0 else None,
    )


def _cleanup_powershell_launcher(
    config: RemoteRunConfig, *, host: str, remote_launcher: str,
    phase: str, timeout: float, result: RemoteCommandResult,
) -> RemoteCommandResult:
    cleanup = _run_ssh_command(
        _ssh_target(config, host).command(_windows_delete_command(remote_launcher)),
        timeout=min(timeout, config.ssh_collect_timeout_seconds),
    )
    if cleanup.returncode != 0:
        warning = f"PowerShell launcher cleanup exited with {cleanup.returncode}."
        cleanup_lost = _transport_connection_lost(cleanup)
        result = dataclasses.replace(
            result, stderr=_append_stderr(result.stderr, warning),
            connection_lost=cleanup_lost, remote_cleanup_confirmed=False,
            failed_phase=(f"{phase}.launcher_cleanup"
                          if cleanup_lost or result.failed_phase is None else result.failed_phase),
        )
    return result


def _run_powershell_operation(
    config: RemoteRunConfig,
    *,
    host: str,
    remote_script: str,
    operation_root: str,
    phase: str,
    timeout: float,
    ready_marker: str | None = None,
    startup_timeout: float | None = None,
) -> RemoteCommandResult:
    """Provision a no-BOM launcher, execute one stdin script, and clean it."""
    if config.remote_shell != "powershell":
        command = _ssh_remote_command(config, host=host, remote_script=remote_script)
        return _run_ssh_command(
            command,
            timeout=timeout,
            input_text=_ssh_stdin_script(config, remote_script),
            ready_marker=ready_marker,
            startup_timeout=startup_timeout,
        )

    launcher_name = f".ovperf-launcher-{uuid.uuid4().hex}.ps1"
    remote_launcher = f"{operation_root.rstrip('/')}/{launcher_name}"
    result: RemoteCommandResult
    with tempfile.TemporaryDirectory(prefix="ovperf-powershell-") as temp_dir:
        local_launcher = Path(temp_dir) / launcher_name
        local_launcher.write_bytes(_POWERSHELL_LAUNCHER.encode("utf-8"))
        bootstrap = _run_ssh_command(
            _ssh_target(config, host).command(_windows_mkdir_command(operation_root)),
            timeout=min(timeout, config.ssh_collect_timeout_seconds),
        )
        if bootstrap.returncode != 0:
            result = dataclasses.replace(
                bootstrap,
                connection_lost=_transport_connection_lost(bootstrap),
                remote_cleanup_confirmed=not _transport_connection_lost(bootstrap),
                failed_phase=f"{phase}.launcher_bootstrap",
            )
            return result

        upload_command = _ssh_target(config, host).scp_command(
            remote_launcher,
            str(local_launcher),
            upload=True,
        )
        upload = _run_scp_command(
            upload_command,
            timeout=min(timeout, config.ssh_collect_timeout_seconds),
            phase=f"{phase}.launcher_upload",
        )
        if upload.returncode != 0:
            result = upload
        else:
            command = _ssh_remote_command(
                config,
                host=host,
                remote_script=remote_script,
                powershell_launcher_path=remote_launcher,
            )
            run = _run_ssh_command(
                command,
                timeout=timeout,
                input_text=_ssh_stdin_script(config, remote_script),
                ready_marker=ready_marker,
                startup_timeout=startup_timeout,
            )
            result = dataclasses.replace(
                run,
                connection_lost=_transport_connection_lost(run),
                remote_cleanup_confirmed=not _transport_connection_lost(run),
                failed_phase=phase if run.returncode != 0 else None,
            )

        if not result.connection_lost:
            result = _cleanup_powershell_launcher(
                config, host=host, remote_launcher=remote_launcher,
                phase=phase, timeout=timeout, result=result,
            )
    return result


def _create_remote_gtl_private_root(config: RemoteRunConfig, host: str) -> str:
    source = "import tempfile; print(tempfile.mkdtemp(prefix='ovperf-gtl-', dir='/tmp'))"
    command = _ssh_remote_command(
        config, host=host, remote_script=shlex.join(["python3", "-I", "-c", source]),
    )
    result = _run_ssh_command(command, timeout=config.ssh_collect_timeout_seconds)
    root = (result.stdout or "").strip()
    if result.returncode != 0 or re.fullmatch(r"/tmp/ovperf-gtl-[a-z0-9_]+", root) is None:
        raise RuntimeError(f"GTL private root creation failed (SSH exit {result.returncode})")
    return root


def _probe_remote_home(config: RemoteRunConfig, host: str) -> str | None:
    """Return the Linux remote HOME, or None (best-effort, never raises)."""
    if config.remote_shell is not None:
        return None
    try:
        command = _ssh_remote_command(
            config, host=host, remote_script='printf %s "${HOME:-}"'
        )
        with _quiet_ssh_console():
            result = _run_ssh_command(command, timeout=config.ssh_collect_timeout_seconds)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if result.returncode != 0:
        return None
    home = (result.stdout or "").strip()
    return home if home.startswith("/") else None


def _probe_remote_windows_temp(config: RemoteRunConfig, host: str) -> str | None:
    """Return the Windows task user's TEMP path, or None.

    Explicit cmd.exe invocation makes expansion independent of OpenSSH's
    configured default shell. The path is validated before it can reach SCP.
    """
    if config.remote_shell != "powershell":
        return None
    command = _ssh_target(config, host).command("cmd.exe /d /c echo %TEMP%")
    try:
        with _quiet_ssh_console():
            result = _run_ssh_command(command, timeout=config.ssh_collect_timeout_seconds)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if result.returncode != 0:
        return None
    temp_root = (result.stdout or "").strip().replace("\\", "/").rstrip("/")
    try:
        _cmd_windows_path(temp_root)
    except ValueError:
        return None
    return temp_root


@lru_cache(maxsize=1)
def _remote_hardware_probe_script() -> str | None:
    """Self-contained Python that prints the target's hardware fingerprint JSON.

    Ships the hardware module source (pure stdlib) so the probe runs with the
    target's system ``python3`` before the workspace/ovperf is installed there.
    Returns None if the source cannot be located (degenerate packaging).
    """
    try:
        source = inspect.getsource(hardware_module)
    except (OSError, TypeError):
        return None
    return (
        source
        + "\nimport json as _json, sys as _sys\n"
        + "_sys.stdout.write(_json.dumps(collect_hardware_fingerprint()))\n"
    )


def _probe_remote_hardware_fingerprint(
    config: RemoteRunConfig | None = None, host: str | None = None,
    *, run: Callable[[list[str], str], Any] | None = None,
    devices: Sequence[Mapping[str, Any]] = (), python: str = "python3",
) -> dict[str, Any] | None:
    """Return the target host's hardware fingerprint, or None (best-effort).

    Collected on the *target* over a single ssh round-trip so that runs which
    fail before the worker writes its report still attribute to the machine
    under test rather than falling back to the orchestrator's hardware (e.g. the
    GTL server). Any failure (ssh, python, parse) returns None.
    """
    # A caller with its own bounded local/SSH runner passes it as ``run``.
    # The normal worker path retains its RemoteRunConfig and SSH behavior.
    script = _remote_hardware_probe_script()
    if script is None:
        return None
    if run is not None:
        # -I: the runner's folder may be the project; its modules must not
        # replace the ones the probe imports.
        command, input_text = [python, "-I", "-"], script
    elif config is None or host is None:
        raise ValueError("Hardware probing requires a command runner or SSH config/host")
    elif config.remote_shell == "powershell":
        # Intentional: stdin carries the probe, so use the bounded direct uv form.
        # -I: no modules from the session's folder, PYTHONPATH or user site.
        command = _ssh_target(config, host).command(
            _windows_remote_uv_command("run", "--no-project", "python", "-I", "-")
        )
        input_text = script
    else:
        payload = base64.b64encode(script.encode("utf-8")).decode("ascii")
        remote_script = (
            f"printf %s {shlex.quote(payload)} | base64 -d | python3 -I - "
            "2>/dev/null"
        )
        command = _ssh_remote_command(
            config, host=host, remote_script=remote_script
        )
        input_text = None
    try:
        with _quiet_ssh_console():
            result = run(command, input_text) if run is not None else _run_ssh_command(
                command, timeout=config.ssh_collect_timeout_seconds, input_text=input_text,
            )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if result.returncode != 0:
        return None
    return _hardware_fingerprint_from_output(result.stdout or "", devices)


def _hardware_fingerprint_from_output(
    output: str, devices: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    text = output.strip()
    if not text:
        return None
    try:
        fingerprint = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(fingerprint, dict) or not fingerprint:
        return None
    if devices:
        details = dict(fingerprint.get("details") or {})
        details["gpu"] = {"available": True, "source": "nvidia-smi prepared-host inventory", "gpus": [
            {"name": d["name"], "uuid": d["uuid"], "pci_bus_id": d["pci"],
             "driver_version": d["driver"], "memory_total_mib": d["memory_total_mib"]} for d in devices]}
        fingerprint = hardware_module.build_hardware_fingerprint(details)
    return fingerprint


def _read_remote_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"No remote ovperf report found at {path.as_posix()}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read remote ovperf report: {exc}"
    if not isinstance(payload, dict):
        return None, "Remote ovperf report is not a JSON object"
    return payload, None


def _remote_report_errors(
    report: dict[str, Any] | None,
    *,
    run_returncode: int,
) -> list[str]:
    if report is None:
        return []
    errors = []
    report_exitstatus = _optional_int(report.get("exitstatus"))
    if (
        report_exitstatus is not None
        and report_exitstatus != 0
        and report_exitstatus != run_returncode
    ):
        errors.append(f"remote ovperf report exitstatus is {report_exitstatus}")

    summary = report.get("summary")
    if isinstance(summary, dict):
        failed = _optional_int(summary.get("failed"))
        if failed and failed > 0:
            noun = "test" if failed == 1 else "tests"
            errors.append(f"remote ovperf report contains {failed} failed {noun}")
    return errors


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


_DELMIA_SCALING_NODEIDS = (
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n256]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n1024]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n4096]",
)
_DELMIA_SCALING_MEANS = (
    "ovphysx.delmia.ovstage.seal.mean",
    "ovphysx.delmia.ovstage.drain.mean",
)
_DELMIA_PARITY_RATIO_NODEIDS = (
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n1]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n64]",
    *_DELMIA_SCALING_NODEIDS,
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n8192]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n16384]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n32768]",
)
_DELMIA_PARITY_FACTOR_NODEIDS = (
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n64]",
    *_DELMIA_SCALING_NODEIDS,
)
_DELMIA_PARITY_FACTOR_NODEID = (
    "tests/perf/ovlibs/ovphysx/test_delmia.py::test_ovphysx_delmia[n4096]"
)
_DELMIA_PARITY_MEANS = (
    "ovphysx.delmia.ovstage.write.mean",
    *_DELMIA_SCALING_MEANS,
    "ovphysx.delmia.tensor.write.mean",
)
_DELMIA_INSERTION_SCALING_NODEIDS = (
    "tests/perf/ovlibs/ovphysx/test_delmia.py::"
    "test_ovphysx_delmia_ompe_104737_dynamic_insertion[c64]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::"
    "test_ovphysx_delmia_ompe_104737_dynamic_insertion[c1280]",
    "tests/perf/ovlibs/ovphysx/test_delmia.py::"
    "test_ovphysx_delmia_ompe_104737_dynamic_insertion[c3600]",
)
_DELMIA_INSERTION_SCALING_COUNTS = (64, 1280, 3600)
_DELMIA_INSERTION_SCALING_METRIC = (
    "ovphysx.delmia.ompe_104737.dynamic_insertion."
    "structural_ingestion.duration"
)
_DELMIA_CPU_NODEIDS_BY_GPU = {
    nodeid.replace("test_delmia.py::", "test_delmia_gpu.py::").replace("[", "_gpu["): nodeid
    for nodeid in (*_DELMIA_PARITY_RATIO_NODEIDS, *_DELMIA_INSERTION_SCALING_NODEIDS)
}


def _delmia_tests_by_worker_mode(
    tests: list[dict[str, Any]],
) -> list[dict[str, list[dict[str, Any]]]]:
    groups: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for test in tests:
        worker = test.get("worker_run_name")
        nodeid = test.get("remote_nodeid")
        if not isinstance(worker, str) or not worker or not isinstance(nodeid, str):
            continue
        cpu_nodeid = _DELMIA_CPU_NODEIDS_BY_GPU.get(nodeid)
        mode = "gpu" if cpu_nodeid is not None else "cpu"
        # Use shared scale keys within each mode without changing report identities.
        group = groups.setdefault((worker, mode), {})
        group.setdefault(cpu_nodeid or nodeid, []).append(test)
    return list(groups.values())


def _finite_metric_value(test: Mapping[str, Any], name: str) -> float | None:
    metrics = test.get("metrics")
    if not isinstance(metrics, list):
        return None
    matches = [
        metric
        for metric in metrics
        if isinstance(metric, dict) and metric.get("name") == name
    ]
    if len(matches) != 1:
        return None
    value = matches[0].get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _delmia_passed_tests(
    worker_tests: Mapping[str, list[dict[str, Any]]], nodeids: Sequence[str],
) -> list[dict[str, Any]]:
    tests = []
    for nodeid in nodeids:
        matches = worker_tests.get(nodeid, [])
        if len(matches) != 1 or matches[0].get("outcome") != "passed":
            return []
        tests.append(matches[0])
    return tests


def _append_delmia_insertion_scaling_metrics(
    tests: list[dict[str, Any]],
) -> None:
    for worker_tests in _delmia_tests_by_worker_mode(tests):
        trio = _delmia_passed_tests(worker_tests, _DELMIA_INSERTION_SCALING_NODEIDS)
        if not trio:
            continue

        durations = [
            _finite_metric_value(test, _DELMIA_INSERTION_SCALING_METRIC)
            for test in trio
        ]
        if any(value is None or value <= 0 for value in durations):
            continue
        values = [value for value in durations if value is not None]
        ratios = (values[1] / values[0], values[2] / values[1])
        x_values = [math.log(count) for count in _DELMIA_INSERTION_SCALING_COUNTS]
        y_values = [math.log(value) for value in values]
        x_mean = sum(x_values) / len(x_values)
        y_mean = sum(y_values) / len(y_values)
        exponent = sum(
            (x - x_mean) * (y - y_mean)
            for x, y in zip(x_values, y_values, strict=True)
        ) / sum((x - x_mean) ** 2 for x in x_values)
        if (
            any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios)
            or not math.isfinite(exponent)
        ):
            continue

        trio[-1]["metrics"].extend(
            (
                {
                    "name": (
                        "ovphysx.delmia.ompe_104737.dynamic_insertion."
                        "structural_ingestion.c1280_over_c64.ratio"
                    ),
                    "value": ratios[0],
                    "source": "ovperf",
                    "description": (
                        "Same-worker structural-ingestion duration ratio at "
                        "c1280 over c64."
                    ),
                },
                {
                    "name": (
                        "ovphysx.delmia.ompe_104737.dynamic_insertion."
                        "structural_ingestion.c3600_over_c1280.ratio"
                    ),
                    "value": ratios[1],
                    "source": "ovperf",
                    "description": (
                        "Same-worker structural-ingestion duration ratio at "
                        "c3600 over c1280."
                    ),
                },
                {
                    "name": (
                        "ovphysx.delmia.ompe_104737.dynamic_insertion."
                        "structural_ingestion.log_log_scaling_exponent"
                    ),
                    "value": exponent,
                    "source": "ovperf",
                    "description": (
                        "Three-point log-log scaling exponent from same-worker "
                        "structural-ingestion durations at c64, c1280, and c3600."
                    ),
                },
            )
        )


def _delmia_scaling_totals(tests: Sequence[dict[str, Any]]) -> list[float]:
    totals = []
    for test in tests:
        means = [_finite_metric_value(test, name) for name in _DELMIA_SCALING_MEANS]
        if any(value is None for value in means):
            return []
        total = sum(value for value in means if value is not None)
        if not math.isfinite(total):
            return []
        totals.append(total)
    return totals


def _append_delmia_incremental_scaling_exponents(
    tests: list[dict[str, Any]],
) -> None:
    for worker_tests in _delmia_tests_by_worker_mode(tests):
        trio = _delmia_passed_tests(worker_tests, _DELMIA_SCALING_NODEIDS)
        if not trio:
            continue

        totals = _delmia_scaling_totals(trio)
        if not totals:
            continue

        delta_low = totals[1] - totals[0]
        delta_high = totals[2] - totals[1]
        if (
            not math.isfinite(delta_low)
            or not math.isfinite(delta_high)
            or delta_low <= 0
            or delta_high <= 0
        ):
            continue
        exponent = (math.log(delta_high) - math.log(delta_low)) / math.log(4)
        if not math.isfinite(exponent):
            continue

        trio[-1]["metrics"].append(
            {
                "name": (
                    "ovphysx.delmia.ovstage.seal_drain."
                    "incremental_scaling_exponent"
                ),
                "value": exponent,
                "source": "ovperf",
                "description": (
                    "Three-point incremental scaling exponent from same-worker "
                    "OVStage seal-plus-drain means at n256, n1024, and n4096 "
                    "(1=linear, 2=quadratic)."
                ),
            }
        )


def _delmia_tensor_parity_ratio(test: dict[str, Any]) -> float | None:
    means = [_finite_metric_value(test, name) for name in _DELMIA_PARITY_MEANS]
    if any(value is None for value in means):
        return None
    control_cost = sum(value for value in means[:3] if value is not None)
    tensor_cost = means[-1]
    if (
        not math.isfinite(control_cost) or control_cost <= 0
        or tensor_cost is None or tensor_cost <= 0
    ):
        return None
    ratio = control_cost / tensor_cost
    return ratio if math.isfinite(ratio) and ratio > 0 else None


def _append_delmia_tensor_parity_metrics(tests: list[dict[str, Any]]) -> None:
    for worker_tests in _delmia_tests_by_worker_mode(tests):
        ratios: dict[str, tuple[dict[str, Any], float]] = {}
        for nodeid in _DELMIA_PARITY_RATIO_NODEIDS:
            matches = worker_tests.get(nodeid, [])
            if len(matches) != 1 or matches[0].get("outcome") != "passed":
                continue
            test = matches[0]
            ratio = _delmia_tensor_parity_ratio(test)
            if ratio is None:
                continue
            test["metrics"].append(
                {
                    "name": (
                        "ovphysx.delmia.ovstage.control_write.tensor_parity_ratio"
                    ),
                    "value": ratio,
                    "source": "ovperf",
                    "description": (
                        "Mean OVStage write-plus-seal-plus-drain cost divided by "
                        "mean direct tensor write cost for the same body count "
                        "(1=parity)."
                    ),
                }
            )
            ratios[nodeid] = (test, ratio)

        _append_delmia_tensor_parity_factor(ratios)


def _append_delmia_tensor_parity_factor(
    ratios: Mapping[str, tuple[dict[str, Any], float]],
) -> None:
    high_ratios = [ratios.get(nodeid) for nodeid in _DELMIA_PARITY_FACTOR_NODEIDS]
    if any(item is None for item in high_ratios):
        return
    try:
        factor = math.exp(
            sum(math.log(item[1]) for item in high_ratios if item is not None)
            / len(high_ratios)
        )
    except OverflowError:
        return
    if not math.isfinite(factor) or factor <= 0:
        return
    ratios[_DELMIA_PARITY_FACTOR_NODEID][0]["metrics"].append(
        {
            "name": (
                "ovphysx.delmia.ovstage.control_write.tensor_parity_factor"
            ),
            "value": factor,
            "source": "ovperf",
            "description": (
                "Geometric mean of same-worker OVStage control-write to direct "
                "tensor-write ratios at n64, n256, n1024, and n4096 (1=parity)."
            ),
        }
    )


def _flatten_worker_tests(
    report: dict[str, Any],
    *,
    host: str,
    run_name: str,
    transport: str,
    artifact_prefix: str,
) -> list[dict[str, Any]]:
    tests = report.get("tests")
    if not isinstance(tests, list):
        return []
    invocation = re.fullmatch(r"(?:remotes|local)/(\w[\w.-]*)", artifact_prefix, flags=re.ASCII)
    flattened = []
    for test in tests:
        if not isinstance(test, dict):
            continue
        copied = copy.deepcopy(test)
        remote_nodeid = str(copied.get("nodeid") or "")
        copied["remote_host"] = host
        copied["remote_run_name"] = run_name
        copied["remote_nodeid"] = remote_nodeid
        copied["worker_host"] = host
        copied["worker_run_name"] = run_name
        copied["worker_transport"] = transport
        if invocation:
            copied["artifact_run_name"] = invocation.group(1)
        copied["nodeid"] = f"{run_name}::{remote_nodeid}" if remote_nodeid else run_name
        _prefix_artifact_paths(copied, prefix=artifact_prefix)
        flattened.append(copied)
    return flattened


def _fill_missing_test_git_metadata(
    tests: list[dict[str, Any]],
    run_git: GitMetadata,
) -> None:
    git_dict = run_git.as_dict()
    for test in tests:
        if "measured_git" not in test:
            test["measured_git"] = dict(git_dict)
        if "commit_sha" not in test:
            test["commit_sha"] = run_git.commit_sha




def _prefix_artifact_paths(test: dict[str, Any], *, prefix: str) -> None:
    artifacts = test.get("artifacts")
    if not isinstance(artifacts, list):
        return
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        path = artifact.get("path")
        if not isinstance(path, str) or _is_absolute_artifact_path(path):
            continue
        # Strip only a literal "./"; lstrip("./") also ate the dot of
        # ".hidden/file" and the dots of "../x".
        artifact["path"] = f"{prefix}/{path[2:] if path.startswith('./') else path}"


def _rebase_artifact_paths(
    test: dict[str, Any],
    *,
    from_dir: str,
    to_dir: str,
) -> None:
    if not from_dir or not to_dir or from_dir == to_dir:
        return
    artifacts = test.get("artifacts")
    if not isinstance(artifacts, list):
        return
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        path = artifact.get("path")
        if not isinstance(path, str) or _is_absolute_artifact_path(path):
            continue
        relative_path = path[2:] if path.startswith("./") else path
        artifact["path"] = posixpath.relpath(
            posixpath.normpath(posixpath.join(from_dir, relative_path)),
            start=to_dir,
        )


def _is_absolute_artifact_path(path: str) -> bool:
    return path.startswith("/") or (len(path) > 2 and path[1] == ":" and path[2] in "\\/")


def _extract_tar_archive(archive_path: Path, destination: Path, *, mode: str = "r:gz", progress_observer=None) -> None:
    if not hasattr(tarfile, "data_filter"):
        raise ValueError(
            "Safe remote archive extraction requires tarfile.data_filter; upgrade to "
            "Python 3.10.12+, 3.11.4+, 3.12+ or an interpreter with the equivalent security backport."
        )
    destination_root = destination.resolve()
    with tarfile.open(archive_path, mode) as archive:
        for member in archive.getmembers():
            member_path = (destination / member.name).resolve()
            try:
                member_path.relative_to(destination_root)
            except ValueError as exc:
                raise ValueError(f"remote report archive contains unsafe path: {member.name}") from exc
        if progress_observer is None:
            archive.extractall(destination, filter="data")
            return
        event = {'stage': 'extraction', 'operation': 'extract', 'state': 'active', 'representation': 'expanded_tree',
                 'current_item': None, 'completed_items': 0, 'total_items': len(archive.getmembers()),
                 'completed_bytes': 0, 'total_bytes': None, 'bytes_kind': 'expanded_read'}
        _collection_observation(progress_observer, **event)
        last_observation = time.monotonic()
        def sample():
            nonlocal last_observation
            now = time.monotonic()
            if now - last_observation >= .5:
                last_observation = now
                _collection_observation(progress_observer, **event)
        original = archive.fileobj
        reading = False
        class ObservedReader:
            def __getattr__(self, name):
                return getattr(original, name)
            def read(self, size=-1):
                chunk = original.read(size)
                if reading and chunk:
                    event['completed_bytes'] += len(chunk)
                    sample()
                return chunk
        archive.fileobj = ObservedReader()
        original_makefile = archive.makefile
        def makefile(*args, **kwargs):
            nonlocal reading
            reading = True
            try:
                return original_makefile(*args, **kwargs)
            finally:
                reading = False
        archive.makefile = makefile
        def members():
            for member in archive.getmembers():
                event['current_item'] = posixpath.normpath(member.name)
                yield member
                event['completed_items'] += 1
                sample()
        try:
            archive.extractall(destination, members=members(), filter='data')
        except BaseException:
            _collection_observation(progress_observer, **{**event, 'state': 'failed'})
            raise
        _collection_observation(progress_observer, **{**event, 'state': 'completed'})


def _remote_report_dir(
    config: RemoteRunConfig,
    *,
    run_id: str,
    run_name: str,
) -> str:
    remote_report_root = config.remote_report_root.rstrip("/") or "/"
    return posixpath.join(remote_report_root, run_id, run_name)


def _remote_dotenv_path(
    config: RemoteRunConfig,
    *,
    run_id: str,
    run_name: str,
) -> str:
    remote_report_root = config.remote_report_root.rstrip("/") or "/"
    return posixpath.join(
        remote_report_root,
        run_id,
        f".{run_name}-private",
        "ovperf-remote.env",
    )


def discover_default_dotenv_files(workdir: Path | None = None) -> tuple[Path, ...]:
    root = (workdir or Path.cwd()).resolve()
    candidates = [root / name for name in DEFAULT_REMOTE_DOTENV_FILENAMES]
    candidates.extend(
        root.parent / sibling / name
        for sibling in DEFAULT_REMOTE_DOTENV_SIBLINGS
        for name in DEFAULT_REMOTE_DOTENV_FILENAMES
    )
    return _existing_unique_paths(candidates)


def discover_default_codex_auth_files(
    env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    source_env = os.environ if env is None else env
    codex_home_value = source_env.get("CODEX_HOME")
    codex_home = (
        Path(codex_home_value).expanduser()
        if codex_home_value
        else Path.home() / ".codex"
    )
    auth_path = codex_home / _AUTH_FILENAME
    if not auth_path.is_file():
        return ()
    return _existing_unique_paths(
        tuple(codex_home / name for name in DEFAULT_CODEX_AUTH_FILENAMES)
    )


def discover_default_claude_auth_files(
    env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    source_env = os.environ if env is None else env
    claude_config_dir = _default_claude_config_dir(source_env)
    home = _home_dir(source_env)
    credentials_path = claude_config_dir / ".credentials.json"
    if not credentials_path.is_file():
        return ()
    candidates = [claude_config_dir / name for name in DEFAULT_CLAUDE_CONFIG_FILENAMES]
    candidates.extend(home / name for name in DEFAULT_CLAUDE_HOME_FILENAMES)
    return _existing_unique_paths(candidates)


def discover_default_opencode_auth_files(
    env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    source_env = os.environ if env is None else env
    opencode_config_dir = _default_opencode_config_dir(source_env)
    opencode_data_dir = _default_opencode_data_dir(source_env)
    candidates: list[Path] = []
    if config_path := source_env.get("OPENCODE_CONFIG"):
        candidates.append(Path(config_path).expanduser())
    if tui_config_path := source_env.get("OPENCODE_TUI_CONFIG"):
        candidates.append(Path(tui_config_path).expanduser())
    candidates.extend(
        opencode_config_dir / name for name in DEFAULT_OPENCODE_CONFIG_FILENAMES
    )
    candidates.extend(
        opencode_data_dir / name for name in DEFAULT_OPENCODE_DATA_FILENAMES
    )
    return _existing_unique_paths(candidates)


def _default_claude_config_dir(env: Mapping[str, str]) -> Path:
    claude_config_dir_value = env.get("CLAUDE_CONFIG_DIR")
    return (
        Path(claude_config_dir_value).expanduser()
        if claude_config_dir_value
        else _home_dir(env) / _CLAUDE_CONFIG_SUBDIR
    )


def _default_opencode_config_dir(env: Mapping[str, str]) -> Path:
    config_dir_value = env.get("OPENCODE_CONFIG_DIR")
    if config_dir_value:
        return Path(config_dir_value).expanduser()
    xdg_config_home = env.get("XDG_CONFIG_HOME")
    config_root = (
        Path(xdg_config_home).expanduser()
        if xdg_config_home
        else _home_dir(env) / _XDG_CONFIG_SUBDIR
    )
    return config_root / "opencode"


def _default_opencode_data_dir(env: Mapping[str, str]) -> Path:
    xdg_data_home = env.get("XDG_DATA_HOME")
    data_root = (
        Path(xdg_data_home).expanduser()
        if xdg_data_home
        else _home_dir(env) / ".local" / "share"
    )
    return data_root / "opencode"


def _home_dir(env: Mapping[str, str]) -> Path:
    home_value = env.get("HOME")
    return Path(home_value).expanduser() if home_value else Path.home()


def _existing_unique_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    existing = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        existing.append(resolved)
    return tuple(existing)


def _split_dotenv_assignment(text: str) -> tuple[str, str] | None:
    """``(NAME, raw value)`` of an assignment, or None for comments and other text.

    The raw value is everything after ``=``, leading blanks included: they
    decide whether a ``#`` right after them starts a comment.
    """
    stripped = text.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export "):].lstrip()
    name, separator, value = stripped.partition("=")
    if not separator:
        return None
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", name, flags=re.ASCII):
        return None
    return name, value


def _without_dotenv_comment(value: str) -> str:
    """``value`` up to the comment sh sees in it.

    As in sh, a comment starts at an unquoted ``#`` that follows unquoted,
    unescaped whitespace. A ``#`` right after ``=`` (``KEY=#abc``), inside a
    word (``abc#def``, a URL fragment) or after an escaped space (``x\\ #y``)
    is part of the value. (uv reads ``KEY=#abc`` as empty; the uploaded file
    quotes the value, so workers get the same text either way.)
    """
    quote = None
    escaped = False
    after_blank = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif quote is not None:
            if char == "\\" and quote == '"':
                escaped = True
            elif char == quote:
                quote = None
        elif char == "\\":
            escaped = True
        elif char in "'\"":
            quote = char
        elif char in " \t\n":
            after_blank = True
            continue
        elif char == "#" and after_blank:
            return value[:index]
        after_blank = False
    return value


def _dotenv_value_text(value: str) -> str | None:
    """The text of a raw value, or None while a quote in it is still open."""
    if not value.strip():
        return ""
    try:
        parts = shlex.split(_without_dotenv_comment(value), comments=False, posix=True)
    except ValueError:
        return None
    return " ".join(parts)


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    """One ``NAME=value`` line of a dotenv file, or None for comments and other lines.

    Values are text: quotes are removed and a ``#`` after unquoted whitespace
    starts a comment, but nothing is expanded or run. Local reads and worker
    uploads share it.
    """
    split = _split_dotenv_assignment(line)
    if split is None:
        return None
    name, value = split
    text = _dotenv_value_text(value)
    return name, value.strip().strip("\"'") if text is None else text


def _dotenv_items(text: str) -> list[tuple[str, str]]:
    """The ``(NAME, value)`` assignments of a dotenv file, in order.

    A quoted value may continue on the following lines (a PEM certificate, for
    example) and keeps its line breaks; otherwise each line is read like
    _parse_dotenv_line. A quote that never closes is read as that one line.
    """
    lines = text.splitlines()
    items: list[tuple[str, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        split = _split_dotenv_assignment(line)
        if split is None:
            continue
        name, value = split
        lead = value.lstrip()
        # Only a value whose opening quote is alone on its line continues.
        if lead[:1] in {'"', "'"} and lead[0] not in lead[1:] and _dotenv_value_text(value) is None:
            for end in range(index, len(lines)):
                value = f"{value}\n{lines[end]}"
                text = _dotenv_value_text(value.rstrip())
                if text is not None:
                    items.append((name, text))
                    index = end + 1
                    break
            else:
                items.append(_parse_dotenv_line(line))
            continue
        items.append(_parse_dotenv_line(line))
    return items


_PLAIN_DOTENV_VALUE = re.compile(r"[\w@%+=:,./-]+", re.ASCII)


def _literal_dotenv_value(value: str) -> str:
    # Values made only of characters that no reader treats specially are
    # written as they are. Others get single quotes, which keep every character
    # literal both for `. file` in sh and for `uv run --env-file`; an embedded
    # quote becomes '\''.
    if _PLAIN_DOTENV_VALUE.fullmatch(value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def _dotenv_payload(paths: Sequence[Path]) -> str:
    """The dotenv file sent to workers: parsed values as literal assignments.

    The worker loads it with ``. file`` (Linux) or ``uv run --env-file``
    (Windows); either way ``$VAR``, ``$(command)`` and backquotes in a value
    stay text. Later files win for a name given twice.
    """
    if not paths:
        return ""
    values: dict[str, str] = {}
    names = []
    for path in paths:
        resolved = path.expanduser().resolve()
        # The names go into a comment line: a line break in one must not end it.
        names.append(resolved.name if resolved.name.isprintable() else json.dumps(resolved.name))
        for name, value in _dotenv_items(resolved.read_text(encoding="utf-8")):
            values[name] = value
    lines = [f"# ovperf remote dotenv (literal values) from: {', '.join(names)}"]
    lines.extend(f"{name}={_literal_dotenv_value(value)}" for name, value in values.items())
    return "\n".join(lines) + "\n"


def _log_distribution_start(
    *,
    worker_runs: Sequence[WorkerRun],
    report_dir: Path,
    run_id: str,
) -> None:
    local_workers = [
        worker for worker in worker_runs if worker.transport == "local"
    ]
    ssh_hosts = [worker.host for worker in worker_runs if worker.transport == "ssh"]
    worker_summary = (
        f"local worker + {len(ssh_hosts)} SSH host(s)"
        if local_workers
        else f"{len(ssh_hosts)} SSH host(s) (localhost disabled)"
    )
    print(
        "== ovperf SSH distribution enabled: "
        f"{worker_summary} ==",
        file=sys.stdout,
        flush=True,
    )
    print(
        f"== ovperf SSH hosts: {', '.join(ssh_hosts) if ssh_hosts else '(none)'} ==",
        file=sys.stdout,
        flush=True,
    )
    print(
        f"== ovperf SSH run id: {run_id}; report dir: {report_dir.as_posix()} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_collection_result(collection: PytestCollectionResult) -> None:
    print(
        "== ovperf collected "
        f"{len(collection.nodeids)} pytest test(s) for SSH distribution ==",
        file=sys.stdout,
        flush=True,
    )
    if collection.exitstatus != 0:
        print(
            f"== ovperf pytest collection exited with {collection.exitstatus} ==",
            file=sys.stdout,
            flush=True,
        )


def _log_worker_assignment(
    worker: WorkerRun,
    assigned_nodeids: Sequence[str],
    *,
    start_position: int = 1,
) -> None:
    worker_kind = "SSH" if worker.transport == "ssh" else "local"
    print(
        "== ovperf assigned "
        f"{worker_kind} worker: {worker.host} ({worker.run_name}), "
        f"{len(assigned_nodeids)} test(s) ==",
        file=sys.stdout,
        flush=True,
    )
    for index, nodeid in enumerate(assigned_nodeids, start=start_position):
        _emit_worker_queue_event(worker, nodeid=nodeid, queue_position=index)


def _log_pending_test_queue(nodeids: Sequence[str]) -> None:
    if not nodeids:
        return
    print(
        f"== ovperf pending test queue: {len(nodeids)} test(s) ==",
        file=sys.stdout,
        flush=True,
    )
    timestamp = utc_now_iso()
    for index, nodeid in enumerate(nodeids, start=1):
        _emit_pending_queue_event(
            nodeid=nodeid,
            queue_position=index,
            timestamp=timestamp,
        )


def _emit_pending_queue_event(
    *,
    nodeid: str,
    queue_position: int,
    timestamp: str,
) -> None:
    _emit_test_event(
        {
            "event": "pending",
            "host": "pending",
            "name": nodeid.rsplit("::", 1)[-1],
            "nodeid": nodeid,
            "queue_position": queue_position,
            "timestamp": timestamp,
            "transport": "pending",
            "worker": "pending",
        }
    )


def _emit_worker_queue_event(
    worker: WorkerRun,
    *,
    nodeid: str,
    queue_position: int,
) -> None:
    _emit_test_event(
        {
            "event": "queued",
            "host": worker.host,
            "name": nodeid.rsplit("::", 1)[-1],
            "nodeid": nodeid,
            "queue_position": queue_position,
            "timestamp": utc_now_iso(),
            "transport": worker.transport,
            "worker": worker.run_name,
        }
    )


def _emit_test_event(payload: Mapping[str, Any]) -> None:
    print(
        TEST_EVENT_PREFIX
        + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        + TEST_EVENT_SUFFIX,
        file=sys.stdout,
        flush=True,
    )


def _log_worker_launch(worker: WorkerRun) -> None:
    if worker.transport != "ssh":
        return
    print(
        f"== ovperf launching SSH worker in background: {worker.host} ({worker.run_name}) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_workspace_sync_start(
    *,
    host: str,
    run_name: str,
    remote_workdir: str,
) -> None:
    emit_phase("syncing_workspace")
    print(
        "== ovperf syncing workspace to SSH worker: "
        f"{host} ({run_name}) -> {remote_workdir} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_workspace_upload_progress(
    *,
    host: str,
    sent_bytes: int,
    total_bytes: int,
    elapsed: float,
    final: bool = False,
) -> None:
    mib = 1024 * 1024
    sent_mib = sent_bytes / mib
    total_mib = total_bytes / mib
    percent = (sent_bytes / total_bytes * 100.0) if total_bytes else 100.0
    rate_mib = (sent_bytes / elapsed / mib) if elapsed > 0 else 0.0
    label = "uploaded" if final else "uploading"
    print(
        f"== ovperf workspace archive {label} to SSH worker {host}: "
        f"{sent_mib:.1f}/{total_mib:.1f} MiB ({percent:.0f}%) "
        f"at {rate_mib:.1f} MiB/s ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_workspace_sync_result(
    *,
    host: str,
    result: RemoteWorkspaceSyncResult,
) -> None:
    print(
        f"== ovperf workspace sync completed for SSH worker: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_preflight_start(*, host: str, run_name: str) -> None:
    emit_phase("preflight_checks")
    print(
        f"== ovperf running SSH preflight: {host} ({run_name}) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_preflight_result(
    *,
    host: str,
    result: RemotePreflightResult,
) -> None:
    print(
        f"== ovperf SSH preflight completed: {host}, exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_start(
    *,
    host: str,
    run_name: str,
    attempt: int,
) -> None:
    emit_phase("gpu_preflight")
    print(
        "== ovperf running SSH GPU preflight: "
        f"{host} ({run_name}), attempt {attempt} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_result(
    *,
    host: str,
    result: RemoteGpuPreflightResult,
    attempt: int,
) -> None:
    print(
        "== ovperf SSH GPU preflight completed: "
        f"{host}, attempt {attempt}, exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_reboot_start(
    *,
    host: str,
    run_name: str,
    reason: str | None,
) -> None:
    reason_text = f": {reason}" if reason else ""
    emit_phase("rebooting_machine")
    print(
        "== ovperf SSH GPU preflight failed; rebooting worker: "
        f"{host} ({run_name}){reason_text} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_reboot_result(
    *,
    host: str,
    result: RemoteRebootResult,
) -> None:
    print(
        f"== ovperf SSH reboot command completed: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_reboot_wait(
    *,
    host: str,
    seconds: float,
) -> None:
    print(
        f"== ovperf waiting {seconds:g} seconds after SSH worker reboot: {host} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_retry_start(*, host: str, run_name: str) -> None:
    print(
        f"== ovperf retrying SSH worker after reboot: {host} ({run_name}) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_gpu_preflight_final_failure(
    *,
    host: str,
    result: RemoteGpuPreflightResult,
    rebooted: bool = True,
) -> None:
    reason_text = f": {result.failure_reason}" if result.failure_reason else ""
    when = "after reboot" if rebooted else "(no reboot: --gpu-preflight-reboot is off or this was an SSH failure)"
    print(
        f"== ovperf SSH GPU preflight failed {when}: "
        f"{host}, exit {result.returncode}{reason_text} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_codex_auth_upload_start(
    *,
    host: str,
    run_name: str,
    codex_auth_files: Sequence[Path],
) -> None:
    if not codex_auth_files:
        print(
            f"== ovperf no Codex auth upload needed for SSH worker: {host} ({run_name}) ==",
            file=sys.stdout,
            flush=True,
        )
        return
    emit_phase("uploading_credentials")
    print(
        "== ovperf uploading Codex auth for SSH worker: "
        f"{host} ({run_name}), {len(codex_auth_files)} file(s) -> "
        "the run's private folder on the worker (CODEX_HOME for its jobs) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_codex_auth_upload_result(
    *,
    host: str,
    result: RemoteCodexAuthUploadResult,
) -> None:
    if not result.command:
        return
    print(
        f"== ovperf Codex auth upload completed for SSH worker: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_claude_auth_upload_start(
    *,
    host: str,
    run_name: str,
    claude_auth_files: Sequence[Path],
) -> None:
    if not claude_auth_files:
        print(
            f"== ovperf no Claude auth upload needed for SSH worker: {host} ({run_name}) ==",
            file=sys.stdout,
            flush=True,
        )
        return
    emit_phase("uploading_credentials")
    print(
        "== ovperf uploading Claude auth for SSH worker: "
        f"{host} ({run_name}), {len(claude_auth_files)} file(s) -> "
        "the run's private folder on the worker (CLAUDE_CONFIG_DIR for its jobs) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_claude_auth_upload_result(
    *,
    host: str,
    result: RemoteClaudeAuthUploadResult,
) -> None:
    if not result.command:
        return
    print(
        f"== ovperf Claude auth upload completed for SSH worker: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_opencode_auth_upload_start(
    *,
    host: str,
    run_name: str,
    opencode_auth_files: Sequence[Path],
) -> None:
    if not opencode_auth_files:
        print(
            f"== ovperf no OpenCode auth/config upload needed for SSH worker: {host} ({run_name}) ==",
            file=sys.stdout,
            flush=True,
        )
        return
    emit_phase("uploading_credentials")
    print(
        "== ovperf uploading OpenCode auth/config for SSH worker: "
        f"{host} ({run_name}), {len(opencode_auth_files)} file(s) -> "
        "the run's private folder on the worker (OPENCODE_CONFIG_DIR for its jobs, "
        "auth.json for the opencode they start) ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_opencode_auth_upload_result(
    *,
    host: str,
    result: RemoteOpencodeAuthUploadResult,
) -> None:
    if not result.command:
        return
    print(
        f"== ovperf OpenCode auth/config upload completed for SSH worker: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_dotenv_upload_start(
    *,
    host: str,
    run_name: str,
    dotenv_files: Sequence[Path],
    remote_dotenv_path: str,
) -> None:
    if not dotenv_files:
        print(
            f"== ovperf no dotenv upload needed for SSH worker: {host} ({run_name}) ==",
            file=sys.stdout,
            flush=True,
        )
        return
    emit_phase("uploading_credentials")
    print(
        "== ovperf uploading dotenv for SSH worker: "
        f"{host} ({run_name}), {len(dotenv_files)} file(s) -> {remote_dotenv_path} ==",
        file=sys.stdout,
        flush=True,
    )


def _log_remote_dotenv_upload_result(
    *,
    host: str,
    result: RemoteDotenvUploadResult,
) -> None:
    if not result.command:
        return
    print(
        f"== ovperf dotenv upload completed for SSH worker: {host}, "
        f"exit {result.returncode} ==",
        file=sys.stdout,
        flush=True,
    )


class _CollectionMetadataPlugin:
    def __init__(self) -> None:
        self.tests: tuple[CollectedPytestTest, ...] = ()

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.tests = tuple(
            CollectedPytestTest(
                nodeid=item.nodeid,
                parallel=_parallel_limit_for_item(item),
            )
            for item in session.items
        )


def _collect_pytest_nodeids(pytest_args: Sequence[str]) -> PytestCollectionResult:
    plugin = _CollectionMetadataPlugin()
    stdout = io.StringIO()
    stderr = io.StringIO()
    args = [*pytest_args, "--collect-only", "-q"]
    # Run collection with the root logger's handlers preserved. Importing test
    # modules during collection can have logging side effects (e.g. a module
    # calling logging.basicConfig() at import). Because we redirect stderr to a
    # throwaway buffer here, any handler such an import binds to the current
    # stderr would outlive this buffer and then raise "I/O operation on closed
    # file" on every later log call. Snapshotting and restoring the handler list
    # contains those side effects to this collection.
    root_logger = logging.getLogger()
    saved_handlers = root_logger.handlers[:]
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exitstatus = int(pytest.main(args, plugins=[plugin]))
    finally:
        root_logger.handlers[:] = saved_handlers
    return PytestCollectionResult(
        tests=plugin.tests,
        exitstatus=exitstatus,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
    )


def _refuse_duplicate_nodeids(collection: PytestCollectionResult) -> PytestCollectionResult:
    """Each job is assigned tests by node ID, so an ID collected twice cannot be told apart: refuse the run."""
    duplicates = sorted(nodeid for nodeid, count in Counter(collection.nodeids).items() if count > 1)
    if collection.exitstatus != 0 or not duplicates:
        return collection
    error = (
        f"pytest collected {len(duplicates)} node ID(s) more than once; each test must be collected once "
        f"(remove the repeated target or --keep-duplicates): {_nodeid_list(duplicates)}"
    )
    print(f"ovperf: error: {error}", file=sys.stderr, flush=True)
    return dataclasses.replace(
        collection, exitstatus=int(pytest.ExitCode.USAGE_ERROR),
        stderr=f"{collection.stderr}{error}\n", error=error,
    )


def _nodeid_list(nodeids: Sequence[str], total: int | None = None, *, limit: int = 10) -> str:
    """The first node IDs of a list for a message, with how many more there are."""
    shown = [str(nodeid) for nodeid in nodeids[:limit]]
    more = max(total if isinstance(total, int) else len(nodeids), len(nodeids)) - len(shown)
    return ", ".join(shown) + (f" (and {more} more)" if more > 0 else "")


def _assignment_mismatch_errors(worker: str, mismatch: Mapping[str, Any]) -> list[str]:
    """The job errors for what the assignment plugin reported on ``worker``."""
    errors = []
    missing, extra = mismatch.get("missing"), mismatch.get("extra")
    if isinstance(missing, list) and missing:
        errors.append(f"assigned test(s) not collected on {worker}: "
                      + _nodeid_list(missing, mismatch.get("missing_count")))
    if isinstance(extra, list) and extra:
        errors.append(f"{worker} collected test(s) the controller did not: "
                      + _nodeid_list(extra, mismatch.get("extra_count")))
    return errors


def _parallel_limit_for_item(item: pytest.Item) -> int:
    marker = item.get_closest_marker("parallel")
    if marker is None:
        return 1
    try:
        return _parallel_limit_from_marker(marker)
    except ValueError as exc:
        raise pytest.UsageError(f"{item.nodeid}: {exc}") from exc


def _parallel_limit_from_marker(marker: pytest.Mark) -> int:
    if marker.args and marker.kwargs:
        raise ValueError(_PARALLEL_MARKER_ARITY_ERROR)
    if len(marker.args) > 1:
        raise ValueError(_PARALLEL_MARKER_ARITY_ERROR)
    if len(marker.kwargs) > 1:
        raise ValueError(_PARALLEL_MARKER_ARITY_ERROR)
    if marker.args:
        value = marker.args[0]
    elif marker.kwargs:
        key, value = next(iter(marker.kwargs.items()))
        if key not in {"limit", "parallel", "value"}:
            raise ValueError(
                "parallel marker keyword must be one of limit, parallel, or value"
            )
    else:
        raise ValueError(_PARALLEL_MARKER_ARITY_ERROR)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("parallel marker value must be a positive integer")
    return value


def _worker_runs(
    hosts: Sequence[str],
    *,
    include_localhost: bool = True,
) -> tuple[WorkerRun, ...]:
    workers = []
    if include_localhost:
        workers.append(("localhost", "local"))
    workers.extend((host, "ssh") for host in hosts)
    counts: dict[str, int] = {}
    runs = []
    for host, transport in workers:
        if transport == "ssh":
            _validate_ssh_host(host)
            base_name = safe_name(host)
        else:
            base_name = "local"
        count = counts.get(base_name, 0) + 1
        counts[base_name] = count
        run_name = base_name if count == 1 else f"{base_name}-{count}"
        runs.append(WorkerRun(host=host, run_name=run_name, transport=transport))
    return tuple(runs)


def _nodeid_prefers_ssh(nodeid: str) -> bool:
    normalized = nodeid.lower()
    return any(marker in normalized for marker in SSH_AFFINITY_NODEID_MARKERS)


def _worker_artifact_prefix(worker: WorkerRun) -> str:
    if worker.transport == "local":
        return f"local/{worker.run_name}"
    return f"remotes/{worker.run_name}"


def _validate_ssh_host(host: str) -> None:
    if not host:
        raise ValueError("SSH host must not be empty")
    if host != host.strip() or any(character.isspace() for character in host):
        raise ValueError(f"SSH host must not contain whitespace: {host!r}")
    if host.startswith("-"):
        raise ValueError(f"SSH host must not start with '-': {host!r}")


def _skipped_worker_result(
    *,
    worker: WorkerRun,
    report_dir: Path,
    reason: str,
) -> dict[str, Any]:
    worker_dir = report_dir / _worker_artifact_prefix(worker)
    return {
        "host": worker.host,
        "run_name": worker.run_name,
        "transport": worker.transport,
        "outcome": "skipped",
        "exitstatus": 0,
        "duration": 0.0,
        "remote_workdir": None,
        "remote_report_dir": None,
        "local_report_dir": _report_path(report_dir, worker_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "skip_reason": reason,
        "errors": [],
        "remote_report": None,
    }


def _failed_collection_result(
    *,
    report_dir: Path,
    collection: PytestCollectionResult,
) -> dict[str, Any]:
    metadata_dir = report_dir / "_ovperf_distribution"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = metadata_dir / "collect-stdout.txt"
    stderr_path = metadata_dir / _COLLECT_STDERR_FILENAME
    stdout_path.write_text(collection.stdout, encoding="utf-8")
    stderr_path.write_text(collection.stderr, encoding="utf-8")
    return {
        "host": "localhost",
        "run_name": "collection",
        "transport": "local",
        "outcome": "failed",
        "exitstatus": collection.exitstatus,
        "duration": 0.0,
        "remote_workdir": None,
        "remote_report_dir": None,
        "local_report_dir": _report_path(report_dir, metadata_dir),
        "report_path": None,
        "stdout_path": _report_path(report_dir, stdout_path),
        "stderr_path": _report_path(report_dir, stderr_path),
        "command_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [collection.error or f"pytest collection exited with {collection.exitstatus}"],
        "remote_report": None,
    }


def _failed_remote_workspace_sync_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    workspace_sync: RemoteWorkspaceSyncResult,
) -> dict[str, Any]:
    if workspace_sync.returncode != 0:
        failure = f"remote workspace sync exited with {workspace_sync.returncode}"
    elif workspace_sync.connection_lost:
        phase = workspace_sync.failed_phase or "workspace_sync"
        failure = f"remote workspace sync lost transport during {phase}"
    else:
        failure = "remote workspace sync cleanup was not confirmed"
    errors = [failure]
    stderr_excerpt = _report_artifact_tail(
        report_dir,
        workspace_sync.stderr_path,
        label="remote workspace sync stderr",
    )
    if stderr_excerpt:
        errors.append(stderr_excerpt)
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": workspace_sync.returncode or (
            255 if workspace_sync.connection_lost else 1
        ),
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": [],
        "preflight_script_path": None,
        "preflight_stdout_path": None,
        "preflight_stderr_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "connection_lost": workspace_sync.connection_lost,
        "remote_cleanup_confirmed": workspace_sync.remote_cleanup_confirmed,
        "failed_phase": workspace_sync.failed_phase,
        "hardware_fingerprint": None,
        "errors": errors,
        "remote_report": None,
    }


def _report_artifact_tail(
    report_dir: Path,
    artifact_path: str | None,
    *,
    label: str,
    max_length: int = 400,
) -> str | None:
    if not artifact_path:
        return None
    path = Path(artifact_path)
    if not path.is_absolute():
        path = report_dir / path
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    line = next((line.strip() for line in reversed(lines) if line.strip()), "")
    if not line:
        return None
    if len(line) > max_length:
        line = f"{line[: max_length - 3]}..."
    return f"{label}: {line}"


def _add_gpu_preflight_metadata(
    result: dict[str, Any],
    *,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
) -> None:
    result.update(_gpu_preflight_metadata(gpu_setup=gpu_setup))


def _gpu_preflight_metadata(
    *,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
) -> dict[str, Any]:
    gpu_preflight_attempts = gpu_setup.attempts
    reboot = gpu_setup.reboot
    first = gpu_preflight_attempts[0]
    latest = gpu_preflight_attempts[-1]
    post_reboot_boot_id = next(
        (
            attempt.boot_id
            for attempt in gpu_preflight_attempts[1:]
            if attempt.boot_id is not None
            and (first.boot_id is None or attempt.boot_id != first.boot_id)
        ),
        latest.boot_id if reboot is not None else None,
    )
    metadata: dict[str, Any] = {
        "gpu_preflight_required": True,
        "gpu_preflight_command": list(latest.command),
        "gpu_preflight_returncode": latest.returncode,
        "gpu_preflight_duration": latest.duration,
        "gpu_preflight_script_path": latest.script_path,
        "gpu_preflight_stdout_path": latest.stdout_path,
        "gpu_preflight_stderr_path": latest.stderr_path,
        "gpu_preflight_failure_reason": latest.failure_reason,
        "gpu_preflight_attempts": [
            _gpu_preflight_attempt_metadata(attempt, attempt_result)
            for attempt, attempt_result in enumerate(
                gpu_preflight_attempts,
                start=1,
            )
        ],
        "gpu_preflight_recovered_after_reboot": (
            reboot is not None
            and latest.returncode == 0
            and gpu_setup.reboot_proof is not None
            and not gpu_setup.recovery_exhausted
        ),
        "gpu_preflight_pre_reboot_boot_id": first.boot_id,
        "gpu_preflight_post_reboot_boot_id": post_reboot_boot_id,
        "gpu_preflight_reboot_proof": gpu_setup.reboot_proof,
        "gpu_preflight_recovery_deadline_seconds": gpu_setup.recovery_deadline,
        "gpu_preflight_recovery_elapsed_seconds": gpu_setup.recovery_elapsed,
        "gpu_preflight_last_transport_failure": gpu_setup.last_transport_failure,
        "gpu_preflight_last_gpu_failure": gpu_setup.last_gpu_failure,
        "gpu_preflight_recovery_exhausted": gpu_setup.recovery_exhausted,
        "gpu_preflight_quarantine_eligible": gpu_setup.quarantine_eligible,
    }
    if reboot is not None:
        metadata.update(
            {
                "gpu_preflight_reboot_command": list(reboot.command),
                "gpu_preflight_reboot_returncode": reboot.returncode,
                "gpu_preflight_reboot_duration": reboot.duration,
                "gpu_preflight_reboot_stdout_path": reboot.stdout_path,
                "gpu_preflight_reboot_stderr_path": reboot.stderr_path,
                "gpu_preflight_reboot_wait_seconds": gpu_setup.recovery_wait,
            }
        )
    return metadata


def _gpu_preflight_attempt_metadata(
    attempt: int,
    result: RemoteGpuPreflightResult,
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "command": list(result.command),
        "returncode": result.returncode,
        "duration": result.duration,
        "script_path": result.script_path,
        "stdout_path": result.stdout_path,
        "stderr_path": result.stderr_path,
        "failure_reason": result.failure_reason,
        "nvidia_smi_returncode": result.nvidia_smi_returncode,
        "boot_id": result.boot_id,
        "failure_kind": result.failure_kind,
        "reachable": result.reachable,
        "driver_diagnostics_path": result.driver_diagnostics_path,
        "driver_diagnostics_truncated": result.driver_diagnostics_truncated,
    }


def _failed_remote_gpu_preflight_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    gpu_setup: RemoteHostGpuPreflightSetupResult,
) -> dict[str, Any]:
    gpu_preflight_attempts = gpu_setup.attempts
    reboot = gpu_setup.reboot
    latest = gpu_preflight_attempts[-1]
    if reboot is not None:
        duration = (
            gpu_preflight_attempts[0].duration
            + reboot.duration
            + gpu_setup.recovery_elapsed
        )
    else:
        duration = sum(result.duration for result in gpu_preflight_attempts)
    reason = latest.failure_reason or f"exit {latest.returncode}"
    result = {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": latest.returncode or 1,
        "duration": duration,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": [],
        "workspace_sync_archive_path": None,
        "workspace_sync_stdout_path": None,
        "workspace_sync_stderr_path": None,
        "preflight_command": [],
        "preflight_script_path": None,
        "preflight_stdout_path": None,
        "preflight_stderr_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [
            f"remote GPU preflight failed after reboot: {reason}"
            if reboot is not None
            else f"remote GPU preflight failed: {reason}"
        ],
        "remote_report": None,
    }
    _add_gpu_preflight_metadata(
        result,
        gpu_setup=gpu_setup,
    )
    return result


def _failed_remote_preflight_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    workspace_sync: RemoteWorkspaceSyncResult,
    preflight: RemotePreflightResult,
) -> dict[str, Any]:
    exitstatus = preflight.returncode or 1
    if preflight.returncode != 0:
        error = f"remote preflight exited with {preflight.returncode}"
    else:
        error = "remote preflight cleanup was not confirmed"
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": exitstatus,
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": list(preflight.command),
        "preflight_script_path": preflight.script_path,
        "preflight_stdout_path": preflight.stdout_path,
        "preflight_stderr_path": preflight.stderr_path,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "connection_lost": preflight.connection_lost,
        "remote_cleanup_confirmed": preflight.remote_cleanup_confirmed,
        "failed_phase": preflight.failed_phase,
        "errors": [error],
        "remote_report": None,
    }


def _failed_worker_exception_result(
    *,
    worker: WorkerRun,
    report_dir: Path,
    exc: Exception,
) -> dict[str, Any]:
    worker_dir = report_dir / _worker_artifact_prefix(worker)
    return {
        "host": worker.host,
        "run_name": worker.run_name,
        "transport": worker.transport,
        "outcome": "failed",
        "exitstatus": 1,
        "duration": 0.0,
        "remote_workdir": None,
        "remote_report_dir": None,
        "local_report_dir": _report_path(report_dir, worker_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": None,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": [],
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [f"{worker.transport} worker raised {type(exc).__name__}: {exc}"],
        "remote_report": None,
    }


def _failed_remote_codex_auth_upload_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    workspace_sync: RemoteWorkspaceSyncResult,
    preflight: RemotePreflightResult,
    codex_auth_upload: RemoteCodexAuthUploadResult,
) -> dict[str, Any]:
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": codex_auth_upload.returncode,
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": list(preflight.command),
        "preflight_script_path": preflight.script_path,
        "preflight_stdout_path": preflight.stdout_path,
        "preflight_stderr_path": preflight.stderr_path,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": codex_auth_upload.stderr_path,
        "claude_auth_upload_stderr_path": None,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": list(codex_auth_upload.command),
        "claude_auth_upload_command": [],
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [
            f"remote Codex auth upload exited with {codex_auth_upload.returncode}"
        ],
        "remote_report": None,
    }


def _failed_remote_claude_auth_upload_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    workspace_sync: RemoteWorkspaceSyncResult,
    preflight: RemotePreflightResult,
    codex_auth_upload: RemoteCodexAuthUploadResult,
    claude_auth_upload: RemoteClaudeAuthUploadResult,
) -> dict[str, Any]:
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": claude_auth_upload.returncode,
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": list(preflight.command),
        "preflight_script_path": preflight.script_path,
        "preflight_stdout_path": preflight.stdout_path,
        "preflight_stderr_path": preflight.stderr_path,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": codex_auth_upload.stderr_path,
        "claude_auth_upload_stderr_path": claude_auth_upload.stderr_path,
        "opencode_auth_upload_stderr_path": None,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": list(codex_auth_upload.command),
        "claude_auth_upload_command": list(claude_auth_upload.command),
        "opencode_auth_upload_command": [],
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [
            f"remote Claude auth upload exited with {claude_auth_upload.returncode}"
        ],
        "remote_report": None,
    }


def _failed_remote_opencode_auth_upload_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    workspace_sync: RemoteWorkspaceSyncResult,
    preflight: RemotePreflightResult,
    codex_auth_upload: RemoteCodexAuthUploadResult,
    claude_auth_upload: RemoteClaudeAuthUploadResult,
    opencode_auth_upload: RemoteOpencodeAuthUploadResult,
) -> dict[str, Any]:
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": opencode_auth_upload.returncode,
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command_path": None,
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": list(preflight.command),
        "preflight_script_path": preflight.script_path,
        "preflight_stdout_path": preflight.stdout_path,
        "preflight_stderr_path": preflight.stderr_path,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": codex_auth_upload.stderr_path,
        "claude_auth_upload_stderr_path": claude_auth_upload.stderr_path,
        "opencode_auth_upload_stderr_path": opencode_auth_upload.stderr_path,
        "dotenv_upload_stderr_path": None,
        "remote_commands": [],
        "ssh_command": [],
        "collect_command": [],
        "codex_auth_upload_command": list(codex_auth_upload.command),
        "claude_auth_upload_command": list(claude_auth_upload.command),
        "opencode_auth_upload_command": list(opencode_auth_upload.command),
        "dotenv_upload_command": [],
        "hardware_fingerprint": None,
        "errors": [
            "remote OpenCode auth/config upload exited with "
            f"{opencode_auth_upload.returncode}"
        ],
        "remote_report": None,
    }


def _failed_remote_host_result(
    *,
    host: str,
    run_name: str,
    report_dir: Path,
    local_host_dir: Path,
    remote_workdir: str,
    remote_report_dir: str,
    command_path: Path,
    remote_commands: Sequence[Sequence[str]],
    ssh_command: Sequence[str],
    workspace_sync: RemoteWorkspaceSyncResult,
    preflight: RemotePreflightResult,
    auth_uploads: tuple[RemoteCodexAuthUploadResult, RemoteClaudeAuthUploadResult,
                        RemoteOpencodeAuthUploadResult, RemoteDotenvUploadResult],
    errors: Sequence[str],
) -> dict[str, Any]:
    codex_auth_upload, claude_auth_upload, opencode_auth_upload, dotenv_upload = auth_uploads
    stdout_path = local_host_dir / "_ovperf_remote" / "ssh-stdout.txt"
    stderr_path = local_host_dir / "_ovperf_remote" / "ssh-stderr.txt"
    stdout_path.write_text("", encoding="utf-8")
    stderr_path.write_text("", encoding="utf-8")
    return {
        "host": host,
        "run_name": run_name,
        "transport": "ssh",
        "outcome": "failed",
        "exitstatus": dotenv_upload.returncode,
        "duration": 0.0,
        "remote_workdir": remote_workdir,
        "remote_report_dir": remote_report_dir,
        "local_report_dir": _report_path(report_dir, local_host_dir),
        "report_path": None,
        "stdout_path": _report_path(report_dir, stdout_path),
        "stderr_path": _report_path(report_dir, stderr_path),
        "command_path": _report_path(report_dir, command_path),
        "workspace_sync_command": list(workspace_sync.command),
        "workspace_sync_archive_path": workspace_sync.archive_path,
        "workspace_sync_stdout_path": workspace_sync.stdout_path,
        "workspace_sync_stderr_path": workspace_sync.stderr_path,
        "preflight_command": list(preflight.command),
        "preflight_script_path": preflight.script_path,
        "preflight_stdout_path": preflight.stdout_path,
        "preflight_stderr_path": preflight.stderr_path,
        "collect_stderr_path": None,
        "archive_path": None,
        "codex_auth_upload_stderr_path": codex_auth_upload.stderr_path,
        "claude_auth_upload_stderr_path": claude_auth_upload.stderr_path,
        "opencode_auth_upload_stderr_path": opencode_auth_upload.stderr_path,
        "dotenv_upload_stderr_path": dotenv_upload.stderr_path,
        "remote_commands": [list(phase) for phase in remote_commands],
        "ssh_command": list(ssh_command),
        "collect_command": [],
        "codex_auth_upload_command": list(codex_auth_upload.command),
        "claude_auth_upload_command": list(claude_auth_upload.command),
        "opencode_auth_upload_command": list(opencode_auth_upload.command),
        "dotenv_upload_command": list(dotenv_upload.command),
        "connection_lost": dotenv_upload.connection_lost,
        "remote_cleanup_confirmed": dotenv_upload.remote_cleanup_confirmed,
        "failed_phase": dotenv_upload.failed_phase,
        "hardware_fingerprint": None,
        "errors": list(errors),
        "remote_report": None,
    }


def _join_thread(thread: threading.Thread, *, timeout: float) -> None:
    thread.join(timeout=timeout)


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        _signal_process_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=SSH_TIMEOUT_TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_process_group(process, signal.SIGKILL)
            try:
                process.wait(timeout=SSH_TIMEOUT_TERMINATION_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        # A leader can exit on TERM while a descendant ignores it and retains
        # inherited pipes. The group, not just the leader, owns this operation.
        _signal_process_group(process, signal.SIGKILL)
        return

    process.kill()
    try:
        process.wait(timeout=SSH_TIMEOUT_TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _signal_process_group(process: subprocess.Popen[str], sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return


def _default_run_id() -> str:
    # A readable UTC stamp keeps run ids sortable/groupable, while a uuid4
    # suffix makes them globally unique and restart-safe (a process-counter or
    # pid suffix can repeat after a service restart and collide across hosts).
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ovperf-{stamp}-{uuid.uuid4().hex[:8]}"


def _append_stderr(stderr: str, message: str | None) -> str:
    if not message:
        return stderr
    return f"{stderr}\n{message}" if stderr else message


def _stderr_text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return value.decode("utf-8", errors="replace")


def _public_remote_result(result: dict[str, Any]) -> dict[str, Any]:
    public = dict(result)
    job_results = public.pop("_job_results", None)
    public.pop("remote_report", None)
    for key in public.copy():
        if key.startswith("_"):
            public.pop(key, None)
    if isinstance(job_results, list) and job_results:
        public["jobs"] = [
            _public_worker_job_result(job_result)
            for job_result in job_results
            if isinstance(job_result, dict)
        ]
    public["errors"] = list(public["errors"])
    return public


def _public_worker_job_result(result: dict[str, Any]) -> dict[str, Any]:
    public = dict(result)
    artifact_run_name = public.get("_artifact_run_name")
    if isinstance(artifact_run_name, str):
        public["artifact_run_name"] = artifact_run_name
    public.pop("remote_report", None)
    for key in public.copy():
        if key.startswith("_"):
            public.pop(key, None)
    public["errors"] = list(public.get("errors", []))
    return public


def _report_path(report_dir: Path, artifact_path: Path) -> str:
    try:
        return artifact_path.resolve().relative_to(report_dir.resolve()).as_posix()
    except ValueError:
        return artifact_path.as_posix()
