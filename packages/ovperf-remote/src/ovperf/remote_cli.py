# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for remote/distributed ovperf runs.

Installed as the ``ovperf-remote`` command; ``python -m ovperf.remote_cli``
runs the same thing (the service invokes it that way when a backend is
configured).  All SSH/backend argument parsing and dotenv helper logic lives
here so that ovperf-runner has no dependency on ovperf-remote.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Mapping, Sequence

from .executors import (
    ExecutorLoadError,
    available_executor_names,
    ensure_executors_loaded,
    get_executor,
)
from .git_metadata import describe_ovperf_build, resolve_ovperf_build
from .github_source import GITHUB_SOURCES_ENV, SourceError, parse_github_sources
from .ovlib_versions import (
    OVLIB_VERSIONS_ENV,
    apply_ovlib_versions_environment,
    parse_ovlib_versions,
)
from .native_ovphysx_selection import OVPHYSX_SDK_SELECTION_ENV
from .remote import (
    DEFAULT_REMOTE_OVPERF_COMMAND,
    DEFAULT_REMOTE_REPORT_ROOT,
    DEFAULT_REMOTE_WORKDIR_PREFIX,
    DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS,
    DEFAULT_SSH_TIMEOUT_SECONDS,
    RemoteRunConfig,
    discover_default_claude_auth_files,
    discover_default_codex_auth_files,
    discover_default_dotenv_files,
    discover_default_opencode_auth_files,
    run_remote_perf_tests,
)
from .remote import _dotenv_items as _remote_dotenv_items
from .remote import _parse_dotenv_line as _remote_parse_dotenv_line
from .report import DEFAULT_REPORT_DIR
from .runner import (
    _native_selection_from_args,
    _pytest_args_with_defaults,
    _reject_collect_only_pytest_options,
    _reject_direct_pytest_options,
    _split_separator_args,
)

EXECUTOR_TYPE_ENV = "OVPERF_EXECUTOR_TYPE"
EXECUTOR_CONFIG_ENV = "OVPERF_EXECUTOR_CONFIG"
DEFAULT_EXECUTOR_TYPE = "ssh"
SSH_HOSTS_ENV = "OVPERF_SSH_HOSTS"
SSH_HOSTS_FILE_ENV = "OVPERF_SSH_HOSTS_FILE"
SSH_COMMAND_ENV = "OVPERF_SSH_COMMAND"
SSH_OPTIONS_ENV = "OVPERF_SSH_OPTIONS"
SSH_TIMEOUT_ENV = "OVPERF_SSH_TIMEOUT_SECONDS"
SSH_COLLECT_TIMEOUT_ENV = "OVPERF_SSH_COLLECT_TIMEOUT_SECONDS"
REMOTE_DOTENV_FILES_ENV = "OVPERF_REMOTE_DOTENV_FILES"
REMOTE_CODEX_AUTH_FILES_ENV = "OVPERF_REMOTE_CODEX_AUTH_FILES"
REMOTE_CLAUDE_AUTH_FILES_ENV = "OVPERF_REMOTE_CLAUDE_AUTH_FILES"
REMOTE_OPENCODE_AUTH_FILES_ENV = "OVPERF_REMOTE_OPENCODE_AUTH_FILES"
REMOTE_WORKDIR_ENV = "OVPERF_REMOTE_WORKDIR"
REMOTE_REPORT_ROOT_ENV = "OVPERF_REMOTE_REPORT_ROOT"
REMOTE_OVPERF_COMMAND_ENV = "OVPERF_REMOTE_OVPERF_COMMAND"
GPU_PREFLIGHT_REBOOT_ENV = "OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT"
DISABLE_DOTENV_CONFIG_ENV = "OVPERF_DISABLE_DOTENV_CONFIG"

logger = logging.getLogger("ovperf.remote_cli")

# Options that only the remote command has (option -> takes a value). A local
# ovperf rerun of a recorded remote command must drop them (the service
# dashboard's repro-script generator does).
REMOTE_ONLY_OPTIONS: dict[str, bool] = {
    "--executor-type": True,
    "--executor-config": True,
    "--ssh-host": True,
    "--gpu-preflight-reboot": False,
    "--no-gpu-preflight-reboot": False,
    "--no-localhost": False,
    "--ssh-command": True,
    "--ssh-option": True,
    "--remote-workdir": True,
    "--remote-report-root": True,
    "--remote-ovperf-command": True,
    "--ssh-timeout-seconds": True,
    "--ssh-collect-timeout-seconds": True,
    "--remote-dotenv-file": True,
    "--remote-codex-auth-file": True,
    "--remote-claude-auth-file": True,
    "--remote-opencode-auth-file": True,
}


# ---------------------------------------------------------------------------
# Dotenv helpers
# ---------------------------------------------------------------------------

def _truthy_env(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in {"", "0", "false", "no"}


def _env_flag(value: str | None) -> bool:
    """True only for an explicit 1/true/yes/on (case-insensitive)."""
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_flag(value: str | None) -> bool | None:
    """None when unset; otherwise True only for an explicit 1/true/yes/on."""
    return None if value is None else _env_flag(value)


def _dotenv_values(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    return dict(_remote_dotenv_items(text))


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    # One parser for local settings and for the values sent to workers.
    return _remote_parse_dotenv_line(line)


def _env_with_dotenv(
    env: Mapping[str, str],
    dotenv_path: Path | None = None,
) -> dict[str, str]:
    if _truthy_env(env.get(DISABLE_DOTENV_CONFIG_ENV)):
        return dict(env)
    merged = _dotenv_values(dotenv_path or Path(".env"))
    merged.update(env)
    return merged


# ---------------------------------------------------------------------------
# SSH / path helpers (moved from runner.py)
# ---------------------------------------------------------------------------

def _split_ssh_hosts(value: str) -> list[str]:
    return [
        host
        for host in (part.strip() for part in re.split(r"[,\s]+", value))
        if host
    ]


def _ssh_hosts_from_env(
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> list[str]:
    hosts = []
    if ssh_hosts := env.get(SSH_HOSTS_ENV):
        hosts.extend(_split_ssh_hosts(ssh_hosts))
    if hosts_file := env.get(SSH_HOSTS_FILE_ENV):
        path = Path(hosts_file).expanduser()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            parser.error(f"could not read ${SSH_HOSTS_FILE_ENV}: {exc}")
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            hosts.extend(_split_ssh_hosts(stripped))
    return hosts


def _ssh_options_from_env(
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> list[str]:
    value = env.get(SSH_OPTIONS_ENV, "")
    try:
        return shlex.split(value)
    except ValueError as exc:
        parser.error(f"invalid ${SSH_OPTIONS_ENV}: {exc}")


def _float_from_env(
    env: Mapping[str, str],
    name: str,
    default: float,
    parser: argparse.ArgumentParser,
) -> float:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError:
        parser.error(f"${name} must be a number")
    if parsed <= 0:
        parser.error(f"${name} must be greater than 0")
    return parsed


def _reject_invalid_ssh_hosts(
    hosts: Sequence[str],
    parser: argparse.ArgumentParser,
) -> None:
    for host in hosts:
        if host != host.strip() or any(character.isspace() for character in host):
            parser.error(f"SSH host from environment must not contain whitespace: {host!r}")
        if host.startswith("-"):
            parser.error(f"SSH host from environment must not start with '-': {host!r}")


def _reject_non_positive(
    value: float,
    option_name: str,
    parser: argparse.ArgumentParser,
) -> None:
    if value <= 0:
        parser.error(f"{option_name} must be greater than 0")


def _is_disabled_value(value: str) -> bool:
    return value.strip().lower() in {"", "0", "false", "no", "none", "off"}


def _is_auto_value(value: str) -> bool:
    # "auto" opts back in to discovering the default login or .env files.
    return value.strip().lower() == "auto"


def _split_path_list(
    value: str,
    parser: argparse.ArgumentParser,
    *,
    env_name: str,
) -> list[Path]:
    try:
        parts = shlex.split(value.replace(",", " "))
    except ValueError as exc:
        parser.error(f"invalid ${env_name}: {exc}")
    return [Path(part) for part in parts if part]


def _validated_file_paths(
    paths: Sequence[Path],
    parser: argparse.ArgumentParser,
    *,
    label: str,
) -> list[Path]:
    resolved = []
    for path in paths:
        candidate = path.expanduser().resolve()
        if not candidate.is_file():
            parser.error(f"{label} does not exist: {candidate.as_posix()}")
        resolved.append(candidate)
    return resolved


def _executor_config_from_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
):
    raw = getattr(args, "executor_config", None)
    if not raw:
        return None
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            parser.error(f"could not read --executor-config file: {exc}")
    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError as exc:
        parser.error(f"--executor-config must be valid JSON: {exc}")
    if not isinstance(envelope, dict) or "executor_type" not in envelope or "spec" not in envelope:
        parser.error(
            '--executor-config must be a JSON object of the form '
            '{"executor_type": "<name>", "spec": <opaque>}'
        )
    if envelope["executor_type"] != args.executor_type:
        parser.error(
            f"--executor-config executor_type {envelope['executor_type']!r} does not match "
            f"selected executor type {args.executor_type!r}"
        )
    return envelope["spec"]


def _remote_dotenv_files_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
    *,
    allow_default_discovery: bool = True,
) -> list[Path]:
    # Nothing is uploaded unless the user names it: the option, a file list in
    # the setting, or "auto" for the working folder's .env (SSH hosts only).
    paths = []
    if args.remote_dotenv_file:
        paths.extend(path.expanduser() for path in args.remote_dotenv_file)
    elif REMOTE_DOTENV_FILES_ENV in env:
        value = env.get(REMOTE_DOTENV_FILES_ENV, "")
        if _is_disabled_value(value):
            return []
        if _is_auto_value(value):
            if allow_default_discovery:
                return list(discover_default_dotenv_files())
            # ./.env discovery serves SSH hosts only; other executors need named files.
            print(f"ovperf-remote: warning: {REMOTE_DOTENV_FILES_ENV}=auto uploads nothing without SSH hosts; "
                  "name the .env files to send", file=sys.stderr)
            return []
        paths.extend(_split_path_list(value, parser, env_name=REMOTE_DOTENV_FILES_ENV))
    else:
        return []
    files = _validated_file_paths(paths, parser, label="remote dotenv file")
    for path in files:
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            parser.error(f"remote dotenv file is not UTF-8 text (byte {exc.start}): {path}")
        except OSError:
            pass  # reported when the file is uploaded
    return files


def _remote_codex_auth_files_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> list[Path]:
    paths = []
    if args.remote_codex_auth_file:
        paths.extend(path.expanduser() for path in args.remote_codex_auth_file)
    elif REMOTE_CODEX_AUTH_FILES_ENV in env:
        value = env.get(REMOTE_CODEX_AUTH_FILES_ENV, "")
        if _is_disabled_value(value):
            return []
        if _is_auto_value(value):
            return list(discover_default_codex_auth_files(env))
        paths.extend(
            _split_path_list(value, parser, env_name=REMOTE_CODEX_AUTH_FILES_ENV)
        )
    else:
        return []
    return _validated_file_paths(paths, parser, label="remote Codex auth file")


def _remote_claude_auth_files_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> list[Path]:
    paths = []
    if args.remote_claude_auth_file:
        paths.extend(path.expanduser() for path in args.remote_claude_auth_file)
    elif REMOTE_CLAUDE_AUTH_FILES_ENV in env:
        value = env.get(REMOTE_CLAUDE_AUTH_FILES_ENV, "")
        if _is_disabled_value(value):
            return []
        if _is_auto_value(value):
            return list(discover_default_claude_auth_files(env))
        paths.extend(
            _split_path_list(value, parser, env_name=REMOTE_CLAUDE_AUTH_FILES_ENV)
        )
    else:
        return []
    return _validated_file_paths(paths, parser, label="remote Claude auth file")


def _remote_opencode_auth_files_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> list[Path]:
    paths = []
    if args.remote_opencode_auth_file:
        paths.extend(path.expanduser() for path in args.remote_opencode_auth_file)
    elif REMOTE_OPENCODE_AUTH_FILES_ENV in env:
        value = env.get(REMOTE_OPENCODE_AUTH_FILES_ENV, "")
        if _is_disabled_value(value):
            return []
        if _is_auto_value(value):
            return list(discover_default_opencode_auth_files(env))
        paths.extend(
            _split_path_list(value, parser, env_name=REMOTE_OPENCODE_AUTH_FILES_ENV)
        )
    else:
        return []
    return _validated_file_paths(paths, parser, label="remote OpenCode auth file")


def _ovlib_versions_from_args(
    args: argparse.Namespace,
    env: Mapping[str, str],
    parser: argparse.ArgumentParser,
) -> dict[str, str] | None:
    raw = getattr(args, "ovlib_versions", None)
    if not raw:
        return None
    try:
        versions = parse_ovlib_versions(raw)
        return apply_ovlib_versions_environment(
            versions,
            source_env=env,
            target_env=os.environ,
        )
    except ValueError as exc:
        parser.error(f"--ovlib-versions: {exc}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _validate_remote_options(args, parser):
    if args.no_localhost and not args.ssh_hosts and args.executor_type == DEFAULT_EXECUTOR_TYPE:
        parser.error(
            "--no-localhost requires at least one SSH host from --ssh-host, "
            f"${SSH_HOSTS_ENV} or ${SSH_HOSTS_FILE_ENV}"
        )
    _reject_invalid_ssh_hosts(args.ssh_hosts, parser)
    if args.ssh_hosts and args.executor_type == DEFAULT_EXECUTOR_TYPE and not Path("pyproject.toml").is_file():
        # Each worker receives the current folder and runs it with uv, which
        # needs the project's pyproject.toml; stop before contacting any host.
        parser.error(
            "SSH runs copy the current folder to each worker and need its pyproject.toml; "
            f"none in {Path.cwd()}. Run from your project folder."
        )
    if args.executor_type not in available_executor_names():
        parser.error(
            f"unknown executor type {args.executor_type!r}; available executor types: "
            + (", ".join(available_executor_names()) or "(none)")
        )
    try:
        get_executor(args.executor_type)
    except ExecutorLoadError as exc:
        parser.error(str(exc))
    if args.capture == "off" and args.capture_gpu_metrics:
        parser.error("--capture-gpu-metrics requires --capture nsys")
    if args.capture == "off" and args.capture_cpu_sampling is not None:
        flag = "--capture-cpu-sampling" if args.capture_cpu_sampling else "--no-capture-cpu-sampling"
        parser.error(f"{flag} requires --capture nsys or nsys-split")
    if args.capture == "nsys-split" and args.capture_gpu_metrics:
        parser.error(
            "--capture-gpu-metrics is not supported with --capture nsys-split "
            "(per-phase captures cannot run under sudo); use --capture nsys"
        )
    # Remote capture: nsys/sudo resolved on the worker, not here.


def _remote_credentials_from_args(args, env, parser):
    if args.executor_type == "horde":
        for kind, env_name in (("dotenv", REMOTE_DOTENV_FILES_ENV),
                               ("codex_auth", REMOTE_CODEX_AUTH_FILES_ENV),
                               ("claude_auth", REMOTE_CLAUDE_AUTH_FILES_ENV),
                               ("opencode_auth", REMOTE_OPENCODE_AUTH_FILES_ENV)):
            if getattr(args, f"remote_{kind}_file") or (
                env.get(env_name) and not _is_disabled_value(env[env_name])
            ):
                parser.error("Horde rejects remote credential uploads")
            setattr(args, f"remote_{kind}_files", [])
    else:
        allow_dotenv_discovery = bool(args.ssh_hosts)
        args.remote_dotenv_files = _remote_dotenv_files_from_args(
            args, env, parser, allow_default_discovery=allow_dotenv_discovery
        )
        args.remote_codex_auth_files = _remote_codex_auth_files_from_args(args, env, parser)
        args.remote_claude_auth_files = _remote_claude_auth_files_from_args(args, env, parser)
        args.remote_opencode_auth_files = _remote_opencode_auth_files_from_args(args, env, parser)


def _parse_args(
    argv: Sequence[str] | None,
    *,
    env: Mapping[str, str],
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="ovperf-remote",
        description=(
            "Run ovperf performance tests on SSH workers (and, unless --no-localhost, on this "
            "machine). Pytest targets go before '--', pytest options after it. SSH hosts come "
            f"from --ssh-host, ${SSH_HOSTS_ENV} or ${SSH_HOSTS_FILE_ENV}."
        ),
        allow_abbrev=False,
    )
    if any(arg in ("-h", "--help") for arg in _split_separator_args(list(argv or []))[0]):
        # Help works even when a setting (or ./.env) holds a bad value or names
        # a broken executor: it shows the built-in defaults.
        env = {}
    else:
        try:
            # Executors named in $OVPERF_EXECUTORS are the user's choice; installed
            # plugins load only when selected, so a broken one cannot block others.
            ensure_executors_loaded()
        except ExecutorLoadError as exc:
            parser.error(str(exc))
    parser.add_argument(
        "--report-dir",
        default=DEFAULT_REPORT_DIR.as_posix(),
        help="Directory for the JSON report and test artifacts (default: %(default)s).",
    )
    parser.add_argument(
        "--report-file",
        help="Path to the JSON report. Defaults to <report-dir>/ovperf-report.json.",
    )
    parser.add_argument(
        "--history-dir",
        default=DEFAULT_REPORT_DIR.as_posix(),
        help="Folder for a dated copy of the aggregate report (default: %(default)s).",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Do not write the dated history copy.",
    )
    parser.add_argument(
        "--executor-type",
        default=env.get(EXECUTOR_TYPE_ENV, DEFAULT_EXECUTOR_TYPE),
        help=(
            f"Executor type. Defaults to ${EXECUTOR_TYPE_ENV} or '{DEFAULT_EXECUTOR_TYPE}'. "
            f"Available: {', '.join(available_executor_names())}."
        ),
    )
    parser.add_argument(
        "--executor-config",
        default=env.get(EXECUTOR_CONFIG_ENV),
        metavar="JSON",
        help=(
            'Executor settings as {"executor_type": <name>, "spec": ...}, or @FILE to read them '
            f"from a file (default: ${EXECUTOR_CONFIG_ENV}). The built-in ssh executor needs none."
        ),
    )
    parser.add_argument(
        "--ovlib-versions",
        default=env.get(OVLIB_VERSIONS_ENV),
        metavar="JSON",
        help=f"Exact OV library versions for every worker, as JSON (default: ${OVLIB_VERSIONS_ENV}).",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Skip the workers' GPU check and GPU sampling (for machines without an NVIDIA GPU).",
    )
    parser.add_argument(
        "--gpu-preflight-reboot",
        action=argparse.BooleanOptionalAction,
        default=_env_optional_flag(env.get(GPU_PREFLIGHT_REBOOT_ENV)),
        help=(
            "When a worker's first GPU check fails on the worker itself, reboot it with "
            "'sudo reboot now' and retry until the collect timeout. Only for disposable "
            "machines; an SSH failure never reboots. Default: off for the ssh executor, "
            "on for executors that book each worker for the run alone; "
            f"${GPU_PREFLIGHT_REBOOT_ENV}=1 or 0 sets it."
        ),
    )
    parser.add_argument(
        "--ovphysx-sdk-selection",
        default=env.get(OVPHYSX_SDK_SELECTION_ENV),
        metavar="JSON",
        help=f"Native OVPhysX SDK selection passed to every worker (default: ${OVPHYSX_SDK_SELECTION_ENV}).",
    )
    parser.add_argument(
        "--github-sources",
        default=env.get(GITHUB_SOURCES_ENV),
        metavar="JSON",
        help=(
            "GitHub sources the job selects (repository to selector); resolved once and forwarded "
            f"to every worker (default: ${GITHUB_SOURCES_ENV})."
        ),
    )
    parser.add_argument(
        "--no-localhost",
        action="store_true",
        help="Run tests on the SSH workers only; by default this machine also runs tests in-process.",
    )
    parser.add_argument(
        "--gpu-sample-interval", type=float, default=0.1,
        help="Seconds between fast collector GPU samples (default: 0.1; telemetry capped at 2 Hz).",
    )
    parser.add_argument(
        "--measured-repo",
        help="Repository URL or path recorded as the measured code (default: the current folder's git remote).",
    )
    parser.add_argument(
        "--measured-commit",
        help="Commit recorded as the measured code (default: the current folder's HEAD).",
    )
    parser.add_argument(
        "--capture",
        choices=("off", "nsys", "nsys-split"),
        default="off",
        help="After the measured pass, run a second pass under Nsight Systems on each worker (default: off).",
    )
    parser.add_argument(
        "--capture-gpu-metrics",
        action="store_true",
        help="Add GPU hardware metrics to --capture nsys (needs passwordless sudo on the worker).",
    )
    parser.add_argument(
        "--capture-cpu-sampling", action=argparse.BooleanOptionalAction, default=None,
        help="Override CPU sampling on the capture worker (enabled by default).",
    )
    parser.add_argument(
        "--ssh-host",
        action="append",
        default=None,
        metavar="HOST",
        help=(
            "SSH worker as [user@]host; repeat it (or separate hosts with commas) for several. "
            f"Replaces ${SSH_HOSTS_ENV} and ${SSH_HOSTS_FILE_ENV}."
        ),
    )
    parser.add_argument(
        "--ssh-command",
        default=env.get(SSH_COMMAND_ENV, "ssh"),
        help=f"SSH client command, split like a shell (default: ${SSH_COMMAND_ENV} or 'ssh').",
    )
    parser.add_argument(
        "--ssh-option",
        action="append",
        default=None,
        metavar="OPTION",
        help=f"Extra argument for every ssh call; repeat for more. Added after ${SSH_OPTIONS_ENV}.",
    )
    parser.add_argument(
        "--remote-workdir",
        default=env.get(REMOTE_WORKDIR_ENV),
        help=(
            "Worker folder for the synced workspace. Default: a new folder per job under "
            f"~/.ovperf (${REMOTE_WORKDIR_ENV}). A folder ovperf did not create must be new or empty."
        ),
    )
    parser.add_argument(
        "--remote-report-root",
        default=env.get(REMOTE_REPORT_ROOT_ENV, DEFAULT_REMOTE_REPORT_ROOT),
        help=(
            f"Worker folder for job reports (${REMOTE_REPORT_ROOT_ENV}). The default "
            f"{DEFAULT_REMOTE_REPORT_ROOT} is replaced by ~/.ovperf/runs when the worker's HOME is known."
        ),
    )
    parser.add_argument(
        "--remote-ovperf-command",
        default=env.get(REMOTE_OVPERF_COMMAND_ENV, DEFAULT_REMOTE_OVPERF_COMMAND),
        help=(
            f"Command that runs ovperf in the synced project on each worker (default: ${REMOTE_OVPERF_COMMAND_ENV} "
            f"or '{DEFAULT_REMOTE_OVPERF_COMMAND}', whose --group is dropped when the project lacks it)."
        ),
    )
    parser.add_argument(
        "--ssh-timeout-seconds",
        type=float,
        default=_float_from_env(env, SSH_TIMEOUT_ENV, DEFAULT_SSH_TIMEOUT_SECONDS, parser),
        help=f"Time limit for one ovperf pass on a worker (default: ${SSH_TIMEOUT_ENV} or %(default)g).",
    )
    parser.add_argument(
        "--ssh-collect-timeout-seconds",
        type=float,
        default=_float_from_env(
            env, SSH_COLLECT_TIMEOUT_ENV, DEFAULT_SSH_COLLECT_TIMEOUT_SECONDS, parser
        ),
        help=(
            "Time limit for each setup, upload and collection step "
            f"(default: ${SSH_COLLECT_TIMEOUT_ENV} or %(default)g)."
        ),
    )
    parser.add_argument(
        "--remote-dotenv-file", action="append", default=None, type=Path, metavar="PATH",
        help=(
            "A .env file whose values (as text) each worker job sees; repeat for more, later files win. "
            f"Default: none; ${REMOTE_DOTENV_FILES_ENV} lists files, or 'auto' for ./.env (SSH hosts only)."
        ),
    )
    parser.add_argument(
        "--remote-codex-auth-file", action="append", default=None, type=Path, metavar="PATH",
        help=(
            "Codex login file sent to a private folder of the run on each SSH worker and removed after the run "
            "(jobs get CODEX_HOME; the worker's own ~/.codex is not touched). "
            f"Default: none; ${REMOTE_CODEX_AUTH_FILES_ENV} lists files, or 'auto' for ~/.codex."
        ),
    )
    parser.add_argument(
        "--remote-claude-auth-file", action="append", default=None, type=Path, metavar="PATH",
        help=(
            "Claude Code login or settings file sent to a private folder of the run on each SSH worker and removed "
            "after the run (jobs get CLAUDE_CONFIG_DIR; the worker's own files are not touched). "
            f"Default: none; ${REMOTE_CLAUDE_AUTH_FILES_ENV} lists files, or 'auto'."
        ),
    )
    parser.add_argument(
        "--remote-opencode-auth-file", action="append", default=None, type=Path, metavar="PATH",
        help=(
            "OpenCode login or config file sent to a private folder of the run on each SSH worker and removed "
            "after the run (jobs get OPENCODE_CONFIG_DIR; the worker's own files are not touched). "
            f"Default: none; ${REMOTE_OPENCODE_AUTH_FILES_ENV} lists files, or 'auto'."
        ),
    )

    ovperf_args, separator_pytest_args = _split_separator_args(argv or [])
    args, passthrough_pytest_args = parser.parse_known_args(ovperf_args)

    args.ssh_hosts = (
        [host for value in args.ssh_host for host in _split_ssh_hosts(value)]
        if args.ssh_host
        else _ssh_hosts_from_env(env, parser)
    )
    args.ssh_option = [
        *_ssh_options_from_env(env, parser),
        *(args.ssh_option or []),
    ]
    _validate_remote_options(args, parser)

    args.executor_config = _executor_config_from_args(args, parser)
    args.ovlib_versions = _ovlib_versions_from_args(args, env, parser)
    args.ovphysx_sdk_selection = _native_selection_from_args(args, parser)
    try:
        args.github_sources = parse_github_sources(args.github_sources, "--github-sources") if args.github_sources else None
    except SourceError as exc:
        parser.error(str(exc))
    _reject_non_positive(args.ssh_timeout_seconds, "--ssh-timeout-seconds", parser)
    _reject_non_positive(
        args.ssh_collect_timeout_seconds, "--ssh-collect-timeout-seconds", parser
    )
    _remote_credentials_from_args(args, env, parser)
    _reject_direct_pytest_options(parser, passthrough_pytest_args)
    _reject_collect_only_pytest_options(parser, separator_pytest_args)
    return args, [*passthrough_pytest_args, *separator_pytest_args]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _require_writable_folder(path: Path, option: str) -> None:
    """Create the folder or exit with one error line naming the problem."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK | os.X_OK):
            raise PermissionError(f"Permission denied: '{path}'")
    except OSError as exc:
        print(f"ovperf-remote: error: {option} {path}: {exc.strerror or exc}", file=sys.stderr)
        raise SystemExit(2) from None


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    argv = sys.argv[1:] if argv is None else list(argv)
    selector = argparse.ArgumentParser(add_help=False)
    # Pre-parse only the executor: Horde runs never read ./.env.
    selector.add_argument("--executor-type", default=os.environ.get(EXECUTOR_TYPE_ENV),
                          help="Executor type (see the full option list).")
    ovperf_argv = _split_separator_args(argv)[0]
    selected, _ = selector.parse_known_args(ovperf_argv)
    if selected.executor_type == "horde" or any(arg in ("-h", "--help") for arg in ovperf_argv):
        # Help never depends on ./.env (it shows the built-in defaults).
        env = dict(os.environ)
    else:
        try:
            env = _env_with_dotenv(os.environ)
        except UnicodeDecodeError as exc:
            print(
                f"ovperf-remote: error: ./.env is not UTF-8 text (byte {exc.start}); save it as UTF-8 "
                f"or set {DISABLE_DOTENV_CONFIG_ENV}=1 to ignore it",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
    args, pytest_args = _parse_args(argv, env=env)
    _require_writable_folder(Path(args.report_dir), "--report-dir")
    if args.report_file:
        # The aggregate report is written last; check where it goes before any test runs.
        report_file = Path(args.report_file).expanduser()
        _require_writable_folder(report_file.parent, "--report-file")
        if report_file.is_dir() or (report_file.exists() and not os.access(report_file, os.W_OK)):
            print(f"ovperf-remote: error: --report-file {report_file}: not a writable file", file=sys.stderr)
            raise SystemExit(2)
    build = resolve_ovperf_build()
    logger.info("%s [source: %s]", describe_ovperf_build(build), build.source)
    history_dir = None if args.no_history else Path(args.history_dir)
    pytest_args = _pytest_args_with_defaults(pytest_args)
    sys.exit(
        int(
            run_remote_perf_tests(
                RemoteRunConfig(
                    hosts=tuple(args.ssh_hosts),
                    report_dir=Path(args.report_dir),
                    executor_type=args.executor_type,
                    executor_config=args.executor_config,
                    include_localhost=not args.no_localhost,
                    report_file=Path(args.report_file) if args.report_file else None,
                    remote_workdir=args.remote_workdir,
                    remote_report_root=args.remote_report_root,
                    remote_ovperf_command=args.remote_ovperf_command,
                    ssh_command=args.ssh_command,
                    ssh_options=tuple(args.ssh_option),
                    ssh_timeout_seconds=args.ssh_timeout_seconds,
                    ssh_collect_timeout_seconds=args.ssh_collect_timeout_seconds,
                    codex_auth_files=tuple(args.remote_codex_auth_files),
                    claude_auth_files=tuple(args.remote_claude_auth_files),
                    opencode_auth_files=tuple(args.remote_opencode_auth_files),
                    dotenv_files=tuple(args.remote_dotenv_files),
                    gpu_enabled=not args.no_gpu,
                    gpu_sample_interval=args.gpu_sample_interval,
                    capture=args.capture,
                    capture_gpu_metrics=args.capture_gpu_metrics,
                    capture_cpu_sampling=args.capture_cpu_sampling,
                    measured_repo=args.measured_repo,
                    measured_commit=args.measured_commit,
                    history_dir=history_dir,
                    ovlib_versions=args.ovlib_versions,
                    ovphysx_sdk_selection=args.ovphysx_sdk_selection,
                    gpu_preflight_reboot=args.gpu_preflight_reboot,
                    github_sources=args.github_sources,
                ),
                pytest_args,
            )
        )
    )


if __name__ == "__main__":
    main()
