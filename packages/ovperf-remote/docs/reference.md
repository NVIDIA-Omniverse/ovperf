# ovperf-remote reference

The details of `ovperf-remote` that its package page, [README.pypi.md](../README.pypi.md), leaves out.

- [Overview](#overview)
- [Installation](#installation): Python versions, what the wheel contains, what is downloaded
- [Command line](#command-line): naming the workers, pytest targets and options
- [What a run does](#what-a-run-does), with [worker requirements and changes](#worker-requirements-and-changes)
- [Credentials and files sent to workers](#credentials-and-files-sent-to-workers)
- [Settings](#settings)
- [Executors](#executors)
- [Exit status](#exit-status)

Changes are in [CHANGELOG.md](../CHANGELOG.md).

## Overview

Remote execution for the ovperf performance tools. `ovperf-remote` runs the
ovperf tests of your project on machines you reach over SSH (and, unless you
turn it off, on the machine you start it from), then collects every worker's
report into one aggregate report. Other executors can be installed as
plugins.

## Installation

Requires Python 3.10+. Archive collection requires `tarfile.data_filter`,
available in Python 3.10.12+, 3.11.4+, 3.12+, or equivalent vendor backports;
missing support fails before extraction. Initial package qualification covers
Python 3.10–3.13.

The wheel contains Python modules and package metadata and installs the
`ovperf-remote` command. It depends on `ovperf-runner` and `pytest`; through
`ovperf-runner` it needs `ovperf-collector`, whose released wheels currently
cover Linux with glibc 2.35 or newer (x86_64, aarch64) and Windows (x64), so
the controlling machine must be one of those. SSH, `tar` and the other worker
tools below are not bundled.

Installing compiles nothing: these packages are pure Python, and PyPI has
`ovperf-collector` wheels only. Each job on a worker builds its own Python
environment with `uv`: it downloads the project's dependencies from the
project's package indexes (PyPI by default) into that job's cache, uv downloads
a Python when the worker has none that fits the project, and a dependency
without a wheel for the worker is compiled there.

## Command line

Run from your project folder: a uv project (`pyproject.toml`) whose
dependencies include `ovperf-runner` and whose tests ovperf can run.

```console
ovperf-remote --ssh-host user@worker-1 --ssh-host user@worker-2 --no-localhost tests/perf -- -k smoke
```

`OVPERF_SSH_HOSTS=user@worker-1,user@worker-2` (or a hosts file in
`OVPERF_SSH_HOSTS_FILE`) names the same workers without the option. Pytest
targets go before `--`, pytest options after it. `python -m
ovperf.remote_cli` runs the same command; prefer `ovperf-remote`: unlike
`python -m`, it does not put the working folder first on the module search
path, so a local `ovperf/` folder cannot replace the installed package (the
packages share the `ovperf` namespace).

## What a run does

1. Collects the tests on the controlling machine (in-process pytest
   collection, so that machine needs the project's test dependencies).
2. Copies the current folder to each worker: in a git checkout, the tracked
   files; otherwise every file except caches, `.env` files and key or
   credential files (`id_rsa*`, `*.pem`, `*.key`, `.ssh/`, `.aws/`, `.netrc`
   and similar). The identity file given to ssh (`-i`, `IdentityFile` in
   `--ssh-command` or `--ssh-option`) is never copied, tracked or not. A
   folder without `pyproject.toml` is refused before any host is contacted.
   Commit new test files: untracked files of a git checkout are not copied.
3. Checks each worker: with GPUs on (the default), `nvidia-smi` must report a
   GPU and driver; `--no-gpu` skips the check. When `uv` is missing, it is
   installed into `~/.local/bin` with the installer from `astral.sh`
   (`curl` or `wget` needed).
4. Runs the tests one job at a time per worker with `uv run --no-dev ovperf`
   in the copied project (`--group perf` and `--group agentic` are added only
   when your project defines those dependency groups; see
   `--remote-ovperf-command`).
5. Collects each worker's report into `<report-dir>/remotes/<worker>/` and
   writes the aggregate `<report-dir>/ovperf-report.json` (plus a dated copy
   in `--history-dir` unless `--no-history`).

Each job runs one test. Two small files uploaded for the job select it:
`assignment.json` and the pytest plugin `ovperf_remote_assignment.py`. If a
worker does not find the same tests as the controlling machine, for example
because a new test file is not committed, the job stops before it runs
anything and names the tests that differ. A test collected twice, or
`-p no:ovperf_remote_assignment` among the pytest options, stops the run
before any test runs.

By default the controlling machine is a worker too and runs tests
in-process; `--no-localhost` uses the SSH workers only. The local worker
cannot capture: with `--capture` it is skipped when SSH workers are named,
and without SSH workers its jobs fail before running.

### Worker requirements and changes

Workers are Linux machines reachable with key-based SSH (use
`--ssh-option`/`OVPERF_SSH_OPTIONS`, for example `-o BatchMode=yes`). They
need `sh`, `python3`, GNU `tar` and `find`, `base64`, and `curl` or `wget`
when `uv` is missing (its installer comes from astral.sh). With GPUs on (the
default) they also need the NVIDIA driver with `nvidia-smi`, plus `mktemp`,
`grep` and `awk` for that check; `--capture` needs `nsys` on the worker and
`--capture-gpu-metrics` passwordless `sudo`. A run creates, under the SSH user's `~/.ovperf` (or
`/tmp/ovperf-remote-*` when the worker's HOME is unknown), one workspace and
one report folder per job; when the run ends it removes each job's scratch
(`tmp`, `uv-cache`) and private folder (uploaded `.env`, assignment files),
the run's login folder, and the workspace and report folder of every job
that passed. Failed jobs keep their workspace and report for diagnosis.
Nothing else on the worker is removed unless you set
`OVPERF_REMOTE_TMP_CLEANUP_PREFIXES`.

A named `--remote-workdir` is never removed and must be new, empty, or a
folder ovperf created earlier (it carries a `.ovperf-workspace` marker);
otherwise the job stops before deleting anything. Do not give two runs that
overlap in time the same named workdir on a worker: each run replaces the
folder's contents with its own copy. Without the option, every run gets its
own folders.

Jobs that run one of ovperf's own agentic test suites additionally get
Node.js and the Codex, Claude Code, OpenCode and Pi command-line tools,
installed under `~/.local/share/ovperf/tools` with links in `~/.local/bin`
that replace programs of the same name there; other jobs get none of them.

An SSH worker is rebooted only when you pass `--gpu-preflight-reboot` (or set
`OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT=1`): after a GPU check that fails on the
worker itself, the run sends `sudo reboot now` and retries until the collect
timeout. Use it only for disposable machines. An SSH failure never reboots.
An executor plugin that books each worker for the run alone can make reboot
its default (see "Executors"); `--no-gpu-preflight-reboot` (or
`OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT=0`) turns that off.

## Credentials and files sent to workers

Beyond the project copy and each job's assignment files, nothing is sent
unless you name it:

| Files | Option (repeatable) | Setting | Lands on the worker |
| --- | --- | --- | --- |
| `.env` files | `--remote-dotenv-file` | `OVPERF_REMOTE_DOTENV_FILES` | a private 0600 file read into each job's environment, removed when the job ends (at the latest when the run ends) |
| Codex login | `--remote-codex-auth-file` | `OVPERF_REMOTE_CODEX_AUTH_FILES` | the run's login folder; jobs get `CODEX_HOME` |
| Claude Code login and settings | `--remote-claude-auth-file` | `OVPERF_REMOTE_CLAUDE_AUTH_FILES` | the run's login folder; jobs get `CLAUDE_CONFIG_DIR` |
| OpenCode login and config | `--remote-opencode-auth-file` | `OVPERF_REMOTE_OPENCODE_AUTH_FILES` | the run's login folder; jobs get `OPENCODE_CONFIG_DIR` |

A setting holds a comma- or space-separated file list, `none` (or empty,
`0`, `off`) to send nothing, or `auto` to use the files found in the default
places (`./.env`; `~/.codex/auth.json` and `config.toml`;
`~/.claude/.credentials.json`, `settings.json` and `~/.claude.json`;
OpenCode's `opencode.json`, `tui.json` and `auth.json`). For `.env`, `auto`
depends on SSH hosts, not on the executor: with SSH hosts (from
`--ssh-host`, `OVPERF_SSH_HOSTS` or `OVPERF_SSH_HOSTS_FILE`) it sends
`./.env`; without them it sends no `.env` and prints a warning. An option
replaces its setting.

`.env` values are read as sh reads the file, but as text: surrounding quotes
are removed; a `#` after unquoted, unescaped whitespace starts a comment,
while `abc#def`, `#abc` and `x\ #y` keep their `#`; a quoted value may span
lines; `$VAR`, `$(...)` and backquotes are not evaluated; and later files
win.

Named login files are uploaded to each SSH worker before its jobs run, into
the run's login folder (by default `~/.ovperf/runs/<run id>/.agent-home`).
The worker account's own login files are not touched. The folder is deleted
when the run ends; if the controlling process is killed outright, delete it
yourself. OpenCode's `auth.json` is used only when a test starts `opencode`
by name.

`ovperf-remote` does not log `uv` in to a package index, and
`UV_AUTH_LOGIN_USERNAME` and `UV_AUTH_LOGIN_PASSWORD` in a `.env` cause no
login. If your project's index needs one, log in once on each worker as the
SSH user (`uv auth login <index URL> --username <name>`), or upload a `.env`
with uv's own variables for a named index, `UV_INDEX_<NAME>_USERNAME` and
`UV_INDEX_<NAME>_PASSWORD`.

## Settings

Each command-line option overrides its setting; settings are read from the
environment and, for the controlling machine only, from `./.env` in the
working folder (set `OVPERF_DISABLE_DOTENV_CONFIG=1` to ignore that file).
The four marked "environment only" are read from the process environment
alone; in `./.env` they have no effect. `--help` ignores the settings and
shows the built-in defaults.

| Setting | Option | Default |
| --- | --- | --- |
| `OVPERF_SSH_HOSTS` | `--ssh-host` (repeatable; replaces both host settings) | none: `user@host` list, comma or space separated |
| `OVPERF_SSH_HOSTS_FILE` | `--ssh-host` | none: one or more hosts per line, `#` comments |
| `OVPERF_SSH_COMMAND` | `--ssh-command` | `ssh` |
| `OVPERF_SSH_OPTIONS` | `--ssh-option` (added after) | none |
| `OVPERF_SSH_TIMEOUT_SECONDS` | `--ssh-timeout-seconds` | 14400 per ovperf pass |
| `OVPERF_SSH_COLLECT_TIMEOUT_SECONDS` | `--ssh-collect-timeout-seconds` | 900 per setup, upload or collection step |
| `OVPERF_REMOTE_WORKDIR` | `--remote-workdir` | a new folder per job under `~/.ovperf` |
| `OVPERF_REMOTE_REPORT_ROOT` | `--remote-report-root` | `~/.ovperf/runs` (`/tmp/ovperf-remote-runs` when HOME is unknown) |
| `OVPERF_REMOTE_OVPERF_COMMAND` | `--remote-ovperf-command` | `uv run --no-dev --group perf ovperf`, without groups the project lacks |
| `OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT` | `--[no-]gpu-preflight-reboot` | off for `ssh`; an executor plugin can make it its default |
| `OVPERF_REMOTE_TMP_CLEANUP` (environment only) | — | on; `0` keeps scratch, workspaces and report folders on the workers and skips the prefix cleanup below; login and `.env` files are deleted either way |
| `OVPERF_REMOTE_TMP_CLEANUP_PREFIXES` (environment only) | — | none; names `/tmp/<prefix>*` entries of the SSH user to delete after each run, whoever created them |
| `OVPERF_WORKSPACE_EXCLUDE` (environment only) | — | none; extra folder or file names left out of the project copy |
| `OVPERF_EXECUTOR_TYPE` | `--executor-type` | `ssh` |
| `OVPERF_EXECUTOR_CONFIG` | `--executor-config` | none (`@FILE` reads JSON from a file) |
| `OVPERF_EXECUTORS` (environment only) | — | none; `module:Class` executors to load |
| `OVPERF_OVLIB_VERSIONS` | `--ovlib-versions` | none |
| `OVPERF_OVPHYSX_SDK_SELECTION` | `--ovphysx-sdk-selection` | none |
| `OVPERF_REMOTE_TOOLS_DIR` (on workers) | — | `~/.local/share/ovperf/tools` |

The ovperf service and separately installed backends set further settings
for the runs they start; do not set them yourself: `OVPERF_HANDOFF_ROOT`,
`OVPERF_HANDOFF_GENERATION`, `OVPERF_HANDOFF_RECOVERY`,
`OVPERF_SERVICE_RUN_ID`, `OVPERF_SERVICE_STATE_DIR`,
`OVPERF_WORKSPACE_OVERLAY_DIR`, `OVPERF_WORKSPACE_OVERLAY_COMMIT`,
`OVPERF_WORKSPACE_CAPTURE_MISSING`, `OVPERF_SCENE_OPTIMIZER_RUNTIME_CACHE_DIR`
and the backends' own settings.

## Executors

`--executor-type ssh` (the default) runs on SSH hosts and the local machine;
`dummy` runs nothing and reports every test as passed (for checking a
setup). Other executors are plugins: a package registers a class under the
`ovperf.executors` entry-point group, with the entry-point name equal to the
executor's `name`, or `OVPERF_EXECUTORS=module:Class` names one. An
installed plugin is imported only when selected (by that name), so a broken
plugin does not affect other runs. Backends for lab schedulers are separate
packages.

An executor that starts pytest itself must run exactly the tests in
`job.assigned_nodeids` (`job.pytest_args` are the same for every job); a job
that reports other tests is marked failed. An executor that books each worker
for the run alone can set the class attribute
`gpu_preflight_reboot_default = True` to make reboot its default. An executor
whose workers need a package index login runs it itself.

## Exit status

`0` when every worker passed or was skipped, `1` when a test or worker
failed, `2` for usage errors (one error line, no traceback), and 128 plus the
signal number when interrupted.
