# ovperf-runner reference

Every command, option, setting and detail of `ovperf-runner`. The
[package page](../README.md) has the short introduction and a first example;
read "Before installation or external downloads" there first.

Sections:

- [What this package provides](#what-this-package-provides)
- [Install](#install)
- [Running tests](#running-tests)
- [Fixtures](#fixtures)
- [Reports](#reports)
- [Collector compatibility](#collector-compatibility)
- [Profiler captures](#profiler-captures)
- [S3 assets](#s3-assets)
- [OV library versions](#ov-library-versions)
- [Commands from other packages](#commands-from-other-packages)
- [Automatic retrieval transport](#automatic-retrieval-transport)
- [Settings](#settings)
- [Tools on the host](#tools-on-the-host)
- [The shared `ovperf` namespace](#the-shared-ovperf-namespace)

## What this package provides

- The `ovperf` command: runs pytest tests with the ovperf plugin, which measures
  every test (wall time, process CPU, process-tree memory and, with an NVIDIA
  GPU, GPU utilization and memory through
  [ovperf-collector](https://pypi.org/project/ovperf-collector/)) and writes
  `ovperf-report.json`.
- The `perf_recorder` and `memory_tracker` fixtures for tests run by `ovperf`.
- Optional profiler captures: Nsight Systems (`--capture nsys`, `nsys-split`)
  and Superluminal on Windows (`--capture superluminal`).
- Python helpers: hardware fingerprints (`ovperf.hardware`), S3 asset downloads
  (`ovperf.assets`) and an S3 client (`ovperf.s3`), OV library version pinning
  (`ovperf.ovlib_versions`).

Remote execution, scheduled jobs, dashboards and capture analysis are separate
ovperf packages; when one is installed, its commands appear in `ovperf --help`
(see Commands from other packages below).

## Install

```bash
pip install ovperf-runner
```

Python 3.10 or later. The runner installs where its `ovperf-collector`
dependency has wheels: Linux x86-64 and aarch64 with glibc 2.35 or later (for
example Ubuntu 22.04) and Windows x86-64, and from collector 0.5 also macOS 15
or later on Apple silicon. Nsight Systems captures need Linux or Windows, and
Superluminal captures need Windows.

Installing compiles nothing: the runner is pure Python, and PyPI has
`ovperf-collector` wheels only, so on any other platform (for example RHEL 9,
whose glibc is 2.34) pip finds no matching collector rather than building one.
The plain `ovperf` command needs no other programs and makes no network
requests of its own. GPU metrics need the NVIDIA driver; without it the run
continues and records why they are missing. Optional tools are listed under
Tools on the host below.

## Running tests

```text
ovperf [options] [pytest-target ...] [-- pytest-option ...]
```

- Test paths and node ids are passed directly; pytest options go after `--`,
  for example `ovperf tests/test_example.py -- -k sort -x`.
- Without a target, `ovperf` runs `tests/perf` when that folder exists in the
  working folder, otherwise pytest's own discovery.
- pytest's `--collect-only` is not supported; run `pytest --collect-only` to
  list tests.
- `ovperf --help` lists every option. The main ones:

| Option | Default | Meaning |
| --- | --- | --- |
| `--report-dir DIR` | `ovperf-results` | Folder for the report and test artifacts. |
| `--report-file FILE` | `<report-dir>/ovperf-report.json` | Report path. Capture passes ignore it (see below). |
| `--history-dir DIR` | `ovperf-results` | Folder for a timestamped copy of every report (`<created-at>-<commit>.json`). |
| `--no-history` | off | Do not write the timestamped copy. |
| `--no-gpu` | off | Do not sample NVIDIA GPUs. |
| `--gpu-sample-interval SECONDS` | `0.1` | Interval of fast GPU samples (minimum 0.001). |
| `--measured-repo PATH_OR_URL` | the pytest root | Repository whose commit tags the run. |
| `--measured-commit SHA` | none | Commit to record without asking Git. |
| `--ovlib-versions JSON` | `$OVPERF_OVLIB_VERSIONS` | Exact OV library versions; see OV library versions below. |
| `--capture MODE` | `off` | `nsys`, `nsys-split` or `superluminal`; see Profiler captures below. |

Output folders the run writes to (`--report-dir`, `--history-dir`, and the
`--report-file` folder when no capture runs) that cannot be created or written
stop the command before the run, with one error line and exit status 2.

## Fixtures

The `ovperf` command registers the plugin that provides these fixtures; a plain
`pytest` run does not have them.

- `perf_recorder`: `record_metric(name, value, unit=None, *, description=None)`
  adds a metric (a JSON scalar) to the test's report entry;
  `record_artifact(name, *, path=None, content=None, filename=None, mime_type=None,
  description=None)` records an existing file or writes `content` into the
  test's artifact folder (`filename` must be a relative path inside it);
  `record_tool_version(name, version)` and `set_measured_repo(repo, *,
  commit_sha=None, branch=None, path=None, source=None)` add provenance.
- `memory_tracker`: `start_window(name)`, `stop_window(name)` and the
  `window(name)` context manager record process-tree RSS and GPU memory for a
  named part of the test (`process.memory.rss.window.<name>.*`,
  `gpu.memory.used.window.<name>.*`). The `started_at` and `stopped_at`
  arguments are accepted for compatibility and ignored: a window starts and
  stops when it is called.

## Reports

`ovperf-report.json` holds, at the top level, `schema_version`, `created_at`,
`executor_type` (`local`), `exitstatus`, `rootpath`, `ovperf_build`, `commit_sha`, `measured_git`,
`measured_repositories`, `hardware_fingerprint`, `summary` (`total`, `passed`,
`failed`, `skipped`) and `tests`; with `--ovlib-versions`, `ovlib_versions`
(source URLs without user info or query values) and, for native OVPhysX
selection, `ovphysx_sdk_selection`; with a timestamped copy, `history_path`.
Each test has `nodeid`, `name`, `outcome`, `duration`, `phases`,
`metrics` (each with `name`, `value`, `source`, optional `unit` and
`description`), `artifacts` (paths relative to the report folder when inside
it), `failure_reason` for failed and skipped tests, `tool_versions`, its
`commit_sha` and `measured_git`, and the measurement versions it was produced
with.

- Reports record absolute local paths (`rootpath`, `measured_git.path`, the
  repository path when it has no `origin` remote, artifacts outside the report
  folder, `history_path`). Review a report before sharing it.
- For skipped tests, scalar parameter values are recorded as
  `pytest.param.<name>` metrics, so do not pass secrets as test parameters.
- NaN and infinite values are written as `null`.
- `ovperf_build` names the runner version; a commit and dirty state appear only
  when the runner runs from a source checkout that tracks it, or when a
  launcher sets `OVPERF_BUILD_VERSION`, `OVPERF_BUILD_COMMIT` and
  `OVPERF_BUILD_DIRTY`.
- Each test's artifacts live in `<report-dir>/artifacts/<test-id>/`, one folder
  per test id (ids that differ only in characters that are not safe in file
  names get a short digest suffix).
- When the state file of a machine-setup script exists (`$BENCH_STATE`, else
  `~/.bench-setup-state.json`), each test also records the `machine_setup` it
  describes; without it nothing is recorded.

## Collector compatibility

The runner requires `ovperf-collector>=0.4.0,<0.6`. Initialization prepares
immutable metric selection; `start_collection()` explicitly starts sampling.
The pytest process owns one collection reference per test and releases it with
`stop_collection()` before exporting the closed test session, then releases its
initialization reference with `shutdown()`.

The runner explicitly enables process-tree RSS and both NVML utilization aliases,
and disables GPM for a new collector. Standard CPU values use native process
ticks for self plus waited-for children at the test edges. Native total/idle
CPU tick snapshots preserve the system utilization formula. These edge utilities
are independent of the selected automatic observations. Standard GPU utilization
remains ordinary NVML duty cycle.

An already initialized collector keeps its selection. The runner checks that
process-tree RSS and, when GPU sampling is requested, the explicit NVML aliases
are enabled before acquiring a collection reference. A compatible owner keeps
its own initialization and collection references. Missing native support,
incompatible selection, or acquisition failure produces
`ovperf.metrics_backend="unavailable"` with a reason and unavailable resource
fields; workload metrics recorded by `PerfRecorder` remain in the report.
There is no alternate resource sampler or `--metrics-backend` mode.

`--gpu-sample-interval` controls fast GPU metrics, defaulting to 0.1 seconds
(10 Hz). Clock-event and temperature telemetry remains capped at 2 Hz and slows
when the requested rate is lower. The accepted minimum interval is 0.001 seconds.
`--no-gpu` disables GPU sampling for a new collector.

Summary translation selects only explicit NVML utilization aliases per GPU.
Generic utilization series are retained as additive per-device metrics, never
substituted for missing NVML values: a generic series can mix GPM and NVML
samples when GPM fails during a window.
`gpu.utilization.device_count` reports how many devices contribute to the
standard utilization aggregate; compare it with `gpu.count` to detect partial
coverage. `gpu.memory.utilization.device_count` covers the memory-controller
aggregate. `gpuN.utilization_source` records the source at the hardware snapshot,
which cannot prove the source of every generic sample in the window.

Older summaries without NVML aliases report standard utilization as unavailable;
missing source metadata is labelled `legacy_unspecified`. Historical reports from GPM-enabled
collectors may have used GPM values under the standard utilization names; a
change in those trends after this correction reflects a measurement-definition
change and must not be treated as an application performance regression.
Metric names, units, standard `source="ovperf"`, report JSON and publisher row
formats are unchanged. The publisher preserves the report's metric array.

Hardware GPU identity also comes from the collector without starting collection.
The hardware module imports the collector lazily: where it is not installed,
GPU identity is unavailable while OS/CPU identity remains available. Existing
stable hardware configuration grouping retains the same GPU name/memory fields;
the full fingerprint hash can change because the probe source changed.

## Profiler captures

`--capture nsys` profiles exactly the requested run once with Nsight Systems
and writes `<report-dir>/nsys/ovperf-report.json` and
`<report-dir>/nsys/captures/ovperf-nsys.nsys-rep`. `--capture nsys-split`
asks tests that implement the `OVPERF_CAPTURE_NSYS_SPLIT*` contract to wrap
each phase subprocess in its own `nsys`, one `.nsys-rep` per phase. Profiling
changes timings: take benchmark numbers from a run without `--capture`.
`--report-file` is not used by capture passes.

- Nsight Systems must be on `PATH`, or named by `OVPERF_CAPTURE_NSYS`.
  `--capture superluminal` (Windows only) needs `SuperluminalCmd.exe` on `PATH`,
  in its default install folder, or named by `OVPERF_CAPTURE_SUPERLUMINAL`.
- CPU and Python stack sampling is on by default (`--no-capture-cpu-sampling`
  or `OVPERF_CAPTURE_CPU_SAMPLING=0` turns it off; the option wins over the
  setting). `OVPERF_CAPTURE_LIGHT=1` flushes CUDA buffers periodically for very
  long captures.
- `--capture-gpu-metrics` samples GPU hardware counters, which the NVIDIA driver
  restricts to root, so the capture runs under passwordless `sudo`;
  `OVPERF_CAPTURE_CPU_SAMPLING_SUDO=1` does the same on Linux for a
  `--capture nsys` run with CPU sampling (not for `nsys-split`). The environment is handed to the privileged process in an owner-only
  file, never on the command line, and afterwards only the root-owned files
  the privileged run created in the capture's report and history folders and
  in the asset cache are handed back to you. The privileged worker uses the
  asset cache the unprivileged command prepares (`OVPERF_ASSET_CACHE_DIR`).
- For OVRTX workloads, GPU metrics derived from the capture are added to the
  capture's report; the export used for that is temporary and bounded by
  `OVPERF_NSYS_EXPORT_TIMEOUT_SECONDS` (default 1800).
- A capture started on its own always runs and never reads or changes a report
  already in `--report-dir`. A coordinating backend that runs a benchmark pass
  and then a capture pass in a fresh report folder sets
  `OVPERF_WORKER_RUN_NAME`; only then is the capture skipped when the benchmark
  pass ran no test, and its GPU metrics added to the benchmark report.
- Captures set NVTX defaults for OVRTX and OVStage workloads when unset:
  `OVPERF_CAPTURE_OVRTX_SETTINGS`, `OVSTAGE_PROFILER_BACKEND=nvtx`,
  `OVSTAGE_PROFILER_CAPTURE_MASK=1` and `OVPC_NVTX_COUNTERS=1`. Runs that
  select or install OVStage also get its debug symbols prepared by
  `ovperf-profile-generator`.

## S3 assets

`ovperf.assets.download_perf_asset(PerfAssetDownload("s3://bucket/key"))`
downloads an object once and reuses the cached copy.

- Credentials: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, and
  `AWS_SESSION_TOKEN` for temporary credentials. AWS profiles and roles are not
  read.
- Region: `OVPERF_S3_REGION`, else `AWS_REGION`, else `AWS_DEFAULT_REGION`,
  else `us-east-1`.
- Endpoint for S3-compatible storage: `OVPERF_S3_ENDPOINT_URL`, else
  `AWS_ENDPOINT_URL_S3`, else `AWS_ENDPOINT_URL`. It must use `https://`;
  plain `http://` is accepted only for a loopback host (127.0.0.1, [::1],
  localhost), and such requests never go through a proxy. It must not contain
  a user name or password.
- Settings come from the environment only. To read them from a dotenv file,
  name it with `OVPERF_S3_DOTENV_FILE` (or pass `dotenv_path`); environment
  values win, and `OVPERF_DISABLE_DOTENV_CONFIG=1` turns dotenv files off.
- Cache: `OVPERF_ASSET_CACHE_DIR`, else a private per-user folder
  (`$XDG_CACHE_HOME/ovperf/assets`, by default `~/.cache/ovperf/assets`;
  `%LOCALAPPDATA%\ovperf\assets` on Windows). The `assets` folder must be
  yours and writable only by you; its parent `ovperf` folder, shared with other
  ovperf tools, must be yours and not writable by every user. A cache you set
  with `OVPERF_ASSET_CACHE_DIR` must also be writable only by you: what is in it
  is taken for downloaded assets. Cache entries that lead out of the cache
  folder through a link are refused.
- The library helpers `ovperf.s3.s3_config_from_env()` and `env_with_dotenv()`
  read `./.env` unless called with `implicit_dotenv=False` or a `dotenv_path`;
  `s3_config_from_env()` also reads the default location from
  `OVPERF_REPORTS_S3_URI`, or `AWS_S3_BUCKET` and `AWS_S3_PREFIX`.

## OV library versions

`--ovlib-versions '{"ovrtx": "0.6.0.1"}'` (or `OVPERF_OVLIB_VERSIONS`) records
exact OV library versions in the report and exports them to the tests as
`OVPERF_<LIBRARY>_REQUIREMENT`, `OVPERF_<LIBRARY>_DISABLE_UPDATE_CHECK=1` and,
for a `{"version": ..., "source": "<index URL>"}` entry,
`OVPERF_<LIBRARY>_INDEX_URL`. Values may be exact versions, PEP 440 specifiers
or wheel/index URLs (HTTPS; plain HTTP only on 127.0.0.1 or [::1]). A conflicting
value already in the environment is an error.

The runner does not choose the native OVPhysX SDK. The choice is made before
the run and passed to the tests with `--ovphysx-sdk-selection JSON` (default
`$OVPERF_OVPHYSX_SDK_SELECTION`): one SDK archive and the exact `ovphysx` and
`ovstage` versions that go with it. If it is malformed or does not match
`--ovlib-versions`, the command stops before any test runs, with exit status 2:

```text
ovperf: error: --ovphysx-sdk-selection: Native selection conflicts with the requested wheel versions
```

## Commands from other packages

Distributions add `ovperf <name>` commands with an entry point in the
`ovperf.commands` group; the entry point is called with the remaining
arguments and returns the exit status:

```toml
[project.entry-points."ovperf.commands"]
hello = "my_package.cli:main"
```

`ovperf --help` lists the installed commands.

## Automatic retrieval transport

Automatic Git metadata lookup recognizes HTTP repository URLs but reports a
nonfatal HTTPS-required error instead of treating them as local paths. Use
HTTPS, SSH, a local checkout, or an explicitly supplied commit (which performs
no network lookup). Git lookups prohibit plaintext protocol rewrites and
redirects and retain TLS certificate verification, including configured CAs.

OV library wheel/index sources require HTTPS. For controlled local staging/test servers,
credential-free HTTP is accepted only on literal `127.0.0.1` and `[::1]`.
`localhost`, other hostnames, alternate IP spellings and HTTP URL credentials
are rejected. These addresses refer to the downloader's own host/network
namespace, not the coordinator or a container host bridge.

This is **initial-input validation**, not a sandbox for uv: inherited uv
configuration, proxies, redirects, index-supplied artifact links and transitive
dependencies are not constrained by this guard. Use trusted, controlled fixtures
for loopback testing; do not treat a loopback input as proof that every download
stays local. Remote HTTP indexes must move to HTTPS.

## Settings

Command-line options win over the settings they mirror.

| Setting | Default | Used for |
| --- | --- | --- |
| `OVPERF_OVLIB_VERSIONS` | none | Default of `--ovlib-versions`. |
| `OVPERF_OVPHYSX_SDK_SELECTION` | none | Default of `--ovphysx-sdk-selection`. |
| `OVPERF_CAPTURE_NSYS` | `nsys` on `PATH` | Nsight Systems executable. |
| `OVPERF_CAPTURE_SUPERLUMINAL` | `SuperluminalCmd.exe` | Superluminal executable (Windows). |
| `OVPERF_CAPTURE_CPU_SAMPLING` | on | CPU and Python sampling in captures. |
| `OVPERF_CAPTURE_CPU_SAMPLING_SUDO` | off | Run `--capture nsys` with CPU sampling under `sudo` (Linux). |
| `OVPERF_CAPTURE_LIGHT` | off | Periodic CUDA buffer flushes for long captures. |
| `OVPERF_NSYS_EXPORT_TIMEOUT_SECONDS` | `1800` | Limit of the export used for capture metrics. |
| `OVPERF_COLLECTOR_RUN_ARTIFACT` | off | Also save the collector's full document per test (large). |
| `OVPERF_ASSET_CACHE_DIR` | per-user cache | Asset cache folder. |
| `OVPERF_S3_DOTENV_FILE` | none | Dotenv file with S3 settings for asset downloads. |
| `OVPERF_DISABLE_DOTENV_CONFIG` | off | Never read dotenv files. |
| `OVPERF_S3_ENDPOINT_URL`, `OVPERF_S3_REGION`, `OVPERF_REPORTS_S3_URI` | none | S3 endpoint, region and default location. |
| `OVPERF_BUILD_VERSION`, `OVPERF_BUILD_COMMIT`, `OVPERF_BUILD_DIRTY` | none | Build identity stamped by a launcher. |
| `BENCH_STATE` | `~/.bench-setup-state.json` | Machine-setup state file to record. |

On/off settings accept `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off`; an
empty or unrecognized value keeps the default.

The runner sets these for the processes it starts, and tests or coordinating
tools may read them: `OVPERF_CAPTURE_ARTIFACT_PATH`,
`OVPERF_CAPTURE_ARTIFACT_NAME`, `OVPERF_CAPTURE_NSYS_SPLIT`,
`OVPERF_CAPTURE_NSYS_SPLIT_DIR`, `OVPERF_CAPTURE_NSYS_SPLIT_PREFIX`,
`OVPERF_CAPTURE_SUPERLUMINAL_ACTIVE`, `OVPERF_CAPTURE_SUPERLUMINAL_DIR`. A
coordinating backend sets `OVPERF_WORKER_RUN_NAME`, `OVPERF_WORKER_HOST`,
`OVPERF_WORKER_TRANSPORT` and `OVPERF_WORKER_JOB_DEADLINE_MONOTONIC`, which add
test events to the output and identify the run.

## Tools on the host

- `nsys` (Nsight Systems) for `--capture nsys` and `nsys-split`; Python stack
  sampling is verified with Nsight Systems 2026.4.1 or later. `sudo` with
  passwordless access for `--capture-gpu-metrics` and
  `OVPERF_CAPTURE_CPU_SAMPLING_SUDO=1`.
- `readelf` (GNU binutils) to prepare OVStage debug symbols during Linux
  `nsys` captures (optional; without it the capture runs and warns).
- `SuperluminalCmd.exe` for `--capture superluminal` (Windows).
- `git` for the measured repository's commit (optional).
- `lscpu` (Linux) and `powercfg` (Windows) for the hardware fingerprint
  (optional; missing tools leave fields empty).

## The shared `ovperf` namespace

`ovperf` is a namespace package shared by the ovperf distributions. An `ovperf`
folder without `__init__.py` on the Python path adds modules to it, and an
`ovperf.py` file or an `ovperf` package with `__init__.py` hides the installed
modules. The `ovperf` command and its capture workers never put the working
folder on the path, but `python -m ovperf` (like any `python -m`) does, and
entries in your own `PYTHONPATH`, including an empty entry, still apply to the
command and its workers.
