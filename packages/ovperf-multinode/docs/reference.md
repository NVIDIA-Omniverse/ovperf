# ovperf-multinode reference

This file holds the detail that the package page (`README.pypi.md`) leaves out: what the package installs, what it provides, what each host needs, every setting and every command.

- [Installation details](#installation-details)
- [What it provides](#what-it-provides)
- [Host prerequisites](#host-prerequisites)
- [Settings](#settings)
- [Commands](#commands)

The [repository page](../README.md) describes the building blocks, span links, run summary and recipes in depth, and the [changelog](../CHANGELOG.md) lists the changes.

Coordinate benchmark processes across prepared Linux hosts, collect performance
telemetry, and align timing and span records. Applications supply their own
workload recipes and choose the hosts, inputs, and output directories.

## Installation details

Python 3.10 or later is required (qualified on 3.10 to 3.13); collecting a
session's evidence needs 3.10.12+, 3.11.4+ or 3.12+ (for
`tarfile.data_filter`). Installing compiles nothing. The package
installs `ovperf-collector` 0.5 and `ovperf-remote`, and through it
`ovperf-runner` and `ovperf-profile-generator`. It installs wherever
`ovperf-collector` 0.5 publishes wheels: Linux x86_64 and aarch64 with glibc
2.35 or later, Windows x64, and macOS 15 or later on Apple silicon. Sessions
are qualified with a Linux controller and Linux hosts.

YATP span parsing and linking are bundled under `ovperf.multinode._vendor.yatp`;
no separate package or private index is required. The `yatp` extra remains
accepted for compatibility and adds no dependencies.

The package shares the `ovperf` namespace with the other ovperf packages: a
folder named `ovperf` in the working folder joins that namespace when you run
`python -m ovperf.multinode...` from there.

## What it provides

- `ovperf.multinode.coordination`: a `RunSession` over `Host`s reached locally
  or over SSH. A run-owned supervisor on each host starts `Process` and `Docker`
  components, holds leases, and stops and removes what the run started, even if
  the controller disappears. `Measure` adds per-component CPU, memory and GPU
  observation from the host.
- `ovperf.multinode.session`: `MultiNodeAttempt` and `run_repetitions`, which
  recipes build on (preflight, input staging, clock exchange, image
  preparation, evidence and timelines). A recipe defines `topology()` and
  `run_workload()`.
- `ovperf.multinode.config`: strict parsing of host and role configuration.
- `ovperf.multinode.images`: resolving image tags to digests with the registry
  API and making each image present on its hosts.
- `ovperf.multinode.kubernetes`: observing a Kubernetes release's Pods as the
  measured components.
- `ovperf.multinode.telemetry`, `spans`, `tcp` and `channels`: reducing what
  was measured over the measured window, span lanes and the traffic between
  components.
- `ovperf.multinode.summary`, `verify`, `connections`, `series` and `relink`:
  reading, checking and updating stored runs.
- A pytest plugin: the `--multinode-config` option and
  `ovperf.multinode.pytest_plugin.config_fixture`.

## Host prerequisites

Each feature needs only its own:

- Every host: Linux, Python 3.10 or later as `python3` (the supervisor uses
  only the standard library), a POSIX shell with `cat`, `cp`, `mkdir` and
  `setsid`, and a readable `/etc/machine-id` and boot id.
- Hosts reached over SSH: the controller's `ssh` and `scp` clients with
  key-based, non-interactive login.
- `Docker` components: Docker on the host; roles with GPUs also need
  `nvidia-smi` and the NVIDIA container runtime.
- `Measure`: the session compiles a small watcher on each host, so each host
  needs a C compiler (`cc`, gcc or clang) with the C library headers (for
  example `build-essential` on Ubuntu, or `gcc` and `glibc-devel` on RHEL)
  and `python3` 3.10.12+, 3.11.4+ or 3.12+. The watcher's C sources come
  from ovperf-collector, which this package installs (0.5.0 or newer, whose
  wheel includes them);
  `Measure(collector_source=...)` names another collector source tree (its
  `c/src`, `c/include` and `third_party` folders) instead. If an older
  collector is installed anyway (for example with `--no-deps`) and no
  `collector_source` is set, a measured session fails as it starts,
  before the session contacts a host (`run_repetitions` has already prepared
  the roles' images on the hosts by then). Each build on a host
  downloads the pinned NVML header from developer.download.nvidia.com unless
  `OVPC_NVML_INCLUDE_DIR` names a local copy in the host's non-interactive
  environment. The header is not kept; a build is reused while the collector
  sources and the host's work root stay the same.
- `Measure(flows=True)` (off by default): passwordless `sudo` on the host. The
  traffic sampler then runs as root with two eBPF programs attached at the
  host's cgroup v2 root and records every flow of the host, other users' and
  containers' included, in the run's evidence. Without it the sampler runs as
  the run's user in the host's network namespace, so the traffic of a container
  on a Docker bridge network (a namespace of its own) or running as root is not
  measured.
- Kubernetes observation: `kubectl` and `helm` on the controller, a Docker
  daemon the run's user can reach on each host (the attempt's preflight runs
  `docker info` there, although a `PodAttempt` starts no containers), and
  passwordless `sudo` on each host for `observe_tcp(namespaces=True)`.

Each host keeps every attempt's folder (logs, evidence archive, the staged
supervisor) under its work root: `/tmp/ovperf-{uid}` for a `Host` and
`/tmp/ovperf-node-{uid}` for a configured node unless `work_root` names another
private folder, with leases in `/tmp/ovperf-leases-{uid}`. Nothing removes
them after a run.

## Settings

Arguments given in code win over these environment variables.

| Setting | Default | Effect |
| --- | --- | --- |
| `OVPERF_REGISTRY_USERNAME`, `OVPERF_REGISTRY_TOKEN` | unset: anonymous | Credentials for resolving published image tags through the registry API. |
| `OVPERF_REGISTRY_AUTH_HOSTS` | unset: the run's one registry; with credentials set, a run whose published images come from several registries is refused | Comma-separated registry hosts (`host` or `host:port`) the credentials belong to; other registries are asked anonymously. Set but empty: no registry gets them. |
| `OVPERF_REGISTRY_AUTH_ORIGINS` | unset: only the registry's own origin | Comma-separated HTTPS origins of token services trusted for bearer tokens. |
| `OVPERF_SPAN_LIMIT` | 2000000 | Spans each repetition keeps. |
| `OVPERF_SPAN_WINDOW` | unset: the whole measured window | Which spans to keep: `A:B` seconds from the window's start, or `middle:S`. |
| `OVPERF_GTL_NODES_FILE` | unset | The node-group file that `{"transport": "ssh", "allocated": i}` nodes are read from. |
| `OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID`, `OVPERF_GTL_DOCKER_AUTH_DEADLINE` | unset | Authenticated image pulls through a lab scheduler's helper; not for general use. If the credential ID is set but that helper is not installed, image preparation stops with an error saying so. |
| `OVPC_NVML_INCLUDE_DIR` (on a host) | unset: download the pinned header | A local NVML header folder for watcher builds. |
| `TMPDIR`, `XDG_RUNTIME_DIR` | the system's | SSH connection sockets go in the first of `TMPDIR`, `XDG_RUNTIME_DIR` and `~/.ovs` short enough for a socket path. |
| `SUDO_UID`, `SUDO_GID` (set by `sudo` on a host) | unset | A sampler running as root gives the files it writes back to that user. |

## Commands

```sh
python -m ovperf.multinode.summary summarize RUN [--output PATH] [--text] [--all-operations]
python -m ovperf.multinode.summary compare RUN_OR_SUMMARY RUN_OR_SUMMARY [--text]
python -m ovperf.multinode.summary step RUN [--step median|slowest|REP:INDEX] [--lanes ROLE ...] [--min-ms MS] [--json]
python -m ovperf.multinode.verify RUN [--json]
python -m ovperf.multinode.connections REPORTS_DIR
python -m ovperf.multinode.series RUN
```

`summarize` writes `RUN/run-summary.json` unless `--output` names another
file. `verify` exits 1 when a check fails. `connections` and `series` update
stored runs in place and never write outside them.
