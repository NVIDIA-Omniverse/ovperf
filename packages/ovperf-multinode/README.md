# ovperf-multinode

Run a benchmark's processes, containers or Kubernetes Pods across prepared Linux hosts, measure what each one
uses and sends, and line up their timing records (spans) on one clock. The package is generic: a benchmark keeps
its own *recipe* (what to launch, when it is ready, what one measured step is) and imports everything else from here.

## Before installation or external downloads

Read this notice before installing dependencies or setting up workers that retrieve collector build inputs (including the NVML header), tools or workload materials. Bundled YATP code remains covered by its included license and notices.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Licensed under Apache-2.0; see `LICENSE` and `THIRD-PARTY-NOTICES.txt`.
This project is currently not accepting contributions.

## Install

Python 3.10 or later (qualified on 3.10 to 3.13); the hosts it drives run Linux.

```sh
python -m pip install ovperf-multinode
```

It brings `ovperf-remote`, `ovperf-collector` (`>=0.5.0,<0.6`) and a bundled Apache-2.0 copy of YATP under
`ovperf.multinode._vendor.yatp` (no separate YATP install; `ovperf-multinode[yatp]` still works, the extra is empty;
see its [provenance](src/ovperf/multinode/_vendor/yatp/VENDOR.md)).

Each host needs a C compiler: the collector's watcher is built there from the installed `ovperf-collector`'s
sources (or `Measure(collector_source=...)`). The build downloads and SHA-256-checks the pinned NVML header;
for offline hosts set `OVPC_NVML_INCLUDE_DIR` in the host's non-interactive SSH environment. Host prerequisites,
settings and commands: [`docs/reference.md`](docs/reference.md).

## What it does

| Need | Module | Main entry points |
|---|---|---|
| Run one workload over prepared hosts, with owned cleanup | `coordination` | `RunSession`, `Measure`, `Process`, `Docker`, `Deadlines` |
| One benchmark attempt: preflight (hardware, images, GPUs, endpoints), input staging, clock exchange, repetitions | `session` | `MultiNodeAttempt`, `run_repetitions`, `record_timeline`, `register_evidence` |
| Parse a recipe's config strictly | `config` | `parse_nodes` (`local`, `ssh`, or node *i* of a GTL node group), `Role`, `Endpoint`, `ConfigError`, `file_digest` |
| Put each role's image on its host (never pulled during an attempt) | `images` | `Published`, `Publisher`, `role_image`, `prepare` |
| CPU, RAM and GPU per component over the measured window | `telemetry` | `reduce_resources`, `reduce_network`, `clock_samples` |
| Traffic between components (TCP bytes; UDP, unix and shared-memory channels; optional eBPF flows with `sudo`) | `tcp`, `channels` | `observe_tcp`, `record_tcp`, `record_channels` |
| A Kubernetes release's Pods and containers as the components | `kubernetes` | `PodAttempt`, `PodWatch`, `observe_release`, `chart_install`, `container_components` |
| Spans on one clock, one lane per host, component and producer; links, barrier phases and step breakdowns from YATP | `spans` | `record_spans`, `read_capture`, `link_capture`, `named_spans` |

Measurement switches are opt-in (`Measure(node_cpu=True, mig=True, flows=True)`), so existing runs keep their outputs.
A window the samplers do not bracket is refused, never estimated.

## Spans and links

Lanes need only spans. Links come only from keys the components record, never from timing:

1. each process logs YATP spans, a `[yatp-process]` record, and `key.<name>=<value>` on both ends of a call;
2. the sample ships `yatp-capture.json` (`yatp-definition-v1`): the `step` anchor, optional `phases`, `match_rules`,
   an optional `barrier` and `"breakdown": true`. The format is YATP's
   [contract](src/ovperf/multinode/_vendor/yatp/docs/contract.md).

The recipe reads the logs (`read_capture`), links them with each host's measured clock (`link_capture`) and records
the result (`record_spans(..., linked=...)`). The timeline then holds the links, each step's breakdown (waterfall),
barrier phases and YATP's `capture_check`. A component you cannot change (a shipped image) can still be linked through
values its spans already record: `read_capture(logs, declared={source: spans.declared_log(...)})`; such links are
marked as derived. Large runs move spans, series and breakdowns into chunk artifacts (`large_runs=True`).

## Command-line tools

All read a run directory written by `ovperf --report-dir`; none runs recipe code.

```sh
python -m ovperf.multinode.summary summarize <run> [--text]        # why a run is fast or slow (run-summary.json)
python -m ovperf.multinode.summary compare <run-a> <run-b> [--text] # speed verdict, or why there is none
python -m ovperf.multinode.summary step <run> [--step slowest]     # how one step ran, per role and thread
python -m ovperf.multinode.verify <run> [--json]                   # FAIL/WARN/ok per check; exits 1 on a failure
python -m ovperf.multinode.connections <reports-dir>               # add link edges to stored runs (idempotent)
python -m ovperf.multinode.series <run>                            # split long resource series into chunks
```

`verify` fails a run whose test or workload check failed, a component with no CPU/RAM observations or under 95%
collector coverage, a timeline the dashboard would reject, or a failed YATP capture check; it warns on unused GPUs,
a real-time-factor spread above 10% and hosts that share a machine. `summary` and `verify` read what the recipe
declared in its benchmark setup: the topology's metrics, `measurement` (speed metrics and an optional
`cross_check`), `workload` (`scale`, `checks`), `evidence` and `waits`. `relink.main` rebuilds a stored run's span
lanes with improved span logic; a repository calls it from its own entry point with its recipes. These tools only
read and rewrite files inside the run.

## Writing a recipe

A recipe subclasses `MultiNodeAttempt` (or uses `PodAttempt` for a Kubernetes release), lists its roles and
endpoints, and calls `run_repetitions`, which prepares every role's image once, runs the repetitions and records the
benchmark setup even when one fails. The package registers one pytest option for every recipe,
`--multinode-config`; a sample's `conftest.py` is one line:

```python
from ovperf.multinode.pytest_plugin import config_fixture

my_sample_config = config_fixture("my_sample_config", "my_sample.recipe")  # loads the config with the recipe's load_config
```

```sh
ovperf path/to/test_my_sample.py --report-dir ovperf-results/<run> -- --multinode-config /path/to/config.json
```

Without the option the test skips; a config the recipe rejects (`ConfigError`) is a usage error. Common patterns:
keyed spans linked by the application's capture definition; steps taken from the application's own spans with lanes
only; or lanes plus spans the recipe exports itself (`extra`).

In this repository the omni-simulation samples live in `tests/perf/omni_simulation/` (the factory sample and parcel
hub), and the GTL node-group check in `tests/perf/node_group/`.

## Behaviour notes

- **Shutdown (0.1.1):** `RunSession.close()` runs `before_quiesce()`, `collect()`, owned cleanup, transport closure
  and the result save, then re-raises the first *fatal* exception from a hook (`KeyboardInterrupt`, `SystemExit`,
  `GeneratorExit`, ...). An earlier workload failure stays first in the error ledger; an existing `Cancelled` or
  fatal exception keeps priority. So a direct `close()` can raise: callers that caught only `RuntimeFailure` must
  let fatal exceptions through, and subclasses customize shutdown in `before_quiesce()` or `collect()`, not
  `close()`. A repeated `close()` returns the saved result. If the final save fails while a fatal exception has
  priority, do not assume `attempt.json` exists. 0.1.0 artifacts are not replaced.
- **Namespace:** the package shares the `ovperf` namespace; a folder named `ovperf` in your working directory joins it
  when you run `python -m ovperf.multinode...` from there.
