# Changelog

## 0.1.3

- Breaking: the eBPF flow tracer is off by default. `Measure(flows=True)` or
  `observe_tcp(flows=True)` turns it on; it runs the traffic sampler as root
  through passwordless `sudo` and records every flow of the host. Recipes that
  relied on the default tracer must ask for it. Traffic sampling without root
  stays on by default; it runs as the run's user in the host's network
  namespace, so without the tracer the traffic of a container on a Docker
  bridge network or running as root is not measured.
- Breaking: registry credentials (`OVPERF_REGISTRY_USERNAME`,
  `OVPERF_REGISTRY_TOKEN`) are sent only to the hosts listed in the new
  `OVPERF_REGISTRY_AUTH_HOSTS`; other registries are asked anonymously, and a
  set but empty list sends them nowhere. When it is unset, a run whose published
  images all come from one registry sends them there as before, and a run whose
  images come from several registries is refused before any request, with a
  message naming `OVPERF_REGISTRY_AUTH_HOSTS`.
- Breaking: the node supervisor's control socket and the attempt's copy of the
  collector watcher now live beside the attempt folder, so a container's
  workspace mount can no longer reach them. Use
  `ovperf.multinode.coordination.launcher_path(agent.root)` instead of
  `<attempt>/tools/launcher`.
- Breaking: `python -m ovperf.multinode.connections` exits 1 when no stored
  run is below the folder, and 2 for a missing folder or a run it could not
  update. It used to exit 0 for a missing or empty folder and stop with a
  traceback at a run it could not update.
- Breaking: `python -m ovperf.multinode.series` needs a stored run folder, one
  holding `ovperf-report.json`, and exits 2 for any other folder. It used to
  split the timelines below any folder, and exit 0 for a missing one.
- ovperf-multinode depends on `ovperf-collector>=0.5.0,<0.6` directly, so
  installing it brings a collector whose wheel includes the watcher's C
  sources. It used to get the collector only through ovperf-runner, which
  also accepts 0.4 releases without them.
- `Measure()` and `PodAttempt` build the collector watcher from the C sources
  of the installed ovperf-collector, which its wheel includes from 0.5.0
  (`ovperf_collector.native_source_dir()`), so measurement works from wheels;
  an editable install of an older collector is found by its project folder
  (PEP 610 `direct_url.json`). `collector_source` still names another tree.
  Without sources (an older collector installed from its wheel), or with a
  tree missing `c/src`, `c/include` or `third_party`, a measured session fails
  as it starts, before the session contacts a host, saying to upgrade
  ovperf-collector to 0.5.0 or newer or to set `collector_source`.
  `run_repetitions` prepares the roles' images on the hosts before its first
  session, so it still contacts them first. `PodAttempt` records the same
  problem before contacting a host.
- Every Python this package starts on a host or the local machine runs in
  isolated mode (`-I`), ovperf-remote's hardware probe included, so modules in
  the working folder are never imported. The launch helper ovperf-remote
  provides for the node supervisor runs a Python guard of its own; giving it
  `-I` is a separate ovperf-remote change. The launch now starts from `/`, so
  that guard cannot import a module from the caller's working folder or the
  node user's home.
- Samplers never write through a symbolic link planted in the attempt folder.
- Stored-run maintenance (`connections` backfill, `relink`) refuses an
  artifact path that a stored report or timeline names when it leaves the run
  (absolute, `..` or through a symbolic link). `relink` raises before
  rewriting anything. `connections` leaves a setup unchanged, link metrics
  included, when one of its timelines, or a span chunk a timeline names, is
  missing, damaged or outside the run, says so in one line and goes on with
  the other setups and runs. It writes a run's files only once every setup of
  the run is computed, so a run it cannot update is left as it was and named
  in one line. `connections` and `series` refuse, in one line, a run whose
  `ovperf-report.json` is not a regular file inside it (a link, for one)
  before they read or write anything of it. Both replace files atomically
  instead of writing through a link. `relink` reads the timeline it is given
  as it is.
  `summarize` replaces the run's `run-summary.json` atomically and never
  through a link, and a new one gets the mode the umask allows; an `--output`
  the user names is written as given (through a link, or to a device such as
  `/dev/null`).
- A measured Docker component whose name leaves no room for its watcher's name
  (more than 42 characters) is refused before its container starts.
- Timelines record the setup's `diagnostic` flag, so `verify` accepts
  diagnostic setups. `MultiNodeAttempt` declares the `topology()` and
  `run_workload()` hooks `run_repetitions` calls.
- Preflight names a missing `/etc/machine-id` or boot id in one line.
- `summary` and `verify`, like `connections` and `series`, print one line and
  exit non-zero for a missing run, a folder without a run report or an
  unwritable output; `connections` and `series` have `--help`. `summarize` no
  longer crashes on a run with an untraced repetition.
- `stale_releases_script` quotes its pattern and label for the shell.
  `install_script(debug=False)` leaves chart values out of the release log.
- When `OVPERF_GTL_DOCKER_AUTH_CREDENTIAL_ID` is set but the helper it needs
  is not installed, image preparation stops with a one-line error saying so.
- The bundled YATP's `NOTICE`, `VENDOR.json` and `VENDOR.md` no longer name
  its private source repositories. The YATP code is unchanged.
- The reference (`docs/reference.md`) lists host prerequisites, settings with
  their defaults, commands and platforms.
