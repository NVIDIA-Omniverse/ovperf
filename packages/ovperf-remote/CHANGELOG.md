# Changelog

## 0.1.3

- Breaking: a failed GPU check no longer reboots an SSH worker. Pass
  `--gpu-preflight-reboot` or set `OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT=1` to
  reboot disposable machines. An executor plugin still reboots by default if
  its class sets `gpu_preflight_reboot_default = True`
  (`--no-gpu-preflight-reboot` or `OVPERF_REMOTE_GPU_PREFLIGHT_REBOOT=0` turns
  it off). An SSH failure never reboots. Without a reboot the job fails at
  once with the check's reason.
- Breaking: login and `.env` files are no longer found and uploaded
  automatically. Name them with `--remote-*-file` or `OVPERF_REMOTE_*_FILES`,
  or set one of those settings to `auto` to use the default places again
  (`./.env` only for runs with SSH hosts, whatever the executor; otherwise
  `auto` sends no `.env` and prints a warning). Discovery no longer reads `.env` files from sibling
  folders.
- Breaking: `.env` values reach workers as text. `$VAR`, `$(...)` and
  backquotes inside a value are no longer expanded or run on Linux workers;
  a quoted value may span lines (a certificate, for example), and, as in
  sh, only a `#` after unquoted whitespace starts a comment (`abc#def`, a URL
  fragment, `#abc` and `x\ #y` keep their `#`). Windows workers, which read
  the file with `uv run --env-file`, used to receive an empty value for
  `KEY=#abc` and now receive `#abc`.
- Breaking: plain SSH benchmarks no longer install Node.js and the agent
  command-line tools; jobs of the agentic suites still do.
- Breaking: when an SSH run ends, only folders the run created are removed:
  each job's scratch and private folder, plus the workspace and report
  folder of each job that passed. Other `/tmp` entries of the SSH user are
  left alone unless `OVPERF_REMOTE_TMP_CLEANUP_PREFIXES` names prefixes.
- Breaking: a `--remote-workdir` that holds files ovperf did not create stops
  the job before anything is deleted; empty it or name a new folder once.
- Breaking: SSH runs need a `pyproject.toml` in the current folder and stop
  before contacting any host without one (`run_remote_perf_tests` raises
  `ValueError`). Copies of folders that are not git
  checkouts leave out key and credential files (`id_rsa*`, `*.pem`, `*.key`,
  `.ssh/`, `.aws/`, `.netrc` and similar), and no copy includes the identity
  file named in the SSH command or options.
- Breaking: with `--capture`, the ssh executor runs every test on the SSH
  workers and skips the local worker, which cannot capture; without SSH
  workers, capture jobs fail before running instead of passing without a
  capture.
- Breaking: installed executor plugins load only when selected, so
  `ovperf.executors.ensure_executors_loaded()` no longer imports them; use
  `get_executor(name)` or `load_entry_point_executors()`. A plugin is
  selected by its entry-point name, which must equal the executor's `name`
  (a plugin whose names differ fails to load with an error naming both).
- Breaking: each job runs exactly its own test. A worker that finds other
  tests than the controlling machine fails the job before anything runs.
- Breaking: a test collected twice, or `-p no:ovperf_remote_assignment` among
  the pytest options, stops the run before any test runs.
- Breaking: an executor plugin that starts pytest itself must run
  `job.assigned_nodeids`; `job.pytest_args` no longer pick the job's tests.
- Breaking: named login files go to a private folder of the run, deleted when
  the run ends. They no longer replace the worker account's own login files.
- Breaking: login files and uploaded `.env` files are deleted from the
  workers even with `OVPERF_REMOTE_TMP_CLEANUP=0`.
- Breaking: `ovperf-remote` no longer logs `uv` in to a package index; log in
  on the workers yourself. `ovperf.remote.UV_AUTH_LOGIN_URL` is removed.
- Breaking: `ovperf.repro`, `ovperf._docker_auth`, `ovperf._docker_auth_target`
  and `ovperf._gtl_credentials` moved out of this package.
- The default worker command adds `--group perf` and `--group agentic` only
  when the copied project defines those groups, so the default works for any
  uv project.
- New `ovperf-remote` command; every option has help text; `--ssh-host`
  names workers on the command line.
- Reports left in a reused report folder are never read as a new run's
  results.
- Worker helper programs, and the hardware probe also when a caller supplies
  the command runner, run with isolated Python and no longer import modules
  from the folder they run in.
- Unwritable report or history folders, and a `--report-file` that cannot
  be written (checked before any test runs), end with one line instead of a
  traceback; quick SSH probes use the collect timeout; output that is not
  UTF-8 no longer stalls a job.
- `--help` works even when a setting or `./.env` holds a bad value, is not
  UTF-8 text or names a broken executor; other commands stop with one error
  line for a `.env` that is not UTF-8. Logged command lines show a
  placeholder instead of the folder-check program, and probe output stays
  off the console.
- A job whose executor raises reports a failed result instead of hanging the
  run; workers with an unsupported transport are refused.
- `pytest` is declared as a direct dependency.
