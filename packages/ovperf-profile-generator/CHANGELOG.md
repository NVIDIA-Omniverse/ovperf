# Changelog

## 0.1.10

- Breaking: `ovperf-profile-generator` and `generate_bundle()` no longer
  replace an existing output folder unless it is empty or holds an earlier
  profile bundle: only bundle files, only data scripts in `windows/` and
  `pages/`, no links, and the bundle's manifest or viewer. They stop before
  exporting the capture and keep any other folder's files; choose a new or
  empty folder, or the folder of an earlier bundle. Previously the folder's
  files were deleted when the new bundle was published.
- The documented command `ovperf-profile-generator capture.nsys-rep --nsys
  /path/to/nsys` and `generate_bundle()` now write a version 3 bundle without
  any `OVPERF_*` setting, also with `--window-retention median-neighbors-v1`.
  Previously the command stopped with a usage error that asked for a
  hosted-reader setting. A generated bundle carries the viewer of the same
  release, which reads everything the generator writes.
- Breaking: `ovperf-profile-generator` reports failures after its arguments
  were accepted (a capture file or `nsys` that does not exist, an unwritable or
  refused output, an exceeded limit) as one `error:` line with exit status 1,
  without the usage text or a traceback. Before, they exited with status 2 and
  the usage text, or with a traceback for an unwritable output, so scripts
  that check for status 2 need updating. Invalid arguments still exit with
  status 2 before any work starts, including option values the generator
  cannot run: `--start-ns` not less than `--end-ns`, `--boundary-domain`
  without `--boundary-range` or together with `--start-ns`/`--end-ns`,
  `--sqlite-export` without `--sqlite-export-provenance` or the reverse,
  `--window-retention median-neighbors-v1` with `--bundle-version 2`, and zero
  or negative counts or limits.
  `ovperf-profile-ui export` and `validate` report failures in one line with
  status 1 too. The analyzer command (`ovperf analyze`), which shares this
  command line, keeps its earlier error reporting: the failures it reported
  as usage errors with status 2 still are.
- Breaking: `python -m ovperf.hot_path` is now the same local command as
  `ovperf-profile-generator`: one capture, on this machine, no AI analysis.
  It rejects `--report-dir`, `--skip`, `--retry-ai` and `--max-workers`
  (exit status 2). In `ovperf.hot_path`, `generate_hot_path_bundle()` and
  `main()` no longer take `execution`, and `generate_report_directory()` is
  removed.
- Breaking: bundles no longer name an AI model or service. They record an
  analysis policy (`ai_policy`) only when a Python caller passes
  `ai_policy=`. A bundle that an earlier release wrote with a policy is
  generated again once instead of being reused.
- Breaking: `analysis_policy()`, `validate_policy()`, `DEFAULT_MODEL`,
  `SUPPORTED_MODELS` and `UnsupportedModelError` are removed from
  `ovperf.profile_ai_contract`. `profile_common.analysis_request()` has no
  default policy, `policy_matches()` requires one, and a caller that passes
  `analyzer=` must also pass `ai_policy=`.
- The reference (`docs/reference.md`) documents every setting the package reads with its default,
  the host tools each command needs, the output folder rules, the symbol cache
  and download limits, what a host must provide to serve the exported viewer,
  and the shared `ovperf` namespace.
- Every option the three commands list in `--help` has help text, with its
  unit and default where it has them.
- Web addresses in capture diagnostics written to bundles lose their user
  name, password, query and fragment, which can hold secrets. A completed
  bundle whose diagnostics an earlier release wrote without this redaction is
  generated again instead of being reused.
- The viewer's missing-manifest message names all three bundle formats, and its
  capability error lists only the capabilities this viewer lacks.
- On Linux and macOS, the bundle lock folder in the system temporary folder
  must belong to the user and be writable only by them, and lock files are
  never opened through a symbolic link. Recovery of interrupted outputs
  treats output names such as `run[1].hot-path` literally. A capture given as
  a symbolic link is reported as such instead of "report not found".
- `--process` and `process=` prefer an exact global PID, PID or executable
  name over partial name matches. `--process 7` selects the process whose PID
  is 7 even when another process name contains `7`, and `--process python`
  selects `/usr/bin/python` when `/usr/bin/python3.12` also ran; both were
  refused as ambiguous before.
- The package's tests run from the package alone: tests that compare with other
  ovperf packages are skipped when those packages are not installed.
- The `nsys export` step of `ovperf-profile-generator` and `generate_bundle()`
  may use the whole `--max-seconds` limit; it was capped at 15 minutes.
  Callers that supply an analyzer, such as `ovperf analyze`, keep the cap.
- `ProfileUIRelease.render_shell()` accepts only relative or `http(s)` URLs for
  the bundled-viewer and run links and refuses other schemes such as
  `javascript:`.
- `ovperf-profile-symbols` checks that `nsys`, `ResolveSymbols` and `readelf`
  are available before it exports anything, reports a failing `nsys` or
  `ResolveSymbols` run with its exit status or timeout and the end of its
  output, and publishes the resolved report on file systems without hard
  links: it copies the report into a temporary file beside the output whose
  name starts with a dot, with no wider permissions than the resolved report,
  and the output name appears only once the copy is complete. Symbol
  downloads through the package's own transport follow redirects only to
  HTTPS (an opener passed to `prepare_symbol_directory()` keeps its own
  policy), and `readelf` output is read in the C locale. Downloads follow a
  deadline derived from `--timeout` instead of a fixed 60 seconds; the
  deadline is checked before each read, and a connection, a redirect or a
  read can still take up to 10 seconds each, so a download can end after the
  deadline.
- Local generation writes its progress status to `.profile-progress/` beside
  the output folder instead of beside the capture, one record per output
  folder, so a capture in a read-only folder can be converted into a writable
  `--output`.
- The generation and validation worker process starts in Python's isolated
  mode and imports only from the caller's own import roots. A `psutil.py`,
  `json.py` or `ovperf/` folder in the working folder, or a `PYTHONPATH`
  naming it, can no longer run code inside the worker.
