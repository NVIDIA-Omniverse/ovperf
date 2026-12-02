# ovperf-profile-generator reference

Every command, option, setting and detail of `ovperf-profile-generator` that
the package page ([README.pypi.md](../README.pypi.md)) leaves out.

- [What the package includes](#what-the-package-includes)
- [Install](#install): Python versions, platforms, the tools to install
  separately and the `fast-json` extra
- [Generate a profile](#generate-a-profile): the `ovperf-profile-generator`
  command, its output folder, limits and exit statuses, and the Python function
- [Settings](#settings): the environment variables the generator reads
- [Resolve library symbols](#resolve-library-symbols): the
  `ovperf-profile-symbols` command and where debug files come from
- [Host the viewer](#host-the-viewer): the `ovperf-profile-ui` command and
  what a host application provides
- [Data and network access](#data-and-network-access)
- [Python namespace](#python-namespace)

The notice to read before installation or external downloads is at the top of
the package page. [CHANGELOG.md](../CHANGELOG.md) lists the changes in each
release.

## What the package includes

Convert a retained NVIDIA Nsight Systems capture into an interactive profile
viewer bundle on your own workstation or server. The package includes the
generator (`ovperf-profile-generator`), an optional symbol-resolution command
(`ovperf-profile-symbols`), the static viewer, and a command that exports the
viewer for a hosting application (`ovperf-profile-ui`).

## Install

```sh
python -m pip install ovperf-profile-generator
```

Python 3.10 or later is required; the package is qualified on Linux x86_64
with Python 3.10 to 3.13. The package itself compiles nothing, at install or
when it runs. It depends on psutil, which has wheels for Linux (glibc, x86_64
and aarch64), macOS and Windows; elsewhere, for example on Alpine (musl), pip
builds psutil from source, which needs a C compiler and the Python development
headers. Your Python's
`sqlite3` module must include the SQLite R*Tree extension, as most builds do;
`python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL
TABLE t USING rtree_i32(id, lo, hi)')"` succeeds when it does.

Install these separately:

- the Nsight Systems CLI (`nsys`) to export captures, unless you pass an
  existing export with `--sqlite-export` and `--sqlite-export-provenance`;
- for `ovperf-profile-symbols` only (Linux captures): `nsys`, the Nsight
  Systems host `ResolveSymbols` tool, `readelf` from GNU binutils and the
  exact runtime libraries of the capture.

The optional `fast-json` extra installs msgspec. It is used only when
`OVPERF_PROFILE_FAST_JSON=1` is set:

```sh
python -m pip install 'ovperf-profile-generator[fast-json]'
OVPERF_PROFILE_FAST_JSON=1 ovperf-profile-generator capture.nsys-rep --nsys /path/to/nsys
```

## Generate a profile

```sh
ovperf-profile-generator capture.nsys-rep --nsys /path/to/nsys
```

This writes a version 3 bundle to `capture.nsys-rep.hot-path/`; open its
`index.html` in a browser. `ovperf-profile-generator --help` describes every
option. Without `--nsys`, `nsys` is taken from `PATH`.
`python -m ovperf.profile_generator` and `python -m ovperf.hot_path` run the
same command with the same options.

- `--output DIRECTORY` names the bundle folder itself. It must be new, empty or
  an earlier bundle, which is replaced only after the new bundle is complete.
  An earlier bundle's folder holds only bundle files, only data scripts in
  `windows/` and `pages/`, no links, and the bundle's manifest or viewer; any
  other existing folder is refused before work starts and keeps its files.
- A completed bundle for the same capture and options is reused instead of
  being generated again.
- Generation runs on this host within limits you can change: 3,600 seconds
  (`--max-seconds`), 16 GiB of resident memory for the export and generation
  processes (`--max-memory-bytes`), 4 GiB of output (`--max-output-bytes`) and
  64 GiB of temporary disk (`--max-temp-bytes`). Temporary files live beside
  the output and are removed afterwards. Counting of SQLite's deleted-but-open
  temporary files against the disk limit works on Linux only.
- Progress is recorded in `.profile-progress/` beside the output folder. The
  capture itself is only read; with the default output, the bundle and its
  progress are written beside it, so convert a capture in a read-only folder
  with `--output` in a writable folder.
- `--bundle-version 2` writes the legacy format (at most 250,000 samples and
  2,000 windows unless overridden).
- Invalid arguments print the usage and exit with status 2 before any work
  starts: unknown options, a missing capture argument, `--start-ns` not less
  than `--end-ns`, `--boundary-domain` without `--boundary-range` or together
  with `--start-ns`/`--end-ns`, `--sqlite-export` without
  `--sqlite-export-provenance` or the reverse,
  `--window-retention median-neighbors-v1` with `--bundle-version 2`, and zero
  or negative counts or limits. Failures after that, such as a capture file
  that does not exist, a refused output folder, a failing `nsys` or an
  exceeded limit, print one `ovperf-profile-generator: error: ...` line and
  exit with status 1.

From Python, `ovperf.profile_generator.generate_bundle(report, output=None,
**options)` does the same and returns the bundle path. Its keyword options
match the command options (`nsys`, `process`, `start_ns`, `end_ns`,
`max_events`, `max_samples`, `max_windows`, `bundle_version`,
`boundary_domain`, `boundary_range`, `window_retention`, `sqlite_export`,
`sqlite_export_provenance`, `source_attribution`, `max_seconds`,
`max_memory_bytes`, `max_output_bytes`, `max_temp_bytes`), and errors are
raised as exceptions. Its memory check also counts the calling process's own
peak memory, so call it from a fresh process or raise `max_memory_bytes`.

The commands run no AI analysis, and their bundles name no AI model or
service. A Python caller can record its own analysis settings with
`generate_bundle(..., ai_policy={...})`, a small flat dictionary that is
stored as given.

A bundle is a folder of static files. Its data files are JavaScript that the
viewer loads, so open or host only bundles from sources you trust, and serve
hosted bundles from an origin that holds no other logins.

## Settings

The generator reads these environment variables when generation starts. There
is no configuration file and no `.env` loading. Command options and these
settings never overlap, so neither takes precedence over the other.

| Setting | Default | Effect |
| --- | --- | --- |
| `OVPERF_PROFILE_FAST_JSON` | off | `1` uses msgspec from the `fast-json` extra for JSON decoding and encoding; output bytes are unchanged. |
| `OVPERF_PROFILE_GENERATOR_WORKERS` | `1` | `2` to `8` encode version 3 pages in that many worker processes; output bytes are unchanged. |
| `OVPERF_PROFILE_PAGE_EXECUTOR` | `process` | `thread` runs the page encoders in threads instead. |
| `OVPERF_PROFILE_VALIDATION_WORKERS` | `1` | `2` to `8` parallelize the final validation of version 3 bundles. |
| `OVPERF_PROFILE_SQLITE_CACHE_MIB` | 16 working, 2 CPU and 8 GPU export reads | `1` to `1024` sets the private SQLite cache per connection, in MiB. |
| `OVPERF_PROFILE_SCRATCH_JOURNAL` | `delete` | `off` skips the rollback journal of the disposable working database. |
| `OVPERF_PROFILE_VIEWER_CACHE_MIB` | `256` | `64`, `128`, `256`, `512` or `1024`: the viewer's decoded-page budget recorded in the bundle. A completed bundle is reused as is, so write to a new output to change it. |
| `OVPERF_PROFILE_NATIVE_FRAME_CACHE` | `1` | `0` disables a cache of formatted native frames, for comparison. |

Experimental switches, off by default and meant for comparing output against
the default path: `OVPERF_PROFILE_BULK_SUMMARY`, `OVPERF_PROFILE_COLUMN_BATCHES`,
`OVPERF_PROFILE_NATIVE_BATCHES`, `OVPERF_PROFILE_GPU_HOST_BATCHES`,
`OVPERF_PROFILE_COMPACT_EVENTS`, `OVPERF_PROFILE_COMPACT_CATALOG`,
`OVPERF_PROFILE_RELEASE_SCRATCH_INDEXES` and
`OVPERF_PROFILE_PROJECT_SUPPORT_VALIDATION` (each enabled by `1`).

Version 2 bundles include collector metrics only when
`OVPERF_HOT_PATH_COLLECTOR_READERS` acknowledges the hosted readers of a
service deployment; version 3 bundles always include them. The settings
`OVPERF_HOT_PATH_V3_READERS`, `OVPERF_PROFILE_CONTEXT_READERS`,
`OVPERF_PROFILE_REPRESENTATION_READERS` and `OVPERF_PROFILE_DEADLINE_EPOCH`
are for hosting services and callers that add an AI analysis; the commands
of this package never read them.

## Resolve library symbols

`ovperf-profile-symbols` resolves sampled frames of the shared libraries you
name in a capture, using Nsight Systems' `ResolveSymbols`, and writes a new
report; the original is never modified:

```sh
ovperf-profile-symbols capture.nsys-rep \
  --runtime /path/to/libexample.so \
  --resolver /path/to/nsight-systems/host-linux-x64/ResolveSymbols \
  --nsys /path/to/nsys \
  --output capture.resolved.nsys-rep
```

Repeat `--runtime` for each library; each must be the exact build the capture
used. The command checks that `nsys`, `ResolveSymbols` and `readelf` exist
before it starts, prints its result as one JSON object on stdout and progress
as JSON lines on stderr, and exits with status 1 when no symbols could be
resolved. `--timeout` (default 600 seconds) limits the `nsys` and
`ResolveSymbols` runs and the symbol downloads, and each `readelf` call has
its own 10-second limit; reading the exports, hashing and writing the
resolved report are not timed, so the command can take somewhat longer.

Debug files come, in this order, from:

1. the folders named by a `DbgFileSearchPath` in `NSYS_CONFIG_DIRECTIVES`; when
   set, the cache and downloads are not used;
2. the cache in `$XDG_CACHE_HOME/ovperf/ovstage-symbols` (default
   `~/.cache/ovperf/ovstage-symbols`), which is never cleaned automatically;
   delete it to reclaim space;
3. a download from `OVPERF_SYMBOL_SERVER_URL`, when set to an HTTPS base URL
   without credentials, a query or a fragment. The store must serve
   `<module>/<Breakpad-id>/<module>.debug`; redirects are followed only to
   HTTPS, each file may be at most 4 GiB, and a stalled transfer fails after
   10 seconds. Every file is checked against the library's full GNU build ID.

`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and `SSL_CERT_DIR` add trusted
certificates for downloads; without them, the system bundle
`/etc/ssl/certs/ca-certificates.crt` is used when present.

## Host the viewer

Every bundle already contains its own `index.html`. For a web application
that serves many bundles with one shared viewer, `ovperf-profile-ui export
DIRECTORY` writes the viewer release (`active.json` and
`releases/<build-id>/`) and `ovperf-profile-ui validate DIRECTORY` checks it.
The export is not a page you can serve as is. The host application:

- serves the files of `releases/<build-id>/` at
  `/static/profile-ui/<build-id>/`;
- serves, as the page of each bundle folder, the shell returned by
  `ovperf.profile_ui.load_releases(DIRECTORY).render_shell(fallback_href)`, so
  the bundle's `manifest.js` and data files load relative to that page;
  `fallback_href` is the link to the bundle's own `index.html` and must be a
  relative or `http(s)` URL;
- grants the web server read access: exported files are owner-readable only.

`ovperf.profile_ui.deployed_releases()` loads the release from
`OVPERF_PROFILE_UI_DIR` (default `/opt/ovperf/profile-ui` when that folder
exists, otherwise the installed release), pinned to `OVPERF_PROFILE_UI_BUILD`
when set. Shells rendered by `render_shell` show the revision from
`OVPERF_SERVICE_REVISION`, else `OVPERF_BUILD_COMMIT`, else `unknown`.

## Data and network access

Generation reads local files, writes the bundle and its progress record, and
makes no network requests. Captures and bundles can contain process names,
paths, NVTX labels and other workload data; you control where those files
are stored and who can access them. The only network access is the optional
symbol download described above, which sends the library file name and build
ID to the configured server and never uploads the capture.

## Python namespace

This package installs its modules into the shared `ovperf` Python namespace,
which other ovperf packages also use. An `ovperf/` folder without
`__init__.py` on the Python path adds modules to that namespace, and an
`ovperf.py` file or `ovperf/__init__.py` there hides the installed modules.
The generator's worker process never imports from the working folder.
