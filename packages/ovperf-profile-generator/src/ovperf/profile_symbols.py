# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve retained Linux OV-library samples before exporting a viewer bundle.

The vendor resolver owns symbolization. OVPerf downloads exact-build symbols,
validates the native evidence, and publishes a new report without changing input.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
import uuid

from .ovstage_symbols import SymbolPreparationError, prepare_symbol_directory


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_rows(connection, query, parameters=()):
    digest = hashlib.sha256()
    for row in connection.execute(query, parameters):
        digest.update(json.dumps(row, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _sampled_module_scope(db, global_pid, modules, progress):
    # Use the exported module association, never infer a module from an IP.
    module_filter = " OR ".join("(m.value=? OR substr(m.value,-?)=?)" for _ in modules)
    names = tuple(value for name in modules for value in (name, len(name) + 1, "/" + name))
    # Match names once in StringIds, not once per frame per requested library.
    module_ids = tuple(r[0] for r in db.execute(
        f"SELECT m.id FROM StringIds m WHERE {module_filter}", names))
    if not module_ids:
        raise SymbolPreparationError("selected process has no sampled frames for the requested libraries")
    module_filter = "c.module IN (" + ",".join("?" for _ in module_ids) + ")"
    names = module_ids
    if progress:
        progress("selected_frames")
    pids = [r[0] for r in db.execute(
        "SELECT DISTINCT (e.globalTid >> 24) << 24 FROM SAMPLING_CALLCHAINS c "
        "JOIN COMPOSITE_EVENTS e ON e.id=c.id JOIN StringIds m ON m.id=c.module "
        f"WHERE {module_filter}", names)]
    if global_pid is None:
        if len(pids) != 1:
            raise SymbolPreparationError("select --process: expected one sampled OV-library process")
        global_pid = pids[0]
    if global_pid not in pids:
        raise SymbolPreparationError("selected process has no sampled frames for the requested libraries")
    parameters = (global_pid,)
    recorded_modules = [r[0] for r in db.execute(
        "SELECT DISTINCT m.value FROM SAMPLING_CALLCHAINS c "
        "JOIN COMPOSITE_EVENTS e ON e.id=c.id JOIN StringIds m ON m.id=c.module "
        "WHERE ((e.globalTid >> 24) << 24)=? "
        f"AND ({module_filter})", (*parameters, *names))]
    if len({Path(p).name for p in recorded_modules}) != len(recorded_modules):
        raise SymbolPreparationError("selected process has ambiguous library modules")
    module_names = {module: Path(module).name for module in recorded_modules}
    return global_pid, module_filter, names, recorded_modules, module_names


def _sample_frame_chains(db, samples, encode):
    chains = {}
    current = None
    chain = hashlib.sha256()
    frame_count = 0
    for sample, depth, ip, module in db.execute(
        "SELECT c.id,c.stackDepth,c.originalIP,m.value FROM SAMPLING_CALLCHAINS c "
        "LEFT JOIN StringIds m ON m.id=c.module "
        "ORDER BY c.id,c.stackDepth,c.originalIP,m.value"):
        if sample not in samples:
            raise SymbolPreparationError("sampled frame has no composite event")
        if sample != current:
            if current is not None:
                chains[current] = chain.hexdigest()
            current, chain = sample, hashlib.sha256()
        chain.update(encode((depth, ip, module)))
        chain.update(b"\n")
        frame_count += 1
    if current is not None:
        chains[current] = chain.hexdigest()
    return chains, frame_count


def _sample_fingerprints(db, progress):
    # Export-local composite IDs can be reassigned when the native report is
    # rewritten. Identify samples by their complete non-symbol content,
    # including their whole callchain, and preserve duplicate occurrences.
    if progress:
        progress("sample_fingerprint")
    columns = [r[1] for r in db.execute("PRAGMA table_info(COMPOSITE_EVENTS)") if r[1] != "id"]
    sample_columns = ",".join('"' + name.replace('"', '""') + '"' for name in columns)
    samples = {row[0]: tuple(row[1:]) for row in db.execute(
        f"SELECT id,{sample_columns} FROM COMPOSITE_EVENTS ORDER BY id")}
    def encode(value):
        return json.dumps(value, separators=(",", ":")).encode()
    def digest_values(values):
        digest = hashlib.sha256()
        for value in sorted(values):
            digest.update(value)
            digest.update(b"\n")
        return digest.hexdigest()
    sample_digest = digest_values(encode(row) for row in samples.values())
    sample_id_digest = _digest_rows(db,
        f"SELECT id,{sample_columns} FROM COMPOSITE_EVENTS ORDER BY id")
    sample_fields = {name: digest_values(encode(row[i]) for row in samples.values())
                     for i, name in enumerate(columns)}
    if progress:
        progress("frame_fingerprint")
    chains, frame_count = _sample_frame_chains(db, samples, encode)
    empty_chain = hashlib.sha256().hexdigest()
    identities = {sample: (*row, chains.get(sample, empty_chain)) for sample, row in samples.items()}
    frame_digest = digest_values(encode(row) for row in identities.values())
    duplicates = Counter()
    for sample, identity in identities.items():
        occurrence = duplicates[identity]
        duplicates[identity] += 1
        identities[sample] = (*identity, occurrence)
    sample_summary = {"count": len(samples), "columns": columns,
                      "field_digests": sample_fields, "export_id_digest": sample_id_digest,
                      "frame_count": frame_count}
    return identities, sample_digest, frame_digest, sample_summary


def _evidence(database: Path, global_pid: int | None, modules, progress=None):
    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as db:
        global_pid, module_filter, names, recorded_modules, module_names = _sampled_module_scope(db, global_pid, modules, progress)
        identities, sample_digest, frame_digest, sample_summary = _sample_fingerprints(db, progress)
        parameters = (global_pid,)
        frames = {}
        for sample, depth, ip, unresolved, symbol, module in db.execute(
            "SELECT c.id,c.stackDepth,c.originalIP,c.unresolved,s.value,m.value "
            "FROM SAMPLING_CALLCHAINS c JOIN COMPOSITE_EVENTS e ON e.id=c.id "
            "JOIN StringIds m ON m.id=c.module LEFT JOIN StringIds s ON s.id=c.symbol "
            f"WHERE ((e.globalTid >> 24) << 24)=? AND ({module_filter})", (*parameters, *names)):
            key = (identities[sample], depth, ip, module_names[module])
            if key in frames:
                raise SymbolPreparationError("duplicate depth/IP/module within a sampled callchain")
            frames[key] = bool(unresolved) or not symbol or symbol.startswith("0x")
        # Symbol strings/IDs may change; event timing and counts may not.
        if progress:
            progress("event_fingerprint")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        event_counts = {table: db.execute('SELECT count(*) FROM "' + table.replace('"', '""') + '"').fetchone()[0]
                        for table in sorted(tables)
                        if table == "NVTX_EVENTS" or table.startswith("CUPTI_ACTIVITY_KIND_")}
        nvtx_digest = None
        if "NVTX_EVENTS" in tables:
            nvtx_digest = _digest_rows(db,
                "SELECT start,end,eventType,globalTid FROM NVTX_EVENTS "
                "ORDER BY start,end,eventType,globalTid")
    return {"global_pid": global_pid, "modules": sorted(recorded_modules), "frames": frames,
            "sample_digest": sample_digest, "frame_digest": frame_digest, "sample_summary": sample_summary,
            "event_counts": event_counts, "nvtx_digest": nvtx_digest}


def _validate_resolution_inputs(report, output, runtimes, timeout):
    if not runtimes or len({p.name for p in runtimes}) != len(runtimes):
        raise ValueError("supply one runtime per library basename")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    for path in (report, *runtimes):
        if path.is_symlink() or not path.is_file():
            raise SymbolPreparationError(f"expected a regular non-symlink input: {path}")
    if any(not (p.name.endswith(".so") or ".so." in p.name) for p in runtimes):
        raise SymbolPreparationError("only Linux shared libraries (.so or .so.VERSION) are supported")
    if output.exists() or output.is_symlink():
        raise SymbolPreparationError("output already exists; preserve the original report and bundle")
    if not output.parent.is_dir():
        raise SymbolPreparationError("output parent directory must exist")
    if ";" in str(output.parent):
        raise SymbolPreparationError("output directory path cannot contain a semicolon")


def _check_native_tools(nsys, resolver, environment):
    """Name a missing host tool before any export, download or resolution starts."""
    search = environment.get("PATH")
    for label, command in (("nsys", nsys), ("ResolveSymbols", resolver), ("readelf", "readelf")):
        if shutil.which(str(command), path=search) is None:
            raise SymbolPreparationError(f"{label} was not found or is not executable: {command}")


def _log_tail(log, limit=4096):
    log.seek(0, os.SEEK_END)
    log.seek(max(0, log.tell() - limit))
    return log.read().decode(errors="replace")


def _symbol_tool_runner(work, environment, deadline, emit):
    def run(command, phase):
        tool = Path(str(command[0])).name
        emit("native_tool_start", phase=phase, tool=tool)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SymbolPreparationError("symbol resolution exceeded its deadline")
        # Retain a bounded diagnostic, not an unbounded PIPE of native output.
        with (work / "native.log").open("w+b") as log:
            try:
                subprocess.run([str(x) for x in command], env=environment,
                               stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=remaining)
            except (OSError, subprocess.SubprocessError) as exc:
                if isinstance(exc, subprocess.TimeoutExpired):
                    reason = f"timed out after {remaining:.0f} seconds"
                elif isinstance(exc, subprocess.CalledProcessError):
                    reason = f"exited with status {exc.returncode}"
                else:
                    reason = str(exc)
                detail = _log_tail(log).strip()
                raise SymbolPreparationError(
                    f"native symbol tool {tool} failed ({reason})" + (f": {detail}" if detail else "")
                ) from exc
            log.seek(0)
            emit("native_tool_complete", phase=phase, diagnostic=log.read(4096).decode(errors="replace"))

    return run


def _publish_report(candidate, output):
    """Create output from candidate without replacing an existing file.

    A hard link publishes the finished report with the candidate's mode. Where
    links are unsupported, the report is copied into a temporary file beside
    the output whose name starts with a dot, created with at most the
    candidate's permission bits, and only the complete copy is published under
    the output name.
    """
    try:
        os.link(candidate, output)
        return
    except FileExistsError:
        raise
    except OSError:
        pass  # File systems without hard links: copy first, then publish the copy.
    mode = stat.S_IMODE(os.stat(candidate).st_mode)
    create = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    # A short name: one built from the output name can exceed the file system's
    # name limit for an output name that is itself valid.
    temporary = output.with_name(f".ovperf-{uuid.uuid4().hex}.partial")
    reserved = False
    try:
        with candidate.open("rb") as source, os.fdopen(os.open(temporary, create, mode), "wb") as target:
            shutil.copyfileobj(source, target, 1024**2)
            target.flush()
            os.fsync(target.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError:
            raise
        except OSError:
            # Reserving the name keeps refusing an existing output; the
            # complete copy then replaces the empty reservation in one step.
            os.close(os.open(output, create, mode))
            reserved = True
            os.replace(temporary, output)
            reserved = False
    except BaseException:
        if reserved:
            output.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_symbol_library(runtime, unresolved_by_module_before, symbol_root, environment, preparation_deadline, emit):
    library = {"module": runtime.name, "status": "unavailable"}
    emit("library_start", module=runtime.name)
    if not unresolved_by_module_before[runtime.name]:
        library.update(status="skipped", reason="no unresolved sampled frames in selected process")
        emit("library_complete", **library)
        return library
    if time.monotonic() >= preparation_deadline:
        library.update(status="skipped", reason="budget reserved for native resolution and validation")
        emit("library_complete", **library)
        return library
    try:
        symbol = prepare_symbol_directory(runtime, env=environment, nsys=None, deadline=preparation_deadline)
        debug = symbol.search_path / ".build-id" / symbol.build_id[:2] / f"{symbol.build_id[2:]}.debug"
        if not debug.is_file():
            debug = symbol.search_path / runtime.name
        target = symbol_root / runtime.name
        try:
            os.link(debug.resolve(), target)
        except OSError:
            shutil.copyfile(debug, target)
        library.update(build_id=symbol.build_id, symbol_source=symbol.source, status="prepared")
    except SymbolPreparationError as exc:
        library["reason"] = str(exc)
    emit("library_complete", **library)
    return library


def _prepare_symbol_libraries(runtimes, unresolved_by_module_before, symbol_root, environment, preparation_deadline, emit):
    library_results, prepared = [], []
    for runtime in runtimes:
        library = _prepare_symbol_library(runtime, unresolved_by_module_before, symbol_root, environment, preparation_deadline, emit)
        library_results.append(library)
        if library["status"] == "prepared":
            prepared.append(runtime.name)
    return library_results, prepared


def _record_library_resolution(library_results, newly_by_module, unresolved_by_module_after):
    for library in library_results:
        name = library["module"]
        library["newly_resolved_frames"] = newly_by_module[name]
        library["unresolved_frames_after"] = unresolved_by_module_after[name]
        if library["status"] == "processed":
            library["status"] = "resolved" if library["newly_resolved_frames"] else "unavailable"
            if not library["newly_resolved_frames"]:
                library["reason"] = "native resolver did not resolve sampled frames"


def _resolved_symbol_counts(before, after, library_results, unresolved_before):
    newly_by_module = Counter()
    for key, unresolved in before["frames"].items():
        remains_unresolved = after["frames"].get(key, True)
        if not unresolved and remains_unresolved:
            raise SymbolPreparationError("previously resolved sampled frames lost their symbols")
        if unresolved and not remains_unresolved:
            newly_by_module[key[3]] += 1
    unresolved_by_module_after = Counter(key[3] for key, value in after["frames"].items() if value)
    newly_resolved = sum(newly_by_module.values())
    unresolved_after = sum(unresolved_by_module_after.values())
    if not newly_resolved or unresolved_after >= unresolved_before:
        raise SymbolPreparationError("resolver did not improve sampled library symbols")
    _record_library_resolution(library_results, newly_by_module, unresolved_by_module_after)
    return newly_resolved, unresolved_after


def resolve_report(report, output, *, runtimes, resolver, nsys="nsys",
                   global_pid=None, resolver_process=None, env=None, timeout=600, progress=None):
    """Resolve exact-build OV libraries, publishing only validated output.

    The caller must supply the runtimes retained for this capture. The native
    resolver matches module identities; force/base-address overrides are forbidden.
    Unavailability raises SymbolPreparationError, so a caller can record a warning
    and keep the original unresolved report. No existing output is overwritten.
"""
    report, output = (Path(p).absolute() for p in (report, output))
    runtimes = [Path(p).absolute() for p in runtimes]
    _validate_resolution_inputs(report, output, runtimes, timeout)
    environment = dict(os.environ if env is None else env)
    _check_native_tools(nsys, resolver, environment)
    started = time.monotonic()
    deadline = started + timeout

    def emit(stage, **details):
        if progress is not None:
            progress({"schema": "ovperf-symbol-progress-v1", "stage": stage,
                      "elapsed_seconds": round(time.monotonic() - started, 3), **details})

    source_hash = _sha256(report)
    with tempfile.TemporaryDirectory(prefix=".ovperf-symbols-", dir=output.parent) as directory:
        work = Path(directory)

        run = _symbol_tool_runner(work, environment, deadline, emit)
        def export(source, destination, phase):
            run([nsys, "export", "--type=sqlite", "--include-json=true",
                 "--output", destination, source], phase + ".export")
            emit("evidence_start", phase=phase)
            result = _evidence(destination, global_pid, [p.name for p in runtimes],
                               progress=lambda stage: emit("evidence_progress", phase=phase, operation=stage))
            emit("evidence_complete", phase=phase, frame_count=len(result["frames"]),
                 sample_summary=result["sample_summary"], sample_digest=result["sample_digest"],
                 frame_digest=result["frame_digest"])
            return result

        before = export(report, work / "before.sqlite", "before")
        unresolved_by_module_before = Counter(key[3] for key, value in before["frames"].items() if value)
        unresolved_before = sum(unresolved_by_module_before.values())
        if not unresolved_before:
            raise SymbolPreparationError("selected library frames are already resolved")
        # Only exact-build validated files enter this private, flat search root.
        # One native pass avoids rewriting a capture once for every library.
        symbol_root = work / "symbols"
        if ";" in str(symbol_root):
            raise SymbolPreparationError("native symbol search directory cannot contain a semicolon")
        symbol_root.mkdir()
        reserve = min(timeout * 0.75, max(timeout / 3, (time.monotonic() - started) * 1.5 + 30))
        preparation_deadline = deadline - reserve
        emit("preparation_budget", validation_reserve_seconds=round(reserve, 3))
        library_results, prepared = _prepare_symbol_libraries(runtimes, unresolved_by_module_before, symbol_root, environment, preparation_deadline, emit)
        if not prepared:
            raise SymbolPreparationError("no libraries could be processed: " + json.dumps(library_results))
        candidate = work / "resolved.nsys-rep"
        selector = ["--global-pid", resolver_process] if resolver_process is not None else []
        run([resolver, "--report", report, "--output", candidate,
             *selector, "--directories", symbol_root], "resolve")
        for library in library_results:
            if library["status"] == "prepared":
                library["status"] = "processed"
        after = export(candidate, work / "after.sqlite", "after")
        mismatches = [key for key in ("global_pid", "modules", "sample_digest", "frame_digest",
                                      "event_counts", "nvtx_digest") if before[key] != after[key]]
        emit("evidence_comparison", mismatches=mismatches,
             export_ids_changed=(before["sample_summary"]["export_id_digest"] !=
                                 after["sample_summary"]["export_id_digest"]),
             before=before["sample_summary"], after=after["sample_summary"])
        if mismatches:
            raise SymbolPreparationError("native evidence changed during resolution: " + ", ".join(mismatches))
        emit("validation_start")
        newly_resolved, unresolved_after = _resolved_symbol_counts(before, after, library_results, unresolved_before)
        if _sha256(report) != source_hash:
            raise SymbolPreparationError("original report changed during resolution")
        result = {"schema": "ovperf-symbol-resolution-v1", "status": "resolved",
                  "source": report.name, "source_sha256": source_hash,
                  "resolved_report": output.name, "resolved_sha256": _sha256(candidate),
                  "libraries": library_results,
                  "global_pid": before["global_pid"], "newly_resolved_frames": newly_resolved,
                  "unresolved_frames_before": unresolved_before,
                  "unresolved_frames_after": unresolved_after,
                  "native_resolver_passes": 1}
        # Never replaces a concurrent result or an existing capture, and never
        # shows a partly copied report.
        _publish_report(candidate, output)
        emit("complete", newly_resolved_frames=newly_resolved, unresolved_frames_after=unresolved_after)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Nsight Systems capture (.nsys-rep) to resolve; it is never modified.")
    parser.add_argument("--output", type=Path, required=True, help="New .nsys-rep file for the resolved report; it must not exist.")
    parser.add_argument("--runtime", type=Path, action="append", required=True, help="Exact captured Linux shared library; repeat for multiple libraries")
    parser.add_argument("--resolver", required=True, help="Compatible Host-package ResolveSymbols executable")
    parser.add_argument("--nsys", default="nsys", help="Nsight Systems CLI used for the before and after exports (default: nsys on PATH).")
    parser.add_argument("--process", type=int, help="Serialized global PID from the native export")
    parser.add_argument("--resolver-process", help="Exact native process ID printed by ResolveSymbols --process-list")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Time limit for the nsys and ResolveSymbols runs and symbol downloads, in "
                             "seconds (default: %(default)s); reading, hashing and publishing are not timed.")
    args = parser.parse_args(argv)
    try:
        result = resolve_report(args.report, args.output, runtimes=args.runtime,
                                resolver=args.resolver, nsys=args.nsys,
                                global_pid=args.process, resolver_process=args.resolver_process, timeout=args.timeout,
                                progress=lambda event: print(json.dumps(event), file=sys.stderr, flush=True))
    except (OSError, ValueError, sqlite3.Error, SymbolPreparationError) as exc:
        print(json.dumps({"schema": "ovperf-symbol-resolution-v1", "status": "unavailable", "reason": str(exc)}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
