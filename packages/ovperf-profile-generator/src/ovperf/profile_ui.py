# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping, Sequence
from urllib.parse import urlsplit

_CSS_SOURCE = 'hot-path.css'
_VIEWER_SOURCE = 'hot-path.js'
_SHELL_SOURCE = 'hot-path.html'
_SHELL_NAME = 'index.html'
_EXPORT_ASSETS_ASSIGNMENT = 'globalThis.OVPERF_HOT_PATH_EXPORT_ASSETS='
_VIEWER_RELEASE_ASSIGNMENT = ';\nglobalThis.OVPERF_HOT_PATH_VIEWER_RELEASE='
_VIEWER_NOT_STARTED = ';\nglobalThis.OVPERF_HOT_PATH_VIEWER_STARTED=false;\n'
_STATUS_ELEMENT = 'const status=document.getElementById("status");'
_ON_LOAD = 'globalThis.addEventListener("load",()=>{'
_BODY_TAG = '<body>'
_RELEASE_DESCRIPTOR = 'release.json'
_ACTIVE_SELECTOR = 'active.json'
_INVALID_ACTIVE_SELECTOR = 'invalid profile UI active selector'


ACTIVE_SCHEMA = "ovperf-profile-ui-active-v1"
RELEASE_SCHEMA = "ovperf-profile-ui-release-v1"
SUPPORTED_BUNDLE_SCHEMAS = ("ovperf-hot-path-v1", "ovperf-hot-path-v2", "ovperf-hot-path-v3")
LEGACY_V3_CAPABILITIES = ("paged-catalog-v1", "indexed-records-v3", "gpu-activities-v1", "gpu-metrics-v1", "gpu-memory-v1")
SUPPORTED_V3_CAPABILITIES = (*LEGACY_V3_CAPABILITIES, "columnar-entries-v1", "gzip-json-v1", "python-samples-v1", "collector-metrics-v1", "cuda-api-spans-v1", "representative-context-v1", "inline-zone-evolution-v1", "sample-stack-support-v1")
BUNDLED_VIEWER_URL_TOKEN = "__OVPERF_BUNDLED_VIEWER_URL__"
RUN_INFO_SLOT = '<dl class="run-info" data-ovperf-run-info hidden></dl>'
_SOURCE_NAMES = (_SHELL_SOURCE, _CSS_SOURCE, _VIEWER_SOURCE)
_DESCRIPTOR_KEYS = {
    "schema",
    "build_id",
    "supported_bundle_schemas",
    "bundled_viewer_url_token",
    "files",
}
_FILE_ROLES = {"shell", "css", "viewer", "export_bootstrap"}
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")
_CAPABILITY = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")


class ProfileUIReleaseError(ValueError):
    pass


@dataclass(frozen=True)
class ProfileUIAsset:
    body: bytes
    content_type: str
    sha256: str


@dataclass(frozen=True)
class ProfileUIRelease:
    build_id: str
    _files: Mapping[str, bytes] = field(repr=False)
    supported_bundle_schemas: tuple[str, ...] = SUPPORTED_BUNDLE_SCHEMAS
    supported_v3_capabilities: tuple[str, ...] | None = None

    @property
    def asset_names(self) -> tuple[str, ...]:
        return tuple(sorted(name for name in self._files if name != _SHELL_NAME))

    def render_shell(
        self,
        fallback_href: str,
        *,
        resource_query: str = "",
        run_info: Mapping[str, str] | None = None,
    ) -> bytes:
        if not isinstance(fallback_href, str) or not fallback_href:
            raise ProfileUIReleaseError("bundled viewer fallback URL must be non-empty")
        if resource_query and (
            not isinstance(resource_query, str)
            or not resource_query.startswith("?")
            or "#" in resource_query
        ):
            raise ProfileUIReleaseError("profile UI resource query is invalid")
        shell = self._files[_SHELL_NAME].decode("utf-8")
        if shell.count(BUNDLED_VIEWER_URL_TOKEN) != 1:
            raise ProfileUIReleaseError("profile UI shell fallback token is invalid")
        shell = shell.replace(
            BUNDLED_VIEWER_URL_TOKEN, html.escape(_checked_href(fallback_href, "bundled viewer URL"), quote=True)
        )
        revision = next(
            (value for value in (os.environ.get("OVPERF_SERVICE_REVISION", ""),
                                 os.environ.get("OVPERF_BUILD_COMMIT", ""))
             if re.fullmatch(r"[A-Za-z0-9._/-]{1,128}", value)),
            "unknown",
        )
        capabilities = ""
        if "ovperf-hot-path-v3" in self.supported_bundle_schemas:
            capabilities = ",".join(self.supported_v3_capabilities if self.supported_v3_capabilities is not None else LEGACY_V3_CAPABILITIES)
        diagnostics = (
            f'<meta name="ovperf-service-revision" content="{html.escape(revision, quote=True)}">'
            f'<meta name="ovperf-viewer-build" content="{self.build_id}">'
            f'<meta name="ovperf-supported-bundle-schemas" content="{html.escape(",".join(self.supported_bundle_schemas), quote=True)}">'
            f'<meta name="ovperf-supported-v3-capabilities" content="{html.escape(capabilities, quote=True)}">'
        )
        shell = _replace_once(shell, "<head>", "<head>" + diagnostics)
        if resource_query:
            escaped_query = html.escape(resource_query, quote=True)
            viewer_name = next(
                name
                for name in self.asset_names
                if name.startswith("hot-path.") and name.endswith(".js")
            )
            shell = _replace_once(
                shell,
                'src="manifest.js"',
                f'src="manifest.js{escaped_query}"',
            )
            shell = _replace_once(
                shell,
                f'src="/static/profile-ui/{self.build_id}/{viewer_name}"',
                f'src="/static/profile-ui/{self.build_id}/{viewer_name}{escaped_query}"',
            )
        run_markup = _run_info_markup(run_info)
        if run_markup is not None and RUN_INFO_SLOT in shell:
            shell = _replace_once(shell, RUN_INFO_SLOT, run_markup)
        return shell.encode("utf-8")

    def asset(self, build_id: str, name: str) -> ProfileUIAsset:
        if build_id != self.build_id or name not in self.asset_names:
            raise ProfileUIReleaseError("unknown profile UI release asset")
        body = self._files[name]
        return ProfileUIAsset(
            body=body,
            content_type=(
                "text/css; charset=utf-8"
                if name.endswith(".css")
                else "text/javascript; charset=utf-8"
            ),
            sha256=hashlib.sha256(body).hexdigest(),
        )


@dataclass(frozen=True)
class ProfileUIReleases:
    build_id: str
    _releases: Mapping[str, ProfileUIRelease] = field(repr=False)

    @property
    def asset_names(self) -> tuple[str, ...]:
        return self._releases[self.build_id].asset_names

    def render_shell(
        self,
        fallback_href: str,
        *,
        resource_query: str = "",
        run_info: Mapping[str, str] | None = None,
    ) -> bytes:
        return self._releases[self.build_id].render_shell(
            fallback_href, resource_query=resource_query, run_info=run_info
        )

    def asset(self, build_id: str, name: str) -> ProfileUIAsset:
        try:
            release = self._releases[build_id]
        except KeyError as exc:
            raise ProfileUIReleaseError("unknown profile UI release asset") from exc
        return release.asset(build_id, name)


def _installed_source_assets() -> dict[str, bytes]:
    pages = resources.files("ovperf").joinpath("static").joinpath("pages")
    assets: dict[str, bytes] = {}
    for name in _SOURCE_NAMES:
        source = pages.joinpath(name)
        if not source.is_file():
            raise ProfileUIReleaseError(f"missing profile UI source asset: {name}")
        assets[name] = source.read_bytes()
    return assets


def _source_assets(value: Mapping[str, bytes] | None) -> dict[str, bytes]:
    assets = _installed_source_assets() if value is None else dict(value)
    if set(assets) != set(_SOURCE_NAMES) or any(
        not isinstance(content, bytes) for content in assets.values()
    ):
        raise ProfileUIReleaseError(
            f"profile UI source assets must be exactly {', '.join(_SOURCE_NAMES)}"
        )
    return assets


def _build_id(
    assets: Mapping[str, bytes],
    *,
    supported_schemas: Sequence[str] = SUPPORTED_BUNDLE_SCHEMAS,
    supported_v3_capabilities: Sequence[str] | None = None,
) -> str:
    digest = hashlib.sha256()
    digest.update(RELEASE_SCHEMA.encode("ascii"))
    for schema in supported_schemas:
        digest.update(b"\0schema\0" + schema.encode("ascii"))
    if supported_v3_capabilities is not None:
        digest.update(b"\0v3-capabilities\0")
        for capability in supported_v3_capabilities:
            digest.update(b"\0capability\0" + capability.encode("ascii"))
    for name in _SOURCE_NAMES:
        content = assets[name]
        digest.update(b"\0asset\0" + name.encode("ascii") + b"\0")
        digest.update(str(len(content)).encode("ascii") + b"\0" + content)
    return digest.hexdigest()


def _safe_json(value: object) -> str:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ProfileUIReleaseError(f"profile UI shell must contain exactly one {old!r}")
    return text.replace(old, new)


_URL_IGNORED = re.compile(r"[\t\n\r]")
_URL_EDGE = "".join(chr(code) for code in range(0x21))


def _checked_href(value: str, what: str) -> str:
    """Accept a relative URL or an absolute http(s) URL for an href."""
    # Browsers drop tabs and newlines and surrounding controls before reading the scheme.
    scheme = urlsplit(_URL_IGNORED.sub("", value).strip(_URL_EDGE)).scheme.lower()
    if scheme not in ("", "http", "https"):
        raise ProfileUIReleaseError(f"{what} must be a relative or http(s) URL")
    return value


def _run_info_markup(run_info: Mapping[str, str] | None) -> str | None:
    if not isinstance(run_info, Mapping):
        return None

    def value(name: str) -> str | None:
        candidate = run_info.get(name)
        return (
            candidate.strip()
            if isinstance(candidate, str) and candidate.strip()
            else None
        )

    items: list[str] = []
    run_id, run_url = value("id"), value("url")
    if run_id is not None and run_url is not None:
        items.append(
            "<div><dt>Run</dt><dd><a href=\""
            + html.escape(_checked_href(run_url, "run URL"), quote=True)
            + "\">"
            + html.escape(run_id)
            + "</a></dd></div>"
        )
    timestamp = value("timestamp")
    if timestamp is not None:
        escaped = html.escape(timestamp, quote=True)
        items.append(
            f'<div><dt>Date/time</dt><dd><time datetime="{escaped}">{escaped}</time></dd></div>'
        )
    status = value("status")
    if status is not None:
        items.append(
            f"<div><dt>Status</dt><dd>{html.escape(status)}</dd></div>"
        )
    if not items:
        return None
    return (
        '<dl class="run-info" data-ovperf-run-info aria-label="Run information">'
        + "".join(items)
        + "</dl>"
    )


def _named_asset(stem: str, suffix: str, content: bytes) -> str:
    return f"{stem}.{hashlib.sha256(content).hexdigest()}.{suffix}"


def _viewer_metadata(
    build_id: str,
    supported_schemas: Sequence[str] = SUPPORTED_BUNDLE_SCHEMAS,
    supported_v3_capabilities: Sequence[str] | None = None,
) -> dict[str, object]:
    metadata = {
        "build_id": build_id,
        "supported_bundle_schemas": list(supported_schemas),
    }
    if supported_v3_capabilities is not None:
        metadata["supported_v3_capabilities"] = list(supported_v3_capabilities)
    return metadata


def _bootstrap_content(
    build_id: str,
    css: bytes,
    viewer: bytes,
    supported_schemas: Sequence[str] = SUPPORTED_BUNDLE_SCHEMAS,
    supported_v3_capabilities: Sequence[str] | None = None,
) -> bytes:
    metadata = _viewer_metadata(build_id, supported_schemas, supported_v3_capabilities)
    return (
        _EXPORT_ASSETS_ASSIGNMENT
        + _safe_json(
            {
                "css": css.decode("utf-8"),
                "js": viewer.decode("utf-8"),
                "viewer": metadata,
            }
        )
        + _VIEWER_RELEASE_ASSIGNMENT
        + _safe_json(metadata)
        + _VIEWER_NOT_STARTED
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_STATE="loading";\n'
        + 'const ovperfBar=document.querySelector("[data-ovperf-loading-progress]");'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS=(label,done,total)=>{'
        + 'if(globalThis.OVPERF_HOT_PATH_VIEWER_STATE!=="loading"||!ovperfBar)return;'
        + 'document.querySelector("[data-ovperf-fallback-message]").textContent=label;'
        + 'if(Number.isInteger(done)&&Number.isInteger(total)&&total>0&&done>=0&&done<=total){'
        + 'ovperfBar.max=total;ovperfBar.value=done;}'
        + 'else ovperfBar.removeAttribute("value");};'
        + 'const ovperfStyle=document.querySelector("[data-ovperf-stylesheet]");'
        + 'let ovperfStyled=!ovperfStyle||Boolean(ovperfStyle.sheet),ovperfAppReady=false;'
        + 'if(ovperfStyle){ovperfStyle.addEventListener("load",()=>{ovperfStyled=true;'
        + 'if(ovperfAppReady)globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL("ready");});'
        + 'ovperfStyle.addEventListener("error",()=>globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL('
        + '"failed","Hosted viewer stylesheet failed to load."));ovperfStyle.media="all";}'
        + 'const ovperfRetry=document.querySelector("[data-ovperf-retry]");'
        + 'ovperfRetry.addEventListener("click",()=>location.reload());'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL=(state,reason="")=>{'
        + 'if(globalThis.OVPERF_HOT_PATH_VIEWER_STATE!=="loading")return;'
        + 'if(state!=="ready"&&state!=="failed")return;'
        + 'if(state==="ready"&&!ovperfStyled){ovperfAppReady=true;'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_PROGRESS("Loading viewer styles…");return;}'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_STATE=state;'
        + 'clearTimeout(ovperfTimeout);'
        + 'const message=document.querySelector("[data-ovperf-fallback-message]");'
        + 'message.textContent=state==="ready"?"Bundled snapshot available. ":'
        + '"Hosted viewer failed: "+reason+". ";'
        + 'ovperfRetry.hidden=state==="ready";'
        + 'if(state==="ready"){'
        + 'const fallback=document.querySelector(".bundled-viewer-fallback");'
        + 'document.querySelector(".masthead > div").append(fallback.querySelector("a"));'
        + 'fallback.remove();}'
        + 'if(state==="failed"){'
        + 'if(ovperfBar)ovperfBar.hidden=true;'
        + _STATUS_ELEMENT
        + 'if(status){status.textContent=reason;status.classList.add("error");}}};'
        + 'const ovperfTimeout=setTimeout(()=>globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL('
        + '"failed","Hosted viewer initialization timed out."),15000);'
        + _ON_LOAD
        + 'if(!globalThis.OVPERF_HOT_PATH_VIEWER_STARTED)'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL("failed",'
        + '"Hosted viewer asset failed to load.");},{once:true});\n'
    ).encode("utf-8")


def _fallback_markup() -> str:
    return (
        '<style>.bundled-viewer-fallback{display:block;padding:1rem;margin:0;'
        'background:#17212d;color:#fff;font:16px/1.5 system-ui}'
        '.bundled-viewer-fallback a{color:#9bd6ff;margin:0 1rem}'
        '.bundled-viewer-fallback progress{display:block;width:min(32rem,90vw);height:1rem;margin:.5rem 0}'
        '.bundled-viewer-fallback [hidden]{display:none}'
        '@media(prefers-reduced-motion:reduce){.bundled-viewer-fallback *{animation:none!important}}'
        '</style>'
        '<aside class="bundled-viewer-fallback" role="status" aria-live="polite">'
        '<span id="ovperf-loading-label" data-ovperf-fallback-message>Loading report and viewer… </span>'
        '<progress data-ovperf-loading-progress aria-labelledby="ovperf-loading-label"></progress>'
        '<a data-ovperf-bundled-viewer href="'
        + BUNDLED_VIEWER_URL_TOKEN
        + '">Open bundled viewer</a><button type="button" data-ovperf-retry hidden>Retry</button></aside>'
    )


def _previous_bootstrap_content(
    build_id: str,
    css: bytes,
    viewer: bytes,
    supported_schemas: Sequence[str] = SUPPORTED_BUNDLE_SCHEMAS,
    supported_v3_capabilities: Sequence[str] | None = None,
) -> bytes:
    metadata = _viewer_metadata(build_id, supported_schemas, supported_v3_capabilities)
    return (
        _EXPORT_ASSETS_ASSIGNMENT
        + _safe_json(
            {
                "css": css.decode("utf-8"),
                "js": viewer.decode("utf-8"),
                "viewer": metadata,
            }
        )
        + _VIEWER_RELEASE_ASSIGNMENT
        + _safe_json(metadata)
        + _VIEWER_NOT_STARTED
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_STATE="loading";\n'
        + 'const ovperfRetry=document.querySelector("[data-ovperf-retry]");'
        + 'ovperfRetry.addEventListener("click",()=>location.reload());'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL=(state,reason="")=>{'
        + 'if(globalThis.OVPERF_HOT_PATH_VIEWER_STATE!=="loading")return;'
        + 'if(state!=="ready"&&state!=="failed")return;'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_STATE=state;'
        + 'clearTimeout(ovperfTimeout);'
        + 'const message=document.querySelector("[data-ovperf-fallback-message]");'
        + 'message.textContent=state==="ready"?"Bundled snapshot available. ":'
        + '"Hosted viewer failed: "+reason+". ";'
        + 'ovperfRetry.hidden=state==="ready";'
        + 'if(state==="ready"){'
        + 'const fallback=document.querySelector(".bundled-viewer-fallback");'
        + 'document.querySelector(".masthead > div").append(fallback.querySelector("a"));'
        + 'fallback.remove();}'
        + 'if(state==="failed"){'
        + _STATUS_ELEMENT
        + 'if(status){status.textContent=reason;status.classList.add("error");}}};'
        + 'const ovperfTimeout=setTimeout(()=>globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL('
        + '"failed","Hosted viewer initialization timed out."),15000);'
        + _ON_LOAD
        + 'if(!globalThis.OVPERF_HOT_PATH_VIEWER_STARTED)'
        + 'globalThis.OVPERF_HOT_PATH_VIEWER_SIGNAL("failed",'
        + '"Hosted viewer asset failed to load.");},{once:true});\n'
    ).encode("utf-8")


def _previous_fallback_markup() -> str:
    return (
        '<aside class="bundled-viewer-fallback" role="status" aria-live="polite">'
        '<span data-ovperf-fallback-message>Hosted viewer is loading. </span>'
        '<a data-ovperf-bundled-viewer href="'
        + BUNDLED_VIEWER_URL_TOKEN
        + '">Open bundled viewer</a><button type="button" data-ovperf-retry hidden>Retry</button></aside>'
    )


def _legacy_bootstrap_content(
    build_id: str, css: bytes, viewer: bytes, supported_schemas: Sequence[str]
) -> bytes:
    """The exact pre-readiness bootstrap, retained for release rollback."""
    metadata = _viewer_metadata(build_id, supported_schemas)
    return (
        _EXPORT_ASSETS_ASSIGNMENT
        + _safe_json({"css": css.decode("utf-8"), "js": viewer.decode("utf-8"), "viewer": metadata})
        + _VIEWER_RELEASE_ASSIGNMENT
        + _safe_json(metadata)
        + _VIEWER_NOT_STARTED
        + _ON_LOAD
        + "if(!globalThis.OVPERF_HOT_PATH_VIEWER_STARTED){"
        + _STATUS_ELEMENT
        + 'if(status){status.textContent="Hosted viewer asset failed to load. '
        + 'Use Open bundled viewer to load the stored snapshot.";'
        + 'status.classList.add("error");}}},{once:true});\n'
    ).encode("utf-8")


def _legacy_fallback_markup() -> str:
    return (
        '<aside class="bundled-viewer-fallback" role="status">'
        'Hosted viewer is loading. <a data-ovperf-bundled-viewer href="'
        + BUNDLED_VIEWER_URL_TOKEN
        + '">Open bundled viewer</a> if loading does not complete.</aside>'
    )


def _hosted_scripts(build_id: str, bootstrap_name: str, viewer_name: str) -> str:
    asset_base = f"/static/profile-ui/{build_id}"
    return (
        f'<script defer src="{asset_base}/{bootstrap_name}"></script>'
        f'<script defer src="{asset_base}/{viewer_name}"></script>'
    )


def _release_contents(
    assets: Mapping[str, bytes], *, supported_v3_capabilities: Sequence[str] | None = None
) -> tuple[str, dict[str, bytes]]:
    build_id = _build_id(assets, supported_v3_capabilities=supported_v3_capabilities)
    css = assets[_CSS_SOURCE]
    viewer = assets[_VIEWER_SOURCE]
    css_name = _named_asset("hot-path", "css", css)
    viewer_name = _named_asset("hot-path", "js", viewer)
    bootstrap = _bootstrap_content(build_id, css, viewer,
                                   supported_v3_capabilities=supported_v3_capabilities)
    bootstrap_name = _named_asset("export-bootstrap", "js", bootstrap)
    asset_base = f"/static/profile-ui/{build_id}"
    shell = assets[_SHELL_SOURCE].decode("utf-8")
    if BUNDLED_VIEWER_URL_TOKEN in shell:
        raise ProfileUIReleaseError(
            "profile UI source shell contains the reserved fallback token"
        )
    shell = _replace_once(
        shell,
        '<html lang="en">',
        f'<html lang="en" data-ovperf-profile-ui-build="{build_id}">',
    )
    shell = _replace_once(
        shell,
        'href="hot-path.css"',
        f'href="{asset_base}/{css_name}" media="print" data-ovperf-stylesheet',
    )
    shell = _replace_once(
        shell, '<script src="manifest.js"></script>', '<script defer src="manifest.js"></script>',
    )
    shell = _replace_once(
        shell,
        _BODY_TAG,
        _BODY_TAG + _fallback_markup(),
    )
    shell = _replace_once(
        shell,
        '<script src="hot-path.js"></script>',
        _hosted_scripts(build_id, bootstrap_name, viewer_name),
    )
    return build_id, {
        _SHELL_NAME: shell.encode("utf-8"),
        css_name: css,
        viewer_name: viewer,
        bootstrap_name: bootstrap,
    }


def _file_entry(path: str, content: bytes) -> dict[str, object]:
    return {
        "path": path,
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def current_release(
    *, source_assets: Mapping[str, bytes] | None = None
) -> ProfileUIRelease:
    build_id, contents = _release_contents(_source_assets(source_assets),
                                           supported_v3_capabilities=SUPPORTED_V3_CAPABILITIES)
    return ProfileUIRelease(build_id, MappingProxyType(contents),
                            supported_v3_capabilities=SUPPORTED_V3_CAPABILITIES)


def _descriptor(release: ProfileUIRelease) -> dict[str, object]:
    role_by_name = {
        _SHELL_NAME: "shell",
        next(name for name in release._files if name.endswith(".css")): "css",
        next(
            name
            for name in release._files
            if name.startswith("hot-path.") and name.endswith(".js")
        ): "viewer",
        next(
            name for name in release._files if name.startswith("export-bootstrap.")
        ): "export_bootstrap",
    }
    descriptor = {
        "schema": RELEASE_SCHEMA,
        "build_id": release.build_id,
        "supported_bundle_schemas": list(release.supported_bundle_schemas),
        "bundled_viewer_url_token": BUNDLED_VIEWER_URL_TOKEN,
        "files": {
            role_by_name[name]: _file_entry(name, content)
            for name, content in sorted(release._files.items())
        },
    }
    if release.supported_v3_capabilities is not None:
        descriptor["supported_v3_capabilities"] = list(release.supported_v3_capabilities)
    return descriptor


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _release_output_directories(output):
    root = Path(output)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ProfileUIReleaseError(f"profile UI output must be a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    releases = root / "releases"
    if releases.is_symlink() or (releases.exists() and not releases.is_dir()):
        raise ProfileUIReleaseError(f"profile UI releases must be a directory: {releases}")
    releases.mkdir(exist_ok=True)

    return root, releases


def export_release(
    output: str | os.PathLike[str],
    *,
    source_assets: Mapping[str, bytes] | None = None,
) -> dict[str, object]:
    built = current_release(source_assets=source_assets)
    build_id = built.build_id
    contents = built._files
    root, releases = _release_output_directories(output)
    descriptor = _descriptor(built)
    release = releases / build_id
    if not release.exists():
        stage = Path(
            tempfile.mkdtemp(prefix=f".{root.name}-{build_id}.", dir=root.parent)
        )
        try:
            for name, content in contents.items():
                (stage / name).write_bytes(content)
            _write_json(stage / _RELEASE_DESCRIPTOR, descriptor)
            os.replace(stage, release)
        finally:
            if stage.exists():
                for child in stage.iterdir():
                    child.unlink()
                stage.rmdir()
    else:
        existing = _validate_release_directory(release, expected_build_id=build_id)
        if existing != descriptor:
            raise ProfileUIReleaseError(f"existing profile UI release differs: {build_id}")

    active = {"schema": ACTIVE_SCHEMA, "build_id": build_id}
    descriptor_fd, descriptor_name = tempfile.mkstemp(
        prefix=f".{root.name}.active.", suffix=".json", dir=root.parent
    )
    os.close(descriptor_fd)
    temporary_active = Path(descriptor_name)
    try:
        _write_json(temporary_active, active)
        os.replace(temporary_active, root / _ACTIVE_SELECTOR)
    finally:
        temporary_active.unlink(missing_ok=True)
    return descriptor


def _validate_file_entry(role: str, value: object) -> tuple[str, int, str]:
    if not isinstance(value, dict) or set(value) != {"path", "size_bytes", "sha256"}:
        raise ProfileUIReleaseError(f"invalid {role} file descriptor")
    path = value.get("path")
    size = value.get("size_bytes")
    digest = value.get("sha256")
    if (
        not isinstance(path, str)
        or PurePosixPath(path).name != path
        or type(size) is not int
        or size < 0
        or not isinstance(digest, str)
        or _HEX_SHA256.fullmatch(digest) is None
    ):
        raise ProfileUIReleaseError(f"invalid {role} file descriptor")
    if role == "shell":
        if path != _SHELL_NAME:
            raise ProfileUIReleaseError("profile UI shell must be index.html")
    elif digest not in path:
        raise ProfileUIReleaseError(f"{role} filename is not content-addressed")
    if role == "css" and not path.endswith(".css"):
        raise ProfileUIReleaseError("profile UI css asset must use a .css filename")
    if role in {"viewer", "export_bootstrap"} and not path.endswith(".js"):
        raise ProfileUIReleaseError(f"profile UI {role} asset must use a .js filename")
    return path, size, digest


def _validate_release_capabilities(capabilities, supported_schemas):
    if (not isinstance(capabilities, list)
            or any(not isinstance(value, str) or _CAPABILITY.fullmatch(value) is None for value in capabilities)
            or len(set(capabilities)) != len(capabilities)
            or (capabilities and "ovperf-hot-path-v3" not in supported_schemas)):
        raise ProfileUIReleaseError("invalid profile UI v3 capabilities")


def _read_release_descriptor(release, expected_build_id):
    descriptor_path = release / _RELEASE_DESCRIPTOR
    if descriptor_path.is_symlink() or not descriptor_path.is_file():
        raise ProfileUIReleaseError(f"invalid profile UI release descriptor: {release}")
    try:
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileUIReleaseError(f"invalid profile UI release descriptor: {release}") from exc
    if not isinstance(descriptor, dict) or set(descriptor) not in (_DESCRIPTOR_KEYS, _DESCRIPTOR_KEYS | {"supported_v3_capabilities"}):
        raise ProfileUIReleaseError("invalid profile UI release descriptor keys")
    supported_schemas = descriptor.get("supported_bundle_schemas")
    capabilities = descriptor.get("supported_v3_capabilities") if "supported_v3_capabilities" in descriptor else None
    if (
        descriptor.get("schema") != RELEASE_SCHEMA
        or descriptor.get("build_id") != expected_build_id
        or not isinstance(supported_schemas, list)
        or not supported_schemas
        or any(not isinstance(schema, str) or not schema for schema in supported_schemas)
        or len(set(supported_schemas)) != len(supported_schemas)
        or descriptor.get("bundled_viewer_url_token") != BUNDLED_VIEWER_URL_TOKEN
    ):
        raise ProfileUIReleaseError("invalid profile UI release descriptor")
    if "supported_v3_capabilities" in descriptor:
        _validate_release_capabilities(capabilities, supported_schemas)
    files = descriptor.get("files")
    if not isinstance(files, dict) or set(files) != _FILE_ROLES:
        raise ProfileUIReleaseError("invalid profile UI release file roles")
    return descriptor, supported_schemas, capabilities, files


def _read_release_files(release, files):
    expected_names = {_RELEASE_DESCRIPTOR}
    validated: dict[str, tuple[str, bytes]] = {}
    for role, value in files.items():
        path, size, digest = _validate_file_entry(role, value)
        expected_names.add(path)
        file_path = release / path
        if file_path.is_symlink() or not file_path.is_file():
            raise ProfileUIReleaseError(f"missing profile UI release file: {path}")
        content = file_path.read_bytes()
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ProfileUIReleaseError(f"profile UI release hash mismatch: {path}")
        validated[role] = (path, content)
    if len({path for path, _content in validated.values()}) != len(_FILE_ROLES):
        raise ProfileUIReleaseError("profile UI release roles must use distinct files")
    if {path.name for path in release.iterdir()} != expected_names:
        raise ProfileUIReleaseError(f"unexpected file in profile UI release: {release}")
    return validated


def _validate_release_directory(
    release: Path, *, expected_build_id: str
) -> dict[str, object]:
    if release.is_symlink() or not release.is_dir():
        raise ProfileUIReleaseError(f"invalid profile UI release directory: {release}")
    descriptor, supported_schemas, capabilities, files = _read_release_descriptor(release, expected_build_id)
    validated = _read_release_files(release, files)
    _shell_name, shell_bytes = validated["shell"]
    css_name, css = validated["css"]
    viewer_name, viewer = validated["viewer"]
    bootstrap_name, bootstrap = validated["export_bootstrap"]
    try:
        shell = shell_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileUIReleaseError("profile UI shell must be UTF-8") from exc
    if shell.count(BUNDLED_VIEWER_URL_TOKEN) != 1:
        raise ProfileUIReleaseError("profile UI shell fallback token is invalid")
    if bootstrap == _bootstrap_content(expected_build_id, css, viewer, supported_schemas, capabilities):
        fallback_markup = _fallback_markup()
    elif bootstrap == _previous_bootstrap_content(expected_build_id, css, viewer, supported_schemas, capabilities):
        fallback_markup = _previous_fallback_markup()
    elif capabilities is None and bootstrap == _legacy_bootstrap_content(expected_build_id, css, viewer, supported_schemas):
        fallback_markup = _legacy_fallback_markup()
    else:
        raise ProfileUIReleaseError("profile UI export bootstrap is inconsistent")
    asset_base = f"/static/profile-ui/{expected_build_id}"
    source_html = shell
    source_html = source_html.replace(' media="print" data-ovperf-stylesheet', "", 1)
    source_html = source_html.replace('<script defer src="manifest.js"', '<script src="manifest.js"', 1)
    source_html = _replace_once(
        source_html,
        f'<html lang="en" data-ovperf-profile-ui-build="{expected_build_id}">',
        '<html lang="en">',
    )
    source_html = _replace_once(
        source_html,
        f'href="{asset_base}/{css_name}"',
        'href="hot-path.css"',
    )
    source_html = _replace_once(
        source_html,
        _BODY_TAG + fallback_markup,
        _BODY_TAG,
    )
    source_html = _replace_once(
        source_html,
        (_hosted_scripts(expected_build_id, bootstrap_name, viewer_name) if _hosted_scripts(expected_build_id, bootstrap_name, viewer_name) in shell else
         f'<script src="{asset_base}/{bootstrap_name}"></script><script src="{asset_base}/{viewer_name}"></script>'),
        '<script src="hot-path.js"></script>',
    )
    if _build_id(
        {
            _SHELL_SOURCE: source_html.encode("utf-8"),
            _CSS_SOURCE: css,
            _VIEWER_SOURCE: viewer,
        },
        supported_schemas=supported_schemas,
        supported_v3_capabilities=capabilities,
    ) != expected_build_id:
        raise ProfileUIReleaseError("profile UI build identity is inconsistent")
    return descriptor


def _release_descriptors(releases):
    descriptors: dict[str, dict[str, object]] = {}
    for release in releases.iterdir():
        if (
            release.is_symlink()
            or not release.is_dir()
            or _HEX_SHA256.fullmatch(release.name) is None
        ):
            raise ProfileUIReleaseError(f"invalid profile UI release directory: {release.name}")
        descriptors[release.name] = _validate_release_directory(
            release, expected_build_id=release.name
        )
    return descriptors


def validate_release(
    output: str | os.PathLike[str], *, build_id: str | None = None
) -> dict[str, object]:
    root = Path(output)
    if root.is_symlink() or not root.is_dir():
        raise ProfileUIReleaseError(f"profile UI release root is unavailable: {root}")
    if {path.name for path in root.iterdir()} != {_ACTIVE_SELECTOR, "releases"}:
        raise ProfileUIReleaseError("invalid profile UI release root")
    active_path = root / _ACTIVE_SELECTOR
    if active_path.is_symlink() or not active_path.is_file():
        raise ProfileUIReleaseError(_INVALID_ACTIVE_SELECTOR)
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileUIReleaseError(_INVALID_ACTIVE_SELECTOR) from exc
    if (
        not isinstance(active, dict)
        or set(active) != {"schema", "build_id"}
        or active.get("schema") != ACTIVE_SCHEMA
        or not isinstance(active.get("build_id"), str)
        or _HEX_SHA256.fullmatch(active["build_id"]) is None
    ):
        raise ProfileUIReleaseError(_INVALID_ACTIVE_SELECTOR)
    releases = root / "releases"
    if releases.is_symlink() or not releases.is_dir():
        raise ProfileUIReleaseError("invalid profile UI releases directory")
    descriptors = _release_descriptors(releases)
    selected = build_id or active["build_id"]
    if selected not in descriptors:
        raise ProfileUIReleaseError(f"profile UI release is unavailable: {selected}")
    return descriptors[selected]


def load_releases(
    output: str | os.PathLike[str], *, build_id: str | None = None
) -> ProfileUIReleases:
    root = Path(output)
    selected = validate_release(root, build_id=build_id)
    loaded: dict[str, ProfileUIRelease] = {}
    for release_dir in (root / "releases").iterdir():
        descriptor = _validate_release_directory(
            release_dir, expected_build_id=release_dir.name
        )
        files = descriptor["files"]
        assert isinstance(files, dict)
        contents = {
            entry["path"]: (release_dir / entry["path"]).read_bytes()
            for entry in files.values()
        }
        loaded[release_dir.name] = ProfileUIRelease(
            release_dir.name, MappingProxyType(contents),
            tuple(descriptor["supported_bundle_schemas"]),
            tuple(descriptor["supported_v3_capabilities"]) if "supported_v3_capabilities" in descriptor else None,
        )
    selected_build = selected["build_id"]
    assert isinstance(selected_build, str)
    return ProfileUIReleases(selected_build, MappingProxyType(loaded))


def deployed_releases() -> ProfileUIRelease | ProfileUIReleases:
    configured = os.environ.get("OVPERF_PROFILE_UI_DIR")
    configured_build = os.environ.get("OVPERF_PROFILE_UI_BUILD") or None
    root = Path(configured or "/opt/ovperf/profile-ui")
    if root.is_dir():
        return load_releases(root, build_id=configured_build)
    if configured or configured_build:
        raise ProfileUIReleaseError(f"profile UI release root is unavailable: {root}")
    return current_release()


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ovperf-profile-ui")
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export", help="Export the installed Profile UI release.")
    export.add_argument("output", help="Release folder for a hosting application; created if missing.")
    validate = actions.add_parser("validate", help="Validate a Profile UI release set.")
    validate.add_argument("output", help="Release folder written by export.")
    args = parser.parse_args(argv)
    try:
        if args.action == "export":
            export_release(args.output)
        else:
            validate_release(args.output)
    except (ProfileUIReleaseError, OSError, ValueError) as exc:
        message = " ".join((str(exc) or type(exc).__name__).split())
        print(f"{parser.prog} {args.action}: error: {message}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
