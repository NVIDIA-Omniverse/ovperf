# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import ipaddress
import os
import posixpath
import shlex
import stat
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree

from ._text import env_flag


REPORTS_S3_URI_ENV = "OVPERF_REPORTS_S3_URI"
S3_ENDPOINT_URL_ENV = "OVPERF_S3_ENDPOINT_URL"
S3_REGION_ENV = "OVPERF_S3_REGION"
AWS_S3_BUCKET_ENV = "AWS_S3_BUCKET"
AWS_S3_PREFIX_ENV = "AWS_S3_PREFIX"
AWS_ACCESS_KEY_ID_ENV = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV = "AWS_SECRET_ACCESS_KEY"
AWS_SESSION_TOKEN_ENV = "AWS_SESSION_TOKEN"
AWS_REGION_ENV = "AWS_REGION"
AWS_DEFAULT_REGION_ENV = "AWS_DEFAULT_REGION"
AWS_ENDPOINT_URL_ENV = "AWS_ENDPOINT_URL"
AWS_ENDPOINT_URL_S3_ENV = "AWS_ENDPOINT_URL_S3"
DISABLE_DOTENV_CONFIG_ENV = "OVPERF_DISABLE_DOTENV_CONFIG"
DEFAULT_AWS_REGION = "us-east-1"
DEFAULT_TIMEOUT_SECONDS = 30.0

# S3 rejects a single (non-multipart) PUT above 5 GiB; anything bigger must go
# through CreateMultipartUpload/UploadPart/CompleteMultipartUpload instead.
# Public so callers that stage large uploads agree on where the multipart path
# kicks in.
MULTIPART_THRESHOLD_BYTES = 5 * 1024**3
# Size of each UploadPart body. Memory use during a multipart upload is
# bounded by this (one part resident at a time), not by the file size --
# that's the whole point of streaming multipart. 64 MiB is
# comfortably above S3's 5 MiB minimum part size (except the last part) and
# keeps well under the 10,000-part-per-upload ceiling for the multi-GB nsys
# captures this was written for (a 9 GB file is ~144 parts).
MULTIPART_CHUNK_SIZE_BYTES = 64 * 1024**2
# SigV4 payload-hash sentinel that tells S3 not to verify a checksum of the
# body against x-amz-content-sha256. Used for the streamed single-PUT path
# below the multipart threshold, where the body is an open file handle and
# hashing it up front would mean reading the whole file twice.
UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD"


class S3Error(RuntimeError):
    """Raised when an S3 operation cannot be completed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class S3Location:
    bucket: str
    prefix: str = ""

    @classmethod
    def parse(cls, uri: str) -> S3Location:
        parsed = urlparse(uri)
        if parsed.scheme != "s3":
            raise ValueError(f"S3 URI must start with s3://: {uri!r}")
        bucket = parsed.netloc.strip()
        if not bucket:
            raise ValueError(f"S3 URI must include a bucket: {uri!r}")
        prefix = parsed.path.lstrip("/")
        return cls(bucket=bucket, prefix=_normalize_s3_prefix(prefix))

    def uri(self) -> str:
        if self.prefix:
            return f"s3://{self.bucket}/{self.prefix}"
        return f"s3://{self.bucket}"

    def object_key(self, relative_path: str = "") -> str:
        relative = _normalize_relative_key(relative_path)
        if self.prefix and relative:
            return f"{self.prefix}/{relative}"
        return self.prefix or relative

    def relative_key(self, key: str) -> str | None:
        normalized_key = key.strip("/")
        if not self.prefix:
            return normalized_key or None
        if normalized_key == self.prefix:
            return None
        prefix = f"{self.prefix}/"
        if not normalized_key.startswith(prefix):
            return None
        return normalized_key.removeprefix(prefix)


@dataclass(frozen=True)
class S3Credentials:
    access_key_id: str
    # Kept out of repr(): configurations end up in logs, tracebacks and
    # assertion messages.
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class S3Config:
    location: S3Location
    credentials: S3Credentials
    region: str = DEFAULT_AWS_REGION
    endpoint_url: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class S3Object:
    key: str
    size: int | None = None


@dataclass(frozen=True)
class S3UploadResult:
    destination_uri: str
    file_count: int


def _notify_upload_progress(
    observer: Callable[[dict[str, int]], None] | None,
    **progress: int,
) -> None:
    if observer is not None:
        try:
            observer(progress)
        except Exception:
            pass  # Progress must never change the upload result.


class _S3ControlError(Exception):
    def __init__(self, original):
        self.original = original


def _check_control(callback, *args):
    if callback is not None:
        try:
            callback(*args)
        except Exception as exc:
            raise _S3ControlError(exc) from exc


class _ObservedReader:
    def __init__(
        self, body: bytes | bytearray | BinaryIO, observer: Callable[[int], None]
    ) -> None:
        self._body = BytesIO(body) if isinstance(body, (bytes, bytearray)) else body
        self._observer = observer
        self._observed_bytes = 0
        observer(0)

    def read(self, size: int = -1) -> bytes:
        chunk = self._body.read(size)
        if chunk:
            self._observed_bytes += len(chunk)
            _check_control(self._observer, self._observed_bytes)
        return chunk


def is_s3_uri(value: object) -> bool:
    return isinstance(value, str) and value.strip().startswith("s3://")


def validate_s3_endpoint(endpoint_url: str, *, setting: str | None = None) -> str:
    """Require an HTTPS endpoint, or plain HTTP only to a loopback host.

    Over plain HTTP the session token, the signed requests and the object data
    cross the network unencrypted, and anyone on the path can change what is
    downloaded. A local stand-in on 127.0.0.1, [::1] or localhost stays usable.
    User info is refused: S3 never uses it, and it would show in the
    configuration and in request errors. The URL is not echoed.
    """
    try:
        parsed = urlparse(endpoint_url)
        host = parsed.hostname or ""
    except ValueError:
        parsed, host = None, ""
    where = f" {setting}" if setting else ""
    if parsed is not None and "@" in parsed.netloc:
        raise S3Error(
            f"S3 endpoint{where} must not contain a user name or password; "
            "S3 requests are signed with AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
        )
    secure = parsed is not None and bool(parsed.netloc) and (
        parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback_host(host))
    )
    if not secure:
        raise S3Error(
            f"S3 endpoint{where} must use https:// "
            "(plain http:// is accepted only for a loopback host such as 127.0.0.1 or localhost)"
        )
    return endpoint_url


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _SameOriginRedirectHandler(HTTPRedirectHandler):
    """Follow a redirect only to the same scheme, host and port.

    urllib copies the signed headers (authorization and the session token) to
    the redirect target, so a redirect to another origin or to plain HTTP
    would hand them to that host. Refused redirects surface as HTTP errors,
    where region redirects are re-signed for the new region.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlparse(req.full_url), urlparse(newurl)
        if (old.scheme, old.netloc) != (new.scheme, new.netloc):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urlopen(request: Request, timeout: float):
    """Open a signed request; redirects are followed only within one origin.

    Plain HTTP is allowed only to a loopback stand-in, and such a request
    never goes through a configured proxy: the proxy would see the signed
    request and the session token, and could change the object.
    """
    handlers: list = [_SameOriginRedirectHandler()]
    target = urlparse(request.full_url)
    if target.scheme == "http" and _is_loopback_host(target.hostname or ""):
        handlers.insert(0, ProxyHandler({}))
    return build_opener(*handlers).open(request, timeout=timeout)


def env_with_dotenv(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: Path | None = None,
    implicit_dotenv: bool = True,
) -> dict[str, str]:
    """``env`` merged over a dotenv file; values from ``env`` win.

    The file is ``dotenv_path`` when given, otherwise ``./.env`` unless
    ``implicit_dotenv`` is false (then no file is read). A truthy
    ``OVPERF_DISABLE_DOTENV_CONFIG`` in ``env`` disables reading any file.
    """
    source_env = os.environ if env is None else env
    if _truthy_env(source_env.get(DISABLE_DOTENV_CONFIG_ENV)):
        return dict(source_env)
    path = dotenv_path or (Path(".env") if implicit_dotenv else None)
    if path is None:
        return dict(source_env)
    merged = _dotenv_values(Path(path))
    merged.update(source_env)
    return merged


def configured_s3_endpoint(env: Mapping[str, str]) -> tuple[str | None, str | None]:
    """(setting, endpoint URL) of the first endpoint setting that is set."""
    for name in (S3_ENDPOINT_URL_ENV, AWS_ENDPOINT_URL_S3_ENV, AWS_ENDPOINT_URL_ENV):
        value = str(env.get(name) or "").strip()
        if value:
            return name, value.rstrip("/")
    return None, None


def s3_config_from_env(
    *,
    uri: str | None = None,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
    implicit_dotenv: bool = True,
) -> S3Config | None:
    merged = env_with_dotenv(env, dotenv_path=dotenv_path, implicit_dotenv=implicit_dotenv)
    location = _s3_location_from_env(uri=uri, env=merged)
    if location is None:
        return None
    access_key_id = merged.get(AWS_ACCESS_KEY_ID_ENV, "").strip()
    secret_access_key = merged.get(AWS_SECRET_ACCESS_KEY_ENV, "").strip()
    if not access_key_id or not secret_access_key:
        raise S3Error(
            f"{AWS_ACCESS_KEY_ID_ENV} and {AWS_SECRET_ACCESS_KEY_ENV} are required "
            f"to use {location.uri()}"
        )
    region = (
        merged.get(S3_REGION_ENV)
        or merged.get(AWS_REGION_ENV)
        or merged.get(AWS_DEFAULT_REGION_ENV)
        or DEFAULT_AWS_REGION
    ).strip()
    endpoint_setting, endpoint_url = configured_s3_endpoint(merged)
    if endpoint_url:
        validate_s3_endpoint(endpoint_url, setting=endpoint_setting)
    return S3Config(
        location=location,
        credentials=S3Credentials(
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            session_token=merged.get(AWS_SESSION_TOKEN_ENV) or None,
        ),
        region=region,
        endpoint_url=endpoint_url or None,
    )


def _s3_location_from_env(
    *,
    uri: str | None,
    env: Mapping[str, str],
) -> S3Location | None:
    location_uri = (uri or env.get(REPORTS_S3_URI_ENV, "")).strip()
    if location_uri:
        return S3Location.parse(location_uri)
    bucket = env.get(AWS_S3_BUCKET_ENV, "").strip()
    if not bucket:
        return None
    if "/" in bucket:
        raise ValueError(
            f"{AWS_S3_BUCKET_ENV} must be a bucket name without a path; "
            f"use {AWS_S3_PREFIX_ENV} for the report prefix"
        )
    return S3Location(
        bucket=bucket,
        prefix=_normalize_s3_prefix(env.get(AWS_S3_PREFIX_ENV, "")),
    )


class S3Client:
    def __init__(self, config: S3Config, *, opener=None,
                 publication_response_limit: int | None = None) -> None:
        self._config = config
        self._opener = opener
        self._publication_response_limit = publication_response_limit

    def list_objects(self, location: S3Location | None = None) -> list[S3Object]:
        target = location or self._config.location
        objects: list[S3Object] = []
        continuation_token: str | None = None
        while True:
            query = {
                "list-type": "2",
                "prefix": target.prefix,
            }
            if continuation_token:
                query["continuation-token"] = continuation_token
            payload = self._request("GET", "", location=target, query=query)
            page, continuation_token = _parse_list_objects_response(payload)
            objects.extend(page)
            if not continuation_token:
                return objects

    def bucket_versioning_status(
        self,
        location: S3Location | None = None,
    ) -> str | None:
        target = location or self._config.location
        payload = self._request(
            "GET",
            "",
            location=S3Location(target.bucket),
            query={"versioning": ""},
        )
        return _parse_bucket_versioning_response(payload)

    def read_object(
        self,
        key: str,
        location: S3Location | None = None,
        *,
        version_id: str | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        query = {"versionId": version_id} if version_id is not None else None
        response_headers: dict[str, str] = {}
        body = self._request(
            "GET",
            key,
            location=location,
            query=query,
            response_headers=response_headers,
            max_bytes=max_bytes,
        )
        if (
            version_id is not None
            and response_headers.get("x-amz-version-id") != version_id
        ):
            raise S3Error("S3 GET returned a different object version than requested")
        return body

    def download_file(
        self,
        key: str,
        path: Path,
        location: S3Location | None = None,
        *,
        max_bytes: int | None = None,
        check: Callable[[], None] | None = None,
    ) -> None:
        self._request(
            "GET",
            key,
            location=location,
            destination=path,
            max_bytes=max_bytes,
            check=check,
        )

    def put_object(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str | None = None,
        location: S3Location | None = None,
    ) -> str | None:
        headers = {"Content-Type": content_type} if content_type else None
        response_headers: dict[str, str] = {}
        self._request(
            "PUT",
            key,
            location=location,
            body=body,
            headers=headers,
            response_headers=response_headers,
        )
        return response_headers.get("x-amz-version-id")

    def put_file(
        self,
        path: Path,
        key: str,
        *,
        content_type: str | None = None,
        location: S3Location | None = None,
        progress_observer: Callable[[dict[str, int]], None] | None = None,
        check: Callable[[], None] | None = None,
    ) -> str | None:
        """Observe request reads separately from S3-confirmed multipart parts.

        Each snapshot has observed_bytes and completed_parts. Multipart adds
        part_number and total_parts; observed_bytes resets for every request.
        Observer errors are ignored.
        """
        if check is not None:
            check()
        size = path.stat().st_size
        if size > MULTIPART_THRESHOLD_BYTES:
            return self._put_file_multipart(
                path,
                key,
                size,
                content_type=content_type,
                location=location,
                progress_observer=progress_observer,
                check=check,
            )
        return self._put_file_streamed(
            path,
            key,
            size,
            content_type=content_type,
            location=location,
            progress_observer=progress_observer,
            check=check,
        )

    def _put_file_streamed(
        self,
        path: Path,
        key: str,
        size: int,
        *,
        content_type: str | None = None,
        location: S3Location | None = None,
        progress_observer: Callable[[dict[str, int]], None] | None = None,
        check: Callable[[], None] | None = None,
    ) -> str | None:
        """PUT a file below the multipart threshold, streamed from disk.

        Sends Content-Length up front and streams the body from an open file
        handle instead of ``path.read_bytes()``, so resident memory stays
        bounded by the HTTP client's send buffer rather than the file size.
        Uses the UNSIGNED-PAYLOAD SigV4 sentinel so we don't have to read the
        whole file a second time just to compute a checksum.
        """
        headers = {"Content-Length": str(size)}
        if content_type:
            headers["Content-Type"] = content_type
        response_headers: dict[str, str] = {}
        def observe(count):
            if check is not None:
                check()
            _notify_upload_progress(progress_observer, observed_bytes=count, completed_parts=0)
        with path.open("rb") as handle:
            self._request(
                "PUT",
                key,
                location=location,
                body=handle,
                payload_hash=UNSIGNED_PAYLOAD,
                headers=headers,
                response_headers=response_headers,
                read_observer=observe if progress_observer is not None or check is not None else None,
                check=check,
            )
        return response_headers.get("x-amz-version-id")

    def _put_file_multipart(
        self,
        path: Path,
        key: str,
        size: int,
        *,
        content_type: str | None = None,
        location: S3Location | None = None,
        progress_observer: Callable[[dict[str, int]], None] | None = None,
        check: Callable[[], None] | None = None,
    ) -> str | None:
        """Upload a file above the multipart threshold in fixed-size chunks.

        CreateMultipartUpload -> UploadPart (one MULTIPART_CHUNK_SIZE_BYTES
        chunk resident at a time, never the whole file) -> CompleteMultipart
        Upload, with AbortMultipartUpload on any failure so a partial upload
        doesn't linger in the bucket as an unreferenced (but billed) object.
        """
        target = location or self._config.location
        total_parts = max(
            1, (size + MULTIPART_CHUNK_SIZE_BYTES - 1) // MULTIPART_CHUNK_SIZE_BYTES
        )
        upload_id = self._create_multipart_upload(
            key,
            content_type=content_type,
            location=target,
        )
        parts: list[tuple[int, str]] = []
        try:
            with path.open("rb") as handle:
                part_number = 1
                while True:
                    if check is not None:
                        check()
                    chunk = handle.read(MULTIPART_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    etag = self._upload_part(
                        key,
                        upload_id,
                        part_number,
                        chunk,
                        location=target,
                        total_parts=total_parts,
                        progress_observer=progress_observer,
                        check=check,
                    )
                    parts.append((part_number, etag))
                    part_number += 1
            if not parts:
                # S3 requires at least one part even for a zero-byte object.
                etag = self._upload_part(
                    key,
                    upload_id,
                    1,
                    b"",
                    location=target,
                    total_parts=total_parts,
                    progress_observer=progress_observer,
                    check=check,
                )
                parts.append((1, etag))
            if check is not None:
                check()
            return self._complete_multipart_upload(
                key,
                upload_id,
                parts,
                location=target,
            )
        except Exception:
            self._abort_multipart_upload(key, upload_id, location=target)
            raise

    def _create_multipart_upload(
        self,
        key: str,
        *,
        content_type: str | None,
        location: S3Location,
    ) -> str:
        headers = {"Content-Type": content_type} if content_type else None
        payload = self._request(
            "POST",
            key,
            location=location,
            query={"uploads": ""},
            headers=headers,
        )
        return _parse_create_multipart_upload_response(payload)

    def _upload_part(
        self,
        key: str,
        upload_id: str,
        part_number: int,
        chunk: bytes,
        *,
        location: S3Location,
        total_parts: int,
        progress_observer: Callable[[dict[str, int]], None] | None = None,
        check: Callable[[], None] | None = None,
    ) -> str:
        progress = {
            "observed_bytes": 0,
            "completed_parts": part_number - 1,
            "part_number": part_number,
            "total_parts": total_parts,
        }

        def observe(count: int) -> None:
            if check is not None:
                check()
            progress["observed_bytes"] = count
            _notify_upload_progress(progress_observer, **progress)

        response_headers: dict[str, str] = {}
        self._request(
            "PUT",
            key,
            location=location,
            query={"partNumber": str(part_number), "uploadId": upload_id},
            body=chunk,
            response_headers=response_headers,
            read_observer=observe if progress_observer is not None or check is not None else None,
            check=check,
        )
        etag = response_headers.get("etag")
        if not etag:
            raise S3Error(
                f"S3 UploadPart for {key} part {part_number} did not return an ETag"
            )
        progress["completed_parts"] = part_number
        _notify_upload_progress(progress_observer, **progress)
        return etag

    def _complete_multipart_upload(
        self,
        key: str,
        upload_id: str,
        parts: Sequence[tuple[int, str]],
        *,
        location: S3Location,
    ) -> str | None:
        response_headers: dict[str, str] = {}
        payload = self._request(
            "POST",
            key,
            location=location,
            query={"uploadId": upload_id},
            body=_complete_multipart_upload_xml(parts),
            headers={"Content-Type": "application/xml"},
            response_headers=response_headers,
        )
        _check_complete_multipart_upload_response(payload)
        return response_headers.get("x-amz-version-id")

    def _abort_multipart_upload(
        self,
        key: str,
        upload_id: str,
        *,
        location: S3Location,
    ) -> None:
        try:
            self._request(
                "DELETE",
                key,
                location=location,
                query={"uploadId": upload_id},
            )
        except S3Error:
            # Best-effort cleanup: don't let a failed abort mask the original
            # upload failure that triggered it.
            pass

    def _request(
        self,
        method: str,
        key: str,
        *,
        location: S3Location | None = None,
        query: Mapping[str, str] | None = None,
        body: bytes | bytearray | BinaryIO = b"",
        payload_hash: str | None = None,
        headers: Mapping[str, str] | None = None,
        destination: Path | None = None,
        max_bytes: int | None = None,
        response_headers: dict[str, str] | None = None,
        read_observer: Callable[[int], None] | None = None,
        check: Callable[[], None] | None = None,
    ) -> bytes:
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("max_bytes must be a nonnegative integer")
        request_config = self._config
        target = location or request_config.location
        for region_attempt in range(2):
            request_url, _host, _canonical_uri = _request_target(
                request_config, target, key, query=query,
            )
            resolved_payload_hash = _request_payload_hash(body, payload_hash)
            template = Request(request_url, data=body, headers=headers or {}, method=method)
            payload, redirect_region = self._request_with_retries(
                template, config=request_config, target=target, query=query or {},
                payload_hash=resolved_payload_hash, destination=destination,
                max_bytes=max_bytes, response_headers=response_headers,
                read_observer=read_observer, check=check,
                allow_redirect=region_attempt == 0 and isinstance(body, (bytes, bytearray)),
                control_response=method != "GET" or not key,
            )
            if redirect_region is None:
                return payload
            request_config = replace(request_config, region=redirect_region)
            if target.bucket == self._config.location.bucket:
                self._config = replace(self._config, region=redirect_region)
        raise AssertionError("S3 request exceeded its single region redirect")

    def _request_with_retries(
        self, template: Request, *, config: S3Config, target: S3Location,
        query: Mapping[str, str], payload_hash: str, destination: Path | None,
        max_bytes: int | None, response_headers: dict[str, str] | None,
        read_observer: Callable[[int], None] | None, check: Callable[[], None] | None,
        allow_redirect: bool, control_response: bool,
    ) -> tuple[bytes, str | None]:
        body_position, attempts = _request_replay_policy(template.get_method(), template.data)
        for attempt in range(attempts):
            _prepare_request_attempt(template.data, body_position, attempt, response_headers, check)
            request = _signed_request(template, config, query, payload_hash, read_observer)
            try:
                payload, error = self._read_response(
                    request, config=config, destination=destination, max_bytes=max_bytes,
                    response_headers=response_headers, check=check,
                    control_response=control_response,
                )
                if error is None:
                    return payload, None
                detail = payload.decode("utf-8", errors="replace").strip()
                redirect_region = _request_redirect_region(error, detail, config, allow_redirect)
                if redirect_region is not None:
                    return payload, redirect_region
                _check_http_retry(error, detail, request.get_method(), target, attempt + 1 == attempts)
            except _S3ControlError as exc:
                raise exc.original
            except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
                _check_transport_retry(exc, request.get_method(), target, attempt + 1 == attempts)
            time.sleep(2**attempt)
        raise AssertionError("S3 retry budget exhausted without a result")

    def _read_response(
        self, request: Request, *, config: S3Config, destination: Path | None,
        max_bytes: int | None, response_headers: dict[str, str] | None,
        check: Callable[[], None] | None, control_response: bool,
    ) -> tuple[bytes, HTTPError | None]:
        error = None
        try:
            response = (self._opener or urlopen)(request, timeout=config.timeout_seconds)
        except HTTPError as exc:
            response = error = exc
        limit = self._response_read_limit(max_bytes, error, control_response)
        with response:
            if error is None and response_headers is not None:
                response_headers.update(
                    (name.lower(), value.strip()) for name, value in response.headers.items()
                )
            if destination is not None and error is None:
                _write_response_file(response, destination, limit, check)
                return b"", None
            if error is not None and self._publication_response_limit is None:
                payload = response.read(max_bytes + 1 if max_bytes is not None else -1)
            else:
                payload = (b"".join(_response_chunks(response, limit, check))
                           if limit is not None else response.read())
                if error is None:
                    _require_complete_body(response, len(payload))
        return payload, error

    def _response_read_limit(self, max_bytes, error, control_response):
        limit = self._publication_response_limit
        if limit is None or (error is None and not control_response):
            return max_bytes
        return min(max_bytes, limit) if max_bytes is not None else limit


def _request_payload_hash(body: bytes | bytearray | BinaryIO, payload_hash: str | None) -> str:
    if payload_hash is not None:
        return payload_hash
    if isinstance(body, (bytes, bytearray)):
        return hashlib.sha256(body).hexdigest()
    raise S3Error("payload_hash is required for a streamed request body")


def _request_replay_policy(method: str, body: bytes | bytearray | BinaryIO) -> tuple[int | None, int]:
    is_streamed_body = not isinstance(body, (bytes, bytearray))
    body_position = body.tell() if is_streamed_body and body.seekable() else None
    # Replay PUTs only: multipart POSTs can commit despite a lost response.
    # Three retries wait 1, 2, and 4 seconds; streams must be rewindable.
    attempts = 4 if method == "PUT" and (not is_streamed_body or body_position is not None) else 1
    return body_position, attempts


def _prepare_request_attempt(body, body_position, attempt, response_headers, check):
    if check is not None:
        check()
    if attempt and body_position is not None:
        body.seek(body_position)
    if response_headers is not None:
        response_headers.clear()


def _signed_request(template, config, query, payload_hash, read_observer):
    method = template.get_method()
    body = template.data
    parsed = urlparse(template.full_url)
    signed_headers = _signed_headers(
        method, canonical_uri=parsed.path,
        query=query, host=parsed.netloc, payload_hash=payload_hash,
        headers=dict(template.header_items()), config=config,
    )
    # Decide replayability from the original body; observe only this send.
    request_body = _ObservedReader(body, read_observer) if read_observer is not None else body
    request = Request(
        template.full_url, data=request_body if method != "GET" else None,
        headers=signed_headers, method=method,
    )
    if (read_observer is not None and isinstance(body, (bytes, bytearray))
            and not request.has_header("Content-length")):
        request.add_unredirected_header("Content-Length", str(len(body)))
    return request


def _write_response_file(response, destination, limit, check):
    """Stream the body to a private sibling folder; replace ``destination`` only when complete.

    An interrupted or short download must neither truncate a file that was
    already there nor leave a partial one under the final name. The partial
    file is written inside an owner-only folder. A file being replaced keeps
    its mode, so a private file stays private; a new file follows the umask.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        info = os.lstat(destination)
        mode = stat.S_IMODE(info.st_mode) if stat.S_ISREG(info.st_mode) else None
    except OSError:
        mode = None
    received = 0
    with tempfile.TemporaryDirectory(prefix=".ovperf-download-", dir=destination.parent) as folder:
        partial = Path(folder) / "payload"
        with partial.open("xb") as output:
            for chunk in _response_chunks(response, limit, check):
                output.write(chunk)
                received += len(chunk)
        _require_complete_body(response, received)
        if mode is not None:
            os.chmod(partial, mode)
        os.replace(partial, destination)


def _require_complete_body(response, received: int) -> None:
    """Fail when the body is shorter than its Content-Length.

    http.client returns a short read silently when the connection drops, so a
    truncated object would otherwise look like a complete one.
    """
    headers = getattr(response, "headers", None)
    declared = headers.get("Content-Length") if headers is not None else None
    try:
        expected = int(declared) if declared is not None else None
    except (TypeError, ValueError):
        expected = None
    if expected is not None and received != expected:
        raise S3Error(f"S3 response ended after {received} of {expected} bytes")


def _request_redirect_region(error, detail, config, allow_redirect):
    region = _s3_redirect_region(error, detail)
    # Streams are exhausted by the first send; only byte bodies may redirect.
    if region and not config.endpoint_url and region != config.region and allow_redirect:
        return region
    return None


def _check_http_retry(error, detail, method, target, final_attempt):
    retryable = error.code in {408, 429, 500, 502, 503, 504}
    if error.code == 400:
        # S3 reports a transient socket timeout as HTTP 400.
        try:
            retryable = ElementTree.fromstring(detail).findtext("{*}Code") == "RequestTimeout"
        except ElementTree.ParseError:
            pass
    if final_attempt or not retryable:
        suffix = f": {detail}" if detail else ""
        raise S3Error(
            f"S3 {method} {target.uri()} failed with HTTP {error.code}{suffix}",
            status_code=error.code,
        ) from error


def _check_transport_retry(error, method, target, final_attempt):
    reason = error.reason if isinstance(error, URLError) else error
    if final_attempt or not isinstance(reason, (ConnectionError, TimeoutError, IncompleteRead)):
        raise S3Error(f"S3 {method} {target.uri()} failed: {reason}") from error


def _response_chunks(response, limit, check):
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("max_bytes must be a nonnegative integer")
    received = 0
    while True:
        _check_control(check)
        chunk = response.read(min(64 * 1024, limit - received + 1) if limit is not None else 1024**2)
        if not chunk:
            return
        received += len(chunk)
        if limit is not None and received > limit:
            raise S3Error("S3 object exceeds read byte limit", status_code=413)
        yield chunk


def upload_directory_to_s3(
    root: Path,
    *,
    base_dir: Path,
    location: S3Location,
    client: S3Client,
    excluded_filenames: Sequence[str] = (),
) -> S3UploadResult:
    # Entries are fnmatch patterns matched against each file's basename
    # (plain filenames still match exactly).
    excluded = tuple(excluded_filenames)
    root = root.resolve()
    base_dir = base_dir.resolve()
    try:
        root.relative_to(base_dir)
    except ValueError as exc:
        raise S3Error(f"upload root is outside base directory: {root}") from exc

    uploaded = 0
    for path in sorted(root.rglob("*")):
        if (
            path.is_symlink()
            or not path.is_file()
            or _excluded_filename(path.name, excluded)
        ):
            continue
        relative = path.resolve().relative_to(base_dir).as_posix()
        client.put_file(
            path,
            location.object_key(relative),
            content_type=_content_type_for_path(path),
            location=location,
        )
        uploaded += 1
    return S3UploadResult(
        destination_uri=location.uri(),
        file_count=uploaded,
    )


def _excluded_filename(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _dotenv_values(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        parsed = _parse_dotenv_line(line)
        if parsed is None:
            continue
        name, value = parsed
        values[name] = value
    return values


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].lstrip()
    name, separator, value = stripped.partition("=")
    if not separator:
        return None
    name = name.strip()
    if not name.isidentifier():
        return None
    value = value.strip()
    if not value:
        return name, ""
    try:
        parts = shlex.split(value, comments=True, posix=True)
    except ValueError:
        return name, value.strip("\"'")
    return name, " ".join(parts)


def _truthy_env(value: str | None) -> bool:
    return env_flag(value)


def _normalize_s3_prefix(value: str) -> str:
    if not value:
        return ""
    normalized = posixpath.normpath(value.strip("/"))
    if normalized in {"", "."}:
        return ""
    if normalized.startswith("../") or normalized == "..":
        raise ValueError(f"S3 prefix must not contain '..': {value!r}")
    return normalized


def _normalize_relative_key(value: str) -> str:
    if not value:
        return ""
    normalized = posixpath.normpath(value.strip("/"))
    if normalized in {"", "."}:
        return ""
    if normalized.startswith("../") or normalized == "..":
        raise ValueError(f"S3 key must not contain '..': {value!r}")
    return normalized


def _request_target(
    config: S3Config,
    location: S3Location,
    key: str,
    *,
    query: Mapping[str, str] | None = None,
) -> tuple[str, str, str]:
    object_key = _normalize_relative_key(key)
    canonical_query = _canonical_query(query or {})
    if config.endpoint_url:
        validate_s3_endpoint(config.endpoint_url)
        parsed = urlparse(config.endpoint_url)
        host = parsed.netloc
        endpoint_path = parsed.path.rstrip("/")
        canonical_uri = _canonical_uri(
            "/".join(
                part
                for part in [endpoint_path, location.bucket, object_key]
                if part
            )
        )
        url = f"{parsed.scheme}://{host}{canonical_uri}"
    else:
        host = f"{location.bucket}.s3.{config.region}.amazonaws.com"
        canonical_uri = _canonical_uri(object_key)
        url = f"https://{host}{canonical_uri}"
    if canonical_query:
        url = f"{url}?{canonical_query}"
    return url, host, canonical_uri


def _signed_headers(
    method: str,
    *,
    canonical_uri: str,
    query: Mapping[str, str],
    host: str,
    payload_hash: str,
    headers: Mapping[str, str],
    config: S3Config,
) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_scope = now.strftime("%Y%m%d")
    request_headers = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if config.credentials.session_token:
        request_headers["x-amz-security-token"] = config.credentials.session_token
    for name, value in headers.items():
        if value is not None:
            request_headers[name.lower()] = str(value).strip()

    signed_names = sorted(request_headers)
    canonical_headers = "".join(
        f"{name}:{_canonical_header_value(request_headers[name])}\n"
        for name in signed_names
    )
    signed_header_names = ";".join(signed_names)
    credential_scope = f"{date_scope}/{config.region}/s3/aws4_request"
    canonical_request = "\n".join(
        [
            method,
            canonical_uri,
            _canonical_query(query),
            canonical_headers,
            signed_header_names,
            payload_hash,
        ]
    )
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    signing_key = _signing_key(
        config.credentials.secret_access_key,
        date_scope=date_scope,
        region=config.region,
    )
    signature = hmac.new(
        signing_key,
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    request_headers["authorization"] = (
        "AWS4-HMAC-SHA256 "
        f"Credential={config.credentials.access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_header_names}, "
        f"Signature={signature}"
    )
    return {name.title(): value for name, value in request_headers.items()}


def _signing_key(secret_access_key: str, *, date_scope: str, region: str) -> bytes:
    date_key = _hmac(f"AWS4{secret_access_key}".encode("utf-8"), date_scope)
    date_region_key = _hmac(date_key, region)
    date_region_service_key = _hmac(date_region_key, "s3")
    return _hmac(date_region_service_key, "aws4_request")


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _canonical_uri(path: str) -> str:
    if not path:
        return "/"
    return "/" + quote(path.lstrip("/"), safe="/-_.~")


def _canonical_query(query: Mapping[str, str]) -> str:
    pairs: list[tuple[str, str]] = []
    for name, value in query.items():
        pairs.append((_aws_quote(name), _aws_quote(value)))
    return "&".join(f"{name}={value}" for name, value in sorted(pairs))


def _aws_quote(value: object) -> str:
    return quote(str(value), safe="-_.~")


def _canonical_header_value(value: str) -> str:
    return " ".join(value.strip().split())


def _s3_redirect_region(error: HTTPError, detail: str) -> str | None:
    region = error.headers.get("x-amz-bucket-region")
    if region:
        return region.strip() or None
    if not detail:
        return None
    try:
        root = ElementTree.fromstring(detail)
    except ElementTree.ParseError:
        return None
    region = root.findtext(".//{*}Region")
    if region:
        return region.strip() or None
    endpoint = root.findtext(".//{*}Endpoint")
    return _s3_region_from_endpoint(endpoint or "")


def _s3_region_from_endpoint(endpoint: str) -> str | None:
    normalized = endpoint.strip().lower()
    for marker in (".s3.", ".s3-", "s3.", "s3-"):
        if marker not in normalized:
            continue
        suffix = normalized.split(marker, 1)[1]
        region = suffix.split(".", 1)[0]
        if region and region != "amazonaws":
            return region
    return None


def _parse_list_objects_response(payload: bytes) -> tuple[list[S3Object], str | None]:
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise S3Error(f"could not parse S3 list response: {exc}") from exc
    objects: list[S3Object] = []
    for contents in root.findall(".//{*}Contents"):
        key = contents.findtext("{*}Key")
        if not key:
            continue
        size_text = contents.findtext("{*}Size")
        try:
            size = int(size_text) if size_text is not None else None
        except ValueError:
            size = None
        objects.append(S3Object(key=key, size=size))
    continuation_token = root.findtext(".//{*}NextContinuationToken")
    return objects, continuation_token or None


def _parse_create_multipart_upload_response(payload: bytes) -> str:
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise S3Error(
            f"could not parse S3 CreateMultipartUpload response: {exc}"
        ) from exc
    upload_id = root.findtext(".//{*}UploadId")
    if not upload_id:
        raise S3Error("S3 CreateMultipartUpload response did not include an UploadId")
    return upload_id


def _check_complete_multipart_upload_response(payload: bytes) -> None:
    """Raise unless CompleteMultipartUpload actually completed the object.

    S3 can answer this call with HTTP 200 and an <Error> document when the
    completion fails after the response started, so the status alone does
    not prove that the object exists. An empty body carries no such evidence
    and is accepted, as before, for stores that send none.
    """
    if not payload.strip():
        return
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise S3Error(f"could not parse S3 CompleteMultipartUpload response: {exc}") from exc
    name = root.tag.rsplit("}", 1)[-1]
    if name == "Error":
        code = (root.findtext("{*}Code") or root.findtext("Code") or "unknown").strip()
        raise S3Error(f"S3 CompleteMultipartUpload failed with {code}")
    if name != "CompleteMultipartUploadResult":
        raise S3Error(f"unexpected S3 CompleteMultipartUpload response <{name}>")


def _complete_multipart_upload_xml(parts: Sequence[tuple[int, str]]) -> bytes:
    root = ElementTree.Element("CompleteMultipartUpload")
    for part_number, etag in parts:
        part_element = ElementTree.SubElement(root, "Part")
        ElementTree.SubElement(part_element, "PartNumber").text = str(part_number)
        ElementTree.SubElement(part_element, "ETag").text = etag
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _parse_bucket_versioning_response(payload: bytes) -> str | None:
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise S3Error(f"could not parse S3 versioning response: {exc}") from exc
    status = root.findtext(".//{*}Status")
    return status.strip() if status and status.strip() else None


def _content_type_for_path(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "application/json"
    if suffix in {".txt", ".log", ".md"}:
        return "text/plain; charset=utf-8"
    if suffix == ".zip":
        return "application/zip"
    return None
