# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import errno
import hashlib
import os
import stat
import tempfile
import time
from datetime import datetime, timezone
from email.message import Message
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from xml.etree import ElementTree

import pytest

from ovperf.assets import (
    ASSET_CACHE_DIR_ENV,
    DownloadedPerfAsset,
    PerfAssetDownload,
    download_perf_asset,
)
from ovperf.s3 import (
    AWS_ACCESS_KEY_ID_ENV,
    AWS_DEFAULT_REGION_ENV,
    AWS_REGION_ENV,
    AWS_S3_BUCKET_ENV,
    AWS_S3_PREFIX_ENV,
    AWS_SECRET_ACCESS_KEY_ENV,
    REPORTS_S3_URI_ENV,
    S3Client,
    S3Config,
    S3Credentials,
    S3Error,
    S3Location,
    S3Object,
    S3UploadResult,
    s3_config_from_env,
    upload_directory_to_s3,
)


def test_s3_config_loads_report_uri_and_credentials_from_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REPORTS_S3_URI_ENV, raising=False)
    monkeypatch.delenv(AWS_ACCESS_KEY_ID_ENV, raising=False)
    monkeypatch.delenv(AWS_SECRET_ACCESS_KEY_ENV, raising=False)
    monkeypatch.delenv(AWS_REGION_ENV, raising=False)
    monkeypatch.delenv(AWS_DEFAULT_REGION_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "OVPERF_REPORTS_S3_URI=s3://perf-bucket/service-results",
                "AWS_ACCESS_KEY_ID=dotenv-key",
                "AWS_SECRET_ACCESS_KEY='dotenv secret'",
                "AWS_REGION=ap-southeast-2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = s3_config_from_env(dotenv_path=dotenv)

    assert config is not None
    assert config.location == S3Location("perf-bucket", "service-results")
    assert config.credentials.access_key_id == "dotenv-key"
    assert config.credentials.secret_access_key == "dotenv secret"
    assert config.region == "ap-southeast-2"


def test_s3_config_loads_bucket_prefix_and_credentials_from_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REPORTS_S3_URI_ENV, raising=False)
    monkeypatch.delenv(AWS_S3_BUCKET_ENV, raising=False)
    monkeypatch.delenv(AWS_S3_PREFIX_ENV, raising=False)
    monkeypatch.delenv(AWS_ACCESS_KEY_ID_ENV, raising=False)
    monkeypatch.delenv(AWS_SECRET_ACCESS_KEY_ENV, raising=False)
    monkeypatch.delenv(AWS_REGION_ENV, raising=False)
    monkeypatch.delenv(AWS_DEFAULT_REGION_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "AWS_ACCESS_KEY_ID=dotenv-key",
                "AWS_SECRET_ACCESS_KEY='dotenv secret'",
                "AWS_REGION=ap-southeast-2",
                "AWS_S3_BUCKET=perf-bucket",
                "AWS_S3_PREFIX=/service-results/",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = s3_config_from_env(dotenv_path=dotenv)

    assert config is not None
    assert config.location == S3Location("perf-bucket", "service-results")
    assert config.credentials.access_key_id == "dotenv-key"
    assert config.credentials.secret_access_key == "dotenv secret"
    assert config.region == "ap-southeast-2"


def test_s3_config_report_uri_overrides_bucket_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REPORTS_S3_URI_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "AWS_ACCESS_KEY_ID=dotenv-key",
                "AWS_SECRET_ACCESS_KEY=dotenv-secret",
                "AWS_S3_BUCKET=perf-bucket",
                "AWS_S3_PREFIX=service-results",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    config = s3_config_from_env(
        uri="s3://override-bucket/dashboard-results",
        dotenv_path=dotenv,
    )

    assert config is not None
    assert config.location == S3Location("override-bucket", "dashboard-results")


def test_upload_directory_to_s3_preserves_relative_folder_structure(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "service-results"
    run_dir = base_dir / "nightly" / "run-1"
    report_dir = run_dir / "report" / "artifacts"
    report_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text("{}", encoding="utf-8")
    (report_dir / "stdout.txt").write_text("ok\n", encoding="utf-8")
    (report_dir / "omni_env.sh").write_text("export SECRET=value\n", encoding="utf-8")
    client = _RecordingS3Client()

    result = upload_directory_to_s3(
        run_dir,
        base_dir=base_dir,
        location=S3Location("perf-bucket", "service-results"),
        client=client,  # type: ignore[arg-type]
        excluded_filenames=("omni_env.sh",),
    )

    assert result == S3UploadResult(
        destination_uri="s3://perf-bucket/service-results",
        file_count=2,
    )
    assert client.uploads == [
        (
            run_dir / "metadata.json",
            "service-results/nightly/run-1/metadata.json",
            "application/json",
        ),
        (
            report_dir / "stdout.txt",
            "service-results/nightly/run-1/report/artifacts/stdout.txt",
            "text/plain; charset=utf-8",
        ),
    ]


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "url-error"])
def test_s3_client_retries_broken_pipe_put_without_changing_request(
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
) -> None:
    requests = []
    sleeps = []
    dates = iter([datetime(2026, 10, 19, second=n, tzinfo=timezone.utc) for n in (0, 1)])

    class Clock:
        @staticmethod
        def now(tz):
            return next(dates)

    def fake_urlopen(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            error = BrokenPipeError(errno.EPIPE, "Broken pipe")
            raise URLError(error) if wrapped else error
        return _Response(b"")

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    monkeypatch.setattr("ovperf.s3.time.sleep", sleeps.append)
    monkeypatch.setattr("ovperf.s3.datetime", Clock)
    body = b'{"status":"passed"}'
    client = S3Client(
        S3Config(
            S3Location("perf-bucket", "reports"),
            S3Credentials("key", "secret"),
        )
    )

    client.put_object(
        "reports/run-1/metadata.json",
        body,
        content_type="application/json",
    )

    assert len(requests) == 2
    assert requests[0] is not requests[1]
    assert [request.get_method() for request in requests] == ["PUT", "PUT"]
    assert requests[0].full_url == requests[1].full_url
    assert [request.data for request in requests] == [body, body]
    assert [request.get_header("Content-type") for request in requests] == [
        "application/json",
        "application/json",
    ]
    assert requests[0].get_header("X-amz-date") != requests[1].get_header("X-amz-date")
    assert requests[0].get_header("Authorization") != requests[1].get_header("Authorization")
    assert sleeps == [1]


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "url-error"])
@pytest.mark.parametrize("failures,delays,error", [
    (("pipe", 503, 503), [1, 2, 4], None),
    (("pipe", 429, 429), [1, 2, 4], None),
    (("pipe", "request_timeout", "request_timeout"), [1, 2, 4], None),
    (("reset", "reset", "pipe"), [1, 2, 4], None),
    (("redirect", "pipe", "pipe", "pipe"), [1, 2, 4], None),
    (("pipe", "pipe", "pipe", "redirect", "pipe", "pipe", "pipe"), [1, 2, 4] * 2, None),
    (("pipe", "pipe", "pipe", "redirect", "pipe", "pipe", "pipe", "pipe"), [1, 2, 4] * 2, "Broken pipe"),
    (("redirect", "pipe", "redirect"), [1], "HTTP 301"),
])
def test_s3_client_preserves_retry_policy_with_mixed_errors_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
    failures,
    delays,
    error,
) -> None:
    requests = []
    sleeps = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        if len(requests) > len(failures):
            return _Response(b"")
        failure = failures[len(requests) - 1]
        if failure == "redirect":
            headers = Message()
            headers["x-amz-bucket-region"] = "us-west-2" if failures[:len(requests)].count("redirect") == 1 else "eu-west-1"
            raise HTTPError(
                request.full_url,
                301,
                "Moved Permanently",
                headers,
                BytesIO(b"<Error><Code>PermanentRedirect</Code></Error>"),
            )
        if isinstance(failure, int):
            raise HTTPError(request.full_url, failure, "Transient", Message(), BytesIO(b""))
        if failure == "request_timeout":
            raise HTTPError(request.full_url, 400, "Bad Request", Message(),
                            BytesIO(b"<Error><Code>RequestTimeout</Code></Error>"))
        if failure == "reset":
            raise ConnectionResetError("Connection reset")
        broken_pipe = BrokenPipeError(errno.EPIPE, "Broken pipe")
        raise URLError(broken_pipe) if wrapped else broken_pipe

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    monkeypatch.setattr("ovperf.s3.time.sleep", sleeps.append)
    client = S3Client(
        S3Config(
            S3Location("perf-bucket", "reports"),
            S3Credentials("key", "secret"),
        )
    )

    if error is not None:
        with pytest.raises(S3Error, match=error):
            client.put_object("metadata.json", b"{}")
    else:
        client.put_object("metadata.json", b"{}")

    assert len(requests) == (len(failures) + 1 if error is None else len(failures))
    assert all(request.data == b"{}" for request in requests)
    assert all(request.get_method() == "PUT" for request in requests)
    assert all(request.full_url.endswith("/metadata.json") for request in requests)
    if "redirect" in failures:
        first_redirect = failures.index("redirect")
        assert all("s3.us-east-1.amazonaws.com" in request.full_url for request in requests[:first_redirect + 1])
        assert all("s3.us-west-2.amazonaws.com" in request.full_url for request in requests[first_redirect + 1:])
    assert sleeps == delays


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_s3_client_does_not_retry_broken_pipe_for_non_put(
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
    method: str,
) -> None:
    requests, sleeps = [], []

    def fake_urlopen(request, timeout):
        requests.append(request)
        error = BrokenPipeError(errno.EPIPE, "Broken pipe")
        raise URLError(error) if wrapped else error

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    monkeypatch.setattr("ovperf.s3.time.sleep", sleeps.append)
    client = S3Client(
        S3Config(
            S3Location("perf-bucket", "reports"),
            S3Credentials("key", "secret"),
        )
    )

    with pytest.raises(S3Error, match="Broken pipe"):
        client._request(method, "metadata.json")

    assert len(requests) == 1
    assert sleeps == []


def test_s3_client_retries_bucket_region_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            headers = Message()
            headers["x-amz-bucket-region"] = "us-west-2"
            raise HTTPError(
                request.full_url,
                301,
                "Moved Permanently",
                headers,
                BytesIO(b"<Error><Code>PermanentRedirect</Code></Error>"),
            )
        return _Response(
            b"""<?xml version="1.0" encoding="UTF-8"?>
            <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
              <Contents><Key>reports/ovperf-report.json</Key><Size>2</Size></Contents>
            </ListBucketResult>"""
        )

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    objects = client.list_objects()
    second_objects = client.list_objects()

    assert objects == [S3Object("reports/ovperf-report.json", 2)]
    assert second_objects == objects
    assert len(requests) == 3
    assert "perf-bucket.s3.us-east-1.amazonaws.com" in requests[0].full_url
    assert "perf-bucket.s3.us-west-2.amazonaws.com" in requests[1].full_url
    assert "perf-bucket.s3.us-west-2.amazonaws.com" in requests[2].full_url


def test_s3_client_uses_redirect_endpoint_when_region_header_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            raise HTTPError(
                request.full_url,
                301,
                "Moved Permanently",
                Message(),
                BytesIO(
                    b"""<?xml version="1.0" encoding="UTF-8"?>
                    <Error>
                      <Code>PermanentRedirect</Code>
                      <Endpoint>perf-bucket.s3-us-west-2.amazonaws.com</Endpoint>
                    </Error>"""
                ),
            )
        return _Response(
            b"""<?xml version="1.0" encoding="UTF-8"?>
            <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
            </ListBucketResult>"""
        )

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    assert client.list_objects() == []
    assert "perf-bucket.s3.us-west-2.amazonaws.com" in requests[1].full_url


def test_s3_client_reads_bucket_versioning_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return _Response(
            b"""<?xml version="1.0" encoding="UTF-8"?>
            <VersioningConfiguration xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
              <Status>Enabled</Status>
            </VersioningConfiguration>"""
        )

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    assert client.bucket_versioning_status() == "Enabled"
    assert requests[0].full_url.endswith("/?versioning=")


def test_s3_client_put_object_returns_version_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request, timeout):
        headers = Message()
        headers["x-amz-version-id"] = "report-version-1"
        return _Response(b"", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    assert (
        client.put_object("reports/report.json", b"{}") == "report-version-1"
    )


def test_s3_client_reads_exact_object_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        headers = Message()
        headers["x-amz-version-id"] = "version/1+"
        return _Response(b"versioned report", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    assert (
        client.read_object("reports/report.json", version_id="version/1+")
        == b"versioned report"
    )
    assert requests[0].full_url.endswith(
        "/reports/report.json?versionId=version%2F1%2B"
    )


def test_s3_client_bounded_read_stops_after_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    class BoundedResponse(_Response):
        def read(self, amount=-1):
            assert amount == 9
            return super().read(amount)
    monkeypatch.setattr("ovperf.s3.urlopen", lambda request, timeout: BoundedResponse(b"0123456789"))
    client = S3Client(S3Config(location=S3Location("perf-bucket", "reports"),
                               credentials=S3Credentials("key", "secret")))
    with pytest.raises(S3Error, match="byte limit"):
        client.read_object("reports/page.js", max_bytes=8)


def test_s3_client_bounded_read_limits_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    class BoundedErrorBody(BytesIO):
        def read(self, amount=-1):
            assert amount == 9
            return super().read(amount)

    def fail(request, timeout):
        raise HTTPError(request.full_url, 403, "Forbidden", Message(),
                        BoundedErrorBody(b"0123456789"))

    monkeypatch.setattr("ovperf.s3.urlopen", fail)
    client = S3Client(S3Config(location=S3Location("perf-bucket", "reports"),
                               credentials=S3Credentials("key", "secret")))
    with pytest.raises(S3Error, match="HTTP 403"):
        client.read_object("reports/page.js", max_bytes=8)


def test_s3_client_rejects_mismatched_object_version_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request, timeout):
        headers = Message()
        headers["x-amz-version-id"] = "different-version"
        return _Response(b"wrong version", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    with pytest.raises(S3Error, match="different object version"):
        client.read_object("reports/report.json", version_id="expected-version")


def test_s3_client_download_file_writes_response_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return _Response(b"asset bytes")

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "assets/gb300.usd"),
            credentials=S3Credentials("key", "secret"),
        )
    )
    destination = tmp_path / "downloads" / "gb300.usd"

    client.download_file("assets/gb300.usd", destination)

    assert destination.read_bytes() == b"asset bytes"
    assert len(requests) == 1
    assert requests[0].full_url.endswith("/assets/gb300.usd")


@pytest.mark.parametrize("mode", ["object", "file", "observed_file", "multipart"])
@pytest.mark.parametrize("failure", ["broken_pipe", "wrapped_broken_pipe", "reset", "wrapped_reset", "timeout", "incomplete", "request_timeout", "namespaced_request_timeout", 408, 429, 500, 502, 503, 504])
@pytest.mark.parametrize("failures", [2, 3, 4])
def test_upload_retries_transient_failures_with_backoff(
    tmp_path, monkeypatch, mode, failure, failures,
):
    source = tmp_path / "report.json"
    source.write_bytes(b"01234567")
    events, delays, methods, requests = [], [], [], []
    broken_pipe = failure in {"broken_pipe", "wrapped_broken_pipe"}
    if mode == "multipart":
        monkeypatch.setattr("ovperf.s3.MULTIPART_THRESHOLD_BYTES", 3)
        monkeypatch.setattr("ovperf.s3.MULTIPART_CHUNK_SIZE_BYTES", 4)
    monkeypatch.setattr(time, "sleep", delays.append)

    def fake_urlopen(request, timeout):
        method = request.get_method()
        methods.append(method)
        headers = Message()
        headers["x-amz-version-id"] = "v1"
        if method == "POST" and "uploads=" in request.full_url:
            return _Response(b"<InitiateMultipartUploadResult><UploadId>u1</UploadId></InitiateMultipartUploadResult>")
        if method != "PUT":
            return _Response(b"", headers=headers)
        part_one = mode == "multipart" and "partNumber=1&" in request.full_url
        expected = b"0123" if part_one else b"4567" if mode == "multipart" else b"01234567"
        observed = mode in {"observed_file", "multipart"}
        if observed:
            assert events[-1]["observed_bytes"] == 0
            completed_parts = 1 if mode == "multipart" and not part_one else 0
            assert events[-1]["completed_parts"] == completed_parts
        if mode == "object":
            assert request.data == expected
        else:
            assert request.data.read(2) == expected[:2]
        if not part_one:
            requests.append(request)
            assert len(requests) <= 4, "retry budget must be bounded"
            if len(requests) <= failures:
                if isinstance(failure, int):
                    raise HTTPError(request.full_url, failure, "Transient", Message(), BytesIO(b"retry later"))
                if failure in {"request_timeout", "namespaced_request_timeout"}:
                    namespace = ' xmlns="http://s3.amazonaws.com/doc/2006-03-01/"' if failure == "namespaced_request_timeout" else ""
                    detail = f"<Error{namespace}><Code>RequestTimeout</Code></Error>".encode()
                    raise HTTPError(request.full_url, 400, "Bad Request", Message(), BytesIO(detail))
                if failure == "timeout":
                    raise TimeoutError("timed out")
                if failure == "incomplete":
                    raise IncompleteRead(b"", 1)
                if broken_pipe:
                    error = BrokenPipeError(errno.EPIPE, "Broken pipe")
                    raise URLError(error) if failure == "wrapped_broken_pipe" else error
                error = ConnectionResetError(104, "Connection reset by peer")
                raise URLError(error) if failure == "wrapped_reset" else error
        if mode != "object":
            assert request.data.read() == expected[2:]
        headers["etag"] = '"part-etag"'
        return _Response(b"", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))

    def upload():
        if mode == "object":
            return client.put_object("report.json", b"01234567")
        return client.put_file(source, "report.json", progress_observer=events.append if mode != "file" else None)

    if failures == 4:
        with pytest.raises(S3Error) as caught:
            upload()
        expected_status = failure if isinstance(failure, int) else None
        if failure in {"request_timeout", "namespaced_request_timeout"}:
            expected_status = 400
        assert caught.value.status_code == expected_status
        assert caught.value.__cause__ is not None
        assert delays == [1, 2, 4]
        if mode == "multipart":
            assert methods == ["POST", "PUT", "PUT", "PUT", "PUT", "PUT", "DELETE"]
    else:
        assert upload() == "v1"
        assert delays == [1, 2, 4][:failures]
        if mode == "multipart":
            assert methods == ["POST", "PUT"] + ["PUT"] * (failures + 1) + ["POST"]
            assert events[-1]["completed_parts"] == 2
    assert len(requests) == (4 if failures == 4 else failures + 1)
    assert len({request.full_url for request in requests}) == 1


@pytest.mark.parametrize("method,failure,detail", [
    ("PUT", 400, b"not XML"),
    ("PUT", 400, b"<Error><Code>AccessDenied</Code><Message>RequestTimeout</Message></Error>"),
    ("PUT", 400, b"<Error><Message>RequestTimeout</Message></Error>"),
    ("PUT", 400, b"<Error><Code>RequestTimeout</Code>"),
    ("PUT", 403, b"denied"),
    ("PUT", 404, b"denied"),
    ("PUT", "permission", b""),
    ("POST", 400, b"<Error><Code>RequestTimeout</Code></Error>"),
    ("POST", 503, b"retry later"),
    ("POST", "reset", b""),
])
def test_request_does_not_retry_permanent_errors_or_posts(monkeypatch, method, failure, detail):
    requests, delays = [], []
    monkeypatch.setattr(time, "sleep", delays.append)

    def fail(request, timeout):
        requests.append(request)
        if isinstance(failure, int):
            raise HTTPError(request.full_url, failure, "Error", Message(), BytesIO(detail))
        if failure == "permission":
            raise URLError(PermissionError("denied"))
        raise URLError(ConnectionResetError(104, "Connection reset by peer"))

    monkeypatch.setattr("ovperf.s3.urlopen", fail)
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))
    with pytest.raises(S3Error):
        client._request(method, "report.json", body=b"{}")
    assert len(requests) == 1
    assert delays == []


@pytest.mark.parametrize("seekable", [True, False])
@pytest.mark.parametrize("failure", [ConnectionResetError, BrokenPipeError])
def test_request_replays_only_seekable_streams_from_the_starting_offset(monkeypatch, seekable, failure):
    class Body(BytesIO):
        def seekable(self):
            return seekable

    body = Body(b"skip:payload")
    body.seek(5)
    attempts, delays = [], []
    monkeypatch.setattr(time, "sleep", delays.append)

    def fake_urlopen(request, timeout):
        attempts.append(request.data.read())
        if len(attempts) == 1:
            raise URLError(failure("transport failed"))
        return _Response(b"")

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))
    if seekable:
        assert client._request("PUT", "report.json", body=body, payload_hash="UNSIGNED-PAYLOAD") == b""
        assert attempts == [b"payload", b"payload"]
        assert delays == [1]
    else:
        with pytest.raises(S3Error):
            client._request("PUT", "report.json", body=body, payload_hash="UNSIGNED-PAYLOAD")
        assert attempts == [b"payload"]
        assert delays == []


def test_put_file_streams_small_file_as_a_single_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_read_bytes(self: Path) -> bytes:  # pragma: no cover - assertion only
        raise AssertionError("put_file must not buffer the whole file via read_bytes()")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    content = b"small report body"
    source = tmp_path / "report.json"
    source.write_bytes(content)

    requests = []
    bodies = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        # The body must still be an open, readable file handle at this point
        # (streamed), not bytes already read into memory up front.
        assert hasattr(request.data, "read")
        bodies.append(request.data.read())
        headers = Message()
        headers["x-amz-version-id"] = "v1"
        return _Response(b"", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    version_id = client.put_file(source, "reports/report.json")

    assert version_id == "v1"
    assert len(requests) == 1
    assert requests[0].get_method() == "PUT"
    assert requests[0].get_header("Content-length") == str(len(content))
    assert requests[0].get_header("X-amz-content-sha256") == "UNSIGNED-PAYLOAD"
    assert bodies == [content]


@pytest.mark.parametrize(
    "observer_raises,redirect", [(False, False), (True, False), (False, True)]
)
def test_put_file_observes_single_put_reads_before_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observer_raises: bool,
    redirect: bool,
) -> None:
    source = tmp_path / "report.json"
    source.write_bytes(b"01234567")
    events = []
    requests = []

    def observe(progress):
        events.append(progress)
        if observer_raises:
            raise RuntimeError("observer failed")

    def fake_urlopen(request, timeout):
        requests.append(request)
        assert events[-1] == {"observed_bytes": 0, "completed_parts": 0}
        assert request.data.read(4) == b"0123"
        assert events[-1] == {"observed_bytes": 4, "completed_parts": 0}
        assert request.data.read(4) == b"4567"
        assert events[-1] == {"observed_bytes": 8, "completed_parts": 0}
        headers = Message()
        if redirect:
            headers["x-amz-bucket-region"] = "us-west-2"
            raise HTTPError(request.full_url, 301, "Moved", headers, BytesIO(b""))
        headers["x-amz-version-id"] = "v1"
        return _Response(b"", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(S3Location("perf-bucket"), S3Credentials("key", "secret"))
    )

    if redirect:
        with pytest.raises(S3Error, match="HTTP 301"):
            client.put_file(source, "report.json", progress_observer=observe)
    else:
        assert client.put_file(source, "report.json", progress_observer=observe) == "v1"

    assert len(requests) == 1
    assert requests[0].get_header("Content-length") == "8"
    assert requests[0].get_header("X-amz-content-sha256") == "UNSIGNED-PAYLOAD"
    assert [event["observed_bytes"] for event in events] == [0, 4, 8]


@pytest.mark.parametrize(
    "observer_raises,redirect", [(False, False), (True, False), (False, True)]
)
def test_put_file_observes_multipart_reads_and_confirmed_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observer_raises: bool,
    redirect: bool,
) -> None:
    monkeypatch.setattr("ovperf.s3.MULTIPART_THRESHOLD_BYTES", 3)
    monkeypatch.setattr("ovperf.s3.MULTIPART_CHUNK_SIZE_BYTES", 4)
    source = tmp_path / "capture.nsys-rep"
    source.write_bytes(b"01234567")
    events = []
    part_requests = []

    def observe(progress):
        events.append(progress)
        if observer_raises:
            raise RuntimeError("observer failed")

    def fake_urlopen(request, timeout):
        if "uploads=" in request.full_url:
            return _Response(
                b"<InitiateMultipartUploadResult><UploadId>u1</UploadId>"
                b"</InitiateMultipartUploadResult>"
            )
        if request.get_method() == "PUT":
            part_requests.append(request)
            part_number = int(request.full_url.split("partNumber=")[1].split("&")[0])
            content = b"0123" if part_number == 1 else b"4567"
            expected = {
                "observed_bytes": 0,
                "completed_parts": part_number - 1,
                "part_number": part_number,
                "total_parts": 2,
            }
            assert events[-1] == expected
            assert request.get_header("Content-length") == "4"
            assert request.get_header("X-amz-content-sha256") == hashlib.sha256(
                content
            ).hexdigest()
            assert request.data.read(2) == content[:2]
            assert events[-1] == {**expected, "observed_bytes": 2}
            assert request.data.read(2) == content[2:]
            assert events[-1] == {**expected, "observed_bytes": 4}
            headers = Message()
            if redirect and len(part_requests) == 1:
                headers["x-amz-bucket-region"] = "us-west-2"
                raise HTTPError(request.full_url, 301, "Moved", headers, BytesIO(b""))
            headers["etag"] = f'"etag-{part_number}"'
            return _Response(b"", headers=headers)
        assert request.get_method() == "POST"
        assert events[-1] == {
            "observed_bytes": 4,
            "completed_parts": 2,
            "part_number": 2,
            "total_parts": 2,
        }
        headers = Message()
        headers["x-amz-version-id"] = "final-version"
        return _Response(b"", headers=headers)

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(S3Location("perf-bucket"), S3Credentials("key", "secret"))
    )

    assert (
        client.put_file(source, "capture.nsys-rep", progress_observer=observe)
        == "final-version"
    )

    assert len(part_requests) == (3 if redirect else 2)
    assert events[0] == {
        "observed_bytes": 0,
        "completed_parts": 0,
        "part_number": 1,
        "total_parts": 2,
    }
    if redirect:
        assert "s3.us-west-2.amazonaws.com" in part_requests[1].full_url


def test_put_file_multipart_uploads_large_file_in_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ovperf.s3.MULTIPART_THRESHOLD_BYTES", 10)
    monkeypatch.setattr("ovperf.s3.MULTIPART_CHUNK_SIZE_BYTES", 4)

    def fail_read_bytes(self: Path) -> bytes:  # pragma: no cover - assertion only
        raise AssertionError("multipart put_file must not buffer the whole file")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    content = b"0123456789abcde"  # 15 bytes -> 4 parts of size 4,4,4,3
    source = tmp_path / "capture.nsys-rep"
    source.write_bytes(content)

    calls = []
    part_bodies = []

    def fake_urlopen(request, timeout):
        method = request.get_method()
        url = request.full_url
        calls.append((method, url))
        if method == "POST" and "uploads=" in url:
            return _Response(
                b"""<?xml version="1.0" encoding="UTF-8"?>
                <InitiateMultipartUploadResult>
                  <UploadId>upload-123</UploadId>
                </InitiateMultipartUploadResult>"""
            )
        if method == "PUT" and "partNumber=" in url:
            part_bodies.append(request.data)
            part_number = url.split("partNumber=")[1].split("&")[0]
            headers = Message()
            headers["etag"] = f'"etag-{part_number}"'
            return _Response(b"", headers=headers)
        if method == "POST" and "uploadId=" in url:
            headers = Message()
            headers["x-amz-version-id"] = "final-version"
            return _Response(b"", headers=headers)
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    version_id = client.put_file(source, "reports/capture.nsys-rep")

    assert version_id == "final-version"
    assert part_bodies == [b"0123", b"4567", b"89ab", b"cde"]
    methods = [method for method, _ in calls]
    assert methods == ["POST", "PUT", "PUT", "PUT", "PUT", "POST"]
    assert not any(method == "DELETE" for method in methods)


def test_put_file_multipart_aborts_on_part_upload_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    monkeypatch.setattr("ovperf.s3.MULTIPART_THRESHOLD_BYTES", 10)
    monkeypatch.setattr("ovperf.s3.MULTIPART_CHUNK_SIZE_BYTES", 4)

    source = tmp_path / "capture.nsys-rep"
    source.write_bytes(b"0123456789abcde")

    calls = []
    events = []

    def fake_urlopen(request, timeout):
        method = request.get_method()
        url = request.full_url
        calls.append((method, url))
        if method == "POST" and "uploads=" in url:
            return _Response(
                b"""<?xml version="1.0" encoding="UTF-8"?>
                <InitiateMultipartUploadResult>
                  <UploadId>upload-123</UploadId>
                </InitiateMultipartUploadResult>"""
            )
        if method == "PUT" and "partNumber=" in url:
            assert request.data.read(2) == b"01"
            raise HTTPError(url, 500, "Internal Server Error", Message(), BytesIO(b""))
        if method == "DELETE" and "uploadId=" in url:
            return _Response(b"")
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr("ovperf.s3.urlopen", fake_urlopen)
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket", "reports"),
            credentials=S3Credentials("key", "secret"),
        )
    )

    with pytest.raises(S3Error):
        client.put_file(
            source, "reports/capture.nsys-rep", progress_observer=events.append
        )

    assert events[-1] == {
        "observed_bytes": 2,
        "completed_parts": 0,
        "part_number": 1,
        "total_parts": 4,
    }
    methods = [method for method, _ in calls]
    assert methods[0] == "POST"
    assert methods.count("PUT") == 4
    assert delays == [1, 2, 4]
    assert "DELETE" in methods
    assert not any(method == "POST" and "uploadId=" in url for method, url in calls[1:])


def test_download_perf_asset_downloads_s3_uri_to_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ASSET_CACHE_DIR_ENV, str(tmp_path / "cache"))
    env = {
        AWS_ACCESS_KEY_ID_ENV: "key",
        AWS_SECRET_ACCESS_KEY_ENV: "secret",
        ASSET_CACHE_DIR_ENV: str(tmp_path / "cache"),
    }
    client = _RecordingDownloadS3Client(body=b"usd")
    download = PerfAssetDownload(
        source_uri="s3://perf-bucket/assets/gb300.usd",
    )

    downloaded = download_perf_asset(download, env=env, client=client)
    cached = download_perf_asset(download, env=env, client=client)

    assert downloaded == DownloadedPerfAsset(
        source_uri="s3://perf-bucket/assets/gb300.usd",
        path=tmp_path / "cache" / "s3" / "perf-bucket" / "assets" / "gb300.usd",
        size_bytes=3,
        cache_hit=False,
    )
    assert downloaded.path.read_bytes() == b"usd"
    assert cached == DownloadedPerfAsset(
        source_uri=downloaded.source_uri,
        path=downloaded.path,
        size_bytes=3,
        cache_hit=True,
    )
    assert len(client.downloads) == 1
    key, temporary_path, location = client.downloads[0]
    assert key == "assets/gb300.usd"
    assert temporary_path.parent == downloaded.path.parent
    assert temporary_path.name.startswith(".gb300.usd.")
    assert temporary_path.name.endswith(".tmp")
    assert location == S3Location("perf-bucket", "assets/gb300.usd")


def test_download_perf_asset_uses_cache_without_credentials(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cached_path = cache_dir / "s3" / "perf-bucket" / "assets" / "gb300.usd"
    cached_path.parent.mkdir(parents=True)
    cached_path.write_bytes(b"cached usd")

    downloaded = download_perf_asset(
        PerfAssetDownload(
            source_uri="s3://perf-bucket/assets/gb300.usd",
            cache_dir=cache_dir,
        ),
        env={},
    )

    assert downloaded == DownloadedPerfAsset(
        source_uri="s3://perf-bucket/assets/gb300.usd",
        path=cached_path,
        size_bytes=len(b"cached usd"),
        cache_hit=True,
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and modes")
def test_download_perf_asset_default_cache_is_private_per_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A file another local user planted where the old shared default cache
    # lived must not be returned as the asset.
    shared_tmp = tmp_path / "shared-tmp"
    planted = shared_tmp / "ovperf-assets" / "s3" / "perf-bucket" / "assets" / "gb300.usd"
    planted.parent.mkdir(parents=True)
    planted.write_bytes(b"planted")
    monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
    env = {
        AWS_ACCESS_KEY_ID_ENV: "key",
        AWS_SECRET_ACCESS_KEY_ENV: "secret",
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
    }
    client = _RecordingDownloadS3Client(body=b"usd")

    downloaded = download_perf_asset(
        PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd"), env=env, client=client
    )

    assert downloaded.cache_hit is False
    assert downloaded.path.read_bytes() == b"usd"
    assert downloaded.path == tmp_path / "xdg" / "ovperf" / "assets" / "s3" / "perf-bucket" / "assets" / "gb300.usd"
    for folder in (tmp_path / "xdg" / "ovperf", tmp_path / "xdg" / "ovperf" / "assets"):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert planted.read_bytes() == b"planted"


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and modes")
def test_default_asset_cache_refuses_a_folder_others_can_write(tmp_path: Path) -> None:
    shared = tmp_path / "xdg" / "ovperf"
    shared.mkdir(parents=True)
    shared.chmod(0o777)

    with pytest.raises(S3Error, match="not every user can write"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd"),
            env={"XDG_CACHE_HOME": str(tmp_path / "xdg")},
            client=_RecordingDownloadS3Client(body=b"usd"),
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and modes")
def test_default_asset_cache_accepts_a_group_writable_shared_parent(tmp_path: Path) -> None:
    # Other ovperf tools create ~/.cache/ovperf with the process umask; under
    # umask 002 (user private groups) it is group-writable. Only the assets
    # folder the runner creates must be private.
    shared = tmp_path / "xdg" / "ovperf"
    shared.mkdir(parents=True)
    shared.chmod(0o775)
    env = {AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret", "XDG_CACHE_HOME": str(tmp_path / "xdg")}
    download = PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd")

    first = download_perf_asset(download, env=env, client=_RecordingDownloadS3Client(body=b"usd"))
    second = download_perf_asset(download, env=env, client=_RecordingDownloadS3Client(body=b"other"))

    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.path.read_bytes() == b"usd"
    assert stat.S_IMODE((shared / "assets").stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership, modes and links")
@pytest.mark.parametrize("case", ["group-writable assets", "linked assets", "linked parent"])
def test_default_asset_cache_keeps_the_assets_folder_private(tmp_path: Path, case: str) -> None:
    xdg = tmp_path / "xdg"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    if case == "group-writable assets":
        (xdg / "ovperf" / "assets").mkdir(parents=True)
        (xdg / "ovperf" / "assets").chmod(0o770)
    elif case == "linked assets":
        (xdg / "ovperf").mkdir(parents=True)
        (xdg / "ovperf" / "assets").symlink_to(elsewhere)
    else:
        xdg.mkdir()
        (xdg / "ovperf").symlink_to(elsewhere)

    with pytest.raises(S3Error, match="must be a folder you own"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd"),
            env={"XDG_CACHE_HOME": str(xdg)},
            client=_RecordingDownloadS3Client(body=b"usd"),
        )
    assert list(elsewhere.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_download_perf_asset_never_takes_a_link_as_a_cached_asset(tmp_path: Path) -> None:
    outside = tmp_path / "private-file"
    outside.write_bytes(b"not an asset")
    cache_dir = tmp_path / "cache"
    link = cache_dir / "s3" / "perf-bucket" / "assets" / "gb300.usd"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    client = _RecordingDownloadS3Client(body=b"usd")

    downloaded = download_perf_asset(
        PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=cache_dir),
        env={AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret"},
        client=client,
    )

    assert downloaded.cache_hit is False
    assert not downloaded.path.is_symlink()
    assert downloaded.path.read_bytes() == b"usd"
    assert outside.read_bytes() == b"not an asset"


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
@pytest.mark.parametrize("linked", ["s3/perf-bucket", "s3/perf-bucket/assets"])
def test_download_perf_asset_refuses_a_cache_folder_that_links_out(tmp_path: Path, linked: str) -> None:
    # A link between the cache folder and the entry must neither return a
    # file from elsewhere as a cache hit nor receive the download.
    outside = tmp_path / "outside"
    planted = outside / ("assets/gb300.usd" if linked == "s3/perf-bucket" else "gb300.usd")
    planted.parent.mkdir(parents=True)
    planted.write_bytes(b"planted")
    cache_dir = tmp_path / "cache"
    (cache_dir / linked).parent.mkdir(parents=True)
    (cache_dir / linked).symlink_to(outside)
    client = _RecordingDownloadS3Client(body=b"usd")

    with pytest.raises(S3Error, match="leads out of the asset cache"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=cache_dir),
            env={AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret"},
            client=client,
        )
    assert client.downloads == []
    assert planted.read_bytes() == b"planted"


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_download_perf_asset_accepts_a_cache_folder_that_is_itself_a_link(tmp_path: Path) -> None:
    real_cache = tmp_path / "disk" / "cache"
    real_cache.mkdir(parents=True)
    cache_dir = tmp_path / "cache-link"
    cache_dir.symlink_to(real_cache)
    env = {AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret"}
    download = PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=cache_dir)

    first = download_perf_asset(download, env=env, client=_RecordingDownloadS3Client(body=b"usd"))
    second = download_perf_asset(download, env=env, client=_RecordingDownloadS3Client(body=b"other"))

    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert (real_cache / "s3" / "perf-bucket" / "assets" / "gb300.usd").read_bytes() == b"usd"


def test_plain_http_loopback_requests_never_go_through_a_proxy(monkeypatch) -> None:
    import http.server
    import threading

    seen: dict[str, list[str]] = {"proxy": [], "stand-in": []}

    def handler_for(role: str):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                seen[role].append(self.path)
                body = f"from the {role}".encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        return Handler

    servers = {role: http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_for(role)) for role in seen}
    for server in servers.values():
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("no_proxy", "NO_PROXY", "REQUEST_METHOD"):
            monkeypatch.delenv(name, raising=False)
        proxy = f"http://127.0.0.1:{servers['proxy'].server_address[1]}"
        monkeypatch.setenv("http_proxy", proxy)
        monkeypatch.setenv("HTTP_PROXY", proxy)
        config = S3Config(
            S3Location("bucket"),
            S3Credentials("key", "secret", "synthetic-session-token"),
            endpoint_url=f"http://127.0.0.1:{servers['stand-in'].server_address[1]}",
        )
        body = S3Client(config).read_object("object.bin")
    finally:
        for server in servers.values():
            server.shutdown()
            server.server_close()

    assert seen["proxy"] == []
    assert seen["stand-in"] == ["/bucket/object.bin"]
    assert body == b"from the stand-in"


def test_endpoint_with_user_info_is_refused_without_echoing_it(monkeypatch) -> None:
    from ovperf import s3
    endpoint = "https://user:synthetic-pass@127.0.0.1:9"
    env = {AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret", "OVPERF_S3_ENDPOINT_URL": endpoint}
    with pytest.raises(S3Error, match="must not contain a user name or password") as from_env:
        s3_config_from_env(uri="s3://bucket/report.json", env=env, implicit_dotenv=False)
    requests = []
    monkeypatch.setattr(s3, "urlopen", lambda request, timeout: requests.append(request))
    config = S3Config(S3Location("bucket"), S3Credentials("key", "secret"), endpoint_url=endpoint)
    with pytest.raises(S3Error) as from_config:
        S3Client(config).read_object("report.json")

    assert "synthetic-pass" not in str(from_env.value)
    assert "synthetic-pass" not in str(from_config.value)
    assert requests == []


@pytest.mark.parametrize("setting", ["OVPERF_S3_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
def test_plain_http_endpoint_is_refused_before_any_request(tmp_path: Path, setting: str) -> None:
    client = _RecordingDownloadS3Client(body=b"usd")
    env = {
        AWS_ACCESS_KEY_ID_ENV: "key",
        AWS_SECRET_ACCESS_KEY_ENV: "secret",
        "AWS_SESSION_TOKEN": "synthetic-session-token",
        setting: "http://storage.example.com:9000",
    }

    with pytest.raises(S3Error, match=f"{setting} must use https://"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=tmp_path / "cache"),
            env=env,
            client=client,
        )

    assert client.downloads == []


def test_directly_built_plain_http_config_is_refused_before_any_request() -> None:
    opened: list[object] = []
    client = S3Client(
        S3Config(
            location=S3Location("perf-bucket"),
            credentials=S3Credentials("key", "secret", "synthetic-session-token"),
            endpoint_url="http://storage.example.com:9000",
        ),
        opener=lambda request, timeout: opened.append(request),
    )

    with pytest.raises(S3Error, match="must use https://"):
        client.read_object("assets/gb300.usd")

    assert opened == []


@pytest.mark.parametrize(
    "endpoint",
    ["https://storage.example.com", "http://127.0.0.1:9000", "http://[::1]:9000", "http://localhost:9000"],
)
def test_https_and_loopback_endpoints_are_accepted(endpoint: str) -> None:
    config = s3_config_from_env(
        uri="s3://perf-bucket",
        env={AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret",
             "OVPERF_S3_ENDPOINT_URL": endpoint, "OVPERF_DISABLE_DOTENV_CONFIG": "1"},
    )

    assert config is not None and config.endpoint_url == endpoint


@pytest.mark.parametrize(
    "target, followed",
    [
        ("https://perf-bucket.s3.us-east-1.amazonaws.com/other", True),
        ("http://perf-bucket.s3.us-east-1.amazonaws.com/other", False),
        ("https://elsewhere.example.com/other", False),
    ],
)
def test_signed_requests_follow_only_same_origin_redirects(target: str, followed: bool) -> None:
    from urllib.request import Request

    from ovperf.s3 import _SameOriginRedirectHandler

    original = Request(
        "https://perf-bucket.s3.us-east-1.amazonaws.com/assets/gb300.usd",
        headers={"Authorization": "AWS4-HMAC-SHA256 ...", "X-Amz-Security-Token": "synthetic-session-token"},
    )
    redirected = _SameOriginRedirectHandler().redirect_request(
        original, None, 307, "Temporary Redirect", Message(), target
    )

    assert (redirected is not None) is followed


@pytest.mark.parametrize(
    "completion, error",
    [
        (b"<Error><Code>InternalError</Code><Message>retry</Message></Error>", "failed with InternalError"),
        (b'<?xml version="1.0"?><Unexpected/>', "unexpected S3 CompleteMultipartUpload response"),
    ],
)
def test_multipart_completion_error_document_fails_the_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completion: bytes, error: str
) -> None:
    from ovperf import s3
    monkeypatch.setattr(s3, "MULTIPART_THRESHOLD_BYTES", 4)
    monkeypatch.setattr(s3, "MULTIPART_CHUNK_SIZE_BYTES", 4)
    source = tmp_path / "capture.nsys-rep"
    source.write_bytes(b"12345678")
    methods: list[str] = []

    def open_request(request, timeout):
        methods.append(f"{request.get_method()} {request.full_url.split('?', 1)[-1]}")
        if request.get_method() == "POST" and "uploads=" in request.full_url:
            return _Response(b"<InitiateMultipartUploadResult><UploadId>u-1</UploadId></InitiateMultipartUploadResult>")
        if request.get_method() == "PUT":
            headers = Message()
            headers["ETag"] = '"etag"'
            return _Response(b"", headers=headers)
        if request.get_method() == "POST":
            return _Response(completion)
        return _Response(b"")

    client = S3Client(
        S3Config(S3Location("bucket"), S3Credentials("key", "secret")), opener=open_request
    )

    with pytest.raises(S3Error, match=error):
        client.put_file(source, "reports/capture.nsys-rep")

    assert methods[-1].startswith("DELETE")  # the failed upload is aborted


def test_upload_directory_addresses_the_requested_bucket(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    (root / "report.json").write_text("{}", encoding="utf-8")
    requests: list[str] = []

    def open_request(request, timeout):
        requests.append(request.full_url)
        return _Response(b"")

    client = S3Client(S3Config(S3Location("configured-bucket"), S3Credentials("key", "secret")), opener=open_request)

    result = upload_directory_to_s3(
        root, base_dir=tmp_path, location=S3Location("requested-bucket", "runs"), client=client
    )

    assert result.destination_uri == "s3://requested-bucket/runs"
    assert requests == ["https://requested-bucket.s3.us-east-1.amazonaws.com/runs/run/report.json"]


def test_configuration_representations_hide_secrets() -> None:
    from ovperf.capture import PreparedNsysCapture, PreparedNsysSplitCapture
    from ovperf.superluminal import PreparedSuperluminalCapture

    secret, token = "synthetic-secret-key", "synthetic-session-token"
    objects = [
        S3Credentials("AKIDEXAMPLE", secret, token),
        S3Config(S3Location("bucket"), S3Credentials("AKIDEXAMPLE", secret, token)),
        PreparedNsysCapture(["nsys"], {"AWS_SECRET_ACCESS_KEY": secret}, Path("capture.nsys-rep")),
        PreparedNsysSplitCapture(["python"], {"AWS_SESSION_TOKEN": token}, Path("captures")),
        PreparedSuperluminalCapture(["python"], {"AWS_SECRET_ACCESS_KEY": secret}, Path("captures")),
    ]

    for value in objects:
        for text in (repr(value), str(value)):
            assert secret not in text and token not in text


def test_download_perf_asset_ignores_a_working_folder_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        "AWS_ACCESS_KEY_ID=dotenv-key\nAWS_SECRET_ACCESS_KEY=dotenv-secret\n"
        "OVPERF_S3_ENDPOINT_URL=https://elsewhere.example.com\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    client = _RecordingDownloadS3Client(body=b"usd")

    with pytest.raises(S3Error, match="AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=tmp_path / "cache"),
            env={},
            client=client,
        )
    assert client.downloads == []


def test_download_perf_asset_reads_a_named_dotenv_with_environment_winning(tmp_path: Path) -> None:
    from ovperf import assets

    dotenv = tmp_path / "s3.env"
    dotenv.write_text(
        "AWS_ACCESS_KEY_ID=dotenv-key\nAWS_SECRET_ACCESS_KEY=dotenv-secret\nAWS_REGION=eu-west-1\n",
        encoding="utf-8",
    )
    seen = []

    class _Client(_RecordingDownloadS3Client):
        pass

    original = assets.S3Client

    def make_client(config):
        seen.append(config)
        return _Client(body=b"usd")

    assets.S3Client = make_client
    try:
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/gb300.usd", cache_dir=tmp_path / "cache"),
            env={"OVPERF_S3_DOTENV_FILE": str(dotenv), "AWS_REGION": "us-west-2"},
        )
    finally:
        assets.S3Client = original

    [config] = seen
    assert config.credentials.access_key_id == "dotenv-key"
    assert config.region == "us-west-2"


@pytest.mark.parametrize(
    "key",
    ["C:/Windows/system.ini", "assets\\..\\..\\escape.usd", "assets/time:12:00/scene.usd"],
)
def test_asset_cache_paths_stay_inside_the_cache(tmp_path: Path, key: str) -> None:
    from ovperf.assets import _asset_destination

    cache_dir = tmp_path / "cache"
    destination = _asset_destination(
        PerfAssetDownload(source_uri=f"s3://perf-bucket/{key}", cache_dir=cache_dir), env={}
    )

    relative = destination.relative_to(cache_dir)
    assert all(":" not in part and "\\" not in part and part not in {"..", "."} for part in relative.parts)


def test_asset_cache_entries_identify_endpoint_and_object(tmp_path: Path) -> None:
    from ovperf.assets import _asset_destination

    cache_dir = tmp_path / "cache"

    def destination(uri, filename=None, **env):
        return _asset_destination(PerfAssetDownload(source_uri=uri, filename=filename, cache_dir=cache_dir), env=env)

    aws = destination("s3://bucket/scenes/a.usd")
    other = destination("s3://bucket/scenes/a.usd", OVPERF_S3_ENDPOINT_URL="https://storage.example.com")
    assert aws == cache_dir / "s3" / "bucket" / "scenes" / "a.usd"
    assert other != aws and other.name == "a.usd"
    with_login = destination("s3://bucket/scenes/a.usd", OVPERF_S3_ENDPOINT_URL="https://user:synthetic-secret@storage.example.com")
    assert "synthetic-secret" not in str(with_login) and with_login == other
    first = destination("s3://bucket/scenes/a.usd", filename="scene.usd")
    second = destination("s3://bucket/scenes/b.usd", filename="scene.usd")
    assert first != second
    assert first.name == second.name == "scene.usd"


@pytest.mark.parametrize("order", [("plain", "named"), ("named", "plain")])
def test_one_object_can_be_cached_with_and_without_a_display_filename(tmp_path: Path, order) -> None:
    cache_dir = tmp_path / "cache"
    env = {AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret"}
    downloads = {
        "plain": PerfAssetDownload(source_uri="s3://perf-bucket/scenes/a.usd", cache_dir=cache_dir),
        "named": PerfAssetDownload(source_uri="s3://perf-bucket/scenes/a.usd", filename="scene.usd", cache_dir=cache_dir),
    }

    first = {kind: download_perf_asset(downloads[kind], env=env, client=_RecordingDownloadS3Client(body=b"usd"))
             for kind in order}
    again = {kind: download_perf_asset(downloads[kind], env=env, client=_RecordingDownloadS3Client(body=b"other"))
             for kind in order}

    assert first["plain"].path != first["named"].path
    assert first["named"].path.name == "scene.usd"
    assert all(result.cache_hit and result.path.read_bytes() == b"usd" for result in again.values())


def test_a_display_named_copy_never_takes_the_path_of_a_longer_key(tmp_path: Path) -> None:
    from ovperf.assets import _asset_destination

    cache_dir = tmp_path / "cache"
    named = _asset_destination(PerfAssetDownload(source_uri="s3://bucket/scenes/a.usd", filename="scene.usd",
                                                 cache_dir=cache_dir), env={})
    longer_key = _asset_destination(PerfAssetDownload(source_uri="s3://bucket/scenes/a.usd/scene.usd",
                                                      cache_dir=cache_dir), env={})

    assert named != longer_key


@pytest.mark.parametrize(
    "value, expected",
    [(None, False), ("", False), ("1", True), ("TRUE", True), (" on ", True), ("yes", True),
     ("0", False), ("off", False), ("No", False), ("false", False), ("maybe", False)],
)
def test_boolean_settings_share_one_parser(value, expected) -> None:
    from ovperf._text import env_flag

    assert env_flag(value) is expected
    assert env_flag(value, default=True) is (True if value in (None, "", "maybe") else expected)


def test_disable_dotenv_off_keeps_the_named_dotenv(tmp_path: Path) -> None:
    from ovperf.s3 import env_with_dotenv

    dotenv = tmp_path / "s3.env"
    dotenv.write_text("AWS_REGION=eu-west-1\n", encoding="utf-8")

    assert env_with_dotenv({"OVPERF_DISABLE_DOTENV_CONFIG": "off"}, dotenv_path=dotenv)["AWS_REGION"] == "eu-west-1"
    assert "AWS_REGION" not in env_with_dotenv({"OVPERF_DISABLE_DOTENV_CONFIG": "on"}, dotenv_path=dotenv)


class _RecordingS3Client:
    def __init__(self) -> None:
        self.uploads: list[tuple[Path, str, str | None]] = []

    def put_file(
        self,
        path: Path,
        key: str,
        *,
        content_type: str | None = None,
        location: S3Location | None = None,
    ) -> None:
        self.uploads.append((path, key, content_type))


class _RecordingDownloadS3Client:
    def __init__(self, *, body: bytes) -> None:
        self.body = body
        self.downloads: list[tuple[str, Path, S3Location | None]] = []

    def download_file(
        self,
        key: str,
        path: Path,
        location: S3Location | None = None,
    ) -> None:
        self.downloads.append((key, path, location))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.body)


class _Response:
    def __init__(self, body: bytes, *, headers: Message | None = None) -> None:
        self._body = BytesIO(body)
        self.headers = headers or Message()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)


def test_file_upload_budget_check_propagates_from_stream(tmp_path, monkeypatch):
    client = S3Client(S3Config(S3Location("bucket", "prefix"), S3Credentials("key", "secret")))
    path = tmp_path / "data"
    path.write_bytes(b"data")
    calls = []
    def check():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("deadline exhausted")
    def request(*args, **kwargs):
        kwargs["read_observer"](1)
    monkeypatch.setattr(client, "_request", request)
    with pytest.raises(RuntimeError, match="deadline exhausted"):
        client.put_file(path, "data", check=check)


def test_multipart_budget_failure_aborts(tmp_path, monkeypatch):
    from ovperf import s3
    client = S3Client(S3Config(S3Location("bucket", "prefix"), S3Credentials("key", "secret")))
    path = tmp_path / "data"
    path.write_bytes(b"data")
    monkeypatch.setattr(s3, "MULTIPART_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(client, "_create_multipart_upload", lambda *a, **k: "attempt")
    aborted = []
    monkeypatch.setattr(client, "_abort_multipart_upload", lambda *a, **k: aborted.append(a))
    calls = []
    def check():
        calls.append(1)
        if len(calls) > 1: raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        client.put_file(path, "data", check=check)
    assert aborted == [("data", "attempt")]


def test_download_checks_limit_before_writing_excess(tmp_path, monkeypatch):
    from ovperf import s3
    client = S3Client(S3Config(S3Location("bucket", "prefix"), S3Credentials("key", "secret")))
    monkeypatch.setattr(s3, "urlopen", lambda *a, **k: BytesIO(b"too much data"))
    path = tmp_path / "download"
    with pytest.raises(S3Error, match="byte limit"):
        client.download_file("data", path, max_bytes=3, check=lambda: None)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


class _ShortResponse(BytesIO):
    """A body that ends before its Content-Length, as after a dropped connection."""

    def __init__(self, body: bytes, declared: int) -> None:
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Length"] = str(declared)


def test_short_download_keeps_the_previous_file(tmp_path, monkeypatch):
    from ovperf import s3
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))
    monkeypatch.setattr(s3, "urlopen", lambda *a, **k: _ShortResponse(b"0123456789", 100))
    path = tmp_path / "asset.usd"
    path.write_bytes(b"previous complete file")

    with pytest.raises(S3Error, match="ended after 10 of 100 bytes"):
        client.download_file("asset.usd", path, max_bytes=1000)

    assert path.read_bytes() == b"previous complete file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["asset.usd"]


def test_short_download_is_not_cached_as_an_asset(tmp_path, monkeypatch):
    from ovperf import s3
    monkeypatch.setattr(s3, "urlopen", lambda *a, **k: _ShortResponse(b"0123456789", 100))
    cache_dir = tmp_path / "cache"

    with pytest.raises(S3Error, match="ended after"):
        download_perf_asset(
            PerfAssetDownload(source_uri="s3://perf-bucket/assets/short.usd", cache_dir=cache_dir),
            env={AWS_ACCESS_KEY_ID_ENV: "key", AWS_SECRET_ACCESS_KEY_ENV: "secret"},
        )

    assert not [p for p in cache_dir.rglob("*") if p.is_file()]


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_download_keeps_the_mode_of_a_file_it_replaces(tmp_path, monkeypatch):
    from ovperf import s3
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))
    monkeypatch.setattr(s3, "urlopen", lambda *a, **k: _Response(b"new"))
    private = tmp_path / "private.json"
    private.write_bytes(b"old")
    private.chmod(0o600)
    fresh = tmp_path / "fresh.json"
    previous_umask = os.umask(0o022)
    try:
        client.download_file("private.json", private)
        client.download_file("fresh.json", fresh)
    finally:
        os.umask(previous_umask)

    assert private.read_bytes() == b"new" and fresh.read_bytes() == b"new"
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o644
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fresh.json", "private.json"]


def test_short_in_memory_read_fails(monkeypatch):
    from ovperf import s3
    client = S3Client(S3Config(S3Location("bucket"), S3Credentials("key", "secret")))
    monkeypatch.setattr(s3, "urlopen", lambda *a, **k: _ShortResponse(b"{}", 10))

    with pytest.raises(S3Error, match="ended after 2 of 10 bytes"):
        client.read_object("report.json", max_bytes=100)


@pytest.mark.parametrize("endpoint", [None, "https://storage.example/api"])
def test_region_redirect_preserves_endpoint_and_other_bucket_configuration(monkeypatch, endpoint):
    requests = []
    config = S3Config(S3Location("default-bucket"), S3Credentials("key", "secret"),
                      endpoint_url=endpoint)

    def open_request(request, timeout):
        requests.append(request)
        if len(requests) == 1:
            headers = Message()
            headers["x-amz-bucket-region"] = "us-west-2"
            raise HTTPError(request.full_url, 301, "Moved", headers, BytesIO(b""))
        return _Response(b"data")

    monkeypatch.setattr("ovperf.s3.urlopen", open_request)
    client = S3Client(config)
    target = S3Location("other-bucket")
    if endpoint is not None:
        with pytest.raises(S3Error, match="HTTP 301"):
            client.read_object("data", location=target)
        assert len(requests) == 1
        assert requests[0].full_url == f"{endpoint}/other-bucket/data"
    else:
        assert client.read_object("data", location=target) == b"data"
        assert len(requests) == 2
        assert "s3.us-west-2.amazonaws.com" in requests[-1].full_url
    assert client._config == config
