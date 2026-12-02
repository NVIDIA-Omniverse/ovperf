# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from ovperf.s3 import S3Client, S3Config, S3Credentials, S3Error, S3Location


class Fragmented(BytesIO):
    headers = {}

    def read(self, n=-1):
        assert n >= 0
        return super().read(min(n, 3))


@pytest.mark.parametrize('method,status,limit', [('PUT', 200, None), ('POST', 200, None),
    ('GET', 503, None), ('PUT', 400, 4), ('GET', 200, 4)])
def test_publication_limit_is_cumulative_terminal_and_closes(method, status, limit):
    response = Fragmented(b'abcdefghijk')
    calls = []
    def opener(request, **kw):
        calls.append(request)
        if status != 200:
            raise HTTPError(request.full_url, status, 'failure', {}, response)
        return response
    client = S3Client(S3Config(S3Location('bucket'), S3Credentials('key', 'secret')),
                      opener=opener, publication_response_limit=8)
    with pytest.raises(S3Error, match='read byte limit'):
        client._request(method, 'object', max_bytes=limit)
    assert len(calls) == 1
    assert response.closed


def test_runtime_get_uses_current_default_opener(monkeypatch):
    config = S3Config(S3Location('bucket'), S3Credentials('key', 'secret'))
    client = S3Client(config)
    class Response(BytesIO):
        headers = {}
    monkeypatch.setattr('ovperf.s3.urlopen', lambda *a, **k: Response(b'original'))
    assert client.read_object('key') == b'original'


def test_publication_object_get_uses_explicit_caller_limit(monkeypatch):
    # Preserve the original default-client read before the publication-specific read.
    config = S3Config(S3Location('bucket'), S3Credentials('key', 'secret'))
    client = S3Client(config)
    class Response(BytesIO):
        headers = {}
    monkeypatch.setattr('ovperf.s3.urlopen', lambda *a, **k: Response(b'original'))
    client.read_object('key')
    publication = S3Client(config, opener=lambda *a, **k: Response(b'123456789'), publication_response_limit=8)
    assert publication.read_object('key', max_bytes=10) == b'123456789'


def test_error_body_read_failure_uses_existing_put_retry(monkeypatch):
    attempts = []
    waits = []
    class Broken(Fragmented):
        def read(self, n=-1):
            raise URLError(ConnectionResetError('reset'))
    def opener(request, **kw):
        response = Broken()
        attempts.append(response)
        raise HTTPError(request.full_url, 503, 'failure', {}, response)
    monkeypatch.setattr('ovperf.s3.time.sleep', waits.append)
    client = S3Client(S3Config(S3Location('bucket'), S3Credentials('key', 'secret')),
                      opener=opener, publication_response_limit=8)
    with pytest.raises(S3Error):
        client.put_object('key', b'body')
    assert waits == [1, 2, 4]
    assert len(attempts) == 4 and all(r.closed for r in attempts)


def test_invalid_explicit_limit_does_not_dispatch():
    calls = []
    client = S3Client(S3Config(S3Location('bucket'), S3Credentials('key', 'secret')),
                      opener=lambda *a, **kw: calls.append(a), publication_response_limit=8)
    with pytest.raises(ValueError, match='max_bytes'):
        client._request('PUT', 'key', max_bytes='bad')
    assert not calls
