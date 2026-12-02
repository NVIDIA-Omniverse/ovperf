# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Symbol downloads stay on HTTPS, follow the caller's deadline and parse readelf in any locale."""

import io
import sys
import time
from urllib.request import Request

import pytest

from ovperf import ovstage_symbols as store
from ovperf.ovstage_symbols import SymbolPreparationError


@pytest.mark.parametrize("target", ["http://symbols.example.com/x.debug", "ftp://symbols.example.com/x.debug"])
def test_redirects_away_from_https_are_refused(target):
    request = Request("https://symbols.example.com/store/lib.so/ID/lib.so.debug")
    with pytest.raises(SymbolPreparationError, match="non-HTTPS"):
        store._HTTPSOnlyRedirect().redirect_request(request, io.BytesIO(), 302, "Found", {}, target)
    followed = store._HTTPSOnlyRedirect().redirect_request(
        request, io.BytesIO(), 302, "Found", {}, "https://mirror.example.com/x.debug")
    assert followed.full_url == "https://mirror.example.com/x.debug"


@pytest.mark.skipif(sys.platform == "win32", reason="runs extensionless scripts as native tools, which Windows cannot execute")
def test_build_id_is_read_in_the_c_locale(tmp_path, monkeypatch):
    readelf = tmp_path / "readelf"
    readelf.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "label = 'Build ID:' if os.environ.get('LC_ALL') == 'C' else 'Build-Kennung:'\n"
        "print('  GNU  0x00000014  NT_GNU_BUILD_ID')\n"
        "print('    ' + label + ' ' + 'ab' * 20)\n")
    readelf.chmod(0o755)
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    assert store.gnu_build_id(tmp_path / "lib.so", readelf=str(readelf)) == "ab" * 20


class _Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_download_deadline_follows_the_callers_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DOWNLOAD_TIMEOUT_SECONDS", 0)
    opener = lambda url, timeout: _Response(b"debug data")  # noqa: E731
    downloaded = store._download("https://symbols.example.com/x", tmp_path / "x.debug", env={},
                                 opener=opener, deadline=time.monotonic() + 60)
    assert downloaded.read_bytes() == b"debug data"
    with pytest.raises(SymbolPreparationError, match="deadline"):
        store._download("https://symbols.example.com/x", tmp_path / "y.debug", env={}, opener=opener)
