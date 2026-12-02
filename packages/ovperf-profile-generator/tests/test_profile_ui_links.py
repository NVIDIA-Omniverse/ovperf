# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted shells link only to relative or http(s) URLs."""

import pytest

from ovperf import profile_ui


@pytest.mark.parametrize("url", ["javascript:alert(1)", " JavaScript:alert(1)", "java\tscript:alert(1)",
                                 "\x01javascript:alert(1)", "data:text/html,<b>x</b>", "vbscript:x"])
def test_executable_link_schemes_are_refused(url):
    release = profile_ui.current_release()
    with pytest.raises(profile_ui.ProfileUIReleaseError, match="relative or http"):
        release.render_shell(url)
    with pytest.raises(profile_ui.ProfileUIReleaseError, match="relative or http"):
        release.render_shell("index.html", run_info={"id": "run-1", "url": url})


@pytest.mark.parametrize("url", ["https://example.com/profile/index.html", "http://127.0.0.1:8000/x",
                                 "../capture.hot-path/index.html", "/profiles/capture/index.html"])
def test_relative_and_http_links_are_rendered(url):
    shell = profile_ui.current_release().render_shell(url, run_info={"id": "run-1", "url": url}).decode()
    assert shell.count(f'href="{url}"') == 2
