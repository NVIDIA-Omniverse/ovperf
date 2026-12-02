# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Initial URL policy for automatic Git and OV library retrieval.

This validates inputs, not redirects or links discovered by an installer.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlsplit, urlunsplit


# A URL inside other text, such as a PEP 508 direct reference "name @ <url>":
# from its scheme to the next whitespace or double quote. An apostrophe can be
# part of a URL (in a password, a path or a query), so it does not end one.
_URL_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"]+")
# Characters that close a quote or a sentence after a URL rather than belong to it.
_URL_TRAILERS = "'.,;:!?)"


def validate_retrieval_url(value: object, *, allow_loopback: bool = True) -> str:
    """Require HTTPS, with credential-free literal loopback HTTP for fixtures.

    Do not echo the input in errors: URLs may contain credentials or tokens.
    Hostnames (including localhost), alternate IP spellings, and scoped IPv6
    addresses are deliberately outside the loopback exception.
    """
    policy = "Retrieval requires an HTTPS URL"
    if allow_loopback:
        policy += " or credential-free HTTP on 127.0.0.1 or [::1]"
    if not isinstance(value, str) or any(
        ord(char) <= 32 or ord(char) == 127 or char == "\\" for char in value
    ):
        raise ValueError(policy)
    try:
        parts = urlsplit(value)
        port = parts.port
        valid = bool(parts.hostname) and (port is None or port > 0)
        secure = parts.scheme == "https"
        local = (
            allow_loopback
            and parts.scheme == "http"
            and parts.hostname in {"127.0.0.1", "::1"}
            and parts.username is None
            and parts.password is None
        )
    except ValueError:
        raise ValueError(policy) from None
    if not valid or not (secure or local):
        raise ValueError(policy)
    return value


def redact_urls(text: str) -> str:
    """``text`` with every URL in it passed through ``redact_url``.

    A trailing apostrophe or sentence punctuation stays outside the URL and is
    put back, so a quoted URL keeps its closing quote. Redacting twice gives
    the same text.
    """

    def redact(match: re.Match) -> str:
        url = match.group(0)
        core = url.rstrip(_URL_TRAILERS)
        return redact_url(core) + url[len(core):]

    return _URL_IN_TEXT.sub(redact, text)


def redact_url(value: str) -> str:
    """``value`` without URL user info or query values, which can carry credentials.

    Text that is not an absolute URL is returned unchanged.
    """
    try:
        parts = urlsplit(value)
    except ValueError:
        return "<invalid URL>"
    if not parts.scheme or not parts.netloc:
        return value
    host = parts.netloc.rpartition("@")[2]
    query = "&".join(f"{name}=<redacted>" for name, _ in parse_qsl(parts.query, keep_blank_values=True))
    return urlunsplit((parts.scheme, host, parts.path, query, parts.fragment))
