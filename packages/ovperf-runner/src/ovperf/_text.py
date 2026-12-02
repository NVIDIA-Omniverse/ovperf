# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


def env_flag(value: object, default: bool = False) -> bool:
    """An on/off setting: 1/true/yes/on or 0/false/no/off, in any case.

    Unset, empty and unrecognized values give ``default``. Every boolean
    setting the runner reads uses this, so they all accept the same words.
    """
    text = "" if value is None else str(value).strip().lower()
    if text in _ON:
        return True
    if text in _OFF:
        return False
    return default


def clean_optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
