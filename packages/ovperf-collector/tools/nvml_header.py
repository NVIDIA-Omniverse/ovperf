# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the official, build-only NVML header; never copy it into package data.

The header stays under NVIDIA's terms, reproduced in LICENSE-NVML.txt (in a
wheel, in its .dist-info/licenses folder). A native wheel carries this script
and its pin in ovperf_collector/sdk/source/tools, never the header."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import urllib.request


def include_dir(build_directory: Path) -> Path:
    pin = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    supplied = os.environ.get("OVPC_NVML_INCLUDE_DIR")
    directory = Path(supplied) if supplied else build_directory / "nvml"
    header = directory / "nvml.h"
    if not header.is_file() and not supplied:
        with urllib.request.urlopen(pin["url"], timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != pin["archive_sha256"]:
            raise RuntimeError("NVML build archive checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as source:
            member = source.getmember(pin["member"])
            if not member.isfile():
                raise RuntimeError("NVML build header is not a regular file")
            data = source.extractfile(member).read()
        if hashlib.sha256(data).hexdigest() != pin["header_sha256"]:
            raise RuntimeError("NVML build header checksum mismatch")
        directory.mkdir(parents=True, exist_ok=True)
        header.write_bytes(data)
    if not header.is_file() or hashlib.sha256(header.read_bytes()).hexdigest() != pin["header_sha256"]:
        raise RuntimeError("OVPC_NVML_INCLUDE_DIR must contain the pinned, unmodified nvml.h")
    return directory.resolve()
