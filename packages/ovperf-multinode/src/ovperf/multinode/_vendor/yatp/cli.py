# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YATP command line."""

import argparse
import sys

from . import links, report, serve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["report", "serve", "links"])
    args = parser.parse_args(sys.argv[1:2])
    return {"report": report.main, "serve": serve.main, "links": links.main}[args.command](sys.argv[2:])
