# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a viewer bundle on the current host, without a remote service or a source checkout."""
from .hot_path import generate_hot_path_bundle
from .hot_path import main as _main


def generate_bundle(report, output=None, **options):
    """Convert one retained capture using the installed Nsight executable."""
    return generate_hot_path_bundle(report, output, **options)


def main(argv=None):
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
