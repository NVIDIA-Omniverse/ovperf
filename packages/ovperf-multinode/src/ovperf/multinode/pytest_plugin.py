# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pytest options every multi-node recipe reads: registered by the installed package, so no
conftest lists the samples and any sample's tests accept it however pytest is invoked.
``config_fixture`` gives a sample the session fixture that loads it."""
import importlib
from pathlib import Path

import pytest

from .config import ConfigError


def pytest_addoption(parser):
    parser.getgroup("multinode").addoption(
        "--multinode-config", type=Path, default=None,
        help="Explicit opt-in: the recipe's config (hosts, images, placement) for the multi-node test being run.")
    parser.getgroup("multinode").addoption(
        "--multinode-cells", default=None, metavar="NAME[,NAME...]",
        help="Run only these cells of the configuration, by name; the recipe defines what a cell is and its names.")


def config_fixture(name: str, recipe: str):
    """A session fixture ``name``: ``--multinode-config`` loaded by ``recipe``'s ``load_config``.

    Its test is skipped without the option, and a config the recipe rejects
    (``ConfigError``) is a usage error. ``recipe`` is a module path, imported
    only when the fixture is used. A sample's conftest is then one line::

        my_sample_config = config_fixture("my_sample_config", "my_sample.recipe")
    """
    @pytest.fixture(scope="session", name=name)
    def fixture(request):
        path = request.config.getoption("--multinode-config")
        if path is None:
            pytest.skip(f"{recipe} runs only with an explicit --multinode-config")
        try:
            return importlib.import_module(recipe).load_config(path)
        except ConfigError as exc:
            raise pytest.UsageError(str(exc)) from exc
    return fixture
