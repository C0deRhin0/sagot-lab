"""Hardware execution is explicit; the default development suite is CPU-only."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-gpu",
        action="store_true",
        default=False,
        help="Explicitly enable tests that execute MLX/Metal operations",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-gpu"):
        return
    skip = pytest.mark.skip(reason="GPU execution disabled; use --run-gpu to opt in")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
