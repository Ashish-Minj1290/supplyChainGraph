"""Shared fixtures: a small, fast dataset generated from the default config."""
from pathlib import Path

import pytest

from supplygraph.generator import generate, load_config, save

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_cfg():
    cfg = load_config(ROOT / "configs" / "default.toml")
    cfg["entities"].update(suppliers=40, factories=6, warehouses=8, distributors=10, customers=30)
    cfg["n_weeks"] = 18   # labels known for weeks 0..14
    cfg["split"] = {"train_weeks": [0, 6], "val_weeks": [9, 10], "test_weeks": [13, 14]}
    cfg["disruption"]["scheduled"] = [{"supplier_id": "SUP_0003", "week": 5, "duration_weeks": 2, "severity": 0.8}]
    return cfg


@pytest.fixture(scope="session")
def small_data(small_cfg):
    return generate(small_cfg)


@pytest.fixture(scope="session")
def small_raw(small_cfg, small_data, tmp_path_factory):
    return save(small_data, small_cfg, tmp_path_factory.mktemp("raw"))
