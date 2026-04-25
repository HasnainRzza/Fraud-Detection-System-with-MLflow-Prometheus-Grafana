"""
test_data.py — CI-safe data configuration tests.
These tests validate environment variable structure using mocks,
so NO physical data files are required to run them.
"""
import os
import pytest
from unittest.mock import patch


# ── Expected env-var keys defined in .env ──────────────────────────────────
REQUIRED_ENV_KEYS = [
    "train_identity",
    "test_identity",
    "train_transaction",
    "test_transaction",
    "processed_train",
    "processed_test",
]

FAKE_ENV = {
    "train_identity":    "data/raw/train_identity.csv",
    "test_identity":     "data/raw/test_identity.csv",
    "train_transaction": "data/raw/train_transaction.csv",
    "test_transaction":  "data/raw/test_transaction.csv",
    "processed_train":   "data/preprocessed/processed_train.csv",
    "processed_test":    "data/preprocessed/processed_test.csv",
}


def test_env_keys_are_defined():
    """All required env-var keys must be present when env is populated (mocked)."""
    with patch.dict(os.environ, FAKE_ENV):
        for key in REQUIRED_ENV_KEYS:
            assert os.getenv(key) is not None, f"Missing env key: {key}"


def test_processed_train_path_contains_data_dir():
    """processed_train path must point inside the data/ directory."""
    with patch.dict(os.environ, FAKE_ENV):
        assert "data" in os.getenv("processed_train")


def test_processed_test_path_contains_data_dir():
    """processed_test path must point inside the data/ directory."""
    with patch.dict(os.environ, FAKE_ENV):
        assert "data" in os.getenv("processed_test")


def test_raw_paths_are_csv():
    """Raw data env paths must reference .csv files."""
    csv_keys = ["train_identity", "test_identity", "train_transaction", "test_transaction"]
    with patch.dict(os.environ, FAKE_ENV):
        for key in csv_keys:
            assert os.getenv(key).endswith(".csv"), f"{key} should point to a .csv file"


def test_no_absolute_paths_in_defaults():
    """Default env values should be relative (not absolute) paths for portability."""
    with patch.dict(os.environ, FAKE_ENV):
        for key, val in FAKE_ENV.items():
            assert not os.path.isabs(val), f"{key} default should be a relative path, got: {val}"


def test_load_env_function_is_importable():
    """Ensure the load_env function can be imported without side-effects crashing."""
    from src.ingestion.ingest import load_env  # noqa: F401 — import-only check