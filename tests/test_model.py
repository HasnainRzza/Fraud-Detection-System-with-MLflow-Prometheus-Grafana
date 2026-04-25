"""
test_model.py — CI-safe model & utility unit tests.
Uses synthetic in-memory DataFrames so NO trained model files
or real data CSVs are needed.
"""
import pytest
import pandas as pd
import numpy as np


# ── Import helpers under test ───────────────────────────────────────────────
from src.train.train_lightgbm import make_numeric
from src.ingestion.ingest import reduce_mem


# ── Fixtures ────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_df():
    """A small synthetic DataFrame that mimics the schema used in training."""
    return pd.DataFrame({
        "TransactionAmt": [100.5, 250.0, 75.25],
        "card1":          [1234, 5678, 9012],
        "card2":          [100.0, 200.0, 300.0],
        "addr1":          [30.0, 40.0, 50.0],
        "P_emaildomain":  ["gmail.com", "yahoo.com", "hotmail.com"],
        "R_emaildomain":  ["gmail.com", None, "hotmail.com"],
        "DeviceType":     ["mobile", "desktop", "mobile"],
        "DeviceInfo":     ["iOS", "Windows", None],
    })


@pytest.fixture
def numeric_only_df():
    """A DataFrame with only numeric columns for reduce_mem tests."""
    return pd.DataFrame({
        "col_int":   [1, 2, 3, 127],
        "col_float": [1.1, 2.2, 3.3, 4.4],
    })


# ── make_numeric tests ──────────────────────────────────────────────────────
def test_make_numeric_returns_dataframe(sample_df):
    """make_numeric must return a pandas DataFrame."""
    result = make_numeric(sample_df)
    assert isinstance(result, pd.DataFrame)


def test_make_numeric_no_object_columns(sample_df):
    """After make_numeric, no object-dtype columns should remain."""
    result = make_numeric(sample_df)
    object_cols = [c for c in result.columns if result[c].dtype == object]
    assert object_cols == [], f"Object columns still present: {object_cols}"


def test_make_numeric_preserves_shape(sample_df):
    """make_numeric must not drop or add columns."""
    result = make_numeric(sample_df)
    assert result.shape == sample_df.shape


def test_make_numeric_numeric_passthrough(sample_df):
    """Purely numeric columns must survive make_numeric unchanged."""
    result = make_numeric(sample_df)
    pd.testing.assert_series_equal(
        result["TransactionAmt"].reset_index(drop=True),
        sample_df["TransactionAmt"].reset_index(drop=True),
        check_names=False,
    )


def test_make_numeric_handles_all_numeric():
    """make_numeric must not crash when given a DataFrame with no object columns."""
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    result = make_numeric(df)
    assert result.shape == df.shape


# ── reduce_mem tests ────────────────────────────────────────────────────────
def test_reduce_mem_returns_dataframe(numeric_only_df):
    """reduce_mem must return a pandas DataFrame."""
    result = reduce_mem(numeric_only_df)
    assert isinstance(result, pd.DataFrame)


def test_reduce_mem_preserves_shape(numeric_only_df):
    """reduce_mem must not change the number of rows or columns."""
    result = reduce_mem(numeric_only_df)
    assert result.shape == numeric_only_df.shape


def test_reduce_mem_downcasts_ints(numeric_only_df):
    """Integer columns should be downcast to a smaller int type."""
    result = reduce_mem(numeric_only_df)
    assert result["col_int"].dtype != np.int64, "Expected int column to be downcast"


def test_reduce_mem_downcasts_floats(numeric_only_df):
    """Float columns should be downcast to float32."""
    result = reduce_mem(numeric_only_df)
    assert result["col_float"].dtype == np.float32


def test_reduce_mem_preserves_values(numeric_only_df):
    """Values must remain correct after memory reduction."""
    result = reduce_mem(numeric_only_df)
    np.testing.assert_array_equal(result["col_int"].values, numeric_only_df["col_int"].values)
