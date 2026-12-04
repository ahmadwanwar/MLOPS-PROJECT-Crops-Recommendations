"""Data tests: schema, missing values, types, invalid records."""
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from src.data.validation import validate, validation_report


def test_valid_data_passes(raw_df):
    assert validation_report(raw_df)["passed"]


def test_missing_values_rejected(raw_df):
    bad = raw_df.copy(); bad.loc[0, "ph"] = np.nan
    assert not validation_report(bad)["passed"]


@pytest.mark.parametrize("col,val", [("ph", 15.0), ("humidity", 120.0), ("N", -5), ("rainfall", -1)])
def test_out_of_range_rejected(raw_df, col, val):
    bad = raw_df.copy(); bad.loc[0, col] = val
    rep = validation_report(bad)
    assert not rep["passed"] and rep["n_failures"] >= 1


def test_unknown_label_rejected(raw_df):
    bad = raw_df.copy(); bad.loc[0, "label"] = "dragonfruit_x"
    assert not validation_report(bad)["passed"]


def test_missing_column_rejected(raw_df):
    with pytest.raises(pa.errors.SchemaErrors):
        validate(raw_df.drop(columns=["K"]))


def test_non_numeric_type_rejected(raw_df):
    bad = raw_df.astype({"temperature": object}); bad.loc[0, "temperature"] = "hot"
    assert not validation_report(bad)["passed"]


def test_all_22_classes_present(raw_df):
    assert validation_report(raw_df)["n_classes"] == 22
