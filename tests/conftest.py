import pandas as pd
import pytest
from scripts.make_synthetic_data import generate


@pytest.fixture(scope="session")
def raw_df():
    return generate(n_per_class=40, seed=1)


@pytest.fixture(scope="session")
def cfg():
    from src.utils.config import pipeline_config
    return pipeline_config()
