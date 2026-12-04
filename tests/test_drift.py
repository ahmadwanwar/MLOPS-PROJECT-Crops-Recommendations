from src.features.preprocessing import BASE_FEATURES
from src.monitoring.drift import detect_drift, simulate_drift


def test_no_drift_on_resample(raw_df):
    ref = raw_df.iloc[:800]
    cur = simulate_drift(raw_df.iloc[800:], "none")
    assert not detect_drift(ref, cur)["drift_detected"]


def test_drought_scenario_detected(raw_df):
    res = detect_drift(raw_df.iloc[:800], simulate_drift(raw_df.iloc[800:], "drought"))
    assert res["drift_detected"] and "rainfall" in res["drifted_features"]
