"""Feature catalogue: name, dtype, source, transformation, freshness, owner."""
from feast import Field
from feast.types import Float64

FEATURE_DOCS = {
    "N":                   ("Nitrogen content ratio in soil",            "raw",     "none"),
    "P":                   ("Phosphorus content ratio in soil",          "raw",     "none"),
    "K":                   ("Potassium content ratio in soil",           "raw",     "none"),
    "temperature":         ("Temperature, deg C",                        "raw",     "none"),
    "humidity":            ("Relative humidity, %",                      "raw",     "none"),
    "ph":                  ("Soil pH",                                   "raw",     "none"),
    "rainfall":            ("Rainfall, mm",                              "raw",     "none"),
    "npk_total":           ("N + P + K",                                 "derived", "src.features.preprocessing.engineer_features"),
    "n_to_k_ratio":        ("N / (K + 1)",                               "derived", "src.features.preprocessing.engineer_features"),
    "temp_humidity_index": ("temperature * humidity / 100",              "derived", "src.features.preprocessing.engineer_features"),
}

FEATURE_FIELDS = [
    Field(name=n, dtype=Float64, description=f"{d} [{kind}; transform: {t}]")
    for n, (d, kind, t) in FEATURE_DOCS.items()
]
FRESHNESS_TTL_DAYS = 365   # expectation: readings older than this are considered stale
