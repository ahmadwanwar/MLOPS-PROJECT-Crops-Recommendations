
"""Persist crop feedback for monitoring and retraining."""

import os
import sqlite3
from pathlib import Path

from src.features.preprocessing import BASE_FEATURES
from src.utils.config import ROOT


def database_path():
    return Path(
        os.getenv(
            "FEEDBACK_DB_PATH",
            str(ROOT / "data" / "feedback" / "feedback.db"),
        )
    )


def save_feedback(record):
    """Store a validated feedback record."""

    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path, timeout=15) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                N REAL NOT NULL,
                P REAL NOT NULL,
                K REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                label TEXT NOT NULL
            )
        """)

        columns = BASE_FEATURES + ["label"]
        values = [record[column] for column in columns]

        cursor = connection.execute(
            """
            INSERT INTO feedback (
                N, P, K, temperature,
                humidity, ph, rainfall, label
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )

        return cursor.lastrowid


def export_feedback(output_path):
    """Export feedback in the format required by the ML pipeline."""

    import pandas as pd

    with sqlite3.connect(database_path()) as connection:
        frame = pd.read_sql_query(
            """
            SELECT N, P, K, temperature,
                   humidity, ph, rainfall, label
            FROM feedback
            """,
            connection,
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    return len(frame)
