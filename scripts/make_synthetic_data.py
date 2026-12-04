"""Generate a synthetic stand-in with the SAME schema as the Kaggle
'Crop Recommendation Dataset' (Atharva Ingle). Use ONLY for development/CI.
Replace data/raw/crop_recommendation.csv with the real Kaggle CSV for the final run.

Per-crop means are rough approximations of the real dataset's profiles.
"""
import argparse
import numpy as np
import pandas as pd

# crop: (N, P, K, temp, humidity, ph, rainfall)
PROFILES = {
    "rice": (80, 48, 40, 23.7, 82, 6.4, 236), "maize": (78, 48, 20, 22.4, 65, 6.2, 85),
    "chickpea": (40, 68, 80, 18.9, 17, 7.3, 80), "kidneybeans": (21, 68, 20, 20.1, 22, 5.7, 106),
    "pigeonpeas": (21, 68, 20, 27.7, 49, 5.8, 149), "mothbeans": (21, 48, 20, 28.2, 53, 6.8, 51),
    "mungbean": (21, 48, 20, 28.5, 85, 6.7, 48), "blackgram": (40, 68, 20, 29.9, 65, 7.1, 68),
    "lentil": (19, 68, 20, 24.5, 64, 6.9, 46), "pomegranate": (19, 19, 40, 21.8, 90, 6.4, 108),
    "banana": (100, 82, 50, 27.4, 80, 5.98, 105), "mango": (20, 28, 30, 31.2, 50, 5.8, 94),
    "grapes": (23, 133, 200, 23.8, 82, 6.0, 69), "watermelon": (99, 17, 50, 25.6, 85, 6.5, 50),
    "muskmelon": (100, 17, 50, 28.7, 92, 6.4, 25), "apple": (21, 134, 200, 22.6, 92, 5.9, 113),
    "orange": (20, 17, 10, 22.8, 92, 7.0, 110), "papaya": (50, 59, 50, 33.7, 92, 6.7, 143),
    "coconut": (22, 17, 31, 27.4, 94, 5.98, 176), "cotton": (118, 46, 20, 24.0, 80, 6.9, 80),
    "jute": (78, 46, 40, 25.0, 79, 6.7, 175), "coffee": (101, 29, 30, 25.5, 58, 6.8, 158),
}
SCALES = (6, 6, 5, 1.5, 3, 0.25, 12)
COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def generate(n_per_class: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for crop, mu in PROFILES.items():
        x = rng.normal(mu, SCALES, size=(n_per_class, 7))
        d = pd.DataFrame(x, columns=COLS)
        d["label"] = crop
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df[["N", "P", "K"]] = df[["N", "P", "K"]].clip(0, 140).round().astype(int)
    df["P"] = df["P"].clip(5, 145)
    df["K"] = df["K"].clip(5, 205)
    df["temperature"] = df["temperature"].clip(0, 50).round(4)
    df["humidity"] = df["humidity"].clip(0, 100).round(4)
    df["ph"] = df["ph"].clip(3.5, 9.9).round(4)
    df["rainfall"] = df["rainfall"].clip(0, 400).round(4)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/crop_recommendation.csv")
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    generate(a.n_per_class, a.seed).to_csv(a.out, index=False)
    print(f"wrote {a.out}")
