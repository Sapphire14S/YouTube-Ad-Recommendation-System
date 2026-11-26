"""Reproducible synthetic YouTube-style ad impression data."""
from pathlib import Path
import numpy as np
import pandas as pd

CATEGORIES = ["Education", "Finance", "Fashion", "Gaming", "Fitness", "Food", "Travel", "Tech"]
GENDERS = ["Female", "Male", "Other"]
DEVICES = ["Mobile", "Desktop", "Tablet", "Smart TV"]
TIMES = ["Morning", "Afternoon", "Evening", "Night"]
AD_TYPES = ["Skippable", "Non-skippable", "Bumper"]

def synthetic_logit(frame):
    """Original noise-free synthetic logit; not real YouTube behaviour."""
    age,device,watch,favourite,time,ad_category,ad_length,ad_type = [frame[c].to_numpy() for c in
        ["age","device","daily_watch_minutes","favourite_category","time_of_day","ad_category","ad_length_seconds","ad_type"]]
    # Transparent synthetic behavioural assumptions; not actual YouTube data.
    score = -1.9
    score += 3.5 * (favourite == ad_category)
    score += 0.006 * (watch - 120)
    score += 0.28 * (device == "Mobile")
    score += 0.22 * (device == "Desktop")
    score += 0.18 * (time == "Evening")
    score += 0.12 * (time == "Night")
    score += 0.20 * ((ad_category == "Education") & (age < 30))
    score += 0.16 * ((ad_category == "Gaming") & (age < 30))
    score += 0.10 * ((ad_category == "Finance") & (age >= 30))
    score -= 0.018 * np.maximum(ad_length - 20, 0)
    score -= 0.38 * (ad_type == "Non-skippable")
    score += 0.08 * (ad_type == "Bumper")
    return score


def generate_dataset(n=18000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 66, n)
    gender = rng.choice(GENDERS, n, p=[0.46, 0.48, 0.06])
    device = rng.choice(DEVICES, n, p=[0.56, 0.22, 0.13, 0.09])
    watch = rng.integers(5, 301, n)
    favourite = rng.choice(CATEGORIES, n)
    time = rng.choice(TIMES, n, p=[0.25, 0.27, 0.32, 0.16])
    ad_category = rng.choice(CATEGORIES, n)
    ad_length = rng.integers(6, 61, n)
    ad_type = rng.choice(AD_TYPES, n, p=[0.48, 0.37, 0.15])

    frame = pd.DataFrame({"age":age,"device":device,"daily_watch_minutes":watch,
        "favourite_category":favourite,"time_of_day":time,"ad_category":ad_category,
        "ad_length_seconds":ad_length,"ad_type":ad_type})
    score = synthetic_logit(frame)
    score += rng.normal(0, 0.20, n)
    probability = 1.0 / (1.0 + np.exp(-score))
    click = rng.binomial(1, probability)

    return pd.DataFrame({
        "age": age, "gender": gender, "device": device,
        "daily_watch_minutes": watch, "favourite_category": favourite,
        "time_of_day": time, "ad_category": ad_category,
        "ad_length_seconds": ad_length, "ad_type": ad_type,
        "clicked": click
    })

if __name__ == "__main__":
    df = generate_dataset()
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/youtube_ad_impressions.csv", index=False)
    print(df.head())
    print(f"\nRows: {len(df):,} | Click rate: {df.clicked.mean():.3f}")
