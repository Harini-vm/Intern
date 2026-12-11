"""
Generates a synthetic but realistic ratings.csv: each user has 1-2 favourite
genres and rates movies in those genres higher (with noise).

Run: python generate_ratings.py
"""

import os

import numpy as np
import pandas as pd

GENRES = ["Action", "Sci-Fi", "Drama", "Comedy", "Romance", "Horror", "Animation",
          "Thriller", "Crime", "Family", "Mystery", "Adventure"]


def generate(movies, n_users=60, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for uid in range(1, n_users + 1):
        fav = set(rng.choice(GENRES, size=rng.integers(1, 3), replace=False))
        harshness = rng.normal(0, 0.4)
        seen = rng.choice(len(movies), size=rng.integers(8, 18), replace=False)
        for i in seen:
            m = movies.iloc[i]
            overlap = len(fav & set(m.genres.split("|")))
            score = 2.5 + 1.2 * overlap + harshness + rng.normal(0, 0.6)
            rows.append((uid, int(m.movie_id), float(np.clip(round(score * 2) / 2, 0.5, 5.0))))
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    df = generate(pd.read_csv(os.path.join(here, "movies.csv")))
    df.to_csv(os.path.join(here, "ratings.csv"), index=False)
    print(f"Wrote {len(df)} ratings for {df.user_id.nunique()} users")
