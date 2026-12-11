# Task 4 – Movie Recommendation System

Suggests movies using three techniques on a 35-movie dataset with 60 users / ~750 ratings.

| Technique | How it works |
|---|---|
| **Content-based filtering** | TF-IDF vectors of each movie's genres + keywords; recommends movies with highest cosine similarity to what you liked. |
| **Collaborative filtering** (item-item) | Builds a user × movie rating matrix, mean-centres each user, computes item-item cosine similarity, then predicts your rating for unseen movies as a similarity-weighted average of your own ratings. |
| **Hybrid** | `0.5 × CF score + 0.5 × content score` (normalised). |
| **Cold start** | A new user types movies/genres they like → content-based recommendations. |

The program also prints a hold-out **RMSE** (20% of ratings hidden) to measure CF accuracy (~0.99 on a 0.5–5 scale).

## Run
```
pip install -r requirements.txt
python recommender.py
```

## Test
```
python -m pytest -q
```

## Data
- `data/movies.csv` – id, title, genres, keywords
- `data/ratings.csv` – user_id, movie_id, rating. Synthetic: produced by `generate_ratings.py`, where each user has favourite genres and rates them higher. Replace with MovieLens (`ratings.csv` / `movies.csv` with the same column names, plus a `keywords` column, which can be empty) to use real data.
