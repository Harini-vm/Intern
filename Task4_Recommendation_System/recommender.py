"""
Task 4 - Movie Recommendation System
====================================
Three recommenders on a small movie dataset:

1. Content-based filtering  - TF-IDF on genres + keywords, cosine similarity.
2. Collaborative filtering  - item-item cosine similarity on the user-rating matrix.
3. Hybrid                   - weighted blend of the two scores.

Run:  python recommender.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class MovieRecommender:
    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movies.movie_id)}

        # ---- content features ------------------------------------------
        text = (self.movies.genres.str.replace("|", " ", regex=False) + " "
                + self.movies.genres.str.replace("|", " ", regex=False) + " "  # weight genres x2
                + self.movies.keywords.fillna(""))
        tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\-]+")
        self.content_sim = cosine_similarity(tfidf.fit_transform(text))

        # ---- user x item rating matrix ---------------------------------
        self.matrix = ratings.pivot_table(index="user_id", columns="movie_id", values="rating").reindex(
            columns=self.movies.movie_id)
        # mean-centre each user's ratings so "harsh" and "generous" raters are comparable
        centred = self.matrix.sub(self.matrix.mean(axis=1), axis=0).fillna(0.0)
        self.item_sim = cosine_similarity(centred.T.values)

    # -------------------------------------------------------------------
    def find_movie(self, query: str):
        q = query.strip().lower()
        exact = self.movies[self.movies.title.str.lower() == q]
        if len(exact):
            return exact.iloc[0].movie_id
        partial = self.movies[self.movies.title.str.lower().str.contains(q, regex=False)]
        return partial.iloc[0].movie_id if len(partial) else None

    def _top(self, scores, exclude, n):
        scores = scores.copy()
        scores[list(exclude)] = -np.inf
        order = np.argsort(-scores)[:n]
        return [(self.movies.title[i], self.movies.genres[i], float(scores[i])) for i in order
                if np.isfinite(scores[i])]

    # ---- 1. content-based --------------------------------------------
    def similar_movies(self, movie_id, n=5):
        idx = self.id_to_idx[movie_id]
        return self._top(self.content_sim[idx], {idx}, n)

    def content_scores_for_user(self, user_id):
        liked = self.matrix.loc[user_id].dropna()
        liked = liked[liked >= 4]
        if liked.empty:
            return np.zeros(len(self.movies))
        idx = [self.id_to_idx[m] for m in liked.index]
        return self.content_sim[idx].mean(axis=0)

    # ---- 2. collaborative filtering ----------------------------------
    def cf_scores_for_user(self, user_id):
        """Predicted rating for every movie = weighted average of the user's ratings
        on similar items (item-item CF)."""
        user = self.matrix.loc[user_id].values
        rated = ~np.isnan(user)
        if not rated.any():
            return np.zeros(len(self.movies))
        sims = self.item_sim[:, rated]                         # (items, rated items)
        weights = np.clip(sims, 0, None)
        denom = weights.sum(axis=1)
        pred = np.where(denom > 0, weights @ user[rated] / np.maximum(denom, 1e-9), np.nanmean(user))
        return pred

    def _rated_idx(self, user_id):
        return {self.id_to_idx[m] for m in self.matrix.loc[user_id].dropna().index}

    def recommend_cf(self, user_id, n=5):
        return self._top(self.cf_scores_for_user(user_id), self._rated_idx(user_id), n)

    def recommend_content(self, user_id, n=5):
        return self._top(self.content_scores_for_user(user_id), self._rated_idx(user_id), n)

    # ---- 3. hybrid -----------------------------------------------------
    def recommend_hybrid(self, user_id, n=5, alpha=0.5):
        cf = self.cf_scores_for_user(user_id) / 5.0                    # scale to 0-1
        cb = self.content_scores_for_user(user_id)
        cb = cb / cb.max() if cb.max() > 0 else cb
        return self._top(alpha * cf + (1 - alpha) * cb, self._rated_idx(user_id), n)

    # ---- new user from preferences ------------------------------------
    def recommend_from_preferences(self, liked_titles, genres=(), n=5):
        """Cold-start: recommend from movies/genres a new user says they like."""
        scores = np.zeros(len(self.movies))
        exclude = set()
        for t in liked_titles:
            mid = self.find_movie(t)
            if mid is not None:
                idx = self.id_to_idx[mid]
                scores += self.content_sim[idx]
                exclude.add(idx)
        for g in genres:
            scores += self.movies.genres.str.lower().str.contains(g.strip().lower(), regex=False).values * 0.5
        return self._top(scores, exclude, n)


# ---------------------------------------------------------------------------
def evaluate_cf(movies, ratings, seed=0):
    """Hold out 20% of ratings and report RMSE of the CF rating predictions."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < 0.2
    train, test = ratings[~mask], ratings[mask]
    rec = MovieRecommender(movies, train)
    errs = []
    for uid, group in test.groupby("user_id"):
        if uid not in rec.matrix.index:
            continue
        pred = rec.cf_scores_for_user(uid)
        for _, r in group.iterrows():
            errs.append(pred[rec.id_to_idx[r.movie_id]] - r.rating)
    return float(np.sqrt(np.mean(np.square(errs))))


def load_data():
    movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
    ratings_path = os.path.join(DATA_DIR, "ratings.csv")
    if not os.path.exists(ratings_path):
        from generate_ratings import generate
        generate(movies).to_csv(ratings_path, index=False)
    return movies, pd.read_csv(ratings_path)


def print_list(title, items):
    print(f"\n{title}")
    for i, (name, genres, score) in enumerate(items, 1):
        print(f"  {i}. {name:<38} [{genres}]  score={score:.2f}")


def main():
    movies, ratings = load_data()
    rec = MovieRecommender(movies, ratings)
    print("=== Movie Recommendation System ===")
    print(f"{len(movies)} movies, {ratings.user_id.nunique()} users, {len(ratings)} ratings")
    print(f"Collaborative filtering hold-out RMSE: {evaluate_cf(movies, ratings):.3f}")

    menu = """
1. Movies similar to a movie (content-based)
2. Recommendations for an existing user (collaborative / content / hybrid)
3. Recommendations for me (tell us what you like)
4. List all movies
5. Quit"""
    while True:
        print(menu)
        choice = input("Choose 1-5: ").strip()
        if choice == "1":
            mid = rec.find_movie(input("Movie title: "))
            if mid is None:
                print("Movie not found.")
                continue
            print_list(f"Because you liked {movies.set_index('movie_id').title[mid]}:", rec.similar_movies(mid))
        elif choice == "2":
            try:
                uid = int(input(f"User id (1-{ratings.user_id.max()}): "))
                assert uid in rec.matrix.index
            except (ValueError, AssertionError):
                print("Unknown user.")
                continue
            top = ratings[ratings.user_id == uid].sort_values("rating", ascending=False).head(5)
            print("\nUser's top-rated movies:")
            for _, r in top.iterrows():
                print(f"  {movies.set_index('movie_id').title[r.movie_id]} ({r.rating})")
            print_list("Collaborative filtering (predicted rating):", rec.recommend_cf(uid))
            print_list("Content-based:", rec.recommend_content(uid))
            print_list("Hybrid:", rec.recommend_hybrid(uid))
        elif choice == "3":
            liked = [t for t in input("Movies you like (comma separated): ").split(",") if t.strip()]
            genres = [g for g in input("Favourite genres (comma separated, optional): ").split(",") if g.strip()]
            print_list("Recommended for you:", rec.recommend_from_preferences(liked, genres))
        elif choice == "4":
            for _, m in movies.iterrows():
                print(f"  {m.movie_id:>2}. {m.title} [{m.genres}]")
        elif choice == "5":
            break


if __name__ == "__main__":
    main()
