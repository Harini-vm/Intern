from recommender import MovieRecommender, evaluate_cf, load_data

movies, ratings = load_data()
rec = MovieRecommender(movies, ratings)


def test_similar_movies_share_genre():
    top = rec.similar_movies(rec.find_movie("Iron Man"), n=3)
    titles = [t for t, _, _ in top]
    assert "Iron Man" not in titles
    assert any(t in titles for t in ("The Avengers", "Avengers: Endgame"))


def test_user_recs_exclude_rated():
    uid = 1
    rated = set(movies.set_index("movie_id").title[ratings[ratings.user_id == uid].movie_id])
    for fn in (rec.recommend_cf, rec.recommend_content, rec.recommend_hybrid):
        recs = fn(uid)
        assert recs and not rated & {t for t, _, _ in recs}


def test_cold_start():
    titles = [t for t, _, _ in rec.recommend_from_preferences(["toy story"], ["animation"])]
    assert "Toy Story" not in titles
    assert any(t in titles for t in ("Finding Nemo", "Coco"))


def test_cf_rmse_reasonable():
    assert evaluate_cf(movies, ratings) < 1.5
