import random

import pytest
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from src.prepare import RATINGS_SCHEMA
from src.recommend import (Recommender, popularity_candidates, popularity_table, rank_top_k)

N_USERS, N_MOVIES, PER_USER = 30, 40, 15


@pytest.fixture(scope="module")
def setup(spark):
    rnd = random.Random(1)
    rows = []
    for u in range(1, N_USERS + 1):
        for m in rnd.sample(range(1, N_MOVIES + 1), PER_USER):
            rows.append((u, m, float(rnd.choice([1, 2, 3, 4, 5])), 1000 + len(rows)))
    train = spark.createDataFrame(rows, RATINGS_SCHEMA).cache()
    model = ALS(rank=4, maxIter=5, regParam=0.1, userCol="userId", itemCol="movieId", ratingCol="rating",
                seed=7, implicitPrefs=False, coldStartStrategy="drop").fit(train)
    seen = {}
    for r in train.collect():
        seen.setdefault(r["userId"], set()).add(r["movieId"])
    users = train.select("userId").distinct()
    return train, model, users, seen


def lists_by_user(df):
    out = {}
    for r in df.orderBy("userId", "rank").collect():
        out.setdefault(r["userId"], []).append((r["rank"], r["movieId"], r["source"], r["score"]))
    return out


@pytest.mark.parametrize("fallback", [False, True])
def test_seen_movies_never_recommended_and_ranks_are_1_to_len(setup, fallback):
    train, model, users, seen = setup
    rec = Recommender(model, train, min_ratings=1, k=10, overgenerate=40)
    got = lists_by_user(rec.top10(users, fallback=fallback))
    rec.release()
    assert len(got) == N_USERS
    for u, items in got.items():
        ranks = [x[0] for x in items]
        movies = [x[1] for x in items]
        assert ranks == list(range(1, len(items) + 1)) and len(items) == 10
        assert not (set(movies) & seen[u])
        assert len(set(movies)) == len(movies)


def test_repeated_run_gives_same_order(setup):
    train, model, users, _ = setup
    rec = Recommender(model, train, min_ratings=1, k=10, overgenerate=40)
    a = lists_by_user(rec.top10(users))
    rec.release()
    b = lists_by_user(rec.top10(users))
    rec.release()
    assert a == b


def test_unknown_user_gets_fallback_list_not_empty(setup):
    train, model, _, seen = setup
    rec = Recommender(model, train, min_ratings=1, k=10, overgenerate=40)
    res = rec.top10_for_user(99999)
    assert len(res) == 10
    assert [x[1] for x in res] == list(range(1, 11))
    assert all(x[3] == "popularity" for x in res)
    assert [x[0] for x in res] == rec.pop_list[:10]
    known = rec.top10_for_user(1)
    assert known[0][3] == "als"


def test_short_als_list_is_filled_without_duplicates_or_seen(setup):
    train, model, users, seen = setup
    rec = Recommender(model, train, min_ratings=1, k=10, overgenerate=10)  # заведомо мало кандидатов
    final = lists_by_user(rec.top10(users))
    counts = {r["userId"]: r["n_candidates"] for r in rec.candidate_counts(users).collect()}
    rec.release()
    assert sum(1 for c in counts.values() if c < 10) > 0
    pop_pos = {m: i for i, m in enumerate(rec.pop_list)}
    for u, items in final.items():
        movies = [x[1] for x in items]
        sources = [x[2] for x in items]
        assert len(items) == 10 and len(set(movies)) == 10 and not (set(movies) & seen[u])
        assert sources == ["als"] * counts[u] + ["popularity"] * (10 - counts[u])
        fill = [pop_pos[m] for m, s in zip(movies, sources) if s == "popularity"]
        assert fill == sorted(fill)


def test_tie_in_score_is_resolved_by_movie_id(spark):
    cands = spark.createDataFrame([(1, 5, 4.0), (1, 3, 4.0), (1, 9, 4.0), (1, 7, 4.5)],
                                  "userId int, movieId int, score double")
    out = [r["movieId"] for r in rank_top_k(cands, 3).orderBy("rank").collect()]
    assert out == [7, 3, 5]


def test_popularity_order_and_threshold(spark):
    rows = ([(1, 10, 5.0, 1)] * 3 + [(2, 10, 3.0, 1)]          # фильм 10: 4 рейтинга, среднее 4.5
            + [(u, 20, 4.0, 1) for u in range(4)]               # фильм 20: 4 рейтинга, среднее 4.0
            + [(u, 30, 5.0, 1) for u in range(4)]               # фильм 30: 4 рейтинга, среднее 5.0
            + [(1, 40, 5.0, 1)] * 2                              # фильм 40: 2 рейтинга, ниже порога
            + [(u, 5, 1.0, 1) for u in range(6)])                # фильм 5: 6 рейтингов
    train = spark.createDataFrame(rows, "userId int, movieId int, rating double, timestamp long")
    pop = popularity_table(train, min_ratings=3).orderBy("pop_rank").collect()
    assert [r["movieId"] for r in pop] == [5, 30, 10, 20]
    assert 40 not in [r["movieId"] for r in pop]


def test_popularity_candidates_keep_order_and_skip_seen(spark):
    rnd = random.Random(3)
    pop_list = list(range(1, 3001))
    rnd.shuffle(pop_list)
    seen = {u: set(rnd.sample(pop_list, 500)) for u in range(5)}
    seen_df = spark.createDataFrame([(u, sorted(s)) for u, s in seen.items()], "userId int, seen array<int>")
    users = spark.createDataFrame([(u,) for u in range(5)] + [(99,)], "userId int")
    out = popularity_candidates(users, seen_df, pop_list, 10).collect()
    got = {}
    for r in sorted(out, key=lambda r: (r["userId"], r["pop_pos"])):
        got.setdefault(r["userId"], []).append(r["movieId"])
    for u in range(5):
        assert got[u] == [m for m in pop_list if m not in seen[u]][:10]
    assert got[99] == pop_list[:10]