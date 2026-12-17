"""Первые 10 рекомендаций: ALS, исключение просмотренного, популярность и резервная стратегия.

Порядок для известного пользователя:
  1. избыточный список ALS (recommendForUserSubset);
  2. исключение фильмов, оценённых в обучающей части;
  3. стабильный порядок: score по убыванию, при равенстве movieId по возрастанию;
  4. сокращение до k, rank = 1..длина списка;
  5. если кандидатов меньше k, список дополняется популярными фильмами (без просмотренных и дублей),
     порядок ALS сохраняется; у нового пользователя (ALS его не знает) список целиком из популярности.
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

LIST_COLS = ["userId", "movieId", "rank", "score", "source"]


def popularity_table(train, min_ratings):
    """Популярность только по обучающей части: n_ratings, затем avg_rating, затем movieId."""
    stats = train.groupBy("movieId").agg(F.count("*").alias("n_ratings"), F.avg("rating").alias("avg_rating"))
    w = Window.orderBy(F.col("n_ratings").desc(), F.col("avg_rating").desc(), F.col("movieId").asc())
    return stats.where(F.col("n_ratings") >= min_ratings).withColumn("pop_rank", F.row_number().over(w))


def als_candidates(model, users, overgenerate):
    """DataFrame(userId, movieId, score): избыточный список ALS; незнакомые модели пользователи пропускаются."""
    recs = model.recommendForUserSubset(users.select("userId"), overgenerate)
    return (recs.select("userId", F.explode("recommendations").alias("rec"))
            .select("userId", F.col("rec.movieId").alias("movieId"),
                    F.col("rec.rating").cast("double").alias("score")))


def rank_top_k(cands, k):
    """Стабильное ранжирование и сокращение до k; n_candidates = число кандидатов пользователя до сокращения."""
    part = Window.partitionBy("userId")
    w = part.orderBy(F.col("score").desc(), F.col("movieId").asc())
    return (cands.withColumn("n_candidates", F.count(F.lit(1)).over(part))
            .withColumn("rank", F.row_number().over(w))
            .where(F.col("rank") <= k))


def popularity_candidates(users, seen_sets, pop_list, n):
    """Первые n популярных фильмов без просмотренных: DataFrame(userId, movieId, pop_pos)."""
    spark = users.sparkSession
    pop_df = spark.createDataFrame([(pop_list,)], "pop array<int>")
    j = (users.select("userId").distinct()
         .join(seen_sets, "userId", "left")
         .crossJoin(F.broadcast(pop_df))
         .withColumn("seen", F.coalesce(F.col("seen"), F.expr("cast(array() as array<int>)")))
         .withColumn("picked", F.slice(F.array_except(F.col("pop"), F.col("seen")), 1, n)))
    return (j.select("userId", F.posexplode("picked").alias("pos0", "movieId"))
            .withColumn("pop_pos", F.col("pos0") + 1).drop("pos0"))


class Recommender:
    def __init__(self, model, train, min_ratings, k=10, overgenerate=200):
        self.spark = train.sparkSession
        self.model, self.train, self.k, self.overgenerate = model, train, k, overgenerate
        self.pop = popularity_table(train, min_ratings).cache()
        self.pop_list = [r["movieId"] for r in self.pop.orderBy("pop_rank").select("movieId").collect()]
        self._cache, self._last_als = [], None

    def _users(self, users):
        return users.select("userId").distinct()

    def _seen_pairs(self, users):
        return (self.train.select("userId", "movieId")
                .join(F.broadcast(self._users(users)), "userId", "left_semi"))

    def _seen_sets(self, users):
        return self._seen_pairs(users).groupBy("userId").agg(F.collect_set("movieId").alias("seen"))

    def als_top10(self, users):
        """Список ALS без просмотренного (кеш; материализуется здесь, чтобы время включало расчёт ALS)."""
        users = self._users(users)
        cands = als_candidates(self.model, users, self.overgenerate)
        fresh = cands.join(self._seen_pairs(users), ["userId", "movieId"], "left_anti")
        als = rank_top_k(fresh, self.k).withColumn("source", F.lit("als")).persist()
        als.count()
        self._cache.append(als)
        self._last_als = als
        return als

    def popularity_top(self, users, n):
        users = self._users(users)
        pc = popularity_candidates(users, self._seen_sets(users), self.pop_list, n)
        scores = self.pop.select("movieId", F.col("n_ratings").cast("double").alias("score"))
        return pc.join(F.broadcast(scores), "movieId", "left")

    def popularity_top10(self, users):
        """Базовый метод: только популярность, без ALS."""
        return (self.popularity_top(users, self.k)
                .select("userId", "movieId", F.col("pop_pos").cast("int").alias("rank"), "score",
                        F.lit("popularity").alias("source")))

    def top10(self, users, fallback=True):
        """Первые k рекомендаций; при fallback список ALS дополняется популярностью."""
        users = self._users(users)
        als = self.als_top10(users)
        base = als.select(*LIST_COLS)
        if not fallback:
            return base
        m = als.groupBy("userId").agg(F.count("*").alias("m"))
        w = Window.partitionBy("userId").orderBy("pop_pos")
        fill = (self.popularity_top(users, self.k)
                .join(als.select("userId", "movieId"), ["userId", "movieId"], "left_anti")
                .join(m, "userId", "left")
                .withColumn("m", F.coalesce(F.col("m"), F.lit(0)))
                .withColumn("fpos", F.row_number().over(w))
                .where(F.col("fpos") <= F.lit(self.k) - F.col("m"))
                .select("userId", "movieId", (F.col("m") + F.col("fpos")).cast("int").alias("rank"),
                        "score", F.lit("popularity").alias("source")))
        return base.unionByName(fill)

    def candidate_counts(self, users):
        """DataFrame(userId, n_candidates) по последнему вызову: 0, если ALS пользователя не знает."""
        cnt = self._last_als.select("userId", "n_candidates").distinct()
        return self._users(users).join(cnt, "userId", "left").fillna(0, subset=["n_candidates"])

    def top10_for_user(self, user_id, fallback=True):
        """Список одного пользователя [(movieId, rank, score, source)]; неизвестный получает резервный."""
        users = self.spark.createDataFrame([(int(user_id),)], "userId int")
        try:
            rows = self.top10(users, fallback).orderBy("rank").collect()
        finally:
            self.release()
        return [(r["movieId"], r["rank"], r["score"], r["source"]) for r in rows]

    def release(self):
        for df in self._cache:
            df.unpersist()
        self._cache, self._last_als = [], None