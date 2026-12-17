"""Метрики качества (проверочная и тестовая части).

Релевантный фильм: оценка пользователя в оцениваемой части >= 4.0 (rel_u = множество таких фильмов).
U = пользователи части с |rel_u| >= 1. По ним усредняются P@10, R@10, MAP@10.
    P@10_u = hits_u / 10                         (знаменатель всегда 10, даже если список короче)
    R@10_u = hits_u / |rel_u|
    AP@10_u = (1 / min(|rel_u|, 10)) * sum_{k=1..10} P@k_u * rel_k_u
    P@10 = среднее P@10_u по U (то же для R@10, MAP@10); пользователь из U без списка даёт 0.
Дополнительно: P@10 по всем пользователям части (пользователи без релевантных дают 0).
Покрытие пользователей = |{u in U: список непуст}| / |U|
Покрытие списков        = |{u in U: в списке 10 фильмов}| / |U|
Покрытие каталога       = |{фильмы хотя бы в одном списке пользователей U}| / |каталог|
RMSE и MAE считаются по строкам, для которых ALS дал прогноз (coldStartStrategy = drop);
dropped_share = доля строк, отброшенных стратегией.
"""
import math
import time

from pyspark.sql import Window
from pyspark.sql import functions as F


def rating_errors(pred, n_rows_total):
    """pred: DataFrame(rating, prediction) только со строками, для которых есть прогноз."""
    r = pred.agg(F.count("*").alias("n"),
                 F.avg(F.pow(F.col("rating") - F.col("prediction"), 2.0)).alias("mse"),
                 F.avg(F.abs(F.col("rating") - F.col("prediction"))).alias("mae")).first()
    n = r["n"]
    return {"rows_total": n_rows_total, "rows_with_prediction": n,
            "rows_dropped": n_rows_total - n,
            "dropped_share": (n_rows_total - n) / n_rows_total if n_rows_total else 0.0,
            "rmse": math.sqrt(r["mse"]) if n else float("nan"),
            "mae": r["mae"] if n else float("nan")}


def rating_metrics(model, rows):
    """RMSE/MAE для строк с прогнозом и время transform (включает расчёт прогнозов)."""
    n_total = rows.count()
    pred = (model.transform(rows)
            .select("rating", F.col("prediction").cast("double").alias("prediction")).cache())
    t0 = time.perf_counter()
    pred.count()
    transform_s = time.perf_counter() - t0
    out = rating_errors(pred, n_total)
    out["transform_seconds"] = transform_s
    pred.unpersist()
    return out


def per_user_table(lists, truth, thr, k=10):
    """DataFrame по пользователям множества U: n_rel, hits, list_len, p, r, ap."""
    lists = lists.where(F.col("rank") <= k).select("userId", "movieId", "rank")
    rel = truth.where(F.col("rating") >= thr).select("userId", "movieId")
    n_rel = rel.groupBy("userId").agg(F.count("*").alias("n_rel"))
    hit = (lists.join(rel.withColumn("_rel", F.lit(1)), ["userId", "movieId"], "left")
           .withColumn("hit", F.coalesce(F.col("_rel"), F.lit(0))).drop("_rel"))
    w = Window.partitionBy("userId").orderBy("rank")
    hit = (hit.withColumn("cum_hits", F.sum("hit").over(w))
           .withColumn("prec_at_hit", F.col("hit") * F.col("cum_hits") / F.col("rank")))
    per = hit.groupBy("userId").agg(F.sum("hit").alias("hits"), F.sum("prec_at_hit").alias("ap_sum"),
                                    F.count("*").alias("list_len"))
    u = n_rel.join(per, "userId", "left").fillna(0, subset=["hits", "ap_sum", "list_len"])
    return (u.withColumn("p", F.col("hits") / F.lit(float(k)))
            .withColumn("r", F.col("hits") / F.col("n_rel"))
            .withColumn("ap", F.col("ap_sum") / F.least(F.col("n_rel"), F.lit(k))))


def summarize(u, k=10):
    """Средние метрики и покрытия по таблице per_user_table (в том числе по её подмножеству)."""
    a = u.agg(F.count("*").alias("n"), F.sum("p").alias("sum_p"), F.avg("p").alias("p"),
              F.avg("r").alias("r"), F.avg("ap").alias("ap"),
              F.sum((F.col("list_len") >= 1).cast("long")).alias("with_list"),
              F.sum((F.col("list_len") >= k).cast("long")).alias("full_list")).first()
    n = a["n"]

    def frac(x):
        return {"numerator": int(x or 0), "denominator": n, "value": (x or 0) / n if n else 0.0}

    return {"n_eval_users": n, "p_at_10": a["p"] or 0.0, "r_at_10": a["r"] or 0.0,
            "map_at_10": a["ap"] or 0.0, "sum_p": a["sum_p"] or 0.0,
            "coverage_users": frac(a["with_list"]), "coverage_lists": frac(a["full_list"])}


def catalog_coverage(lists, eval_users, catalog_size, k=10):
    n = (lists.where(F.col("rank") <= k)
         .join(F.broadcast(eval_users.select("userId")), "userId", "left_semi")
         .select("movieId").distinct().count())
    return {"numerator": n, "denominator": catalog_size, "value": n / catalog_size if catalog_size else 0.0}


def ranking_metrics(lists, truth, thr, catalog_size, k=10):
    u = per_user_table(lists, truth, thr, k).cache()
    s = summarize(u, k)
    n_part = truth.select("userId").distinct().count()
    out = {"n_users_part": n_part, "n_eval_users": s["n_eval_users"],
           "users_without_relevant": n_part - s["n_eval_users"],
           "p_at_10": s["p_at_10"], "r_at_10": s["r_at_10"], "map_at_10": s["map_at_10"],
           "p_at_10_all_users": s["sum_p"] / n_part if n_part else 0.0,
           "coverage_users": s["coverage_users"], "coverage_lists": s["coverage_lists"],
           "coverage_catalog": catalog_coverage(lists, u, catalog_size, k)}
    u.unpersist()
    return out