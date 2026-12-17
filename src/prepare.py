"""Шаг 1. Временное разбиение MovieLens 20M внутри пользователя, проверки и профиль.

    python -u -m src.prepare

Правило разбиения (внутри каждого пользователя, порядок (timestamp, movieId)):
    n  = число рейтингов пользователя
    b1 = max(1, floor(n * 70 / 100))     позиции 1..b1       -> train (минимум одна запись)
    b2 = max(b1, floor(n * 85 / 100))    позиции b1+1..b2    -> valid
    остальные позиции                                         -> test
Деление целочисленное, поэтому округление не зависит от чисел с плавающей точкой.
"""
import argparse
import csv
from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType

from src.spark_utils import get_spark
from src.utils import ROOT, Timings, apply_overrides, env_info, load_config, save_json

PARTS = ("train", "valid", "test")
RATINGS_SCHEMA = StructType([
    StructField("userId", IntegerType()),
    StructField("movieId", IntegerType()),
    StructField("rating", DoubleType()),
    StructField("timestamp", LongType()),
])
COLS = ["userId", "movieId", "rating", "timestamp"]


def rule_sizes(n, train_pct=70, valid_pct=85):
    """Размеры (train, valid, test) для пользователя с n рейтингами (чистый Python)."""
    b1 = min(n, max(1, n * train_pct // 100))
    b2 = min(n, max(b1, n * valid_pct // 100))
    return b1, b2 - b1, n - b2


def read_ratings(spark, path):
    return spark.read.csv(str(path), header=True, schema=RATINGS_SCHEMA)


def assign_parts(ratings, train_pct=70, valid_pct=85):
    """Добавляет столбцы pos (позиция внутри пользователя), n, b1, b2 и part."""
    by_user = Window.partitionBy("userId")
    ordered = by_user.orderBy("timestamp", "movieId")
    df = (ratings
          .withColumn("pos", F.row_number().over(ordered))
          .withColumn("n", F.count(F.lit(1)).over(by_user)))
    df = df.withColumn("b1", F.greatest(F.lit(1).cast("long"), F.expr(f"(n * {train_pct}) div 100")))
    df = df.withColumn("b2", F.greatest(F.col("b1"), F.expr(f"(n * {valid_pct}) div 100")))
    return df.withColumn(
        "part",
        F.when(F.col("pos") <= F.col("b1"), "train")
        .when(F.col("pos") <= F.col("b2"), "valid")
        .otherwise("test"))


def split_frames(df_with_part):
    return {p: df_with_part.where(F.col("part") == p).select(*COLS) for p in PARTS}


def load_parts(spark, splits_dir):
    return {p: spark.read.parquet(str(splits_dir / f"part={p}")) for p in PARTS}


def part_counts(parts):
    out = {}
    for p, df in parts.items():
        r = df.agg(F.count("*").alias("rows"), F.countDistinct("userId").alias("users"),
                   F.countDistinct("movieId").alias("movies")).first()
        out[p] = {"rows": r["rows"], "users": r["users"], "movies": r["movies"]}
    return out


def overlap_check(parts):
    """Части не пересекаются: число строк равно числу различных пар (userId, movieId) в объединении."""
    rows = {p: parts[p].count() for p in PARTS}
    keys = None
    for p in PARTS:
        s = parts[p].select("userId", "movieId")
        keys = s if keys is None else keys.union(s)
    distinct = keys.distinct().count()
    total = sum(rows.values())
    return {"rows_sum": total, "distinct_keys": distinct,
            "overlap_or_duplicate_rows": total - distinct, "ok": total == distinct}


def time_order_checks(parts):
    """Порядок train <= valid <= test внутри пользователя (для доступных частей).

    viol_*      строгий порядок по паре (timestamp, movieId): max(части A) < min(части B)
    viol_time_* порядок только по времени, как в задании: max(A).timestamp <= min(B).timestamp
    ties_*      пользователи, у которых время на границе совпало (их разводит второй ключ movieId)
    """
    def edge(part, fn, name):
        return parts[part].groupBy("userId").agg(fn(F.struct("timestamp", "movieId")).alias(name))

    e = (edge("train", F.max, "tr_max")
         .join(edge("valid", F.min, "va_min"), "userId", "left")
         .join(edge("valid", F.max, "va_max"), "userId", "left")
         .join(edge("test", F.min, "te_min"), "userId", "left"))

    def ts(c):
        return F.col(f"{c}.timestamp")

    def s(cond):
        return F.sum(cond.cast("long"))

    r = e.agg(
        F.count("*").alias("users_with_train"),
        s(F.col("va_min").isNotNull()).alias("users_with_valid"),
        s(F.col("te_min").isNotNull()).alias("users_with_test"),
        s(F.col("tr_max") >= F.col("va_min")).alias("viol_train_valid"),
        s(F.col("va_max") >= F.col("te_min")).alias("viol_valid_test"),
        s(F.col("tr_max") >= F.col("te_min")).alias("viol_train_test"),
        s(ts("tr_max") > ts("va_min")).alias("viol_time_train_valid"),
        s(ts("va_max") > ts("te_min")).alias("viol_time_valid_test"),
        s(ts("tr_max") > ts("te_min")).alias("viol_time_train_test"),
        s(ts("tr_max") == ts("va_min")).alias("ties_train_valid"),
        s(ts("va_max") == ts("te_min")).alias("ties_valid_test"),
    ).first().asDict()
    out = {k: int(v or 0) for k, v in r.items()}
    out["ok"] = all(out[k] == 0 for k in out if k.startswith("viol_"))
    return out


def history_gaps(parts):
    """Пользователи без проверочной или тестовой части (у всех есть train по правилу b1 >= 1)."""
    tu = parts["train"].select("userId").distinct()
    out = {"users_with_train": tu.count()}
    for name in ("valid", "test"):
        out[f"users_without_{name}_part"] = tu.join(
            parts[name].select("userId").distinct(), "userId", "left_anti").count()
    return out


def cold_start_stats(parts, thr):
    """Доли холодного старта: пользователи и фильмы проверочной/тестовой части без обучающей истории."""
    tr_items = parts["train"].select("movieId").distinct().withColumn("_in", F.lit(1))
    tr_users = parts["train"].select("userId").distinct().withColumn("_in", F.lit(1))
    out = {}
    for name in ("valid", "test"):
        df = parts[name]
        rel = F.col("rating") >= thr
        cold = F.col("_in").isNull()
        a = (df.join(F.broadcast(tr_items), "movieId", "left")
             .agg(F.count("*").alias("rows"),
                  F.sum(cold.cast("long")).alias("rows_cold_item"),
                  F.sum(rel.cast("long")).alias("rows_relevant"),
                  F.sum((rel & cold).cast("long")).alias("rows_relevant_cold_item")).first())
        items = df.select("movieId").distinct()
        users = df.select("userId").distinct()
        n_items, n_users = items.count(), users.count()
        cold_items = items.join(F.broadcast(tr_items), "movieId", "left_anti").count()
        cold_users = users.join(F.broadcast(tr_users), "userId", "left_anti").count()
        rel_users = df.where(rel).select("userId").distinct().count()

        def share(a_, b_):
            return (a_ / b_) if b_ else 0.0

        out[name] = {
            "rows": a["rows"], "rows_cold_item": a["rows_cold_item"],
            "share_rows_cold_item": share(a["rows_cold_item"], a["rows"]),
            "rows_relevant": a["rows_relevant"], "rows_relevant_cold_item": a["rows_relevant_cold_item"],
            "share_relevant_rows_cold_item": share(a["rows_relevant_cold_item"], a["rows_relevant"]),
            "users": n_users, "cold_users": cold_users, "share_cold_users": share(cold_users, n_users),
            "items": n_items, "cold_items": cold_items, "share_cold_items": share(cold_items, n_items),
            "users_with_relevant": rel_users, "users_without_relevant": n_users - rel_users,
        }
    return out


def history_stats(parts):
    """Размеры обучающей истории пользователей и популярность фильмов (для порогов в плане)."""
    uc = parts["train"].groupBy("userId").count()
    qs = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    quant = dict(zip(map(str, qs), uc.approxQuantile("count", qs, 0.001)))
    ut = (5, 10, 15, 20, 30, 50, 100)
    ur = uc.agg(*[F.sum((F.col("count") < t).cast("long")).alias(f"lt_{t}") for t in ut]).first().asDict()
    ic = parts["train"].groupBy("movieId").count()
    it = (5, 10, 20, 50, 100, 200, 500)
    ir = ic.agg(*[F.sum((F.col("count") >= t).cast("long")).alias(f"ge_{t}") for t in it]).first().asDict()
    return {"train_ratings_per_user_quantiles": quant, "train_users_with_fewer_than": ur,
            "train_items_with_at_least": ir}


def example_user(parts, min_n=20):
    """Все рейтинги одного пользователя с метками частей (для проверки правила глазами)."""
    allp = None
    for p in PARTS:
        d = parts[p].withColumn("part", F.lit(p))
        allp = d if allp is None else allp.union(d)
    uid = (allp.groupBy("userId").count().where(F.col("count") >= min_n)
           .orderBy("count", "userId").first()["userId"])
    rows = allp.where(F.col("userId") == uid).orderBy("timestamp", "movieId").collect()
    out = []
    for i, r in enumerate(rows, 1):
        out.append({"pos": i, "userId": r["userId"], "movieId": r["movieId"], "rating": r["rating"],
                    "timestamp": r["timestamp"],
                    "datetime_utc": datetime.fromtimestamp(r["timestamp"], tz=timezone.utc).isoformat(),
                    "part": r["part"]})
    return uid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    sp, thr = cfg["split"], cfg["relevance_threshold"]
    splits_dir = ROOT / cfg["paths"]["splits"]
    out_dir = ROOT / cfg["results_dir"] / "raw" / "prepare"
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = get_spark(cfg)
    timings = Timings()
    ratings = read_ratings(spark, ROOT / cfg["paths"]["ratings"])

    with timings.measure("source_profile"):
        r = ratings.agg(F.count("*").alias("rows"), F.countDistinct("userId").alias("users"),
                        F.countDistinct("movieId").alias("movies")).first()
        keys = ratings.select("userId", "movieId").distinct().count()
        movies_file = spark.read.csv(str(ROOT / cfg["paths"]["movies"]), header=True).count()
    source = {"ratings_rows": r["rows"], "unique_user_movie_keys": keys,
              "users": r["users"], "movies_rated": r["movies"], "movies_in_catalog_file": movies_file}

    with timings.measure("split_and_write"):
        df = assign_parts(ratings, sp["train_pct"], sp["valid_pct"])
        (df.select(*COLS, "part").write.mode("overwrite").partitionBy("part").parquet(str(splits_dir)))

    parts = load_parts(spark, splits_dir)
    with timings.measure("profile_and_checks"):
        counts = part_counts(parts)
        overlap = overlap_check(parts)
        order = time_order_checks(parts)
        gaps = history_gaps(parts)
        cold = cold_start_stats(parts, thr)
        hist = history_stats(parts)
        uid, example = example_user(parts)

    total = sum(c["rows"] for c in counts.values())
    checks = {
        "rows_preserved": total == source["ratings_rows"],
        "source_keys_unique": source["unique_user_movie_keys"] == source["ratings_rows"],
        "parts_disjoint": overlap["ok"],
        "time_order": order["ok"],
    }
    checks["all_ok"] = all(checks.values())
    profile = {
        "rule": {"train_pct": sp["train_pct"], "valid_pct": sp["valid_pct"],
                 "order": ["timestamp", "movieId"], "min_train_rows_per_user": 1,
                 "rounding": "b1 = max(1, n*train_pct div 100); b2 = max(b1, n*valid_pct div 100)",
                 "sizes_train_valid_test": {str(n): rule_sizes(n, sp["train_pct"], sp["valid_pct"])
                                            for n in (1, 2, 3, 4, 10, 20, 21, 100)}},
        "relevance_threshold": thr, "source": source,
        "parts": {p: {**counts[p], "share_of_rows": counts[p]["rows"] / total} for p in PARTS},
        "checks": checks, "overlap": overlap, "time_order": order,
        "incomplete_histories": gaps, "cold_start": cold, "history_stats": hist,
        "example_user": uid,
    }
    res = ROOT / cfg["results_dir"]
    save_json(profile, res / "split_profile.json")
    save_json(cfg, out_dir / "config_effective.json")
    save_json(env_info(spark), out_dir / "env.json")
    timings.to_csv(out_dir / "timings.csv")
    with open(res / "split_example_user.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(example[0]))
        w.writeheader()
        w.writerows(example)

    print("\nчасти:", {p: counts[p]["rows"] for p in PARTS})
    print("проверки:", checks)
    print("пользователей без valid/test:", gaps)
    print("холодный старт:", {k: {m: cold[k][m] for m in ("share_rows_cold_item", "share_cold_items", "share_cold_users",
                                                             "users_without_relevant")} for k in cold})
    print("timings:", [(x["stage"], x["seconds"]) for x in timings.rows])
    spark.stop()
    if not checks["all_ok"]:
        raise SystemExit("ПРОВЕРКИ НЕ ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()