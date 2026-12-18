"""Шаг 5. Диагностика результатов и примеры (после финальной оценки; параметры не меняются).

    python -u -m src.diagnostics

1. Профиль популярности рекомендованных фильмов (число обучающих рейтингов) для списков ALS, для
   списков популярности и для релевантных оценок теста: проверка объяснения результата ALS.
2. Демонстрация резервной стратегии: избыточный список ALS сокращён до 12, у части пользователей
   остаётся меньше 10 кандидатов; сравниваются списки ALS и ALS с резервной стратегией.
3. Примеры: пользователь с самой короткой историей, с самой длинной и неизвестный пользователь.
Выход: results/diagnostics.json, results/examples.md
"""
import argparse
import json

from pyspark.ml.recommendation import ALSModel
from pyspark.sql import functions as F

from src.evaluate import ranking_metrics
from src.recommend import Recommender
from src.spark_utils import get_spark
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json

BUCKETS = ["нет в обучении", "<50", "50-499", ">=500"]


def bucket(col):
    return (F.when(col.isNull(), "нет в обучении").when(col < 50, "<50")
            .when(col < 500, "50-499").otherwise(">=500"))


def popularity_profile(items, item_counts):
    """items: DataFrame со столбцом movieId (строка на рекомендацию или на релевантную оценку)."""
    j = items.select("movieId").join(F.broadcast(item_counts), "movieId", "left").cache()
    n = j.count()
    q = j.agg(F.percentile_approx("n_ratings", [0.1, 0.5, 0.9]).alias("q")).first()["q"]
    by = {r["b"]: r["c"] for r in
          j.groupBy(bucket(F.col("n_ratings")).alias("b")).agg(F.count("*").alias("c")).collect()}
    d = j.select("movieId", "n_ratings").distinct()
    nd = d.count()
    med = d.agg(F.percentile_approx("n_ratings", 0.5).alias("m")).first()["m"]
    j.unpersist()
    return {"rows": n, "distinct_movies": nd,
            "n_ratings_p10_p50_p90_by_rows": None if q is None else [float(x) for x in q],
            "median_n_ratings_distinct_movies": None if med is None else float(med),
            "share_rows_by_train_ratings_bucket": {b: (by.get(b, 0) / n if n else 0.0) for b in BUCKETS}}


def pick(m):
    return {"n_eval_users": m["n_eval_users"], "p_at_10": m["p_at_10"], "r_at_10": m["r_at_10"],
            "map_at_10": m["map_at_10"], "coverage_users": m["coverage_users"]["value"],
            "coverage_lists": m["coverage_lists"]["value"]}


def fallback_demo(model, train, test, plan, cfg, catalog, test_users, over=12, n_users=5000):
    k, thr = plan["recommendation"]["k"], cfg["relevance_threshold"]
    users = test_users.orderBy(F.rand(cfg["seed"])).limit(n_users).cache()
    n = users.count()
    truth = test.join(F.broadcast(users.select("userId")), "userId", "left_semi")
    rec = Recommender(model, train, plan["popularity"]["min_ratings"], k, over)
    base = rec.top10(users, fallback=False).persist()
    base.count()
    cc = rec.candidate_counts(users).cache()
    short = cc.where(F.col("n_candidates") < k).count()
    zero = cc.where(F.col("n_candidates") == 0).count()
    m_base = ranking_metrics(base, truth, thr, catalog, k)
    full = rec.top10(users, fallback=True).persist()
    full.count()
    m_full = ranking_metrics(full, truth, thr, catalog, k)
    ex = (full.where(F.col("source") == "popularity").groupBy("userId").agg(F.count("*").alias("c"))
          .orderBy(F.desc("c"), "userId").first())
    example = None
    if ex is not None:
        uid = ex["userId"]

        def rows(df):
            return [(r["movieId"], r["rank"], r["score"], r["source"])
                    for r in df.where(F.col("userId") == uid).orderBy("rank").collect()]

        example = {"userId": uid, "als_only": rows(base), "with_fallback": rows(full)}
    out = {"sample_users": n, "overgenerate": over, "users_lt10_candidates": short,
           "users_zero_candidates": zero, "als_only": pick(m_base), "als_with_fallback": pick(m_full),
           "example": example}
    for df in (base, full, cc, users):
        df.unpersist()
    rec.release()
    return out


def md_list(title, rows, titles):
    out = [f"**{title}**", "", "| rank | movieId | фильм | score | source |", "|---|---|---|---|---|"]
    for movie, rank, score, source in sorted(rows, key=lambda r: r[1]):
        sc = float("nan") if score is None else score
        out.append(f"| {rank} | {movie} | {titles.get(movie, '?')} | {sc:.3f} | {source} |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--plan", default="configs/plan.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    res = ROOT / cfg["results_dir"]
    chosen = json.loads((res / "selected_config.json").read_text(encoding="utf-8"))["chosen"]

    spark = get_spark(cfg)
    k, thr = plan["recommendation"]["k"], cfg["relevance_threshold"]
    splits = ROOT / cfg["paths"]["splits"]
    train = spark.read.parquet(str(splits / "part=train")).cache()
    test = spark.read.parquet(str(splits / "part=test")).cache()
    model = ALSModel.load(str(ROOT / "work" / "models" / chosen["run_id"]))
    catalog = train.select("movieId").distinct().count()
    item_counts = train.groupBy("movieId").agg(F.count("*").alias("n_ratings")).cache()
    test_users = test.select("userId").distinct().cache()
    min_r = plan["popularity"]["min_ratings"]

    # 1. профиль популярности
    als_lists = spark.read.parquet(str(res / "top10.parquet")).where(F.col("source") == "als")
    rec = Recommender(model, train, min_r, k, plan["recommendation"]["overgenerate"])
    pop_lists = rec.popularity_top10(test_users)
    profile = {
        "ALS (top10.parquet, source=als)": popularity_profile(als_lists, item_counts),
        "Популярность (top-10 без просмотренных)": popularity_profile(pop_lists, item_counts),
        "Релевантные оценки теста (rating >= 4)": popularity_profile(test.where(F.col("rating") >= thr), item_counts),
    }
    print("профиль популярности:", json.dumps(profile, ensure_ascii=False)[:1500], flush=True)

    # 2. демонстрация резервной стратегии
    demo = fallback_demo(model, train, test, plan, cfg, catalog, test_users)
    print("резервная стратегия:", {x: demo[x] for x in ("sample_users", "users_lt10_candidates",
                                                           "als_only", "als_with_fallback")}, flush=True)

    # 3. примеры
    tc = train.groupBy("userId").agg(F.count("*").alias("train_n")).cache()
    s_u, l_u = tc.orderBy("train_n", "userId").first(), tc.orderBy(F.desc("train_n"), "userId").first()
    cases = [("Пользователь с самой короткой историей", s_u["userId"], s_u["train_n"]),
             ("Пользователь с самой длинной историей", l_u["userId"], l_u["train_n"]),
             ("Неизвестный пользователь (резервная стратегия)", -1, 0)]
    examples, ids = [], set()
    for title, uid, n in cases:
        lst = rec.top10_for_user(uid)
        hist = []
        if uid > 0:
            hist = [(r["movieId"], r["rating"]) for r in
                    train.where(F.col("userId") == uid).orderBy(F.desc("rating"), F.desc("timestamp")).limit(5).collect()]
        examples.append((title, uid, n, hist, lst))
        ids |= {m for m, *_ in lst} | {m for m, _ in hist}
    if demo["example"]:
        for key in ("als_only", "with_fallback"):
            ids |= {m for m, *_ in demo["example"][key]}
    movies = spark.read.csv(str(ROOT / cfg["paths"]["movies"]), header=True)
    titles = {int(r["movieId"]): r["title"] for r in
              movies.where(F.col("movieId").cast("int").isin(list(ids))).select("movieId", "title").collect()}

    md = ["# Примеры списков первых 10 рекомендаций", ""]
    for title, uid, n, hist, lst in examples:
        md += [f"## {title}", "", f"userId = {uid}, число обучающих рейтингов: {n}", ""]
        if hist:
            md += ["Лучшие оценки в обучающей части:", ""] + \
                  [f"- {titles.get(m, '?')} (movieId {m}): {r}" for m, r in hist] + [""]
        md += md_list("Первые 10", lst, titles)
    if demo["example"]:
        ex = demo["example"]
        md += [f"## Короткий список ALS дополнен популярностью (избыточный список {demo['overgenerate']})", "",
               f"userId = {ex['userId']}", ""]
        md += md_list("Только ALS", ex["als_only"], titles) + md_list("ALS с резервной стратегией", ex["with_fallback"], titles)
    (res / "examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json({"selected": chosen, "popularity_profile": profile, "fallback_demo": demo,
               "examples": [{"title": t, "userId": u, "train_n": n, "history": h, "top10": l}
                            for t, u, n, h, l in examples], "env": env_info(spark)},
              res / "diagnostics.json")
    print("готово: results/diagnostics.json, results/examples.md", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()