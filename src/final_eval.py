"""Шаг 4. Финальная оценка на тестовой части (после фиксации конфигурации по valid).

    python -u -m src.final_eval --smoke          # проверка конвейера на 2% пользователей
    nohup python -u -m src.final_eval > results/raw/final_eval.log 2>&1 &

Три системы на одном множестве пользователей: ALS, популярность, ALS с резервной стратегией
(плюс симуляция нового пользователя). Выход: metrics.json, coverage.json, top10.parquet,
comparison_test.md в results/.
"""
import argparse
import shutil
import statistics
import time

from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import functions as F

from src.evaluate import per_user_table, ranking_metrics, rating_metrics, summarize
from src.recommend import Recommender
from src.spark_utils import get_spark
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json
import json

DEFINITIONS = {
    "relevant": "фильм с rating >= 4.0 в оцениваемой части",
    "eval_users_U": "пользователи части, у которых есть хотя бы один релевантный фильм",
    "P@10": "среднее по U от hits/10 (знаменатель всегда 10)",
    "R@10": "среднее по U от hits/|rel|",
    "MAP@10": "среднее по U от (1/min(|rel|,10)) * sum_k P@k * rel_k",
    "coverage_users": "доля U, у которых список непуст",
    "coverage_lists": "доля U, у которых в списке 10 фильмов",
    "coverage_catalog": "фильмы хотя бы в одном списке пользователей U / фильмы с рейтингом в обучающей части",
    "RMSE/MAE": "по строкам теста, для которых ALS дал прогноз; dropped_share = доля строк, отброшенных coldStartStrategy",
}


def new_user_lists(users, rec, k):
    top = rec.pop.orderBy("pop_rank").limit(k).select(
        "movieId", F.col("pop_rank").cast("int").alias("rank"), F.col("n_ratings").cast("double").alias("score"))
    return (users.select("userId").distinct().crossJoin(F.broadcast(top))
            .withColumn("source", F.lit("popularity")))


def grouped(u, tc, thr_rare, k):
    uu = (u.join(tc, "userId", "left").fillna(0, subset=["train_n"])
          .withColumn("grp", F.when(F.col("train_n") == 0, "cold_start")
                      .when(F.col("train_n") < thr_rare, "rare").otherwise("sufficient")).cache())
    out = {}
    for g in ("sufficient", "rare", "cold_start"):
        s = summarize(uu.where(F.col("grp") == g), k)
        out[g] = {"applicable": s["n_eval_users"] > 0, "n_eval_users": s["n_eval_users"],
                  "p_at_10": s["p_at_10"], "r_at_10": s["r_at_10"], "map_at_10": s["map_at_10"],
                  "coverage_users": s["coverage_users"]["value"], "coverage_lists": s["coverage_lists"]["value"]}
    uu.unpersist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--plan", default="configs/plan.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    res = ROOT / cfg["results_dir"]
    sel_path = res / "selected_config.json"
    if not args.smoke and not sel_path.exists():
        raise SystemExit("нет results/selected_config.json: сначала подбор ALS и фиксация выбора по valid")
    out_dir = res / "raw" / ("final_eval_smoke" if args.smoke else "final_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = get_spark(cfg)
    k, thr = plan["recommendation"]["k"], cfg["relevance_threshold"]
    thr_rare = plan["groups"]["rare_history_train_ratings_lt"]
    splits = ROOT / cfg["paths"]["splits"]
    train = spark.read.parquet(str(splits / "part=train"))
    test = spark.read.parquet(str(splits / "part=test"))
    if args.smoke:
        train, test = train.where(F.col("userId") % 50 == 0), test.where(F.col("userId") % 50 == 0)
    train, test = train.cache(), test.cache()

    if args.smoke:
        a = plan["als"]
        model = ALS(rank=8, regParam=0.1, maxIter=2, seed=a["seed"], userCol="userId", itemCol="movieId",
                    ratingCol="rating", implicitPrefs=False, coldStartStrategy="drop").fit(train)
        chosen = {"run_id": "smoke", "rank": 8, "regParam": 0.1, "maxIter": 2}
    else:
        chosen = json.loads(sel_path.read_text(encoding="utf-8"))["chosen"]
        model = ALSModel.load(str(ROOT / "work" / "models" / chosen["run_id"]))
    print("конфигурация:", chosen, flush=True)

    test_users = test.select("userId").distinct().cache()
    n_test_users = test_users.count()
    catalog = train.select("movieId").distinct().count()
    tc = train.groupBy("userId").agg(F.count("*").alias("train_n")).cache()
    rm = rating_metrics(model, test)
    print("рейтинги на test:", {x: rm[x] for x in ("rmse", "mae", "dropped_share")}, flush=True)

    rec = Recommender(model, train, plan["popularity"]["min_ratings"], k, plan["recommendation"]["overgenerate"])
    systems, lists, extra = {}, {}, {}

    def run(name, builder):
        t0 = time.perf_counter()
        df = builder().persist()
        n = df.count()
        secs = time.perf_counter() - t0
        lists[name] = df
        m = ranking_metrics(df, test, thr, catalog, k)
        u = per_user_table(df, test, thr, k).cache()
        m["groups"] = grouped(u, tc, thr_rare, k)
        u.unpersist()
        m.update({"first10_seconds_all_users": secs, "first10_ms_per_user": 1000 * secs / n_test_users,
                  "list_rows": n})
        systems[name] = m
        print(name, {x: m[x] for x in ("p_at_10", "r_at_10", "map_at_10")}, round(secs, 1), "с", flush=True)

    run("ALS", lambda: rec.top10(test_users, fallback=False))
    cc = rec.candidate_counts(test_users).cache()
    extra["users_test_total"] = n_test_users
    extra["users_lt10_candidates"] = cc.where(F.col("n_candidates") < k).count()
    extra["users_zero_candidates"] = cc.where(F.col("n_candidates") == 0).count()
    cc.unpersist()
    rec.release()
    run("Популярность", lambda: rec.popularity_top10(test_users))
    run("ALS с резервной стратегией", lambda: rec.top10(test_users, fallback=True))
    rec.release()
    run("Новый пользователь (симуляция: глобальный топ без истории)",
        lambda: new_user_lists(test_users, rec, k))

    # задержка одного запроса: известные пользователи и неизвестный
    known = [r["userId"] for r in test_users.orderBy("userId").limit(5).collect()]
    lat = []
    for uid in known:
        t0 = time.perf_counter()
        rec.top10_for_user(uid)
        lat.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    unknown = rec.top10_for_user(-1)
    lat_new = time.perf_counter() - t0
    latency = {"known_user_seconds": lat, "known_user_median_seconds": statistics.median(lat),
               "unknown_user_seconds": lat_new, "unknown_user_list_len": len(unknown)}

    # top10.parquet: итоговые списки (ALS с резервной стратегией) для всех пользователей теста
    final = (lists["ALS с резервной стратегией"].select("userId", "movieId", "rank", "score", "source")
             .orderBy("userId", "rank"))
    tmp = ROOT / "work" / "top10_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    final.coalesce(1).write.mode("overwrite").parquet(str(tmp))
    shutil.copy(next(tmp.glob("part-*.parquet")), res / ("top10_smoke.parquet" if args.smoke else "top10.parquet"))
    back = spark.read.parquet(str(res / ("top10_smoke.parquet" if args.smoke else "top10.parquet")))
    per = back.groupBy("userId").agg(F.count("*").alias("c"), F.min("rank").alias("mn"), F.max("rank").alias("mx"),
                                     F.countDistinct("rank").alias("dr")).cache()
    top10_check = {
        "columns": back.columns, "rows": back.count(), "users": per.count(),
        "users_with_10": per.where(F.col("c") == 10).count(),
        "users_lt10": per.where(F.col("c") < 10).count(),
        "rank_min": per.agg(F.min("mn")).first()[0], "rank_max": per.agg(F.max("mx")).first()[0],
        "users_with_repeated_ranks": per.where(F.col("c") != F.col("dr")).count(),
        "source_counts": {r["source"]: r["count"] for r in back.groupBy("source").count().collect()},
    }

    # итоги
    metrics = {"selected": chosen, "test_rating_metrics": rm, "systems": systems, "latency": latency,
               "definitions": DEFINITIONS, "groups_rule": plan["groups"], "smoke": args.smoke}
    cov = {name: {x: m[x] for x in ("coverage_users", "coverage_lists", "coverage_catalog", "n_eval_users",
                                    "users_without_relevant", "n_users_part")} for name, m in systems.items()}
    cov["ALS_short_lists"] = extra
    cov["top10_parquet"] = top10_check
    suffix = "_smoke" if args.smoke else ""
    save_json(metrics, res / f"metrics{suffix}.json")
    save_json(cov, res / f"coverage{suffix}.json")
    save_json(cfg, out_dir / "config_effective.json")
    save_json(env_info(spark), out_dir / "env.json")

    hdr = ["Метод", "P@10", "R@10", "MAP@10", "Покрытие пользователей", "Покрытие списков",
           "Покрытие каталога", "Время первых 10 (с на всех / мс на пользователя)"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for name, m in systems.items():
        lines.append("| " + " | ".join([
            name, f"{m['p_at_10']:.4f}", f"{m['r_at_10']:.4f}", f"{m['map_at_10']:.4f}",
            f"{m['coverage_users']['value']:.4f}", f"{m['coverage_lists']['value']:.4f}",
            f"{m['coverage_catalog']['value']:.4f}",
            f"{m['first10_seconds_all_users']:.1f} / {m['first10_ms_per_user']:.2f}"]) + " |")
    (res / f"comparison_test{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("top10.parquet:", top10_check, flush=True)
    print("короткие списки ALS:", extra, "| задержка:", latency, flush=True)
    spark.stop()


if __name__ == "__main__":
    main()