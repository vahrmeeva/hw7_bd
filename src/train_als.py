"""Шаг 3. Подбор ALS на проверочной части: полная таблица запусков.

    python -u -m src.train_als --smoke        # проверка конвейера на выборке пользователей
    nohup python -u -m src.train_als > results/raw/als_tuning.log 2>&1 &

Читаются только обучающая и проверочная части (тестовая часть не загружается).
Этап 1: rank x regParam при maxIter=10. Этап 2: maxIter=20 для двух лучших комбинаций этапа 1.
Результат: results/raw_measurements.csv (строка на запуск), results/raw/tuning/<run_id>.json,
results/selected_config.json (выбор по правилу из configs/plan.json, фиксируется до оценки на test).
Запуск можно повторять: успешно завершённые конфигурации пропускаются.
"""
import argparse
import csv
import json
import os
import time

from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from src.evaluate import ranking_metrics, rating_metrics
from src.recommend import Recommender
from src.spark_utils import get_spark
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json, write_csv


def load_part(spark, splits_dir, part):
    return spark.read.parquet(str(splits_dir / f"part={part}"))


def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return round(total / 1024 / 1024, 2)


def read_rows(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cost_s(r):
    return float(r["fit_seconds"]) + float(r["transform_seconds"]) + float(r["recommend_seconds"])


def top_combos(rows, n):
    """Две (n) лучшие комбинации (rank, regParam) этапа 1 по P@10 на valid; при равенстве меньшее время."""
    s1 = [r for r in rows if str(r["stage"]) == "1" and r["status"] == "ok"]
    s1.sort(key=lambda r: (-float(r["valid_p_at_10"]), cost_s(r)))
    out = []
    for r in s1:
        c = (int(r["rank"]), float(r["regParam"]))
        if c not in out:
            out.append(c)
        if len(out) == n:
            break
    return out


def select_config(rows, rule):
    """Правило выбора из плана: покрытие списков -> максимум P@10 -> среди близких минимум времени."""
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        raise SystemExit("нет успешных запусков")
    passing = [r for r in ok if float(r["valid_coverage_lists"]) >= rule["min_list_coverage"]]
    note = "прошли порог покрытия списков"
    if not passing:
        best_cov = max(float(r["valid_coverage_lists"]) for r in ok)
        passing = [r for r in ok if float(r["valid_coverage_lists"]) == best_cov]
        note = "ни одна конфигурация не прошла порог; взяты с максимальным покрытием списков"
    best_p = max(float(r["valid_p_at_10"]) for r in passing)
    near = [r for r in passing
            if float(r["valid_p_at_10"]) >= (1 - rule["p_at_10_relative_tolerance"]) * best_p]
    chosen = min(near, key=lambda r: (cost_s(r), int(r["rank"])))
    return {
        "chosen": {"run_id": chosen["run_id"], "rank": int(chosen["rank"]),
                   "regParam": float(chosen["regParam"]), "maxIter": int(chosen["maxIter"])},
        "rule": rule, "coverage_filter_note": note,
        "best_valid_p_at_10_among_passing": best_p,
        "passing": [r["run_id"] for r in passing],
        "within_tolerance_of_best": [r["run_id"] for r in near],
        "table": [{"run_id": r["run_id"], "valid_p_at_10": float(r["valid_p_at_10"]),
                   "valid_coverage_lists": float(r["valid_coverage_lists"]),
                   "valid_rmse": float(r["valid_rmse"]), "cost_seconds": round(cost_s(r), 1)} for r in ok],
    }


def run_one(spark, train, valid, valid_users, catalog_size, cfg, plan, run_id, stage, rank, reg,
            max_iter, models_dir, tuning_dir):
    a, k, thr = plan["als"], plan["recommendation"]["k"], cfg["relevance_threshold"]
    als = ALS(rank=rank, regParam=reg, maxIter=max_iter, seed=a["seed"], userCol="userId",
              itemCol="movieId", ratingCol="rating", implicitPrefs=a["implicitPrefs"],
              coldStartStrategy=a["coldStartStrategy"], numUserBlocks=a["numUserBlocks"],
              numItemBlocks=a["numItemBlocks"], checkpointInterval=a["checkpointInterval"])
    t0 = time.perf_counter()
    model = als.fit(train)
    fit_s = time.perf_counter() - t0

    path = models_dir / run_id
    model.write().overwrite().save(str(path))
    nu, ni = model.userFactors.count(), model.itemFactors.count()
    rm = rating_metrics(model, valid)

    rec = Recommender(model, train, plan["popularity"]["min_ratings"], k,
                      plan["recommendation"]["overgenerate"])
    try:
        t0 = time.perf_counter()
        lists = rec.als_top10(valid_users)
        rec_s = time.perf_counter() - t0
        rk = ranking_metrics(lists, valid, thr, catalog_size, k)
        cc = rec.candidate_counts(valid_users)
        lt10 = cc.where(F.col("n_candidates") < k).count()
        zero = cc.where(F.col("n_candidates") == 0).count()
    finally:
        rec.release()

    row = {
        "run_id": run_id, "stage": str(stage), "rank": rank, "regParam": reg, "maxIter": max_iter,
        "seed": a["seed"], "implicitPrefs": a["implicitPrefs"], "coldStartStrategy": a["coldStartStrategy"],
        "numUserBlocks": a["numUserBlocks"], "numItemBlocks": a["numItemBlocks"],
        "status": "ok", "fit_seconds": round(fit_s, 2), "transform_seconds": round(rm["transform_seconds"], 2),
        "recommend_seconds": round(rec_s, 2),
        "valid_rmse": rm["rmse"], "valid_mae": rm["mae"], "valid_rows": rm["rows_total"],
        "valid_rows_dropped": rm["rows_dropped"], "valid_dropped_share": rm["dropped_share"],
        "valid_p_at_10": rk["p_at_10"], "valid_r_at_10": rk["r_at_10"], "valid_map_at_10": rk["map_at_10"],
        "valid_p_at_10_all_users": rk["p_at_10_all_users"],
        "valid_coverage_users": rk["coverage_users"]["value"],
        "valid_coverage_lists": rk["coverage_lists"]["value"],
        "valid_coverage_catalog": rk["coverage_catalog"]["value"],
        "valid_n_eval_users": rk["n_eval_users"], "valid_users_without_relevant": rk["users_without_relevant"],
        "users_lt10_candidates": lt10, "users_zero_candidates": zero,
        "user_factor_rows": nu, "item_factor_rows": ni, "factor_dim": rank,
        "user_factors_bytes": nu * rank * 4, "item_factors_bytes": ni * rank * 4,
        "factors_disk_mb": dir_size_mb(path / "userFactors") + dir_size_mb(path / "itemFactors"),
        "spark_master": cfg["spark"]["master"], "driver_memory": cfg["spark"]["driver_memory"],
    }
    save_json({"row": row, "rating_metrics": rm, "ranking_metrics": rk,
               "factor_size_definition": "строки факторов * rank * 4 байта (float32); factors_disk_mb сумма файлов "
                                         "userFactors и itemFactors сохранённой модели"},
              tuning_dir / f"{run_id}.json")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--plan", default="configs/plan.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stage", choices=["1", "2", "all"], default="all")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--select-only", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    res = ROOT / cfg["results_dir"]
    raw_csv = res / ("raw/smoke_measurements.csv" if args.smoke else "raw_measurements.csv")
    tuning_dir = res / "raw" / ("smoke" if args.smoke else "tuning")
    models_dir = ROOT / "work" / ("models_smoke" if args.smoke else "models")
    tuning_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(raw_csv)

    if args.select_only:
        sel = select_config(rows, plan["selection_rule"])
        save_json(sel, res / "selected_config.json")
        print(json.dumps(sel["chosen"], ensure_ascii=False))
        return

    spark = get_spark(cfg)
    sc = spark.sparkContext
    ck = ROOT / "work" / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    sc.setCheckpointDir(str(ck))
    splits = ROOT / cfg["paths"]["splits"]
    train, valid = load_part(spark, splits, "train"), load_part(spark, splits, "valid")
    if args.smoke:
        train, valid = train.where(F.col("userId") % 50 == 0), valid.where(F.col("userId") % 50 == 0)
    train, valid = train.cache(), valid.cache()
    thr = cfg["relevance_threshold"]
    valid_users = valid.where(F.col("rating") >= thr).select("userId").distinct().cache()
    catalog_size = train.select("movieId").distinct().count()
    print(f"train={train.count()} valid={valid.count()} eval_users={valid_users.count()} "
          f"catalog={catalog_size}", flush=True)
    save_json(cfg, tuning_dir / "config_effective.json")
    save_json(env_info(spark), tuning_dir / "env.json")

    def execute(stage, rank, reg, it):
        run_id = f"s{stage}_r{rank}_l{reg}_i{it}"
        if any(r["run_id"] == run_id and r["status"] == "ok" for r in rows):
            print("пропуск (уже выполнено):", run_id, flush=True)
            return
        print(f"\n=== {run_id} ===", flush=True)
        try:
            row = run_one(spark, train, valid, valid_users, catalog_size, cfg, plan, run_id, stage,
                          rank, reg, it, models_dir, tuning_dir)
        except Exception as e:  # ошибка одного запуска не должна останавливать серию
            row = {"run_id": run_id, "stage": str(stage), "rank": rank, "regParam": reg, "maxIter": it,
                   "status": f"failed: {type(e).__name__}: {str(e)[:200]}"}
        rows[:] = [r for r in rows if r["run_id"] != run_id] + [row]
        write_csv(rows, raw_csv)
        print({k: row.get(k) for k in ("status", "fit_seconds", "transform_seconds", "recommend_seconds",
                                      "valid_rmse", "valid_p_at_10", "valid_r_at_10", "valid_map_at_10",
                                      "valid_coverage_users", "valid_coverage_lists")}, flush=True)

    if args.smoke:
        execute("smoke", 8, 0.1, 2)
        spark.stop()
        return

    s1, s2 = plan["als"]["stage1"], plan["als"]["stage2"]
    if args.stage in ("1", "all"):
        for rank in s1["rank"]:
            for reg in s1["regParam"]:
                execute(1, rank, reg, s1["maxIter"])
    if args.stage in ("2", "all"):
        for rank, reg in top_combos(rows, s2["top_combinations_from_stage1"]):
            execute(2, rank, reg, s2["maxIter"])
        sel = select_config(rows, plan["selection_rule"])
        save_json(sel, res / "selected_config.json")
        print("\nВЫБРАНА КОНФИГУРАЦИЯ:", sel["chosen"], "|", sel["coverage_filter_note"], flush=True)
    spark.stop()


if __name__ == "__main__":
    main()