from pyspark.sql import functions as F

from src.prepare import (PARTS, RATINGS_SCHEMA, assign_parts, cold_start_stats, history_gaps,
                         overlap_check, rule_sizes, split_frames, time_order_checks)

EXPECTED = {1: (1, 0, 0), 2: (1, 0, 1), 3: (2, 0, 1), 4: (2, 1, 1),
            10: (7, 1, 2), 20: (14, 3, 3), 21: (14, 3, 4), 100: (70, 15, 15)}


def mk(spark, rows):
    return spark.createDataFrame(rows, RATINGS_SCHEMA)


def sizes(parts):
    out = {p: {} for p in PARTS}
    for p in PARTS:
        for r in parts[p].groupBy("userId").agg(F.count("*").alias("c")).collect():
            out[p][r["userId"]] = r["c"]
    return out


def synthetic(spark, ns=tuple(EXPECTED)):
    rows = [(n, 1000 + i, 4.0, 1_000_000 + i) for n in ns for i in range(n)]
    return mk(spark, rows)


# правило разбиения 70/15/15, минимум одна обучающая запись, границы при малом n
def test_split_sizes_follow_rule_and_keep_one_train_row(spark):
    parts = split_frames(assign_parts(synthetic(spark)))
    sz = sizes(parts)
    for n, (tr, va, te) in EXPECTED.items():
        assert rule_sizes(n) == (tr, va, te)
        assert (sz["train"].get(n, 0), sz["valid"].get(n, 0), sz["test"].get(n, 0)) == (tr, va, te)
        assert sz["train"].get(n, 0) >= 1


# одинаковое время разрешается вторым ключом movieId
def test_equal_timestamps_are_ordered_by_movie_id(spark):
    rows = [(1, m, 3.0, 500) for m in (9, 3, 7, 1, 5, 8, 2, 6, 4, 10)]
    parts = split_frames(assign_parts(mk(spark, rows)))
    train = sorted(r["movieId"] for r in parts["train"].collect())
    valid = [r["movieId"] for r in parts["valid"].collect()]
    test = sorted(r["movieId"] for r in parts["test"].collect())
    assert train == [1, 2, 3, 4, 5, 6, 7] and valid == [8] and test == [9, 10]


# инварианты выполняются на корректном разбиении
def test_invariants_hold_on_correct_split(spark):
    ratings = synthetic(spark)
    parts = split_frames(assign_parts(ratings))
    ov = overlap_check(parts)
    assert ov["ok"] and ov["rows_sum"] == ratings.count() and ov["overlap_or_duplicate_rows"] == 0
    order = time_order_checks(parts)
    assert order["ok"] and order["users_with_train"] == len(EXPECTED)


# проверки действительно ловят нарушения
def test_checks_detect_overlap_and_time_violations(spark):
    parts = {
        "train": mk(spark, [(1, 1, 4.0, 100), (1, 5, 4.0, 100)]),
        "valid": mk(spark, [(1, 2, 4.0, 50), (1, 3, 4.0, 100)]),
        "test": mk(spark, [(1, 3, 4.0, 100)]),   # дубль строки из valid
    }
    ov = overlap_check(parts)
    assert not ov["ok"] and ov["overlap_or_duplicate_rows"] == 1
    order = time_order_checks(parts)
    assert not order["ok"]
    assert order["viol_time_train_valid"] == 1      # valid раньше train по времени
    assert order["ties_train_valid"] == 0


def test_boundary_tie_is_ordered_by_second_key_not_flagged(spark):
    parts = {
        "train": mk(spark, [(1, 1, 4.0, 100)]),
        "valid": mk(spark, [(1, 2, 4.0, 100)]),
        "test": mk(spark, [(1, 3, 4.0, 100)]),
    }
    order = time_order_checks(parts)
    assert order["ok"] and order["ties_train_valid"] == 1 and order["ties_valid_test"] == 1
    swapped = {"train": parts["valid"], "valid": parts["train"], "test": parts["test"]}
    assert time_order_checks(swapped)["viol_train_valid"] == 1   # время равно, но movieId идёт назад


# доли холодного старта и неполные истории считаются верно
def test_cold_start_and_gap_counters(spark):
    parts = {
        "train": mk(spark, [(1, 1, 5.0, 1), (1, 2, 3.0, 2), (2, 1, 4.0, 3)]),
        "valid": mk(spark, [(1, 2, 5.0, 4), (1, 3, 4.0, 5), (3, 1, 2.0, 6)]),
        "test": mk(spark, [(2, 4, 5.0, 7), (1, 1, 1.0, 8)]),
    }
    c = cold_start_stats(parts, 4.0)
    v, t = c["valid"], c["test"]
    assert (v["rows"], v["rows_cold_item"], v["rows_relevant"], v["rows_relevant_cold_item"]) == (3, 1, 2, 1)
    assert (v["items"], v["cold_items"], v["users"], v["cold_users"]) == (3, 1, 2, 1)
    assert (v["users_with_relevant"], v["users_without_relevant"]) == (1, 1)
    assert (t["rows"], t["rows_cold_item"], t["rows_relevant"], t["rows_relevant_cold_item"]) == (2, 1, 1, 1)
    assert (t["items"], t["cold_items"], t["users"], t["cold_users"]) == (2, 1, 2, 0)
    assert (t["users_with_relevant"], t["users_without_relevant"]) == (1, 1)
    g = history_gaps(parts)
    assert g["users_with_train"] == 2
    assert g["users_without_valid_part"] == 1 and g["users_without_test_part"] == 0