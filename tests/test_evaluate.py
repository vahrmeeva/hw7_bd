import math

from src.evaluate import ranking_metrics, rating_errors

TRUTH_SCHEMA = "userId int, movieId int, rating double"
LIST_SCHEMA = "userId int, movieId int, rank int"


def test_ranking_metrics_hand_computed(spark):
    truth = spark.createDataFrame([
        (1, 1, 2.0), (1, 2, 5.0), (1, 5, 4.0),             # user1: релевантные {2, 5}
        (2, 4, 4.5), (2, 6, 4.0), (2, 20, 5.0), (2, 8, 3.0),  # user2: релевантные {4, 6, 20}
        (3, 7, 4.0),                                        # user3: релевантный {7}, списка нет
        (4, 9, 3.0),                                        # user4: релевантных нет
    ], TRUTH_SCHEMA)
    rows = [(1, 1, 1), (1, 2, 2), (1, 3, 3)] + [(2, m, i + 1) for i, m in enumerate(range(4, 14))]
    lists = spark.createDataFrame(rows, LIST_SCHEMA)
    m = ranking_metrics(lists, truth, 4.0, catalog_size=26, k=10)
    assert (m["n_users_part"], m["n_eval_users"], m["users_without_relevant"]) == (4, 3, 1)
    # user1: hits=1, P=0.1, R=0.5, AP=(1/2)/min(2,10)=0.25 (список из 3 фильмов, знаменатель P всё равно 10)
    # user2: hits=2 (ранги 1 и 3), P=0.2, R=2/3, AP=(1+2/3)/3
    # user3: списка нет -> 0
    assert math.isclose(m["p_at_10"], (0.1 + 0.2 + 0.0) / 3)
    assert math.isclose(m["r_at_10"], (0.5 + 2 / 3 + 0.0) / 3)
    assert math.isclose(m["map_at_10"], (0.25 + (1 + 2 / 3) / 3 + 0.0) / 3)
    assert math.isclose(m["p_at_10_all_users"], 0.3 / 4)
    assert m["coverage_users"] == {"numerator": 2, "denominator": 3, "value": 2 / 3}
    assert m["coverage_lists"] == {"numerator": 1, "denominator": 3, "value": 1 / 3}
    assert m["coverage_catalog"] == {"numerator": 13, "denominator": 26, "value": 0.5}


def test_p_at_10_denominator_does_not_depend_on_list_length(spark):
    truth = spark.createDataFrame([(1, 1, 5.0), (1, 2, 5.0)], TRUTH_SCHEMA)
    short = spark.createDataFrame([(1, 1, 1)], LIST_SCHEMA)
    full = spark.createDataFrame([(1, 1, 1)] + [(1, 100 + i, i + 1) for i in range(1, 10)], LIST_SCHEMA)
    a = ranking_metrics(short, truth, 4.0, 10)
    b = ranking_metrics(full, truth, 4.0, 10)
    assert math.isclose(a["p_at_10"], 0.1) and math.isclose(b["p_at_10"], 0.1)
    assert a["coverage_lists"]["value"] == 0.0 and b["coverage_lists"]["value"] == 1.0


def test_rating_errors_and_dropped_share(spark):
    pred = spark.createDataFrame([(4.0, 3.5), (2.0, 2.5), (5.0, 4.0)], "rating double, prediction double")
    e = rating_errors(pred, n_rows_total=4)
    assert e["rows_with_prediction"] == 3 and e["rows_dropped"] == 1 and e["dropped_share"] == 0.25
    assert math.isclose(e["rmse"], math.sqrt(0.5)) and math.isclose(e["mae"], 2 / 3)