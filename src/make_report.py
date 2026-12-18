"""Собирает таблицы из results/ в приложение к results/report.md.

    python -m src.make_report
Всё после строки <!-- TABLES --> в report.md перезаписывается.
"""
import csv
import json

from src.utils import ROOT

RES = ROOT / "results"
MARK = "<!-- TABLES -->"


def jload(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(v):
    if v is None or v == "":
        return ""
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            return v
        v = int(v) if v.lstrip("-").isdigit() else f
    if isinstance(v, int):
        return f"{v:,}".replace(",", " ") if abs(v) >= 10000 else str(v)
    if v != v:
        return "nan"
    return f"{v:.1f}" if abs(v) >= 100 else f"{v:.5g}"


def table(rows, cols, headers=None):
    if not rows:
        return "(нет данных)"
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main():
    body = ["## Приложение. Таблицы (генерируются из results/ скриптом src/make_report.py)\n"]

    def add(title, text):
        body.append(f"### {title}\n\n{text}\n")

    # A. все запуски ALS
    p = RES / "raw_measurements.csv"
    runs = list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
    for r in runs:
        r["status"] = r["status"][:40]
    runs.sort(key=lambda r: (r["stage"], int(r["rank"]), float(r["regParam"])))
    cols = ["run_id", "status", "rank", "regParam", "maxIter", "fit_seconds", "transform_seconds",
            "recommend_seconds", "valid_rmse", "valid_mae", "valid_dropped_share", "valid_p_at_10",
            "valid_r_at_10", "valid_map_at_10", "valid_p_at_10_all_users", "valid_coverage_users",
            "valid_coverage_lists", "valid_coverage_catalog", "users_lt10_candidates", "user_factor_rows",
            "item_factor_rows", "factors_disk_mb"]
    add("Таблица A. Все запуски ALS на проверочной части (results/raw_measurements.csv)", table(runs, cols))

    # B. выбор конфигурации
    sel = jload("selected_config.json")
    if sel:
        tol = sel["rule"]["p_at_10_relative_tolerance"]
        add("Таблица B. Выбор конфигурации по правилу из configs/plan.json (до оценки на test)",
            f"Выбрано: `{sel['chosen']['run_id']}` ({sel['coverage_filter_note']}). Лучший P@10 среди прошедших порог "
            f"покрытия: {fmt(sel['best_valid_p_at_10_among_passing'])}; в допуске {tol:.0%} от лучшего: "
            f"{', '.join(sel['within_tolerance_of_best'])}.\n\n"
            + table(sel["table"], ["run_id", "valid_p_at_10", "valid_coverage_lists", "valid_rmse", "cost_seconds"]))

    # C. разбиение
    sp = jload("split_profile.json")
    if sp:
        rows = [{"Часть": k, "Строк": v["rows"], "Доля строк": v["share_of_rows"],
                 "Пользователей": v["users"], "Фильмов": v["movies"]} for k, v in sp["parts"].items()]
        txt = table(rows, list(rows[0]))
        txt += "\n\nПроверки: " + ", ".join(f"{k}={fmt(v)}" for k, v in sp["checks"].items())
        txt += "\n\nПорядок по времени: " + ", ".join(f"{k}={fmt(v)}" for k, v in sp["time_order"].items())
        txt += "\n\nПересечения: " + ", ".join(f"{k}={fmt(v)}" for k, v in sp["overlap"].items())
        txt += "\n\nНеполные истории: " + ", ".join(f"{k}={fmt(v)}" for k, v in sp["incomplete_histories"].items())
        cs = [{"Часть": k, "Строк с фильмом без обучающих рейтингов": c["rows_cold_item"],
               "Доля строк": c["share_rows_cold_item"], "Фильмов без обучающих рейтингов": c["cold_items"],
               "Различных фильмов": c["items"], "Доля фильмов": c["share_cold_items"],
               "Пользователей без обучающей истории": c["cold_users"],
               "Доля пользователей": c["share_cold_users"],
               "Релевантных строк на таких фильмах": c["rows_relevant_cold_item"],
               "Пользователей без релевантных": c["users_without_relevant"]}
              for k, c in sp["cold_start"].items()]
        txt += "\n\nХолодный старт:\n\n" + table(cs, list(cs[0]))
        h = sp["history_stats"]
        txt += ("\n\nОбучающих рейтингов на пользователя (квантили): "
                + ", ".join(f"{k}: {fmt(v)}" for k, v in h["train_ratings_per_user_quantiles"].items())
                + "\n\nПользователей с числом обучающих рейтингов меньше порога: "
                + ", ".join(f"{k}: {fmt(v)}" for k, v in h["train_users_with_fewer_than"].items()))
        add("Таблица C. Профиль временного разбиения (results/split_profile.json)", txt)

    m, cov, dg = jload("metrics.json"), jload("coverage.json"), jload("diagnostics.json")
    if m:
        # D. сравнение систем на test
        rows = []
        for name, s in m["systems"].items():
            rows.append({"Метод": name, "P@10": s["p_at_10"], "R@10": s["r_at_10"], "MAP@10": s["map_at_10"],
                         "Покрытие пользователей": s["coverage_users"]["value"],
                         "Покрытие списков": s["coverage_lists"]["value"],
                         "Покрытие каталога": s["coverage_catalog"]["value"],
                         "Время первых 10, с (все)": s["first10_seconds_all_users"],
                         "мс на пользователя": s["first10_ms_per_user"],
                         "P@10 по всем пользователям части": s["p_at_10_all_users"]})
        s0 = next(iter(m["systems"].values()))
        add("Таблица D. Сравнение систем на test (одно множество пользователей)",
            f"Пользователей в тестовой части: {fmt(s0['n_users_part'])}; в усреднении (есть релевантный фильм): "
            f"{fmt(s0['n_eval_users'])}; без релевантных (исключены из P/R/MAP, приведены отдельно): "
            f"{fmt(s0['users_without_relevant'])}.\n\n" + table(rows, list(rows[0])))
        # F. рейтинги
        rm = m["test_rating_metrics"]
        add("Таблица F. RMSE и MAE на test (строки, для которых ALS дал прогноз)",
            table([rm], ["rows_total", "rows_with_prediction", "rows_dropped", "dropped_share", "rmse", "mae",
                         "transform_seconds"]))
        # G. группы
        names = {"sufficient": ("достаточная история", "в обучении не менее 20 рейтингов"),
                 "rare": ("редкая история", "в обучении меньше 20 рейтингов"),
                 "cold_start": ("холодный старт", "в обучении нет рейтингов пользователя")}
        gr = []
        for name, s in m["systems"].items():
            for g, v in s["groups"].items():
                lab, rule = names[g]
                na = "н/п (группа пуста)"
                gr.append({"Метод": name, "Группа": lab, "Правило": rule, "Пользователей": v["n_eval_users"],
                           "P@10": v["p_at_10"] if v["applicable"] else na,
                           "R@10": v["r_at_10"] if v["applicable"] else na,
                           "MAP@10": v["map_at_10"] if v["applicable"] else na,
                           "Покрытие пользователей": v["coverage_users"] if v["applicable"] else na,
                           "Покрытие списков": v["coverage_lists"] if v["applicable"] else na})
        add("Таблица G. Качество по группам истории (test; пользователи с релевантными фильмами)",
            table(gr, list(gr[0])))
        # J. задержка
        lat = m["latency"]
        add("Таблица J. Время одного запроса (секунды; включает запуск задачи Spark)",
            f"Известные пользователи: {', '.join(fmt(x) for x in lat['known_user_seconds'])}; медиана "
            f"{fmt(lat['known_user_median_seconds'])}. Неизвестный пользователь: {fmt(lat['unknown_user_seconds'])} "
            f"(длина списка {lat['unknown_user_list_len']}).")
    if cov:
        # E. покрытия
        rows = []
        for name, c in cov.items():
            if name in ("ALS_short_lists", "top10_parquet"):
                continue
            for key, lab in (("coverage_users", "пользователей"), ("coverage_lists", "полных списков"),
                             ("coverage_catalog", "каталога")):
                rows.append({"Метод": name, "Вид покрытия": lab, "Числитель": c[key]["numerator"],
                             "Знаменатель": c[key]["denominator"], "Значение": c[key]["value"]})
        add("Таблица E. Покрытия: числитель и знаменатель (results/coverage.json)",
            table(rows, ["Метод", "Вид покрытия", "Числитель", "Знаменатель", "Значение"]))
        # K. счётчики
        txt = "Короткие списки ALS в основном прогоне: " + ", ".join(
            f"{k}={fmt(v)}" for k, v in cov["ALS_short_lists"].items())
        txt += "\n\nПроверка top10.parquet: " + ", ".join(f"{k}={fmt(v)}" for k, v in cov["top10_parquet"].items())
        add("Таблица K. Счётчики пользователей и проверка top10.parquet", txt)
    if dg:
        # H. профиль популярности
        rows = []
        for k, v in dg["popularity_profile"].items():
            b = v["share_rows_by_train_ratings_bucket"]
            rows.append({"Список": k, "Строк": v["rows"], "Различных фильмов": v["distinct_movies"],
                         "Медиана обучающих рейтингов (различные фильмы)": v["median_n_ratings_distinct_movies"],
                         "p10 / p50 / p90 по строкам": " / ".join(fmt(x) for x in (v["n_ratings_p10_p50_p90_by_rows"] or [])),
                         "Нет в обучении": b["нет в обучении"], "<50": b["<50"], "50-499": b["50-499"],
                         ">=500": b[">=500"]})
        add("Таблица H. Профиль популярности фильмов в списках (доли строк по числу обучающих рейтингов)",
            table(rows, list(rows[0])))
        # I. резервная стратегия
        d = dg["fallback_demo"]
        rows = [{"Список": "только ALS", **d["als_only"]}, {"Список": "ALS с резервной стратегией", **d["als_with_fallback"]}]
        add("Таблица I. Резервная стратегия при коротких списках ALS (демонстрация на test)",
            f"Выборка {fmt(d['sample_users'])} пользователей, избыточный список ALS сокращён до {d['overgenerate']}; "
            f"пользователей с менее чем 10 кандидатами: {fmt(d['users_lt10_candidates'])}, без кандидатов: "
            f"{fmt(d['users_zero_candidates'])}. Параметры не подбирались по этим данным.\n\n"
            + table(rows, ["Список", "n_eval_users", "p_at_10", "r_at_10", "map_at_10", "coverage_users",
                           "coverage_lists"]))

    report = RES / "report.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    head = text.split(MARK)[0].rstrip() + "\n\n" + MARK + "\n\n"
    report.write_text(head + "\n".join(body) + "\n", encoding="utf-8")
    print("обновлено:", report)


if __name__ == "__main__":
    main()