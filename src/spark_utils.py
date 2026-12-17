"""Создание SparkSession с фиксированными ресурсами."""
import os
import sys

from pyspark.sql import SparkSession

from src.utils import ROOT


def get_spark(cfg):
    s = cfg["spark"]
    # воркеры должны использовать тот же python (с numpy) из .venv
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    # и видеть наш пакет src (понадобится для функций, которые уходят на воркеры)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in [str(ROOT), os.environ.get("PYTHONPATH")] if p
    )
    spark = (
        SparkSession.builder.appName(s["app_name"])
        .master(s["master"])
        .config("spark.driver.memory", s["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(s["shuffle_partitions"]))
        .config("spark.sql.adaptive.enabled", "false")  # число разделов не меняется само
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "true")
        .config("spark.ui.retainedStages", "5000")
        .config("spark.ui.retainedJobs", "5000")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark