"""Общие мелочи: конфиг, замеры времени, запись результатов."""
import csv
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else ROOT / "configs" / "base.json"
    return json.loads(path.read_text(encoding="utf-8"))


def apply_overrides(cfg, items):
    """Переопределения вида data.n_rows=10000000 (значение в формате JSON)."""
    for item in items or []:
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        node[last] = value
    return cfg


def save_json(obj, path):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


class Timings:
    """Копит замеры по этапам, чтобы потом отделить обучение, прогноз и подбор."""

    def __init__(self):
        self.rows = []

    @contextmanager
    def measure(self, stage, **extra):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.rows.append(
                {"stage": stage, "seconds": round(time.perf_counter() - t0, 3), **extra}
            )

    def to_csv(self, path):
        fields = []
        for r in self.rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.rows)


def env_info(spark=None):
    import numpy
    import pyspark

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "pyspark": pyspark.__version__,
    }
    try:
        with open("/proc/meminfo") as f:
            info["mem_total_kb"] = int(f.readline().split()[1])
    except OSError:
        pass
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True)
        info["java"] = out.stderr.splitlines()[0]
    except OSError:
        pass
    if spark is not None:
        info["spark_conf"] = dict(sorted(spark.sparkContext.getConf().getAll()))
    return info

def write_csv(rows, path):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
