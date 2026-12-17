import pytest

from src.spark_utils import get_spark


@pytest.fixture(scope="session")
def spark():
    cfg = {"spark": {"app_name": "hw6_tests", "master": "local[2]",
                     "driver_memory": "1g", "shuffle_partitions": 4}}
    s = get_spark(cfg)
    yield s
    s.stop()