import os
import sys

import pytest

from tests.bigdata.helpers import run_all


@pytest.fixture(scope='session')
def spark():
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master('local[2]').appName('bigdata-tests').config('spark.ui.enabled', 'false')
         .config('spark.sql.shuffle.partitions', '4').config('spark.sql.session.timeZone', 'UTC')
         .config('spark.sql.execution.arrow.pyspark.enabled', 'true').getOrCreate())
    s.sparkContext.setLogLevel('ERROR')
    yield s
    s.stop()


@pytest.fixture(scope='module')
def run(spark, tmp_path_factory):
    return run_all(spark, tmp_path_factory.mktemp('base'))
