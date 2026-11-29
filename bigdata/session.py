import os
import sys

from pyspark.sql import SparkSession


def get_spark(cfg, app='anomaly-bigdata'):
    os.environ.setdefault('PYSPARK_PYTHON', sys.executable)   # Python workers must match the driver's minor version
    s = cfg['spark']
    b = (SparkSession.builder.appName(app).master(s['master'])
         .config('spark.driver.memory', s['driver_memory'])
         .config('spark.sql.shuffle.partitions', str(s['shuffle_partitions']))
         .config('spark.sql.session.timeZone', 'UTC')
         .config('spark.sql.execution.arrow.pyspark.enabled', 'true')
         .config('spark.ui.enabled', 'false'))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    return spark
