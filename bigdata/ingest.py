"""Stage 1: PaySim CSV -> Parquet in the data lake (file:// or hdfs://).

The CSV has no event id, so transaction_id is the 0-based row position in the file (a PaySim row is one
transaction). Rows keep file order, which is also step order.
"""
import hashlib
import json
import time
from datetime import datetime, timezone

from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType

from . import config

CSV = StructType([
    StructField('step', IntegerType()), StructField('type', StringType()), StructField('amount', DoubleType()),
    StructField('nameOrig', StringType()), StructField('oldbalanceOrg', DoubleType()), StructField('newbalanceOrig', DoubleType()),
    StructField('nameDest', StringType()), StructField('oldbalanceDest', DoubleType()), StructField('newbalanceDest', DoubleType()),
    StructField('isFraud', IntegerType()), StructField('isFlaggedFraud', IntegerType()), StructField('_corrupt', StringType())])
TABLE = StructType([
    StructField('transaction_id', LongType()), StructField('step', IntegerType()), StructField('type', StringType()),
    StructField('amount', DoubleType()), StructField('src_acc', StringType()), StructField('old_balance_orig', DoubleType()),
    StructField('new_balance_orig', DoubleType()), StructField('dst_acc', StringType()), StructField('old_balance_dest', DoubleType()),
    StructField('new_balance_dest', DoubleType()), StructField('label', IntegerType()), StructField('is_flagged', IntegerType()),
    StructField('corrupt', StringType())])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(spark, cfg):
    path = config.csv_path(cfg)
    started = time.time()
    digest = sha256(path)
    expected_sha = cfg['source'].get('sha256')
    if expected_sha and digest != expected_sha:
        raise RuntimeError(f'{path} sha256 {digest} != expected {expected_sha}')
    raw = spark.read.csv(str(path), header=True, schema=CSV, mode='PERMISSIVE', columnNameOfCorruptRecord='_corrupt')
    indexed = raw.rdd.zipWithIndex().map(lambda p: (p[1], *p[0]))
    table = spark.createDataFrame(indexed, schema=TABLE)
    table.coalesce(8).write.mode('overwrite').parquet(config.uri(cfg, 'raw', 'transactions'))
    n_rows = spark.read.parquet(config.uri(cfg, 'raw', 'transactions')).count()
    with open(path, 'rb') as f:
        expected = sum(1 for _ in f) - 1
    if n_rows != expected:
        raise RuntimeError(f'Row count mismatch: parquet {n_rows} vs csv {expected}')
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'storage': config.uri(cfg, 'raw'),
                'transactions': n_rows, 'seconds': round(time.time() - started, 1), 'source_sha256': {path.name: digest}}
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ingest_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest
