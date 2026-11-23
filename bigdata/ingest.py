"""Stage 1: raw JSONL -> Parquet in the data lake (file:// or hdfs://)."""
import hashlib
import json
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType

from . import config

PAYLOAD = StructType([
    StructField('sourceAccountId', StringType()), StructField('destinationAccountId', StringType()),
    StructField('amount', LongType()), StructField('fee', LongType()), StructField('currency', StringType()),
    StructField('channel', StringType()), StructField('status', StringType()), StructField('transactionType', StringType()),
    StructField('device_id', StringType()), StructField('platform', StringType())])
EVENT = StructType([
    StructField('event_id', StringType()), StructField('aggregate_type', StringType()), StructField('aggregate_id', StringType()),
    StructField('event_type', StringType()), StructField('occurred_at', StringType()), StructField('sequence', LongType()),
    StructField('payload', PAYLOAD)])
LABEL = StructType([
    StructField('event_id', StringType()), StructField('transaction_id', StringType()),
    StructField('is_anomaly', StringType()), StructField('scenario_id', StringType())])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(spark, cfg):
    events_path, labels_path = config.source(cfg, 'raw', 'events.jsonl'), config.source(cfg, 'raw', 'labels.jsonl')
    started = time.time()
    raw = spark.read.schema(EVENT).json(str(events_path))
    p = F.col('payload')
    events = (raw.filter(F.col('aggregate_type') == 'transaction')
              .select('event_id', F.col('aggregate_id').alias('transaction_id'), 'event_type', 'occurred_at', 'sequence',
                      p['sourceAccountId'].alias('src_acc'), p['destinationAccountId'].alias('dst_acc'),
                      p['amount'].alias('amount'), p['fee'].alias('fee'), p['currency'].alias('currency'),
                      p['channel'].alias('channel'), p['transactionType'].alias('transaction_type'),
                      p['device_id'].alias('device_id'), p['platform'].alias('platform')))
    labels = (spark.read.schema(LABEL).json(str(labels_path))
              .select('event_id', 'transaction_id', (F.col('is_anomaly') == 'true').cast('int').alias('label'), 'scenario_id'))
    events.coalesce(8).write.mode('overwrite').parquet(config.uri(cfg, 'raw', 'events'))
    labels.coalesce(2).write.mode('overwrite').parquet(config.uri(cfg, 'raw', 'labels'))
    n_events = spark.read.parquet(config.uri(cfg, 'raw', 'events')).count()
    n_labels = spark.read.parquet(config.uri(cfg, 'raw', 'labels')).count()
    expected_events = int(spark.read.schema(EVENT).json(str(events_path)).filter(F.col('aggregate_type') == 'transaction').count())
    expected_labels = sum(1 for _ in open(labels_path, 'rb'))
    if n_events != expected_events or n_labels != expected_labels:
        raise RuntimeError(f'Row count mismatch: events {n_events}/{expected_events}, labels {n_labels}/{expected_labels}')
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(), 'storage': config.uri(cfg, 'raw'),
        'transaction_events': n_events, 'labels': n_labels, 'seconds': round(time.time() - started, 1),
        'source_sha256': {'events.jsonl': sha256(events_path), 'labels.jsonl': sha256(labels_path)}}
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ingest_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest
