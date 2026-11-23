"""Stage 2: clean, join labels, split by whole days (50/30/20)."""
import json
import math
from datetime import datetime, timedelta, timezone

from pyspark.sql import functions as F

from . import config

REQUESTS = ['TransferCreated', 'TransactionRequested']
COMPLETED = ['TransferCompleted', 'TransactionPosted']
TYPES = ['TRANSFER', 'CASH_IN', 'CASH_OUT', 'PAYMENT', 'DEBIT']
CHANNELS = ['mobile', 'web', 'desktop']
TS_FORMAT = "yyyy-MM-dd'T'HH:mm:ss[.SSSSSS]XXX"


def micros(iso):
    d = datetime.fromisoformat(iso)
    return int(round(d.timestamp() * 1_000_000))


def parse_ts(df):
    return df.withColumn('ts_us', F.unix_micros(F.to_timestamp('occurred_at', TS_FORMAT)))


def boundaries(cfg, ts_min, ts_max):
    """Return ({split: (from_us, to_us)}, reference counts or None)."""
    manifest = config.ROOT / cfg['split_manifest']
    if manifest.exists():
        splits = json.loads(manifest.read_text(encoding='utf8'))['splits']
        b = {name: (micros(s['from_inclusive']), micros(s['to_exclusive'])) for name, s in splits.items()}
        ref = {name: {'count': s['count'], 'anomaly': s['anomaly']} for name, s in splits.items()}
        return b, ref
    tz = timezone(timedelta(hours=7))
    first = datetime.fromtimestamp(ts_min / 1e6, tz).replace(hour=0, minute=0, second=0, microsecond=0)
    last = datetime.fromtimestamp(ts_max / 1e6, tz).replace(hour=0, minute=0, second=0, microsecond=0)
    days = (last - first).days + 1
    a = int(math.floor(days * cfg['split']['train']))
    c = int(math.floor(days * (cfg['split']['train'] + cfg['split']['validation'])))
    edge = lambda k: int(round((first + timedelta(days=k)).timestamp() * 1e6))
    return {'train': (edge(0), edge(a)), 'validation': (edge(a), edge(c)), 'test': (edge(c), edge(days))}, None


def reject_reason(types):
    c = F.col
    return (F.when(c('event_id').isNull() | c('transaction_id').isNull(), 'missing_id')
            .when(c('ts_us').isNull(), 'bad_timestamp')
            .when(c('src_acc').isNull() | (c('src_acc') == ''), 'missing_source')
            .when(c('dst_acc').isNull() | (c('dst_acc') == ''), 'missing_destination')
            .when(c('amount').isNull() | (c('amount') <= 0), 'bad_amount')
            .when(~c('type').isin(types), 'bad_type')
            .when(~c('channel').isin(CHANNELS), 'bad_channel')
            .when(c('label').isNull(), 'missing_label'))


def run(spark, cfg):
    events = spark.read.parquet(config.uri(cfg, 'raw', 'events'))
    labels = spark.read.parquet(config.uri(cfg, 'raw', 'labels'))
    report = {'events_in': events.count()}
    events = parse_ts(events.dropDuplicates(['event_id']))
    report['events_after_dedupe'] = events.count()

    requests = (events.filter(F.col('event_type').isin(REQUESTS))
                .withColumn('type', F.when(F.col('event_type') == 'TransferCreated', 'TRANSFER')
                            .otherwise(F.coalesce(F.col('transaction_type'), F.lit('unknown')))))
    labels = labels.dropDuplicates(['event_id']).select('event_id', 'label', 'scenario_id')
    requests = requests.join(labels, 'event_id', 'left')
    flagged = requests.withColumn('reject_reason', reject_reason(TYPES))
    rejected = flagged.filter(F.col('reject_reason').isNotNull())
    valid = flagged.filter(F.col('reject_reason').isNull()).drop('reject_reason')
    report['requests_in'] = flagged.count()
    report['rejected'] = {r['reject_reason']: r['count'] for r in rejected.groupBy('reject_reason').count().collect()}
    report['orphan_labels'] = labels.join(events.filter(F.col('event_type').isin(REQUESTS)).select('event_id'), 'event_id', 'left_anti').count()
    rejected.write.mode('overwrite').parquet(config.uri(cfg, 'prepared', 'rejected'))

    stat = valid.agg(F.min('ts_us').alias('lo'), F.max('ts_us').alias('hi')).first()
    bounds, ref = boundaries(cfg, stat['lo'], stat['hi'])
    split = F.lit(None).cast('string')
    for name, (lo, hi) in bounds.items():
        split = F.when((F.col('ts_us') >= lo) & (F.col('ts_us') < hi), name).otherwise(split)
    valid = valid.withColumn('split', split)
    report['outside_split_range'] = valid.filter(F.col('split').isNull()).count()
    valid = valid.filter(F.col('split').isNotNull())
    cols = ['transaction_id', 'event_id', 'split', 'ts_us', 'src_acc', 'dst_acc', 'amount', 'fee', 'type', 'channel',
            'device_id', 'platform', 'label', 'scenario_id']
    valid.select(*cols).coalesce(8).write.mode('overwrite').parquet(config.uri(cfg, 'prepared', 'requests'))

    done = (parse_ts(events.filter(F.col('event_type').isin(COMPLETED)))
            .select('transaction_id', F.col('ts_us').alias('done_ts_us')))
    done = done.join(valid.select('transaction_id'), 'transaction_id', 'left_semi').dropDuplicates(['transaction_id'])
    done.coalesce(4).write.mode('overwrite').parquet(config.uri(cfg, 'prepared', 'completed'))

    prepared = spark.read.parquet(config.uri(cfg, 'prepared', 'requests'))
    counts = {r['split']: {'count': r['count'], 'anomaly': r['anomaly']}
              for r in prepared.groupBy('split').agg(F.count('*').alias('count'), F.sum('label').alias('anomaly')).collect()}
    report['splits'] = counts
    report['reference_match'] = None if ref is None else all(counts.get(k) == v for k, v in ref.items())
    # assumption used by the feature stage: a successful result carries the request timestamp
    gap = (prepared.select('transaction_id', 'ts_us').join(spark.read.parquet(config.uri(cfg, 'prepared', 'completed')), 'transaction_id')
           .agg(F.max(F.abs(F.col('done_ts_us') - F.col('ts_us'))).alias('gap')).first()['gap'])
    report['max_result_gap_us'] = gap
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prepare_report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    return report
