"""Stage 3: causal tabular features with Spark windows.

Every window is a range on request time and ends at -1 microsecond, so a request only sees events
with a strictly earlier timestamp (requests sharing a timestamp see the same history).
"""
import json
import math

from pyspark.sql import Window
from pyspark.sql import functions as F

from . import config
from .clean_split import CHANNELS, TYPES

CONTINUOUS_PREFIXES = ('log_', 'channel_prior', 'hour_prior')


def feature_names(cfg):
    o = cfg['features']
    names = ['log_amount', 'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'weekend']
    names += [f'log_src_request_count_{w}s' for w in o['request_windows_seconds']]
    names += ['log_src_history_count', 'log_seconds_since_previous', 'has_previous',
              'log_src_type_completed_mean_amount', 'log_src_type_mean_count', 'has_type_mean_history',
              'log_amount_to_type_mean', 'type_mean_reference_reliable',
              'new_receiver', 'channel_prior_fraction', 'hour_prior_fraction', 'new_device', 'cold_start']
    names += [f'type_{t}' for t in TYPES + ['unknown']] + [f'channel_{c}' for c in CHANNELS + ['unknown']]
    return names


def window(partition, lo, hi):
    return Window.partitionBy(*partition).orderBy('ts_us').rangeBetween(lo, hi)


def build(spark, cfg):
    o = cfg['features']
    req = spark.read.parquet(config.uri(cfg, 'prepared', 'requests'))
    done = spark.read.parquet(config.uri(cfg, 'prepared', 'completed'))
    df = req.join(done, 'transaction_id', 'left')
    done_flag = F.col('done_ts_us').isNotNull()
    df = (df.withColumn('amount_done', F.when(done_flag, F.col('amount')).otherwise(F.lit(0)).cast('double'))
            .withColumn('done_flag', done_flag.cast('int')))
    local = F.from_utc_timestamp(F.timestamp_micros('ts_us'), cfg['timezone'])
    df = (df.withColumn('local_ts', local)
            .withColumn('hour', F.hour('local_ts'))
            .withColumn('hour_frac', F.hour('local_ts') + F.minute('local_ts') / 60.0)
            .withColumn('weekday', (F.dayofweek('local_ts') + 5) % 7))
    unbounded, one = Window.unboundedPreceding, -1
    w_src = window(['src_acc'], unbounded, one)
    w_type = lambda lo: window(['src_acc', 'type'], lo, one)
    df = df.withColumn('n_prior', F.count(F.lit(1)).over(w_src))
    for sec in o['request_windows_seconds']:
        df = df.withColumn(f'cnt_{sec}', F.count(F.lit(1)).over(window(['src_acc'], -sec * 1_000_000, one)))
    mw = o['mean_window_seconds'] * 1_000_000
    df = (df.withColumn('prev_ts', F.max('ts_us').over(w_src))
            .withColumn('mean_n', F.coalesce(F.sum('done_flag').over(w_type(-mw)), F.lit(0)))
            .withColumn('mean_sum', F.coalesce(F.sum('amount_done').over(w_type(-mw)), F.lit(0.0)))
            .withColumn('seen_dst', F.count(F.lit(1)).over(window(['src_acc', 'dst_acc'], unbounded, one)))
            .withColumn('seen_dev', F.count(F.lit(1)).over(window(['src_acc', 'device_id'], unbounded, one)))
            .withColumn('seen_channel', F.count(F.lit(1)).over(window(['src_acc', 'channel'], unbounded, one)))
            .withColumn('seen_hour', F.count(F.lit(1)).over(window(['src_acc', 'hour'], unbounded, one))))
    n = F.col('n_prior').cast('double')
    mean = F.when(F.col('mean_n') > 0, F.col('mean_sum') / F.col('mean_n')).otherwise(F.lit(0.0))
    reliable = F.col('mean_n') >= o['amount_min_history']
    tau = 2 * math.pi
    cols = [
        F.log1p('amount').alias('log_amount'),
        F.sin(F.col('hour_frac') * tau / 24).alias('hour_sin'), F.cos(F.col('hour_frac') * tau / 24).alias('hour_cos'),
        F.sin(F.col('weekday') * tau / 7).alias('weekday_sin'), F.cos(F.col('weekday') * tau / 7).alias('weekday_cos'),
        (F.col('weekday') >= 5).cast('double').alias('weekend')]
    cols += [F.log1p(F.col(f'cnt_{s}').cast('double')).alias(f'log_src_request_count_{s}s') for s in o['request_windows_seconds']]
    cols += [F.log1p(n).alias('log_src_history_count'),
             F.when(n > 0, F.log1p((F.col('ts_us') - F.col('prev_ts')) / 1e6)).otherwise(F.lit(0.0)).alias('log_seconds_since_previous'),
             (n > 0).cast('double').alias('has_previous'),
             F.log1p(mean).alias('log_src_type_completed_mean_amount'),
             F.log1p(F.col('mean_n').cast('double')).alias('log_src_type_mean_count'),
             (F.col('mean_n') > 0).cast('double').alias('has_type_mean_history'),
             F.when(reliable & (mean > 0), F.log1p(F.col('amount') / mean)).otherwise(F.lit(0.0)).alias('log_amount_to_type_mean'),
             reliable.cast('double').alias('type_mean_reference_reliable'),
             (F.col('seen_dst') == 0).cast('double').alias('new_receiver'),
             F.when(n > 0, F.col('seen_channel') / n).otherwise(F.lit(0.0)).alias('channel_prior_fraction'),
             F.when(n > 0, F.col('seen_hour') / n).otherwise(F.lit(0.0)).alias('hour_prior_fraction'),
             ((F.col('seen_dev') == 0) & F.col('device_id').isNotNull()).cast('double').alias('new_device'),
             (F.col('n_prior') < o['cold_start_min_requests']).cast('double').alias('cold_start')]
    kind = F.when(F.col('type').isin(TYPES), F.col('type')).otherwise('unknown')
    chan = F.when(F.col('channel').isin(CHANNELS), F.col('channel')).otherwise('unknown')
    cols += [(kind == t).cast('double').alias(f'type_{t}') for t in TYPES + ['unknown']]
    cols += [(chan == c).cast('double').alias(f'channel_{c}') for c in CHANNELS + ['unknown']]
    keep = [F.col(c) for c in ('transaction_id', 'split', 'ts_us', 'label', 'scenario_id', 'src_acc', 'dst_acc', 'amount', 'type', 'channel')]
    return df.select(*keep, *cols)


def run(spark, cfg):
    names = feature_names(cfg)
    feats = build(spark, cfg)
    assert [c for c in feats.columns if c in names] == names, 'feature order mismatch'
    nulls = feats.select(*[F.sum(F.col(c).isNull().cast('int')).alias(c) for c in names]).first().asDict()
    bad = {k: v for k, v in nulls.items() if v}
    if bad:
        raise RuntimeError(f'Null feature values: {bad}')
    cont = [c for c in names if c.startswith(CONTINUOUS_PREFIXES)]
    train = feats.filter(F.col('split') == 'train')
    stats = train.agg(*[F.mean(c).alias(f'm_{c}') for c in cont], *[F.stddev_pop(c).alias(f's_{c}') for c in cont],
                      F.count('*').alias('n'), F.sum('label').alias('pos')).first().asDict()
    scale = {c: {'mean': stats[f'm_{c}'], 'std': stats[f's_{c}'] or 1.0} for c in cont}
    for c in cont:
        feats = feats.withColumn(c, (F.col(c) - F.lit(scale[c]['mean'])) / F.lit(scale[c]['std']))
    neg, pos = stats['n'] - stats['pos'], stats['pos']
    feats.coalesce(8).write.mode('overwrite').parquet(config.uri(cfg, 'features', 'all'))
    meta = {'feature_names': names, 'scaled_columns': cont, 'scaler': scale, 'fit_split': 'train', 'fit_count': stats['n'],
            'class_weight_positive': neg / pos, 'train_positive': pos, 'train_negative': neg,
            'windows': cfg['features']}
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'preprocessing.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    return meta
