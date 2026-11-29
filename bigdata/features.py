"""Stage 3: causal tabular features with Spark windows.

PaySim has no timestamp inside a step (one simulated hour), so every window is a range on step that ends at
step-1: a transaction only sees rows from strictly earlier steps, and rows of the same step see the same history.
99.86% of sources appear once, so account history is built on the destination side. Labels are never read.
With use_balances=false the pre-transaction balances are left out (the GATv2 PaySim reference excludes them).
"""
import json
import math

from pyspark.sql import Window
from pyspark.sql import functions as F

from . import config
from .clean_split import TYPES

SCALED_PREFIX = 'log_'
MAX_RATIO = 100.0


def feature_names(cfg):
    o = cfg['features']
    names = ['log_amount', 'hour_sin', 'hour_cos', 'dest_is_merchant']
    if o['use_balances']:
        names += ['log_old_balance_orig', 'orig_balance_zero', 'log_amount_to_orig_balance', 'drains_account',
                  'log_old_balance_dest', 'dest_balance_zero']
    names += [f"log_dst_count_{w}h" for w in o['windows_steps']]
    names += ['log_dst_history_count', 'has_dst_history', 'log_steps_since_dst_previous', 'log_dst_prior_amount_sum',
              'log_dst_prior_mean_amount', 'log_amount_to_dst_mean', 'dst_mean_reference_reliable']
    names += [f'type_{t}' for t in TYPES + ['unknown']]
    return names


def window(lo, hi):
    return Window.partitionBy('dst_acc').orderBy('step').rangeBetween(lo, hi)


def build(spark, cfg):
    o = cfg['features']
    df = spark.read.parquet(config.uri(cfg, 'prepared', 'requests'))
    unbounded, one = Window.unboundedPreceding, -1
    w_all = window(unbounded, one)
    df = df.withColumn('n_prior', F.count(F.lit(1)).over(w_all))
    for w in o['windows_steps']:
        df = df.withColumn(f'cnt_{w}', F.count(F.lit(1)).over(window(-w, one)))
    df = (df.withColumn('prev_step', F.max('step').over(w_all))
            .withColumn('amount_sum', F.coalesce(F.sum('amount').over(w_all), F.lit(0.0))))
    n = F.col('n_prior').cast('double')
    mean = F.when(n > 0, F.col('amount_sum') / n).otherwise(F.lit(0.0))
    reliable = F.col('n_prior') >= o['min_history']
    hour = (F.col('step') - 1) % 24
    tau = 2 * math.pi
    cols = [F.log1p('amount').alias('log_amount'), F.sin(hour * tau / 24).alias('hour_sin'), F.cos(hour * tau / 24).alias('hour_cos'),
            F.col('dst_acc').startswith('M').cast('double').alias('dest_is_merchant')]
    if o['use_balances']:
        old = F.col('old_balance_orig')
        ratio = F.when(old > 0, F.least(F.col('amount') / old, F.lit(MAX_RATIO))).otherwise(F.lit(0.0))
        cols += [F.log1p(old).alias('log_old_balance_orig'), (old == 0).cast('double').alias('orig_balance_zero'),
                 F.log1p(ratio).alias('log_amount_to_orig_balance'),
                 ((old > 0) & (F.col('amount') >= old)).cast('double').alias('drains_account'),
                 F.log1p('old_balance_dest').alias('log_old_balance_dest'),
                 (F.col('old_balance_dest') == 0).cast('double').alias('dest_balance_zero')]
    cols += [F.log1p(F.col(f'cnt_{w}').cast('double')).alias(f'log_dst_count_{w}h') for w in o['windows_steps']]
    cols += [F.log1p(n).alias('log_dst_history_count'), (n > 0).cast('double').alias('has_dst_history'),
             F.when(n > 0, F.log1p((F.col('step') - F.col('prev_step')).cast('double'))).otherwise(F.lit(0.0)).alias('log_steps_since_dst_previous'),
             F.log1p('amount_sum').alias('log_dst_prior_amount_sum'), F.log1p(mean).alias('log_dst_prior_mean_amount'),
             F.when(reliable & (mean > 0), F.log1p(F.col('amount') / mean)).otherwise(F.lit(0.0)).alias('log_amount_to_dst_mean'),
             reliable.cast('double').alias('dst_mean_reference_reliable')]
    kind = F.when(F.col('type').isin(TYPES), F.col('type')).otherwise('unknown')
    cols += [(kind == t).cast('double').alias(f'type_{t}') for t in TYPES + ['unknown']]
    keep = [F.col(c) for c in ('transaction_id', 'split', 'step', 'label', 'src_acc', 'dst_acc', 'amount', 'type')]
    return df.select(*keep, *cols)


def run(spark, cfg):
    names = feature_names(cfg)
    feats = build(spark, cfg)
    assert [c for c in feats.columns if c in names] == names, 'feature order mismatch'
    nulls = feats.select(*[F.sum(F.col(c).isNull().cast('int')).alias(c) for c in names]).first().asDict()
    bad = {k: v for k, v in nulls.items() if v}
    if bad:
        raise RuntimeError(f'Null feature values: {bad}')
    cont = [c for c in names if c.startswith(SCALED_PREFIX)]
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
            'features': cfg['features']}
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'preprocessing.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    return meta
