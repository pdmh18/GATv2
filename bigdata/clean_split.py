"""Stage 2: validate rows and split by simulated hour (step): train / validation / test = 70 / 15 / 15."""
import json
import math

from pyspark.sql import functions as F

from . import config

TYPES = ['TRANSFER', 'CASH_IN', 'CASH_OUT', 'PAYMENT', 'DEBIT']


def boundaries(cfg, step_max):
    """{split: (first_step, last_step_exclusive)}; step 1..floor(max*0.7), then up to floor(max*0.85), then the rest."""
    a = int(math.floor(step_max * cfg['split']['train']))
    c = int(math.floor(step_max * (cfg['split']['train'] + cfg['split']['validation'])))
    return {'train': (1, a + 1), 'validation': (a + 1, c + 1), 'test': (c + 1, step_max + 1)}


def reject_reason(types):
    c = F.col
    balances = ['old_balance_orig', 'new_balance_orig', 'old_balance_dest', 'new_balance_dest']
    bad_balance = F.lit(False)
    for b in balances:
        bad_balance = bad_balance | c(b).isNull() | (c(b) < 0)
    return (F.when(c('corrupt').isNotNull(), 'malformed_row')
            .when(c('step').isNull() | (c('step') < 1), 'bad_step')
            .when(c('src_acc').isNull() | (c('src_acc') == ''), 'missing_source')
            .when(c('dst_acc').isNull() | (c('dst_acc') == ''), 'missing_destination')
            .when(c('amount').isNull() | (c('amount') < 0), 'bad_amount')
            .when(~c('type').isin(types), 'bad_type')
            .when(bad_balance, 'bad_balance')
            .when(c('label').isNull() | ~c('label').isin(0, 1), 'bad_label'))


def run(spark, cfg):
    raw = spark.read.parquet(config.uri(cfg, 'raw', 'transactions'))
    report = {'rows_in': raw.count()}
    flagged = raw.withColumn('reject_reason', reject_reason(TYPES))
    rejected = flagged.filter(F.col('reject_reason').isNotNull())
    valid = flagged.filter(F.col('reject_reason').isNull()).drop('reject_reason', 'corrupt')
    report['rejected'] = {r['reject_reason']: r['count'] for r in rejected.groupBy('reject_reason').count().collect()}
    rejected.write.mode('overwrite').parquet(config.uri(cfg, 'prepared', 'rejected'))

    stat = valid.agg(F.min('step').alias('lo'), F.max('step').alias('hi'), F.countDistinct('src_acc').alias('sources'),
                     F.countDistinct('dst_acc').alias('destinations'), F.count('*').alias('n'),
                     F.sum((F.col('amount') == 0).cast('int')).alias('zero_amount')).first()
    bounds = boundaries(cfg, stat['hi'])
    report['step_range'] = [stat['lo'], stat['hi']]
    report['boundaries'] = {k: [lo, hi - 1] for k, (lo, hi) in bounds.items()}
    report['distinct_sources'], report['distinct_destinations'] = stat['sources'], stat['destinations']
    report['zero_amount_rows'] = stat['zero_amount']
    split = F.lit(None).cast('string')
    for name, (lo, hi) in bounds.items():
        split = F.when((F.col('step') >= lo) & (F.col('step') < hi), name).otherwise(split)
    valid = valid.withColumn('split', split)
    report['outside_split_range'] = valid.filter(F.col('split').isNull()).count()
    valid = valid.filter(F.col('split').isNotNull())
    cols = ['transaction_id', 'split', 'step', 'type', 'amount', 'src_acc', 'dst_acc', 'old_balance_orig', 'new_balance_orig',
            'old_balance_dest', 'new_balance_dest', 'label']
    valid.select(*cols).coalesce(8).write.mode('overwrite').parquet(config.uri(cfg, 'prepared', 'requests'))

    prepared = spark.read.parquet(config.uri(cfg, 'prepared', 'requests'))
    counts = {r['split']: {'count': r['count'], 'anomaly': r['anomaly']}
              for r in prepared.groupBy('split').agg(F.count('*').alias('count'), F.sum('label').alias('anomaly')).collect()}
    report['splits'] = counts
    ref = cfg.get('split_reference')
    report['reference_match'] = None if not ref else all(counts.get(k) == v for k, v in ref.items())
    out = config.local(cfg, 'reports')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prepare_report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    return report
