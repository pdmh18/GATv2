import csv
import random
from pathlib import Path

from bigdata import clean_split, features

HEADER = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest',
          'isFraud', 'isFlaggedFraud']


def tx(step, src, dst, amount, ttype='TRANSFER', old_orig=1000.0, old_dest=0.0, label=0):
    new_orig = max(old_orig - amount, 0.0)
    return [step, ttype, amount, src, old_orig, new_orig, dst, old_dest, old_dest + amount, label, 0]


def base_rows(seed=7, future=False, flip_labels=False):
    """Random traffic over steps 1..100 (split at 70 / 85) plus hand-written rows that exercise the causal rules."""
    rng = random.Random(seed)
    rows = []
    pool = [f'C{i}' for i in range(15)] + [f'M{i}' for i in range(5)]
    for i in range(700):
        ttype = rng.choice(['PAYMENT', 'CASH_OUT', 'TRANSFER', 'CASH_IN', 'DEBIT'])
        fraud = ttype in ('CASH_OUT', 'TRANSFER') and rng.random() < 0.2
        old = float(rng.randrange(100, 5000))
        amount = old if fraud else float(rng.randrange(10, 400))
        rows.append(tx(rng.randrange(1, 101), f'S{i}', rng.choice(pool), amount, ttype, old_orig=old, old_dest=float(rng.randrange(0, 300)),
                       label=int(fraud)))
    rows += [tx(10, 'H1', 'CX', 100.0, old_orig=1000.0, old_dest=50.0),
             tx(20, 'H2', 'CX', 200.0, old_orig=200.0),                       # drains the source account
             tx(20, 'H3', 'CX', 300.0, old_orig=1000.0),                      # same step as H2
             tx(30, 'H4', 'CX', 400.0, old_orig=0.0),
             tx(6, 'H5', 'CR', 1000.0)] + [tx(s, f'R{s}', 'CR', 100.0) for s in range(1, 6)]
    rows += [tx(50, 'HM', 'M999', 20.0, 'PAYMENT')]
    rows += [tx(41, 'Z1', 'C1', 0.0, 'CASH_OUT'),                              # zero amount is a valid PaySim row
             tx(40, 'B1', 'C1', -5.0), tx(42, 'B2', 'C1', 5.0, 'BOGUS'), tx(0, 'B3', 'C1', 5.0)]
    rows.sort(key=lambda r: r[0])   # file order is step order, as in PaySim
    if future:
        rows += [tx(100, 'F1', 'CX', 9_000_000.0, old_orig=9_000_000.0, label=1), tx(100, 'F2', 'C1', 9_000_000.0, label=1)]
    if flip_labels:
        for r in rows:
            r[9] = 1 - r[9]
    return rows


def write_run(tmp, rows, use_balances=True):
    src = Path(tmp) / 'src'
    src.mkdir(parents=True, exist_ok=True)
    path = src / 'paysim.csv'
    with open(path, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    return {
        'storage': {'root': str(Path(tmp) / 'lake'), 'hdfs_root': 'hdfs://unused/anomaly'}, 'use_hdfs': False,
        'source': {'csv': str(path), 'sha256': None}, 'output': str(Path(tmp) / 'out'),
        'spark': {'master': 'local[2]', 'driver_memory': '1g', 'shuffle_partitions': 4},
        'split': {'train': 0.7, 'validation': 0.15}, 'split_reference': None,
        'features': {'use_balances': use_balances, 'windows_steps': [1, 24, 168], 'min_history': 5},
        'models': {'seed': 42, 'rf_trees': 5, 'rf_depth': 4, 'rf_subsample': 1.0, 'sk_rf_trees': 10, 'sk_rf_depth': 4,
                   'sk_rf_max_samples': 0.5, 'gbt_iter': 5, 'gbt_depth': 3, 'gbt_step': 0.1, 'gbt_subsample': 1.0,
                   'hgb_iter': 10, 'hgb_lr': 0.1, 'hgb_leaves': 7, 'hgb_l2': 1.0, 'if_trees': 20, 'if_fit_sample': 200},
        'reference': None}


def run_all(spark, tmp, use_balances=True, **kw):
    from bigdata import ingest
    rows = base_rows(**kw)
    cfg = write_run(tmp, rows, use_balances)
    ingest.run(spark, cfg)
    prep = clean_split.run(spark, cfg)
    meta = features.run(spark, cfg)
    pdf = spark.read.parquet(__import__('bigdata.config', fromlist=['uri']).uri(cfg, 'features', 'all')).toPandas()
    return cfg, prep, meta, pdf, rows
