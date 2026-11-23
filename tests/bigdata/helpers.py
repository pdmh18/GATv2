import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bigdata import clean_split, features

TZ = timezone(timedelta(hours=7))
START = datetime(2025, 1, 1, tzinfo=TZ)


def iso(dt):
    return dt.isoformat()


def event(tx, kind, at, src, dst, amount, channel='mobile', ttype=None, device='dev', eid=None):
    payload = {'sourceAccountId': src, 'destinationAccountId': dst, 'amount': amount, 'fee': 0, 'currency': 'VND',
               'channel': channel, 'status': 'requested', 'device_id': device, 'platform': 'android'}
    if ttype:
        payload['transactionType'] = ttype
    return {'event_id': eid or f'e-{tx}-{kind}', 'aggregate_type': 'transaction', 'aggregate_id': tx, 'event_type': kind,
            'schema_version': 2, 'occurred_at': iso(at), 'sequence': 1 if 'Request' in kind else 2, 'payload': payload}


def completed(tx, at, src, dst, amount, ttype='CASH_OUT'):
    e = event(tx, 'TransactionPosted', at, src, dst, amount, ttype=ttype)
    e['event_id'] = f'e-{tx}-done'
    e['sequence'] = 2
    return e


def base_rows(seed=7, future=False, flip_labels=False):
    """Random traffic on 20 days plus hand-written traffic for account X on day 2."""
    rng = random.Random(seed)
    events, labels = [], []
    accounts = [f'acc{i}' for i in range(12)]

    def add(tx, at, src, dst, amount, label, ttype='CASH_OUT', device='dev', channel='mobile', ok=True, with_label=True):
        events.append(event(tx, 'TransactionRequested', at, src, dst, amount, channel=channel, ttype=ttype, device=device))
        if ok:
            events.append(completed(tx, at, src, dst, amount, ttype))
        if with_label:
            labels.append({'event_id': f'e-{tx}-TransactionRequested', 'transaction_id': tx,
                           'is_anomaly': bool(label) != flip_labels, 'scenario_id': 'normal'})

    for i in range(700):
        at = START + timedelta(seconds=rng.randrange(0, 19 * 86400 + 86000))
        src, dst = rng.sample(accounts, 2)
        label = rng.random() < 0.1
        amount = rng.randrange(50_000, 400_000) * (6 if label else 1)
        add(f'r{i}', at, src, dst, amount, label, ttype=rng.choice(['CASH_OUT', 'PAYMENT', 'DEBIT']),
            device=f'd-{src}', channel=rng.choice(['mobile', 'web']), ok=rng.random() > 0.05)
    t0 = START + timedelta(days=1, hours=10)
    add('x1', t0, 'X', 'D1', 100_000, 0, device='dx1')
    add('x2', t0 + timedelta(seconds=30), 'X', 'D1', 150_000, 0, device='dx1')
    add('x3', t0 + timedelta(seconds=60), 'X', 'D2', 120_000, 0, device='dx2')
    add('x4', t0 + timedelta(seconds=60), 'X', 'D3', 130_000, 0, device='dx3')   # same timestamp as x3
    # data-quality rows
    add('bad-amount', t0 + timedelta(hours=1), 'X', 'D1', 0, 0)
    add('no-label', t0 + timedelta(hours=2), 'X', 'D1', 90_000, 0, with_label=False)
    events.append(dict(events[0]))   # exact duplicate event
    if future:
        late = START + timedelta(days=19, hours=23, minutes=59, seconds=59)
        add('future1', late, 'X', 'D9', 10_000_000, 1, device='brand-new')
        add('future2', late, 'acc1', 'acc2', 9_000_000, 1)
    events.sort(key=lambda e: e['occurred_at'])
    return events, labels


def write_run(tmp, events, labels):
    src = Path(tmp) / 'src'
    (src / 'raw').mkdir(parents=True, exist_ok=True)
    (src / 'raw' / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n', encoding='utf8')
    (src / 'raw' / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in labels) + '\n', encoding='utf8')
    return {
        'storage': {'root': str(Path(tmp) / 'lake'), 'hdfs_root': 'hdfs://unused/anomaly'}, 'use_hdfs': False,
        'source': str(src), 'split_manifest': str(Path(tmp) / 'none.json'), 'feature_artifacts': str(Path(tmp) / 'none'),
        'output': str(Path(tmp) / 'out'), 'spark': {'master': 'local[2]', 'driver_memory': '1g', 'shuffle_partitions': 4},
        'timezone': 'Asia/Ho_Chi_Minh', 'split': {'train': 0.5, 'validation': 0.3},
        'features': {'request_windows_seconds': [120, 300, 3600, 86400], 'mean_window_seconds': 604800,
                     'amount_min_history': 5, 'cold_start_min_requests': 20},
        'models': {'seed': 42, 'rf_trees': 5, 'rf_depth': 4, 'sk_rf_trees': 10, 'sk_rf_depth': 4, 'if_trees': 20, 'if_contamination': 0.02},
        'reference_gatv2': {'name': 'ref', 'source': '-', 'test': {'precision': 1, 'recall': 1, 'f1': 1, 'average_precision': 1, 'roc_auc': 1}}}




def run_all(spark, tmp, **kw):
    from bigdata import ingest
    events, labels = base_rows(**kw)
    cfg = write_run(tmp, events, labels)
    ingest.run(spark, cfg)
    prep = clean_split.run(spark, cfg)
    meta = features.run(spark, cfg)
    pdf = spark.read.parquet(__import__('bigdata.config', fromlist=['uri']).uri(cfg, 'features', 'all')).toPandas()
    return cfg, prep, meta, pdf


