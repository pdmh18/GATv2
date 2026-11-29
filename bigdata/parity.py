"""Recompute the destination-history features by brute force (plain NumPy, no windows) and compare with Spark."""
import json
import math

import numpy as np
from pyspark.sql import functions as F

from . import config
from .features import feature_names


def reference_row(step, amount, hist_steps, hist_amounts, cfg):
    """Features of one request given the destination's strictly earlier rows."""
    o = cfg['features']
    prior = hist_steps < step
    s, a = hist_steps[prior], hist_amounts[prior]
    n = len(s)
    mean = float(a.sum() / n) if n else 0.0
    out = {f'log_dst_count_{w}h': math.log1p(int(np.sum(s >= step - w))) for w in o['windows_steps']}
    out.update({'log_dst_history_count': math.log1p(n), 'has_dst_history': float(n > 0),
                'log_steps_since_dst_previous': math.log1p(step - int(s.max())) if n else 0.0,
                'log_dst_prior_amount_sum': math.log1p(float(a.sum())), 'log_dst_prior_mean_amount': math.log1p(mean),
                'log_amount_to_dst_mean': math.log1p(amount / mean) if n >= o['min_history'] and mean > 0 else 0.0,
                'dst_mean_reference_reliable': float(n >= o['min_history'])})
    return out


def run(spark, cfg, meta, sample=3000, tol=1e-6):
    feats = spark.read.parquet(config.uri(cfg, 'features', 'all'))
    ids = feats.filter(F.col('split') == 'train').select('transaction_id').toPandas().transaction_id.to_numpy()
    rng = np.random.default_rng(42)
    picked = [int(i) for i in rng.choice(ids, size=min(sample, len(ids)), replace=False)]
    mine = feats.filter(F.col('transaction_id').isin(picked)).toPandas().set_index('transaction_id')
    for c, v in meta['scaler'].items():
        mine[c] = mine[c] * v['std'] + v['mean']
    dsts = mine[['dst_acc']].drop_duplicates()
    hist = (spark.read.parquet(config.uri(cfg, 'prepared', 'requests')).select('dst_acc', 'step', 'amount')
            .join(spark.createDataFrame(dsts), 'dst_acc', 'left_semi').toPandas())
    groups = {k: (g.step.to_numpy(), g.amount.to_numpy()) for k, g in hist.groupby('dst_acc')}
    names = [n for n in feature_names(cfg) if n.startswith(('log_dst', 'has_dst', 'log_steps_since_dst', 'log_amount_to_dst', 'dst_mean'))]
    worst = {n: 0.0 for n in names}
    for _, r in mine.iterrows():
        hs, ha = groups[r.dst_acc]
        ref = reference_row(int(r.step), float(r.amount), hs, ha, cfg)
        for n in names:
            d = abs(float(r[n]) - ref[n])
            worst[n] = d if d != d else max(worst[n], d)
    bad = {k: v for k, v in worst.items() if not v <= tol}
    report = {'status': 'ok' if not bad else 'mismatch', 'sample': len(mine), 'tolerance': tol,
              'max_abs_diff': max(worst.values()), 'mismatched': bad, 'columns': worst}
    (config.local(cfg, 'reports') / 'parity_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report
