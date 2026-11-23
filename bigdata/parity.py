"""Compare Spark features with the NumPy engine's tensor (if it still exists)."""
import json

import numpy as np

from . import config
from .features import feature_names


def run(spark, cfg, meta, sample=5000, tol=1e-3):
    art = config.ROOT / cfg['feature_artifacts']
    if not (art / 'transaction_features.npy').exists():
        return {'status': 'skipped', 'reason': 'NumPy feature tensor not found (make clean-data?)'}
    man = json.loads((art / 'manifest.json').read_text(encoding='utf8'))
    pre = json.loads((art / 'preprocessing.json').read_text(encoding='utf8'))
    cols = man['feature_names']
    arr = np.load(art / 'transaction_features.npy', mmap_mode='r')
    ids = [json.loads(line)['transaction_id'] for line in open(art / 'requests.jsonl', encoding='utf8')]
    train_mask = np.load(art / 'train_mask.npy')
    rng = np.random.default_rng(42)
    rows = np.sort(rng.choice(np.flatnonzero(train_mask), size=min(sample, int(train_mask.sum())), replace=False))
    ref = np.asarray(arr[rows], dtype=np.float64)
    scale = {i: (m, s) for i, m, s in zip(pre['numeric_indices'], pre['mean'], pre['scale'])}
    for i, (m, s) in scale.items():
        ref[:, i] = ref[:, i] * s + m
    mine = spark.read.parquet(config.uri(cfg, 'features', 'all')).toPandas().set_index('transaction_id')
    sc = meta['scaler']
    for c, v in sc.items():
        mine[c] = mine[c] * v['std'] + v['mean']
    picked = mine.loc[[ids[r] for r in rows]]
    result, worst = {}, 0.0
    for name in feature_names(cfg):
        if name not in cols:
            result[name] = 'not in NumPy artifact'
            continue
        diff = float(np.max(np.abs(picked[name].to_numpy() - ref[:, cols.index(name)])))
        result[name] = diff
        worst = diff if diff != diff else max(worst, diff)
    bad = {k: v for k, v in result.items() if isinstance(v, float) and not v <= tol}
    report = {'status': 'ok' if not bad else 'mismatch', 'sample': len(rows), 'tolerance': tol, 'max_abs_diff': worst,
              'mismatched': bad, 'columns': result}
    (config.local(cfg, 'reports') / 'parity_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report
