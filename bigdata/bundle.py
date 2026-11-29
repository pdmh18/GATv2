"""Stage 6: export the best exportable model as a numpy-only bundle that anomaly-service can load.

Only scikit-learn models are candidates (Logistic Regression, Random Forest, Hist Gradient Boosting): their fitted
trees/weights are plain arrays, so the serving side needs numpy only. The winner is the candidate with the highest F1 on
validation (the test split is never used to choose). The model is refit with the training seed, its scores are compared with
the stored scores of the train stage, and the numpy evaluator is checked against scikit-learn before anything is written.
"""
import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, evaluate, models_sklearn
from .features import feature_names

KIND = {'sklearn_logistic_regression': 'logistic_regression', 'sklearn_random_forest': 'random_forest',
        'sklearn_hist_gradient_boosting': 'hist_gradient_boosting'}
FEATURE_STEP_SECONDS = 3600


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pack_trees(trees):
    """trees: list of (feature, threshold, left, right, value) arrays with leaf feature = -1 and tree-local child indices."""
    sizes = [len(t[0]) for t in trees]
    return {'node_feature': np.concatenate([t[0] for t in trees]).astype(np.int32), 'node_threshold': np.concatenate([t[1] for t in trees]).astype(np.float64),
            'node_left': np.concatenate([t[2] for t in trees]).astype(np.int32), 'node_right': np.concatenate([t[3] for t in trees]).astype(np.int32),
            'node_value': np.concatenate([t[4] for t in trees]).astype(np.float64), 'tree_offsets': np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)}


def export_random_forest(rf):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        counts = t.value[:, 0, :]
        prob = counts[:, 1] / np.maximum(counts.sum(axis=1), 1e-300)
        leaf = t.children_left < 0
        trees.append((np.where(leaf, -1, t.feature), np.where(leaf, 0.0, t.threshold), np.where(leaf, -1, t.children_left), np.where(leaf, -1, t.children_right), prob))
    return pack_trees(trees)


def export_hgb(hgb):
    trees = []
    for per_iter in hgb._predictors:
        (p,) = per_iter
        n = p.nodes
        leaf = n['is_leaf'].astype(bool)
        i64 = lambda col: n[col].astype(np.int64)   # node indices are unsigned in scikit-learn
        trees.append((np.where(leaf, -1, i64('feature_idx')), np.where(leaf, 0.0, n['num_threshold']), np.where(leaf, -1, i64('left')), np.where(leaf, -1, i64('right')), n['value']))
    arrays = pack_trees(trees)
    arrays['baseline'] = np.array([float(np.ravel(hgb._baseline_prediction)[0])])
    return arrays


def export_logistic(lr):
    return {'coef': lr.coef_.ravel().astype(np.float64), 'intercept': np.array([float(lr.intercept_[0])])}


def tree_value(arrays, t, x):
    off = int(arrays['tree_offsets'][t])
    i = 0
    feat, thr, left, right = arrays['node_feature'], arrays['node_threshold'], arrays['node_left'], arrays['node_right']
    while True:
        f = feat[off + i]
        if f < 0:
            return arrays['node_value'][off + i]
        i = left[off + i] if x[f] <= thr[off + i] else right[off + i]


def predict_numpy(kind, arrays, x):
    """Probability of the positive class for one float32 feature vector, using only numpy."""
    if kind == 'logistic_regression':
        z = float(np.dot(arrays['coef'], x) + arrays['intercept'][0])
        return 1.0 / (1.0 + math.exp(-z))
    n_trees = len(arrays['tree_offsets']) - 1
    total = sum(tree_value(arrays, t, x) for t in range(n_trees))
    if kind == 'random_forest':
        return float(total / n_trees)
    return 1.0 / (1.0 + math.exp(-(float(arrays['baseline'][0]) + float(total))))


def select(cfg):
    out = config.local(cfg, 'scores')
    scores = {p.stem: pd.read_parquet(p) for p in sorted(out.glob('*.parquet'))}
    results = evaluate.evaluate_all(scores)
    candidates = {n: results[n] for n in KIND if n in results}
    if not candidates:
        raise SystemExit('No exportable model scores found; run the train stage first')
    best = max(candidates, key=lambda n: candidates[n]['validation']['f1'])
    return best, results, scores


def run(spark, cfg, out_dir, model_version, min_diff=1e-6):
    best, results, scores = select(cfg)
    m = cfg['models']
    names = feature_names(cfg)
    pdf, _ = models_sklearn.load(spark, cfg)
    tr = pdf[pdf.split == 'train']
    ev = pdf[pdf.split.isin(['validation', 'test'])].reset_index(drop=True)
    x_tr, y_tr, x_ev = tr[names].to_numpy(np.float32), tr.label.to_numpy(), ev[names].to_numpy(np.float32)
    model = models_sklearn.FITTERS[best](x_tr, y_tr, m)
    kind = KIND[best]
    arrays = {'logistic_regression': export_logistic, 'random_forest': export_random_forest, 'hist_gradient_boosting': export_hgb}[kind](model)
    stored = scores[best].set_index('transaction_id').score
    refit = pd.Series(model.predict_proba(x_ev)[:, 1], index=ev.transaction_id.to_numpy())
    refit_diff = float(np.max(np.abs(refit.reindex(stored.index).to_numpy() - stored.to_numpy())))
    if refit_diff > min_diff:
        raise RuntimeError(f'refit differs from the train-stage scores by {refit_diff}')
    rng = np.random.default_rng(m['seed'])
    sample = rng.choice(len(x_ev), size=min(2000, len(x_ev)), replace=False)
    ref = model.predict_proba(x_ev[sample])[:, 1]
    mine = np.array([predict_numpy(kind, arrays, x_ev[i]) for i in sample])
    numpy_diff = float(np.max(np.abs(ref - mine)))
    if numpy_diff > 1e-9:
        raise RuntimeError(f'numpy evaluator differs from scikit-learn by {numpy_diff}')
    meta = json.loads((config.local(cfg, 'reports') / 'preprocessing.json').read_text(encoding='utf8'))
    threshold = results[best]['test']['threshold']
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / 'model.npz', **arrays)
    pre = {'feature_names': names, 'scaler': meta['scaler'], 'features': cfg['features'], 'step_seconds': FEATURE_STEP_SECONDS, 'utc_offset_hours': 7,
           'transaction_types': ['TRANSFER', 'CASH_IN', 'CASH_OUT', 'PAYMENT', 'DEBIT'], 'fit_split': meta['fit_split'], 'fit_count': meta['fit_count']}
    (out_dir / 'preprocessing.json').write_text(json.dumps(pre, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    table = {n: {'validation_f1': r['validation']['f1'], 'validation_precision': r['validation']['precision'], 'validation_recall': r['validation']['recall'],
                 'threshold': r['validation']['threshold'], 'exportable': n in KIND} for n, r in results.items()}
    selection = {'rule': 'highest F1 on validation among exportable models; threshold = best-F1 threshold on validation; test never used to choose',
                 'selected': best, 'model_kind': kind, 'candidates': table, 'test': {k: results[best]['test'][k] for k in ('precision', 'recall', 'f1', 'average_precision', 'roc_auc', 'tp', 'fp', 'fn', 'tn')},
                 'use_balances': cfg['features']['use_balances'], 'refit_max_abs_diff': refit_diff, 'numpy_max_abs_diff': numpy_diff,
                 'dataset': 'PaySim PS_20174392719_1491204439457_log.csv', 'split': cfg['split'], 'trees': int(len(arrays.get('tree_offsets', [0])) - 1)}
    (out_dir / 'selection.json').write_text(json.dumps(selection, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    feature_version = 'paysim-tabular-' + hashlib.sha256(json.dumps(names).encode()).hexdigest()[:12]
    files = {p: sha256(out_dir / p) for p in ('model.npz', 'preprocessing.json', 'selection.json')}
    bundle = {'schema_version': 1, 'family': 'paysim-tabular', 'model_kind': kind, 'model_version': model_version, 'feature_version': feature_version,
              'threshold': threshold, 'created_at': datetime.now(timezone.utc).isoformat(), 'files': files,
              'score_policy': 'Class-weighted model score; not a calibrated fraud probability.'}
    (out_dir / 'bundle.json').write_text(json.dumps(bundle, indent=1) + '\n', encoding='utf8')
    return selection
