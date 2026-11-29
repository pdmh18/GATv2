"""scikit-learn baselines on the Spark-prepared features: IsolationForest, LogisticRegression, RandomForest."""
import time

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import config
from .features import feature_names


def load(spark, cfg):
    from pyspark.sql import functions as F
    names = feature_names(cfg)
    sdf = spark.read.parquet(config.uri(cfg, 'features', 'all')).select('transaction_id', 'split', 'label', *[F.col(c).cast('float') for c in names])
    pdf = sdf.toPandas()
    pdf = pdf.sort_values('transaction_id', kind='stable').reset_index(drop=True)   # same row order on any storage backend
    return pdf, names


def run(spark, cfg):
    pdf, names = load(spark, cfg)
    m = cfg['models']
    tr = pdf[pdf.split == 'train']
    ev = pdf[pdf.split.isin(['validation', 'test'])]
    x_tr, y_tr, x_ev = tr[names].to_numpy(np.float32), tr.label.to_numpy(), ev[names].to_numpy(np.float32)
    base = ev[['transaction_id', 'split', 'label']].reset_index(drop=True)
    scores, seconds, importance = {}, {}, {}

    def emit(name, score):
        out = base.copy()
        out['score'] = score
        scores[name] = out

    t0 = time.time()
    lr = LogisticRegression(class_weight='balanced', max_iter=500, random_state=m['seed']).fit(x_tr, y_tr)
    seconds['sklearn_logistic_regression'] = round(time.time() - t0, 1)
    emit('sklearn_logistic_regression', lr.predict_proba(x_ev)[:, 1])
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=m['sk_rf_trees'], max_depth=m['sk_rf_depth'], min_samples_leaf=5, max_samples=m['sk_rf_max_samples'],
                                class_weight='balanced_subsample', n_jobs=-1, random_state=m['seed']).fit(x_tr, y_tr)
    seconds['sklearn_random_forest'] = round(time.time() - t0, 1)
    emit('sklearn_random_forest', rf.predict_proba(x_ev)[:, 1])
    importance['sklearn_random_forest'] = dict(zip(names, [float(v) for v in rf.feature_importances_]))
    t0 = time.time()
    iso = IsolationForest(n_estimators=m['if_trees'], random_state=m['seed'], n_jobs=-1).fit(x_tr)   # labels are not used
    seconds['isolation_forest'] = round(time.time() - t0, 1)
    rng = np.random.default_rng(m['seed'])
    ref = x_tr[rng.choice(len(x_tr), size=min(m['if_fit_sample'], len(x_tr)), replace=False)]
    raw_ref, raw_ev = -iso.score_samples(ref), -iso.score_samples(x_ev)
    lo, hi = float(raw_ref.min()), float(raw_ref.max())
    emit('isolation_forest', np.clip((raw_ev - lo) / (hi - lo), 0.0, 1.0))
    return scores, seconds, importance
