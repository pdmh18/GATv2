import json
import math

import numpy as np
import pytest

from bigdata import config, evaluate, features, models_sklearn, models_spark
from bigdata.clean_split import micros
from tests.bigdata.helpers import run_all


def unscale(meta, pdf, col):
    s = meta['scaler'].get(col)
    return pdf[col] * s['std'] + s['mean'] if s else pdf[col]


def row(pdf, tx):
    return pdf[pdf.transaction_id == tx].iloc[0]


def test_cleaning_rejects_and_dedupes(spark, run):
    cfg, prep, meta, pdf = run
    assert prep['events_after_dedupe'] == prep['events_in'] - 1
    assert prep['rejected'] == {'bad_amount': 1, 'missing_label': 1}
    assert prep['orphan_labels'] == 0
    assert 'bad-amount' not in set(pdf.transaction_id) and 'no-label' not in set(pdf.transaction_id)
    rejected = spark.read.parquet(config.uri(cfg, 'prepared', 'rejected')).toPandas()
    assert dict(zip(rejected.transaction_id, rejected.reject_reason)) == {'bad-amount': 'bad_amount', 'no-label': 'missing_label'}
    assert prep['max_result_gap_us'] == 0


def test_split_is_chronological_by_day_and_keeps_timestamps_together(run):
    _, prep, _, pdf = run
    assert prep['outside_split_range'] == 0
    spans = pdf.groupby('split').ts_us.agg(['min', 'max'])
    assert spans.loc['train', 'max'] < spans.loc['validation', 'min'] <= spans.loc['validation', 'max'] < spans.loc['test', 'min']
    per_ts = pdf.groupby('ts_us').split.nunique()
    assert per_ts.max() == 1
    days = (pdf.ts_us // 86_400_000_000)
    assert pdf.groupby('split').size().sum() == len(pdf) and len(pdf) == sum(v['count'] for v in prep['splits'].values())


def test_hand_checked_causal_features(run):
    _, _, meta, pdf = run
    x1, x2, x3, x4 = (row(pdf, t) for t in ('x1', 'x2', 'x3', 'x4'))
    assert (x1.has_previous, x1.new_receiver, x1.new_device, x1.cold_start) == (0, 1, 1, 1)
    assert (x2.has_previous, x2.new_receiver, x2.new_device) == (1, 0, 0)
    counts = lambda r: unscale(meta, r.to_frame().T, 'log_src_request_count_120s').iloc[0]
    assert counts(x1) == pytest.approx(0.0)
    assert counts(x2) == pytest.approx(math.log1p(1))
    assert counts(x3) == pytest.approx(math.log1p(2))
    assert counts(x4) == pytest.approx(math.log1p(2))            # x3 shares the timestamp and is invisible
    assert x3.new_receiver == 1 and x4.new_receiver == 1 and x3.new_device == 1 and x4.new_device == 1
    hist = lambda r: unscale(meta, r.to_frame().T, 'log_src_history_count').iloc[0]
    assert hist(x3) == hist(x4) == pytest.approx(math.log1p(2))
    gap = lambda r: unscale(meta, r.to_frame().T, 'log_seconds_since_previous').iloc[0]
    assert gap(x2) == pytest.approx(math.log1p(30)) and gap(x3) == gap(x4) == pytest.approx(math.log1p(30))
    mean = lambda r, c: unscale(meta, r.to_frame().T, c).iloc[0]
    assert mean(x3, 'log_src_type_mean_count') == pytest.approx(math.log1p(2))     # x1, x2 completed
    assert mean(x3, 'log_src_type_completed_mean_amount') == pytest.approx(math.log1p(125_000))
    assert x3.type_mean_reference_reliable == 0                                      # fewer than 5 observations


def test_features_ignore_labels_and_future_events(spark, run, tmp_path):
    _, _, _, base = run
    _, _, _, other = run_all(spark, tmp_path, future=True, flip_labels=True)
    names = features.feature_names(run[0])
    shared = base.merge(other, on='transaction_id', suffixes=('_a', '_b'))
    assert len(shared) == len(base)
    assert (base.set_index('transaction_id').label != other.set_index('transaction_id').loc[base.transaction_id].label.to_numpy()).all()
    for c in names:
        np.testing.assert_allclose(shared[c + '_a'], shared[c + '_b'], atol=1e-9, err_msg=c)


def test_scaler_is_fit_on_train_only(run):
    _, prep, meta, pdf = run
    assert meta['fit_split'] == 'train' and meta['fit_count'] == prep['splits']['train']['count']
    train = pdf[pdf.split == 'train']
    for c in meta['scaled_columns']:
        assert abs(train[c].mean()) < 1e-6
        assert train[c].std(ddof=0) == pytest.approx(1.0, abs=1e-6) or train[c].std(ddof=0) == pytest.approx(0.0, abs=1e-9)
    assert not pdf[features.feature_names(run[0])].isna().any().any()


def test_models_score_in_unit_interval_and_evaluate_uses_validation_threshold(spark, run):
    cfg, _, meta, _ = run
    s1, _, _ = models_spark.run(spark, cfg, meta)
    s2, _, _ = models_sklearn.run(spark, cfg)
    scores = {**s1, **s2}
    assert set(scores) == {'mllib_logistic_regression', 'mllib_random_forest', 'sklearn_logistic_regression',
                           'sklearn_random_forest', 'isolation_forest'}
    for name, df in scores.items():
        assert df.score.between(0, 1).all(), name
        assert set(df.split) == {'validation', 'test'}
    df = scores['sklearn_random_forest']
    full = evaluate.evaluate_all(scores)
    val = df[df.split == 'validation']
    thr = evaluate.choose_threshold(val.label.to_numpy(), val.score.to_numpy())
    assert full['sklearn_random_forest']['test']['threshold'] == thr
    changed = df.copy()
    changed.loc[changed.split == 'test', 'score'] = 1 - changed.loc[changed.split == 'test', 'score']
    assert evaluate.evaluate_all({'sklearn_random_forest': changed})['sklearn_random_forest']['test']['threshold'] == thr


def test_choose_threshold_ties_pick_higher_threshold():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert evaluate.choose_threshold(y, s) == 0.8
    m = evaluate.metrics(y, s, 0.8)
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (2, 0, 0, 2) and m['f1'] == 1.0
