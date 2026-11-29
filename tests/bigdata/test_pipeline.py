import math

import numpy as np
import pytest

from bigdata import config, evaluate, features, models_sklearn, models_spark, parity
from tests.bigdata.helpers import run_all


def unscale(meta, r, col):
    s = meta['scaler'].get(col)
    return r[col] * s['std'] + s['mean'] if s else r[col]


def row(pdf, src):
    return pdf[pdf.src_acc == src].iloc[0]


def test_cleaning_rejects_bad_rows_and_ids_follow_file_order(spark, run):
    cfg, prep, _, pdf, rows = run
    assert prep['rows_in'] == len(rows)
    assert prep['rejected'] == {'bad_amount': 1, 'bad_type': 1, 'bad_step': 1}
    assert prep['zero_amount_rows'] == 1 and 'Z1' in set(pdf.src_acc)
    assert not {'B1', 'B2', 'B3'} & set(pdf.src_acc)
    rejected = spark.read.parquet(config.uri(cfg, 'prepared', 'rejected')).toPandas()
    assert dict(zip(rejected.src_acc, rejected.reject_reason)) == {'B1': 'bad_amount', 'B2': 'bad_type', 'B3': 'bad_step'}
    position = {r[3]: i for i, r in enumerate(rows)}
    assert pdf.transaction_id.is_unique
    assert all(int(r.transaction_id) == position[r.src_acc] for r in pdf.itertuples())


def test_split_is_70_15_15_by_step_and_keeps_steps_together(run):
    _, prep, _, pdf, _ = run
    assert prep['boundaries'] == {'train': [1, 70], 'validation': [71, 85], 'test': [86, 100]}
    assert prep['outside_split_range'] == 0
    spans = pdf.groupby('split').step.agg(['min', 'max'])
    assert spans.loc['train', 'max'] < spans.loc['validation', 'min'] <= spans.loc['validation', 'max'] < spans.loc['test', 'min']
    assert pdf.groupby('step').split.nunique().max() == 1
    assert len(pdf) == sum(v['count'] for v in prep['splits'].values())


def test_hand_checked_causal_features(run):
    _, _, meta, pdf, _ = run
    h = {k: row(pdf, k) for k in ('H1', 'H2', 'H3', 'H4', 'H5', 'HM')}
    u = lambda k, c: unscale(meta, h[k], c)
    assert (u('H1', 'has_dst_history'), u('H1', 'log_dst_history_count'), u('H1', 'log_steps_since_dst_previous')) == (0, 0, 0)
    for k in ('H2', 'H3'):                                                      # same step: both see only the step-10 row
        assert u(k, 'log_dst_history_count') == pytest.approx(math.log1p(1))
        assert u(k, 'log_dst_count_1h') == pytest.approx(0.0)
        assert u(k, 'log_dst_count_24h') == pytest.approx(math.log1p(1))
        assert u(k, 'log_steps_since_dst_previous') == pytest.approx(math.log1p(10))
        assert u(k, 'log_dst_prior_amount_sum') == pytest.approx(math.log1p(100))
    assert u('H4', 'log_dst_history_count') == pytest.approx(math.log1p(3))     # H1, H2, H3
    assert u('H4', 'log_dst_count_24h') == pytest.approx(math.log1p(3))
    assert u('H4', 'log_dst_prior_amount_sum') == pytest.approx(math.log1p(600))
    assert u('H4', 'log_dst_prior_mean_amount') == pytest.approx(math.log1p(200))
    assert u('H4', 'dst_mean_reference_reliable') == 0 and u('H4', 'log_amount_to_dst_mean') == 0   # fewer than 5 observations
    assert u('H5', 'dst_mean_reference_reliable') == 1
    assert u('H5', 'log_amount_to_dst_mean') == pytest.approx(math.log1p(10))
    assert (h['HM'].dest_is_merchant, h['H1'].dest_is_merchant) == (1, 0)


def test_balance_features_use_only_pre_transaction_values(run):
    _, _, meta, pdf, _ = run
    u = lambda k, c: unscale(meta, row(pdf, k), c)
    assert row(pdf, 'H2').drains_account == 1 and u('H2', 'log_amount_to_orig_balance') == pytest.approx(math.log1p(1))
    assert row(pdf, 'H3').drains_account == 0 and u('H3', 'log_amount_to_orig_balance') == pytest.approx(math.log1p(0.3))
    assert row(pdf, 'H4').orig_balance_zero == 1 and row(pdf, 'H4').drains_account == 0
    assert u('H1', 'log_old_balance_dest') == pytest.approx(math.log1p(50)) and row(pdf, 'H1').dest_balance_zero == 0
    assert not any('new_balance' in c for c in pdf.columns)


def test_no_balance_config_drops_balance_features(run):
    cfg = dict(run[0], features={**run[0]['features'], 'use_balances': False})
    names = features.feature_names(cfg)
    assert not any('balance' in n or n == 'drains_account' for n in names)
    assert len(names) == len(features.feature_names(run[0])) - 6


def test_features_ignore_labels_and_future_rows(spark, run, tmp_path):
    _, _, _, base, _ = run
    _, _, _, other, _ = run_all(spark, tmp_path, future=True, flip_labels=True)
    names = features.feature_names(run[0])
    shared = base.merge(other, on='transaction_id', suffixes=('_a', '_b'))
    assert len(shared) == len(base)
    assert (shared.label_a != shared.label_b).all()
    for c in names:
        np.testing.assert_allclose(shared[c + '_a'], shared[c + '_b'], atol=1e-9, err_msg=c)


def test_scaler_is_fit_on_train_only(run):
    _, prep, meta, pdf, _ = run
    assert meta['fit_split'] == 'train' and meta['fit_count'] == prep['splits']['train']['count']
    train = pdf[pdf.split == 'train']
    for c in meta['scaled_columns']:
        assert abs(train[c].mean()) < 1e-6
        assert train[c].std(ddof=0) == pytest.approx(1.0, abs=1e-6) or train[c].std(ddof=0) == pytest.approx(0.0, abs=1e-9)
    assert not pdf[features.feature_names(run[0])].isna().any().any()


def test_parity_with_brute_force_reference(spark, run):
    cfg, _, meta, _, _ = run
    report = parity.run(spark, cfg, meta, sample=300)
    assert report['status'] == 'ok', report['mismatched']
    assert report['sample'] == 300


def test_models_score_in_unit_interval_and_evaluate_uses_validation_threshold(spark, run):
    cfg, _, meta, _, _ = run
    s1, _, _ = models_spark.run(spark, cfg, meta)
    s2, _, _ = models_sklearn.run(spark, cfg)
    scores = {**s1, **s2}
    assert set(scores) == {'mllib_logistic_regression', 'mllib_random_forest', 'sklearn_logistic_regression',
                           'sklearn_random_forest', 'isolation_forest', 'mllib_gbt',
                           'sklearn_hist_gradient_boosting'}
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
