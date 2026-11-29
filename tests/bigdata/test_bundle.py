import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from bigdata import bundle


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 6)).astype(np.float32)
    y = ((x[:, 0] + 0.5 * x[:, 1] ** 2 + rng.normal(scale=0.5, size=600)) > 1.0).astype(int)
    return x, y


@pytest.mark.parametrize('kind, make, export', [
    ('random_forest', lambda: RandomForestClassifier(n_estimators=8, max_depth=5, class_weight='balanced_subsample', random_state=1), bundle.export_random_forest),
    ('hist_gradient_boosting', lambda: HistGradientBoostingClassifier(max_iter=15, max_leaf_nodes=7, class_weight='balanced', early_stopping=False, random_state=1), bundle.export_hgb),
    ('logistic_regression', lambda: LogisticRegression(class_weight='balanced', max_iter=300), bundle.export_logistic)])
def test_numpy_evaluator_matches_scikit_learn(data, kind, make, export):
    x, y = data
    model = make().fit(x, y)
    arrays = export(model)
    expected = model.predict_proba(x)[:, 1]
    got = np.array([bundle.predict_numpy(kind, arrays, row) for row in x])
    np.testing.assert_allclose(got, expected, atol=1e-6 if kind == 'logistic_regression' else 1e-9)   # float32 coefficients in scikit-learn


def test_only_scikit_learn_models_are_exportable():
    assert set(bundle.KIND) == {'sklearn_logistic_regression', 'sklearn_random_forest', 'sklearn_hist_gradient_boosting'}
