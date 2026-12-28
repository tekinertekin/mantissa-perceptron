"""Smoke tests for the Perceptron. Skipped entirely if the mantissa engine
is not available (pip install or sibling ../mantissa checkout with a built
dist/libmantissa.*)."""
import numpy as np
import pytest

from mantissa_perceptron import Perceptron

try:
    from mantissa_perceptron import engine
    engine()
except (ImportError, OSError) as e:          # not installed or not built
    pytest.skip(f"mantissa engine unavailable: {e}", allow_module_level=True)


def separable_blobs(n=200, d=5, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    w = rng.standard_normal(d).astype(np.float32)
    y = (X @ w + 0.5 > 0).astype(np.int64)
    X += 0.3 * np.sign(X @ w + 0.5)[:, None] * w / np.linalg.norm(w)  # widen margin
    return X, y


@pytest.mark.parametrize("rule", ["perceptron", "delta"])
def test_converges_on_separable_data(rule):
    X, y = separable_blobs()
    clf = Perceptron(rule=rule, epochs=200).fit(X, y)
    assert clf.score(X, y) == 1.0
    if rule == "perceptron":
        assert clf.converged_                     # Novikoff guarantee


def test_perceptron_rule_is_lr_invariant():
    X, y = separable_blobs()
    p1 = Perceptron(rule="perceptron", lr=0.01, shuffle=False).fit(X, y)
    p2 = Perceptron(rule="perceptron", lr=10.0, shuffle=False).fit(X, y)
    assert np.array_equal(p1.w_, p2.w_)


def test_predict_shapes_and_labels():
    X, y = separable_blobs()
    y_lab = np.where(y == 1, 7, -3)              # arbitrary label values survive
    clf = Perceptron().fit(X, y_lab)
    pred = clf.predict(X[:10])
    assert pred.shape == (10,)
    assert set(np.unique(pred)) <= {-3, 7}
    assert clf.decision_function(X).shape == (len(X),)


def test_rejects_bad_input():
    X, y = separable_blobs()
    with pytest.raises(ValueError):
        Perceptron(rule="nonsense")
    with pytest.raises(ValueError):
        Perceptron().fit(X, np.zeros(len(X)))    # one class
    with pytest.raises(ValueError):
        Perceptron().fit(X, y).predict(X[:, :2])  # wrong feature count


def test_prediction_is_as_precise_as_training():
    """Separated with a margin that bfloat16, which reads 2.003 as 2, loses."""
    X, y = [[1.0], [3.0], [2.003]], [0, 1, 1]
    clf = Perceptron(shuffle=False).fit(X, y)
    assert clf.converged_
    assert clf.score(X, y) == 1.0


def test_decision_function_against_numpy(monkeypatch):
    import mantissa_perceptron.perceptron as p
    monkeypatch.setattr(p, "_BLOCK", 64)                 # several blocks
    X, y = separable_blobs()
    clf = Perceptron(rule="delta", lr=0.001).fit(X, y)
    want = X.astype(np.float64) @ clf.w_.astype(np.float64) + clf.b_[0]
    assert np.allclose(clf.decision_function(X), want, atol=1e-5)
    assert np.allclose(clf.decision_function(X.astype(np.float64)), want, atol=1e-5)


def test_delta_approaches_least_squares():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 3)).astype(np.float32)
    y = (X @ [1.0, -2.0, 0.5] + rng.standard_normal(400) > 0).astype(int)
    clf = Perceptron(rule="delta", lr=1e-4, epochs=300).fit(X, y)
    A = np.c_[X, np.ones(400)]
    best = np.linalg.lstsq(A, 2.0 * y - 1.0, rcond=None)[0]
    assert np.allclose(np.r_[clf.w_, clf.b_], best, atol=0.01)


def test_divergence_is_an_error():
    with pytest.raises(ValueError, match="diverged.*below 1e-06"):
        Perceptron(rule="delta").fit([[1000.0], [-1000.0]], [1, 0])


def test_nan_is_refused():
    X, y = separable_blobs()
    clf = Perceptron().fit(X, y)
    X[3, 1] = np.nan
    with pytest.raises(ValueError, match="nan"):
        clf.predict(X)
    for rule in ("perceptron", "delta"):
        with pytest.raises(ValueError, match="nan"):
            Perceptron(rule=rule).fit(X, y)


def test_bad_parameters():
    for kw in (dict(epochs=0), dict(lr=0.0), dict(lr=float("nan"))):
        with pytest.raises(ValueError):
            Perceptron(**kw)
    with pytest.raises(RuntimeError, match="fit"):
        Perceptron().predict([[1.0]])
