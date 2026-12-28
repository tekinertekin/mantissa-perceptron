"""Binary perceptron on the mantissa C engine.

Two classic training rules, selected by ``rule=``:

- ``"perceptron"`` — Rosenblatt's mistake-driven rule (Rosenblatt, 1958):
  update only on a misclassified sample, ``w += lr * t * x`` with targets
  t in {-1, +1}. Converges in finitely many mistakes on linearly separable
  data (Novikoff, 1962) and is invariant to ``lr`` when weights start at
  zero.
- ``"delta"`` — the Widrow-Hoff least-mean-squares rule (Widrow & Hoff,
  1960), a.k.a. ADALINE: SGD on the squared error of the *linear* output.
  Better behaved on non-separable data, where the pure perceptron rule
  oscillates forever.

Either way an epoch is one call into mantissa. Training and prediction are
float32 throughout.

mantissa's backward pass defines the STEP/SIGN derivative as 0 (see
mantissa ``include/activations.h``), so a step activation cannot be trained
through ``train_step`` — which is exactly why the perceptron rule is
implemented as the mistake-driven update rather than pretend-gradients.

Deliberately minimal: binary classification only, dense float32 inputs,
no sample weights, no sparse matrices, no multiclass one-vs-rest.
Interface follows scikit-learn conventions (fit / predict / score,
trailing-underscore fitted attributes) without claiming compatibility.
"""
from __future__ import annotations

import math

import numpy as np

from ._engine import engine, load_mantissa

__all__ = ["Perceptron"]

_BLOCK = 1 << 16        # rows converted to float32 at a time when predicting


class Perceptron:
    """Single-neuron binary classifier: predict class 1 iff w·x + b > 0.

    Parameters
    ----------
    lr : float
        Learning rate of ``rule="delta"``. Keep it below 1 / (|x|^2 + 1) for
        the longest sample x, or steps may overshoot; that bound shrinks with
        the number of features. ``rule="perceptron"`` ignores it: starting
        from zero, it would scale ``w_`` and ``b_`` and leave the boundary
        where it is, so training runs at 1.
    epochs : int
        Maximum passes over the data. Training stops early at the end of
        any epoch with zero misclassified training samples.
    rule : {"perceptron", "delta"}
        Training rule (see module docstring).
    shuffle : bool
        Reshuffle sample order each epoch (seeded, reproducible).
    seed : int
        Seed for the shuffle RNG.

    Fitted attributes
    -----------------
    w_ : float32 ndarray, shape (n_features,)
    b_ : float32 ndarray, shape (1,)
    classes_ : ndarray, shape (2,) — sorted original labels; classes_[1]
        is the positive class.
    errors_ : list of int — misclassified training samples per epoch.
        Rosenblatt counts in-epoch as samples are visited (it updates only
        on mistakes, so a zero certifies separation); delta counts with a
        post-epoch pass over the final weights (LMS updates on every
        sample, so only the post-epoch count certifies convergence).
    n_epochs_ : int — epochs actually run.
    converged_ : bool — last epoch had zero training mistakes.
    """

    def __init__(self, lr: float = 0.01, epochs: int = 100,
                 rule: str = "perceptron", shuffle: bool = True, seed: int = 0):
        if rule not in ("perceptron", "delta"):
            raise ValueError(f"rule must be 'perceptron' or 'delta', got {rule!r}")
        self.lr = float(lr)
        self.epochs = int(epochs)
        if not (math.isfinite(self.lr) and self.lr > 0.0):
            raise ValueError(f"lr must be positive and finite, got {lr}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {epochs}")
        self.rule = rule
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

    # -- training -----------------------------------------------------------

    def fit(self, X, y):
        X = np.ascontiguousarray(self._check_X(X), dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("X contains nan or infinity")
        y = np.asarray(y).ravel()
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(f"binary classifier: need exactly 2 classes, got {len(self.classes_)}")
        t = np.where(y == self.classes_[1], 1.0, -1.0).astype(np.float32)

        n, d = X.shape
        self.w_ = np.zeros(d, dtype=np.float32)
        self.b_ = np.zeros(1, dtype=np.float32)
        self.errors_ = []
        identity = load_mantissa().IDENTITY
        rng = np.random.default_rng(self.seed)
        # Binds the buffers once; w_ and b_ are updated in place from C.
        trainer = engine().trainer(self.w_, X, t, n, 1, d, bias=self.b_)
        z = np.empty(n, dtype=np.float32)

        for _ in range(self.epochs):
            # Measured faster than drawing all epochs' orders at once or
            # shuffling an int32 array in place (docs/LEARNINGS.md, L9).
            order = rng.permutation(n).astype(np.int32) if self.shuffle else None
            if self.rule == "perceptron":
                mistakes = trainer.perceptron_epoch(1.0, order=order)
            else:
                loss = trainer.train_epoch(identity, self.lr, order=order)
                if not math.isfinite(loss):
                    self._raise_diverged(X)
                # Counted after the epoch: this rule moves the weights on every
                # sample, so only the final ones can be said to separate the
                # data. (The other rule moves them on mistakes only; there, an
                # epoch without one is proof.)
                trainer.margins(z)
                mistakes = int(np.count_nonzero((z + self.b_[0]) * t <= 0.0))
            self.errors_.append(mistakes)
            if mistakes == 0:
                break
        if not np.isfinite(self.w_).all():       # overflowed in the last epoch
            self._raise_diverged(X)
        self.n_epochs_ = len(self.errors_)
        self.converged_ = self.errors_[-1] == 0
        return self

    # -- inference ----------------------------------------------------------

    def decision_function(self, X):
        """Signed margins w·x + b, shape (n_samples,).

        One threaded C call: with the samples as the weight matrix and w as
        the input, the engine's row-parallel matrix-vector product computes
        them all at once.
        """
        if not hasattr(self, "w_"):
            raise RuntimeError("model has no weights — call fit() first")
        X = self._check_X(X, n_features=self.w_.shape[0])
        n, d = X.shape
        z = np.empty(n, dtype=np.float32)
        tk, identity = engine(), load_mantissa().IDENTITY
        for s in range(0, n, _BLOCK):
            rows = np.ascontiguousarray(X[s:s + _BLOCK], dtype=np.float32)
            tk.linear_forward_batch(rows, self.w_, None, None, z[s:s + _BLOCK],
                                    1, len(rows), d, identity)
        z += self.b_[0]
        if not np.isfinite(z).all():
            raise ValueError("X contains nan or infinity")
        return z

    def predict(self, X):
        return np.where(self.decision_function(X) > 0.0,
                        self.classes_[1], self.classes_[0])

    def score(self, X, y) -> float:
        """Mean accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))

    # -- internals ----------------------------------------------------------

    def _raise_diverged(self, X):
        bound = 1.0 / (float(np.einsum("ij,ij->i", X, X).max()) + 1.0)
        raise ValueError(f"training diverged: lr={self.lr:g} is too large for "
                         f"these features. Standardize them, or use an lr below "
                         f"{bound:.1g}")

    @staticmethod
    def _check_X(X, n_features=None):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got ndim={X.ndim}")
        if n_features is not None and X.shape[1] != n_features:
            raise ValueError(f"X has {X.shape[1]} features, model was fit with {n_features}")
        return X
