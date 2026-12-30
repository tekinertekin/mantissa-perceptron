# mantissa-perceptron

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

Perceptron classifier in Python, powered by the mantissa C engine. Rosenblatt
+ ADALINE rules, classic UCI datasets, benchmarks vs scikit-learn and
TensorFlow — Rosenblatt's rule trains faster than scikit-learn's on all five
datasets, and predicts about 4× faster.

**Rosenblatt's perceptron, with a C engine.**

A minimal binary classifier (`fit` / `predict` / `score`) whose compute runs
in [mantissa](https://github.com/tekinertekin/mantissa) — a fast, memory-lean
neural-network core in C. The Python layer is thin on purpose: an epoch of
either rule is one call into C, on zero-copy float32 buffers.

Two classic rules, both honest about what they are:

- `rule="perceptron"` — Rosenblatt (1958), mistake-driven; converges in
  finitely many mistakes on linearly separable data (Novikoff, 1962).
- `rule="delta"` — Widrow-Hoff LMS / ADALINE (1960). The one to use when the
  data is not separable.

Both rules are unpacked in plain language (with the papers) in
[New to perceptrons?](#new-to-perceptrons-the-four-ideas-in-this-package)

Minimal on purpose: binary only, dense float32, no multiclass, no sparse.
sklearn-like interface, not sklearn-compatible.

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with
small Python packages built on top. Each package sits under the one it depends
on — ⭐ marks where you are, and every other name links to its repo.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - ⭐ **mantissa-perceptron** — perceptron & ADALINE, the linear classics *(you are here)*
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit


## Install

```sh
pip install mantissa-perceptron
```

This pulls in the engine (`mantissa-core`) automatically.

From a checkout: clone this repo next to
[mantissa](https://github.com/tekinertekin/mantissa), then
`pip install ./mantissa` and `pip install -e ./mantissa-perceptron`.

## Quickstart

```python
from mantissa_perceptron import Perceptron, datasets

X, y = datasets.load("banknote")            # prints the curl command if missing
Xtr, Xte, ytr, yte = datasets.split(X, y)   # seeded, stratified, standardized
clf = Perceptron().fit(Xtr, ytr)
print(clf.score(Xte, yte))
```

## New to perceptrons? The four ideas in this package

**The single neuron.** A perceptron is one artificial neuron: it multiplies
each input feature by a learned weight, adds them up with a bias term, and
answers with the sign — `y = step(w·x + b)`. Geometrically the weights are a
learned direction in feature space and the bias slides the decision line
along it: everything on one side of the hyperplane `w·x + b = 0` is class 1,
everything on the other side is class 0. The unit dates to the
McCulloch & Pitts (1943) threshold neuron ("A Logical Calculus of the Ideas
Immanent in Nervous Activity", *Bulletin of Mathematical Biophysics* 5);
what Rosenblatt added was a way to *learn* the weights from examples
(Rosenblatt, 1958, "The Perceptron: A Probabilistic Model for Information
Storage and Organization in the Brain", *Psychological Review* 65(6)):

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-perceptron/main/assets/concepts/singleneuron.svg" width="320" alt="a single neuron: inputs x1..xd feeding one output o1">

**The mistake-driven rule** (`rule="perceptron"`). Rosenblatt's rule only
acts when the neuron is *wrong*: predict, and on a mistake nudge the weights
toward the missed sample — `w += lr·t·x` with targets `t ∈ {−1, +1}` (a
correct answer changes nothing). The surprise is that this converges: if any
hyperplane separates the two classes with margin γ, the rule finds one after
at most `(R/γ)²` mistakes — a finite bound that does not even depend on the
number of samples (Novikoff, 1962, "On Convergence Proofs on Perceptrons",
*Proc. Symposium on the Mathematical Theory of Automata*). That is why the
iris row in the accuracy table below converges in 3 epochs, exactly as the
theorem promises.

**The delta / LMS rule** (`rule="delta"`). ADALINE's alternative (Widrow &
Hoff, 1960, "Adaptive Switching Circuits", *IRE WESCON Convention Record*)
updates on *every* sample, not just mistakes: it runs gradient descent on
the squared error of the **linear** output `w·x + b` before the step is
applied — `w += 2·lr·(t − w·x − b)·x`, the 2 being the derivative of the
square. Because the objective is a smooth bowl
rather than a count of mistakes, it settles to the least-squares boundary
even when no perfect separator exists — the case where the mistake-driven
rule oscillates forever. That is the rule to reach for on non-separable
data, and it is why delta wins on pima below.

**The famous limit.** A single neuron can only draw one line, so it cannot
represent XOR — no line puts (0,0) and (1,1) on one side and (0,1) and (1,0)
on the other. Minsky & Papert made the limits precise in *Perceptrons* (MIT
Press, 1969), and the fix is a hidden layer between input and output —
[mantissa](https://github.com/tekinertekin/mantissa) (the engine under this
package) trains XOR with exactly that, and
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) keeps stacking
from there:

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-perceptron/main/assets/concepts/mlp.svg" width="320" alt="a multilayer perceptron: input layer, one hidden layer, output layer">

<sub>Concept diagrams by Zhang, Lipton, Li & Smola, [*Dive into Deep
Learning*](https://d2l.ai), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) —
redistributed here with attribution, unmodified. The same source and license
as the concept diagrams in the sister repo
[mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn).</sub>

## Datasets

Five small classics (UCI + the standard Pima mirror). **Nothing downloads
implicitly** — `data/` is gitignored and library code never touches the
network. Fetch explicitly:

```sh
python -m mantissa_perceptron fetch all     # or a single name
python -m mantissa_perceptron list
```

| name | n | d | task |
|------|---|---|------|
| iris | 100 | 4 | setosa vs versicolor (linearly separable) |
| banknote | 1372 | 4 | genuine vs forged banknotes |
| breast_cancer | 569 | 30 | WDBC malignant vs benign |
| sonar | 208 | 60 | mine vs rock |
| pima | 768 | 8 | diabetes onset |

One real held-out test sample from each, with the trained model's answer
under it (`rule="perceptron"`, the fixed protocol: 75/25 stratified split
seed 42, standardized features, 100 epochs, seed 0; feature values shown
raw, pre-standardization, so they stay human-readable). Correctly-classified
examples — the *measured* accuracy per dataset and rule is in
[Accuracy](#accuracy):

| iris | banknote | breast_cancer | sonar | pima |
|:----:|:--------:|:-------------:|:-----:|:----:|
| petal 1.7 cm, sepal 5.4 cm | wavelet var 3.62, skew 8.67 | mean radius 18.25, mean area 1040 | 60 sonar bands, peak 1.00@28 | glucose 85, BMI 26.6, age 31 |
| → setosa ✓ | → genuine ✓ | → malignant ✓ | → rock ✓ | → no diabetes ✓ |

## Results

### Accuracy

<!-- BEGIN:ACCURACY (owned by Dev A — bench/accuracy.py output; do not edit outside these markers) -->
Test accuracy on the held-out 25% (stratified split, seed 42, features
standardized on train statistics only), 100 epochs. The `perceptron` rule has no
learning rate to choose; the `delta` (ADALINE) rule's `lr` is tuned per dataset
on the **train set only**, from 0.0001 to 0.03. Numbers as measured by
`python -m bench.accuracy`.

| dataset | n | d | rule | lr | train acc | test acc | epochs run | converged |
|---|---|---|---|---|---|---|---|---|
| iris | 100 | 4 | perceptron | — | 1.000 | 1.000 | 3 | yes |
| iris | 100 | 4 | delta | 0.0001 | 1.000 | 1.000 | 1 | yes |
| banknote | 1372 | 4 | perceptron | — | 0.991 | 0.980 | 100 | no |
| banknote | 1372 | 4 | delta | 0.0001 | 0.980 | 0.968 | 100 | no |
| breast_cancer | 569 | 30 | perceptron | — | 0.995 | 0.944 | 100 | no |
| breast_cancer | 569 | 30 | delta | 0.0003 | 0.972 | 0.958 | 100 | no |
| sonar | 208 | 60 | perceptron | — | 0.936 | 0.788 | 100 | no |
| sonar | 208 | 60 | delta | 0.0003 | 0.917 | 0.750 | 100 | no |
| pima | 768 | 8 | perceptron | — | 0.625 | 0.599 | 100 | no |
| pima | 768 | 8 | delta | 0.001 | 0.780 | 0.771 | 100 | no |

iris is linearly separable, so the perceptron converges to a perfect
boundary (Novikoff). banknote and breast_cancer are nearly separable. sonar
(60 features, 208 samples) overfits — high train, weak test.

On pima the mistake-driven rule never settles, and its row is one snapshot of
that: stopped anywhere between epoch 85 and 115, its test accuracy is between
0.60 and 0.78. Always answering "no diabetes" gives 0.65. The delta rule
settles, at 0.77.
<!-- END:ACCURACY -->

### Speed and memory vs famous implementations

<!-- BEGIN:BENCH (owned by Dev B — bench/speed.py + bench/plots.py; do not edit outside these markers) -->
On the largest dataset (**banknote**, 1372×4, 100-epoch cap, medians of 15 runs):

| contender | fit (ms) ↓ | predict (ms) ↓ | peak RSS (MB) ↓ |
|-----------|-----------:|---------------:|----------------:|
| ours (perceptron) | 1.22 | 0.013 | 28.9 |
| ours (delta) | 2.74 | 0.013 | 29.0 |
| scikit-learn | 1.47 | 0.053 | 97.5 |
| numpy (hand-rolled) | 52.21 | 0.006 | 29.0 |
| pure Python | 39.49 | 0.090 | 29.0 |
| TensorFlow | 964.69 | 0.052 | 469.5 |

*torch omitted — not importable in this environment; the harness includes it
automatically when it is.*

Fit time in ms on all five:

| dataset | ours (perceptron) | ours (delta) | scikit-learn |
|---|---:|---:|---:|
| iris | 0.04 | 0.04 | 0.40 |
| banknote | 1.22 | 2.74 | 1.47 |
| breast_cancer | 0.91 | 2.12 | 1.16 |
| sonar | 0.72 | 1.36 | 0.98 |
| pima | 1.18 | 1.94 | 1.58 |

How far to trust this: `ours_perceptron` runs twice in every round, under two
names. Identical code came out within 2% on fit (13% on iris, whose fits take
0.04 ms) and within 7% on predict. Smaller differences than that mean nothing.

- **The mistake-driven rule trains 1.2–1.4× faster than scikit-learn's** on the
  four sets that use the full 100 epochs. On iris it is 9×, mostly because we
  stop at zero mistakes and scikit-learn with `tol=None` does not.
- **The delta rule is slower than scikit-learn's perceptron**, except on iris. It
  writes the weights on every sample, the other rule only on mistakes, and it
  makes one more pass per epoch to count them.
- **Predict is about 4× faster than scikit-learn** and about half as fast as
  `X @ w + b` in numpy: at this size, calling into C costs more than the work.
- **Memory is what an import costs.** We, numpy and pure Python are all at 29 MB,
  the interpreter with numpy loaded; scikit-learn's import brings 97 and
  TensorFlow's 470. The data is far too small to show anything else.
- **TensorFlow**: the whole epoch is one `@tf.function` graph (tracing excluded,
  like imports). Sequential per-sample updates are not its shape — every step
  dispatches kernels.

The first version of this package needed 535 ms for the Rosenblatt fit and 661
for delta, because every sample crossed from Python to C. How that went down is
in [`docs/LEARNINGS.md`](docs/LEARNINGS.md).

![test accuracy per dataset: ours vs scikit-learn](https://raw.githubusercontent.com/tekinertekin/mantissa-perceptron/main/assets/accuracy.png)
![median fit time per dataset per contender, log scale](https://raw.githubusercontent.com/tekinertekin/mantissa-perceptron/main/assets/fit_time.png)
![peak RSS per contender, import plus fit](https://raw.githubusercontent.com/tekinertekin/mantissa-perceptron/main/assets/peak_rss.png)

**Fairness caveats.**
- scikit-learn's `Perceptron` is Cython SGD doing strictly more bookkeeping per
  epoch than the naive rule.
- We set `tol=None` on scikit-learn to disable its early stopping and equalize
  the 100-epoch budget; our early stop fires only at zero training mistakes.
- `numpy`/`pure Python` implement the same mistake-driven rule in-process and
  are the honest baseline for what the old per-sample FFI loop was costing.
- TensorFlow runs the identical rule and epoch/shuffle protocol; only graph
  tracing (a one-time compile) is excluded from fit timing. Eager TF was
  ~100× slower still and would have benchmarked the interpreter, not TF.

**Environment.** Apple M4 · Python 3.9.6 · numpy 2.0.2 · scikit-learn 1.6.1 ·
TensorFlow 2.20.0 · mantissa 0.2.12 · 2026-12-28. Raw samples and versions in
`bench/results/speed.json` (regenerable, gitignored).
<!-- END:BENCH -->

### Methodology

Fixed protocol: stratified 75/25 split (seed 42), features standardized on
train statistics only, epochs capped identically for every contender.
Timings are medians over repeats in random order on one machine (library
versions and CPU recorded in `bench/results/speed.json`); peak RSS is
measured per contender in a fresh subprocess, import cost included, because
that is what a user pays. *Measure, don't assume.*

## License

MIT — © Tekin Ertekin. Engine:
[mantissa](https://github.com/tekinertekin/mantissa), same author, MIT.
