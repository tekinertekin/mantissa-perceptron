# Changelog

Release notes for **mantissa-perceptron**, newest first. The measurements behind
them are in [docs/LEARNINGS.md](docs/LEARNINGS.md).

---

## v0.2.0 (December 29, 2026)

- Prediction is float32, like training. It used to round samples and weights to
  bfloat16.
- A diverging delta rule raises and suggests a learning rate; it used to end as
  `converged_ = True` with nan weights. nan in the data is refused.
- `rule="perceptron"` ignores `lr`, as the documentation always said it could.
- Benchmark: random order, an A/A control, a wider learning rate grid.
- Needs mantissa-core 0.2.12.

## v0.1.0

First release.
