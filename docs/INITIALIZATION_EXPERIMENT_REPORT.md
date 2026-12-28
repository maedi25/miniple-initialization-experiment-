# Residual-output initialization experiment

## Change

This experiment changes only the initialization of the two residual output
projections in every transformer block:

- `block.attn.out_proj.weight`
- `block.mlp.fc2.weight`

The original model initialized both projections to zero. The new
`residual_init_scale` setting preserves that behavior at scale `0`.

For a positive scale, both projections use a zero-mean Gaussian distribution:

```text
std = scale * 0.02 / sqrt(2 * n_layers)
```

The default scale is `0`, so ordinary training keeps the original zero
initialization. A positive scale is selected only for the candidate arm.

## Code changes

- [`model.py`](../model.py) adds `residual_init_scale` to the model
  configuration and applies it to the two targeted projections.
- [`train.py`](../train.py) adds `--residual-init-scale`, validates that the
  value is finite and nonnegative, and passes it into a fresh model
  configuration.
- [`scripts/train.sh`](../scripts/train.sh) forwards
  `RESIDUAL_INIT_SCALE` to `train.py`.
- [`tests/test_residual_projection_initialization.py`](../tests/test_residual_projection_initialization.py)
  checks the zero and positive-scale initialization behavior.

The change does not include  model dimensions, the forward graph, parameter
count, optimizer, data, schedule, or validation protocol.

## Controlled experiment

Keep all settings fixed except `RESIDUAL_INIT_SCALE`:

- random initialization with seed 1337
- the same prepared training data and canonical hashes
- the same tokenizer and frozen validation data
- the same batch geometry and training schedule
- the same optimizer and learning-rate schedule
- full-vocabulary next-token validation CE as the primary metric

The control uses the original zero initialization:

```bash
RESIDUAL_INIT_SCALE=0 OUT_DIR=runs/init_zero bash scripts/train.sh
```

The candidate uses the depth-scaled Gaussian initialization:

```bash
RESIDUAL_INIT_SCALE=1 OUT_DIR=runs/init_gaussian bash scripts/train.sh
```

  when runnnig use a fresh output directory for each of those . Do not use `--resume` to switch initialization because the option applies only to fresh runs.

## Verification

Run the following  CPU test:

```bash
python -m unittest tests.test_residual_projection_initialization -v
```

The test verifies that scale `0` produces exact zeros, positive scales use the
expected depth-scaled standard deviation, and invalid scales are rejected.

## Status

This report documents the implementation and experiment design. It does not
claim a completed full-budget result. A full run must report the exact token
budget, frozen validation CE, benchmarks, and any hardware or numerical
differences.
