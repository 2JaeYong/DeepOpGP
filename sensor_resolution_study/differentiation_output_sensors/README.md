# Differentiation Output-Sensor Resolution Study

This isolated study varies only the number of Data GP output sensors: 12, 24, 48, and 96.
It preserves the finalized differentiation setup: 10 input sensors, 50 training functions,
100 test functions, normalized differentiation, output noise standard deviation 0.05, the
WNO Data GP, and per-sample RBF Function GP fitting. The common high-resolution evaluation
grid has 473 points. It contains every point of the legacy 60-point grid, so the 12-sensor
condition preserves the final experiment's output-sensor locations exactly.

Run the seed-0 pilot on physical GPU 1 with:

```bash
CUDA_VISIBLE_DEVICES=1 GPU=0 conda run --no-capture-output -n operator_gp bash run_seed0.sh
```

The evaluation uses latent Data GP posterior covariance, not likelihood observation noise.
Before covariance propagation it rescales the normalized covariance as `D Sigma D`, where
`D` is the diagonal output-normalization scale. `covariance_check.json` records the maximum
difference between the rescaled covariance diagonal and the corresponding rescaled Data GP
posterior variance.

Outputs are kept entirely under this directory: generated data, checkpoints, raw per-sample
metrics, serialized evaluation outputs, summary CSV/LaTex tables, and figures.
