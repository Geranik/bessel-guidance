# Reproducing the illustrations

For the fixed-class paths, the curves of drift per unit of clock time and the original detector comparisons, see [the appendix figures](appendix/README.md).

For the 25 paths in the talk, the clock itself and the direct restart experiment, see [the original panels and their inputs](talk/README.md).

Run [paper_figures.ipynb](../../notebooks/paper_figures.ipynb). Sections 1–4 have the original PNGs here, taken directly from the final saved outputs of the supplied plotting notebook. The portable edition uses standard Matplotlib styling and saves new images under `runs/`. Section 5 generated the additional comparison below.

| Plot | Inputs and interpretation |
| --- | --- |
| [Two clocks and drift](fig_paths_drift.png) | `bessel_look.npz` from [400 paths per setting](../../src/gaussian/bessel_look.py). The first two panels track the same 14 paths. |
| [Minimum and dip forecasts](fig_minlaw_steps.png) | Full-path minima with final confidence above 0.99 on the left. The right uses [grid refinement](../../results/mnist_run2/results_exp1b_steps.json), with bootstrap intervals over paths. |
| [Reliability](fig_reliability.png) | `P1_calibration` from [mixture](../../results/gaussian/results.json), [MNIST](../../results/mnist_run2/results_trained.json) and [Fashion-MNIST](../../results/fashion_mnist/results_trained.json). |
| [Digits](fig_data.png) | The first training image of each digit and a sample from the fitted mixture. |
| [Drift by confidence](fig_drift_bins.png) | Replots the original classifier estimates printed to two decimal places in section 11 of both training notebooks. |
