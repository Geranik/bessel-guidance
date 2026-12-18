# Figures

The [paper figures](paper/) combine the two training runs with results from a Gaussian mixture fitted to MNIST. The [figure notebook](../notebooks/paper_figures.ipynb) generates five plots. The [original talk figures](paper/talk/) include the clock by step, the minimum curves and the forecast and restart comparison.

Browse [MNIST run 1](mnist_run1/), [MNIST run 2](mnist_run2/) or [Fashion-MNIST](fashion_mnist/). These PNG files come from the original experiment folders. The inline Colab renderings can differ in resolution.

| PNG files | Source |
| --- | --- |
| `trained_trajectories`, `trained_drift`, `trained_minlaw` | Section 8 of each notebook |
| `grid_w1`, `grid_w2`, `grid_w4` | Section 9 of each notebook |
| `bessel_signature_trained` | MNIST section 11, confidence bins for the original and fine-tuned classifiers |
| `bessel_signature_calibrated` | MNIST section 12 and Fashion-MNIST section 11, original and calibrated classifiers |
| `push_split` | MNIST section 13 and Fashion-MNIST section 12, [guidance decomposition](../src/cell_push_split_D.py) |
| `honest_grid`, `honest_tradeoff` | MNIST section 14, [clean-digit evaluation](../src/cell_honest_E_v1.py) |
| `ece_by_time` | MNIST section 15, [calibration diagnostics](../src/cell_diagnostics_F.py) |
| `cost_vs_evidence` | MNIST section 16, [compute comparison](../src/cell_cost_G.py) |
| `exp1_transfer` | MNIST section 17, [dip forecasts](../src/cell_exp1_transfer.py) |
| `exp2_detect` | MNIST section 18, [perturbation tests](../src/cell_exp2_detect.py) |
| `exp1b_error_vs_step`, `exp1b_local_kappa` | MNIST section 19, [grid refinement](../src/cell_exp1b_steps.py) |

Use [MNIST](../notebooks/MNIST.ipynb) or [Fashion-MNIST](../notebooks/Fashion_MNIST.ipynb) to locate the indicated sections. For the first MNIST run, select the smaller model before running sections 1–9.
