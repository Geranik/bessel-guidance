# Experiment code

Start with the [MNIST notebook](../notebooks/MNIST.ipynb) or [Fashion-MNIST notebook](../notebooks/Fashion_MNIST.ipynb). The scripts run in the notebook kernel and share its models, data and variables. The setup cell defines `SRC` for source files and `OUT` for a new run. The base networks, sampler and first nine sections are in the notebooks themselves.

## Code behind the saved outputs

| Task | Source | Where it runs |
| --- | --- | --- |
| Collect intermediate states | [Fashion data](cell_fashion_F1.py) | Fashion-MNIST 10, inline |
| Fit temperatures | [Calibration](cell_calibration_C.py) | MNIST 12 and Fashion-MNIST 11, inline |
| Compare paired updates | [Guidance shift](cell_push_split_D.py) | MNIST 13 and Fashion-MNIST 12 (inline) |
| Evaluate with a clean-digit classifier | [Evaluation v1](cell_honest_E_v1.py) | MNIST 14 |
| Measure calibration by noise level | [Diagnostics](cell_diagnostics_F.py) | MNIST 15 |
| Compare extra model calls | [Compute cost](cell_cost_G.py) | MNIST 16 |
| Predict dips across samplers | [Transfer](cell_exp1_transfer.py) | MNIST 17 |
| Perturb probabilities and gradients | [Detection](cell_exp2_detect.py) | MNIST 18 |
| Change the number of steps | [Grid refinement](cell_exp1b_steps.py) | MNIST 19 |

The last three scripts share [ideal_lab.py](ideal_lab.py). It fits Gaussian mixtures to MNIST in a lower-dimensional space and computes class probabilities and scores analytically. Use the MNIST kernel so that `train_ds` contains digits.

## Additional scripts

The original folders also contain the following variants. They have no separate archived outputs here. Some write to the same filenames as the versions above, so use a fresh run directory when comparing versions.

- [Revised evaluation](cell_honest_E.py), [timing](cell_cost_timing.py) and [confidence along unguided paths](cell_loop_H.py). The last script expects `tau_calibration.pt` in `OUT` after the calibration cell.
- [Transfer with bootstrap intervals](cell_exp1_transfer_v2.py) and [revised grid refinement](cell_exp1b_steps_v2.py).
- [Extended detection](cell_exp2b_detect.py), [combined tests](cell_exp2c_union.py) and [combined tests with matched false alarm rates](cell_exp2c_union_v2.py).
