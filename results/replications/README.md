# Local replications

The [archived measurements](../gaussian/) belong to the original runs. These two directories record independent local executions of the supplied Gaussian mixture and bootstrap scripts on the same Mac, each with the same seeds. The [Gaussian notebook](../../notebooks/Gaussian_mixture.ipynb) and [MNIST section 17.1](../../notebooks/MNIST.ipynb) show the OpenBLAS run. The comparison below uses both environments. The neural networks were not retrained.

| Environment | Corrected minimum at weight 2, 1,000 steps, upper level 0.5 | Transfer on 1,000-step grids | Transfer on 250-step grids |
| --- | --- | --- | --- |
| [Original archive](../gaussian/results_minlaw_bgk_T1000.json) | D = 0.0281, p = 0.5431 | Mean signed error +0.013, no archived bootstrap intervals | No archived bootstrap intervals |
| [NumPy 2.0.2, Accelerate](accelerate/results_exp1_transfer.json) | D = 0.0237, p = 0.7500 | +0.010, 22/24 | +0.019, 9/24 |
| [NumPy 1.26.4, OpenBLAS](openblas/results_exp1_transfer.json) | D = 0.0424, p = 0.1089 | +0.011, 18/24 | +0.016, 17/24 |

The transfer columns count the 95% whole-trajectory bootstrap intervals that include zero for the grid-adjusted forecast error. These counts describe related settings. The original [transfer JSON](../mnist_run2/results_exp1_transfer.json) stores standard errors only. Its rows cannot determine the whole-trajectory bootstrap count. The grid correction for transfers shifts two thresholds. The minimum test instead adjusts the lowest observed probability.

For the 4,000-step stopped tests, we examine five conditions at three levels per run. The original archive has no nominal p-values below 0.05. The Accelerate repeat has three (unguided, final class at 0.99 and latent class at 0.9 and 0.99). The OpenBLAS repeat has two (weight 1 at 0.5 and 0.9). These tests share paths. The effective sample size for latent labels gives approximate p-values. The direction of the change in KS distance at weight 2 after the grid correction also varies across runs.

## Why identical seeds can give different paths

Both local executions used the MNIST training split, Python 3.9.6, SciPy 1.13.1 and scikit-learn 1.6.1. NumPy used a different linear algebra library in each environment, with one OpenBLAS thread and a two-thread limit for Accelerate. NumPy 2.0.2 issued matrix multiplication warnings in this setup. The recorded summaries are finite. The OpenBLAS run completed without these warnings.

The sign of each principal axis is arbitrary. The two local fits gave opposite signs on 33 of 40 axes. After sign alignment, the maximum absolute difference between the two bases was below 2 × 10⁻¹³ and all component weights matched. Drawing the same noise coordinates in two different bases can give different simulated images. The original basis was not archived, so we cannot attribute every difference from the original run to the sign choices.

Each `pca_fit.npz` records the first 40 rows of `Vt`, the component log weights, means and covariance eigenvalues from a separate check of the same fit. The [MNIST notebook](../../notebooks/MNIST.ipynb) verifies the sign comparison and the bootstrap counts. The `results_minlaw_stopped` files use first crossings. `results_finer.json` uses a final-confidence filter.
