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

## Grid and detector checks

Three additional runs used the OpenBLAS environment above and the local MNIST training split. Each script ran in a separate process and fitted its own mixture. Section 20 of the [MNIST notebook](../../notebooks/MNIST.ipynb) reads the grid and combined-test JSON files. All original Colab measurements remain in their own folders.

| Script | Measurements | Plots |
| --- | --- | --- |
| [Grid refinement v2](../../src/cell_exp1b_steps_v2.py) | [Forecasts, observed exits and final step](openblas/results_exp1b_steps.json) | [Forecast errors](openblas/exp1b_error_vs_step.png), [local drift](openblas/exp1b_local_kappa.png) |
| [Individual checks](../../src/cell_exp2b_detect.py) | [False alarms, detection rates and paired differences](openblas/results_exp2b_detect.json) | [Without guidance](openblas/exp2b_A.png), [with guidance](openblas/exp2b_B.png) |
| [Combined tests v2](../../src/cell_exp2c_union_v2.py) | [Group results and paired intervals](openblas/results_exp2c_union.json) | [Differences in detection rates](openblas/exp2c_union.png) |

For 4,000 steps, w = 2 and m = 0.2, the original raw forecast error is +0.045. The repeat gives +0.011 with a 95% interval from −0.016 to +0.038. The exit-level calculation uses observed outcomes. In this calculation we apply the scale function before averaging. The local drift plot uses squared probability changes as a proxy for the clock.

The [original detector plots](../../figures/paper/appendix/README.md) show differences in detection rates before matching false alarm rates. In the OpenBLAS repeat, each check used the 95th percentile on groups drawn from 2,000 unperturbed paths. With no guidance, drift and fluctuation each flagged all 120 groups of 25 paths with the sine perturbation. Calibration flagged 7. With guidance at weight 2, drift and fluctuation each flagged all 120 groups and the one-step check flagged 15. In this repeat, false alarm rates on the test groups ranged from 0% to 8.3% across both settings and group sizes. The [extended detection output](openblas/results_exp2b_detect.json) stores rates by group size under each of the four perturbations.

In the combined-test experiment, the thresholds were reset to target 5% false alarms. In the guided sine experiment, drift and the pair each flagged all 120 groups of 25 paths. The one-step check flagged 9. These counts use the matched thresholds in the paired comparison with the same group size.

For logits multiplied by 1.25 at w = 2, the drift and combined checks flag 60.0% and 55.8% of 120 groups of 25 paths. The 95% paired interval for the difference includes zero. These rates use the second set of thresholds, chosen to target 5% false alarms. The cost estimates use assumptions about the cost of evaluating the classifier and its gradient.

To run these checks from the repository root with an existing MNIST training set in `data/MNIST/raw`, use the command below. Change `MNIST_DIR` to the parent of the MNIST folder if needed. Each invocation writes to a new directory under `runs/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
for script in cell_exp1b_steps_v2 cell_exp2b_detect cell_exp2c_union_v2
do
  python - "$script" <<'PY'
import os
import runpy
import sys
from pathlib import Path
from tempfile import mkdtemp
from torchvision.datasets import MNIST

src = Path("src").resolve()
data = MNIST(os.environ.get("MNIST_DIR", "data"), train=True, download=False)
Path("runs").mkdir(exist_ok=True)
out = Path(mkdtemp(prefix=sys.argv[1] + "-", dir="runs")).resolve()
print(out)
runpy.run_path(str(src / (sys.argv[1] + ".py")),
               init_globals={"SRC": src, "OUT": out, "train_ds": data})
PY
done
```
