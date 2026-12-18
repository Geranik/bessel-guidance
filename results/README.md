# Reading the results

The [Gaussian archive](gaussian/) contains the original paths used for plotting, the minimum statistics and their summaries. The [replications](replications/) keep fresh runs separate from the original files.

Start with [MNIST run 2](mnist_run2/results_trained.json) or [Fashion-MNIST](fashion_mnist/results_trained.json). These files match the printed measurements in section 7 of the two notebooks. [MNIST run 1](mnist_run1/results_trained.json) uses a smaller network and clipping.

| Result | What was measured | Notebook section |
| --- | --- | --- |
| `results_trained.json` | Fluctuations, calibration, drift, target matches and path minima | Both 7 |
| [Model outcomes](mnist_run2/results_model_law.json) | Classifier fine-tuned on the sampler's own paths | MNIST 11 |
| [Digit calibration](mnist_run2/results_calibrated.json) and [clothing calibration](fashion_mnist/results_calibrated.json) | Temperatures and measurements after calibration | MNIST 12, Fashion-MNIST 11 |
| [Digit updates](mnist_run2/results_push_split.json) and [clothing updates](fashion_mnist/results_push_split.json) | Effect of guidance compared with an unguided step using the same noise | MNIST 13, Fashion-MNIST 12 |
| [Independent evaluation](mnist_run2/results_honest.json) | Predictions from a separate classifier trained on clean digits | MNIST 14 |
| [Calibration diagnostics](mnist_run2/results_diagnostics.json) | Calibration errors and drift on 1,000 fresh unguided paths | MNIST 15 |
| [Cost comparison](mnist_run2/results_cost.json) | Extra computation for two ways of checking probabilities | MNIST 16 |
| [Dip forecasts](mnist_run2/results_exp1_transfer.json) | Eight Gaussian mixture samplers, three sampling conditions and two lower thresholds | MNIST 17 |
| [Perturbation tests](mnist_run2/results_exp2_detect.json) | Sensitivity to changes in probabilities or gradients | MNIST 18 |
| [Grid refinement](mnist_run2/results_exp1b_steps.json) | Forecasts on grids of 250 to 4,000 steps and independent continuations | MNIST 19 |
| [New grid and detector checks](replications/README.md#grid-and-detector-checks) | Separate runs with exit levels, last-step checks and matched false alarm rates | MNIST 20 |

## Interpreting the numbers

- In section 7, the guiding classifier labels the 800 images at each weight. Section 14 uses a separate sample of 500 digits per weight to compare evaluators. The matrix warning in that cell concerns the feature distance.
- The P4 minimum uses the full path, conditional on final confidence above 0.99. It answers a different question from stopping at the first crossing of an upper level. Only six Fashion-MNIST paths qualify at weight 1. The later comparison requires more than ten.
- For MNIST run 2 at weight 4, the first bin has too few observations for the two update estimates. In `results_push_split.json` both missing values are stored as JSON `null` in place of the original `NaN`.
- The archived transfer forecasts use standard errors. The [bootstrap revision](../src/cell_exp1_transfer_v2.py) was run separately in MNIST section 17.1. [Local reruns](replications/) include its whole-path intervals. The grid refinement experiment has its own bootstrap intervals.
