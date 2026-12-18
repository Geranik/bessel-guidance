# Class probabilities in clock A and checks for gradient errors

These are the three original images from the project report. The two detector charts show the original run. The [replication files](../../../results/replications/README.md#grid-and-detector-checks) contain a separate run on the same MNIST training split. Its numerical results can differ.

## Drift in clock time

[Paths and drift](fig_bessel_clock.png) compares a class chosen independently of the final outcome with targets under guidance. The blue line is a different example in each panel. The three horizontal axes cover different intervals.

- The [sampler](../../../src/gaussian/meander_test.py) returns class probabilities, estimated variance increments and final probabilities. To follow a class chosen before the run, use that same column of the probability and variance arrays at every step. The original selection of example paths and the four-panel plotting script were not saved.
- The [400-path script](../../../src/gaussian/bessel_look.py) selects the winning class for its unguided arrays. Those columns illustrate conditioning on the outcome, so they cannot reproduce the first panel. Under guidance it keeps the class selected in advance. The [arrays](../../../results/gaussian/bessel_look.npz) include the three guided weights.
- For each bin of pre-step probability, divide the sum of consecutive probability changes by the sum of the corresponding clock increments. The [plotting notebook](../../../notebooks/paper_figures.ipynb) uses a different denominator for the drift coefficient. It sums the ratios of each clock increment to the corresponding probability.

The vertical axis ends at 40. Three low-probability estimates from the saved guided paths exceed this limit.

| Probability range | Weight | Paths entering range | Steps | Drift per unit of clock time |
| --- | ---: | ---: | ---: | ---: |
| [0.02, 0.05) | 2 | 44 | 1,038 | 47.90 |
| [0.02, 0.05) | 4 | 5 | 58 | 72.78 |
| [0.05, 0.10) | 4 | 349 | 39,905 | 42.01 |

## Which changes can each test detect?

[Without guidance](fig_detection_unguided.png) and [with guidance at weight 2](fig_detection_guided.png) use the [extended detection experiment](../../../src/cell_exp2b_detect.py). Each point gives the fraction of groups flagged by drift minus the fraction flagged by the other check on the same groups. Positive values favour drift. A zero can arise when both tests detect all groups or when both miss all groups.

In the original chart, “gradients only” means a small sine perturbation to log probabilities that can cause a large change in their gradients. “Sign flips” means a change from scaled logits of 1.25 in the first half to 0.8 in the second. The test called “no gradient” replaces the variance increment with the squared probability change in the diagnostic. The guided sampler still uses a gradient.

The original false alarm rates ranged from about 2% to 8%. The original numerical output is unavailable. See the separate [repeat without guidance](../../../results/replications/openblas/exp2b_A.png), [guided repeat](../../../results/replications/openblas/exp2b_B.png) and [measurements](../../../results/replications/openblas/results_exp2b_detect.json). The [combined check](../../../src/cell_exp2c_union_v2.py) compares two of the perturbations at a common target false alarm rate. Its [measurements](../../../results/replications/openblas/results_exp2c_union.json) include paired comparisons and bootstrap intervals.
