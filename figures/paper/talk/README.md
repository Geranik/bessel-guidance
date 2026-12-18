# Original figures from the project talk

These are the panels used for the clock, minimum and forecast comparisons in the report. This page links each panel to the experiment and records which inputs are available for a fresh plot.

## One path on two time axes

| Probability by step | Clock by step | Probability by clock |
| --- | --- | --- |
| ![Probability by generation step](fig_by_step.png) | ![Accumulated noise by generation step](fig_clock.png) | ![Probability by clock time](fig_by_clock.png) |

All three panels show the same 25 unguided paths. The blue line follows the same path in each panel. [The sampler](../../../src/gaussian/meander_test.py) records the probabilities and the clock increments before each step. [The original plotting script](../../../src/gaussian/figs.py) selects 25 paths from 2,000 with seed 3, tracking the class with largest final posterior. For each path the clock at step k sums the variance estimates from steps 0 through k−1. The clock starts at zero.

The original plot files were saved in the talk. The original 2,000-path array and the stand-alone script that laid out the middle panel were not archived here. [Section 1 of the figure notebook](../../../notebooks/paper_figures.ipynb) contains the clock calculation and plots probability against steps and clock time on 14 paths from the archived [400-path run](../../../results/gaussian/bessel_look.npz). This run uses a different seed.

## When does the leading class change?

[The trajectories and histogram](fig_trajectories.png) use the same 25 example paths on the left and all 2,000 paths on the right. The median last change occurs at step 512. See the [original summary](../../../results/gaussian/results.json) and [plotting script](../../../src/gaussian/figs.py).

## Minimum over the full run

[The two empirical CDFs](fig_minlaw.png) use the full run with a final posterior above 0.99. The dashed diagonal is the uniform prediction. The [first-crossing test](../../../src/gaussian/minlaw_stopped.py) instead stops at a fixed upper level and has no final-confidence filter.

- The [1,000-step summary](../../../results/gaussian/results.json) contains the original KS distances and counts. The arrays for the final class and weight 1 can be generated in a fresh run. The original copies of those two arrays were not retained.
- For weight 4, both original arrays are available at [1,000 steps](../../../results/gaussian/u_w4.npy) and [4,000 steps](../../../results/gaussian/u_fine_w4.npy).

To redraw the trajectories, drift bars and both CDF panels on a fresh run, run the [Gaussian notebook](../../../notebooks/Gaussian_mixture.ipynb) through the fine grid. From its output folder run `python /path/to/bessel-guidance/src/gaussian/figs.py`. This writes three PNGs in that folder. Numerical libraries can change the paths even with the same seeds. See the [two replications](../../../results/replications/README.md).

## Forecasts and restarts

[The forecast comparison](fig_forecast.png) plots the raw Bessel formula on the horizontal axis in both panels. The [saved results](../../../results/mnist_run2/results_exp1_transfer.json) hold 48 aggregate forecasts in `rows` and 120 state-level comparisons in `direct`.

- **Left.** Eight samplers, three choices of class and two depths give 48 points. The talk shows 95% intervals from resampling entire paths. The original JSON stores standard errors. For interval endpoints from later runs see [Accelerate](../../../results/replications/accelerate/results_exp1_transfer.json) and [OpenBLAS](../../../results/replications/openblas/results_exp1_transfer.json).
- **Right.** The test uses 30 states per setting and 40 continuations per state. It compares 1,000 linear steps and 250 cosine steps, each without guidance and with weight 2. The lower and upper levels are 0.2 and 0.9. Each saved pair uses the formula in `p_bessel` and the observed share of dips among resolved continuations in `p_num`.

See [the restart experiment](../../../src/cell_exp1_transfer.py), [the whole-path bootstrap](../../../src/cell_exp1_transfer_v2.py) and [MNIST sections 17 and 17.1](../../../notebooks/MNIST.ipynb).
