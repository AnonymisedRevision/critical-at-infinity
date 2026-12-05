# Critical at Infinity: code and stored results

Code for the paper "Critical at Infinity: Activation Asymptotics Determine the Heavy-Tail Index of Stochastic Gradient Descent" (anonymous submission, under double-blind review).

**The result in short.** Train one unit with activation s by SGD with a constant learning rate. What happens far from the origin depends on the ratio s(z)s'(z)/z for large z.

* If it goes to zero (tanh, sigmoid), all moments of the weights are finite.
* If it goes to a positive constant (ReLU, GELU, SiLU, leaky ReLU and others), the weights have an exact power-law tail. Its index kappa solves E[R^kappa] = 1 and depends on the activation only through its two squared slopes at infinity.
* If it goes to infinity, SGD explodes.

**What is in this repository.**

* `tailindex/`: the method. `kesten.py` is Algorithm 1 (kappa for isotropic Gaussian inputs), `popdyn.py` is Algorithm 2 (kappa from unlabeled inputs of any data set), `formulas.py` contains the closed forms.
* `experiments/`: all experiments with their scripts, raw results, logs and tables.
* `figures/`: the script that draws the figures, and the figures.
* `reproduce.py`: one entry point for everything. `quickstart.py`: a short demonstration. `tests/`: fast tests.

There are no raw data and no manuscript text here.

## Installation

Python 3.10 or newer, then

```
pip install -r requirements.txt
```

A GPU with CUDA is needed only to run the large simulations again. The figures, the tables, the tests and the quick start run on a CPU. The simulators compile small CUDA kernels at run time (Windows and Linux). On Linux the library `libnvrtc` must be in the torch package, in `site-packages/nvidia/*/lib` or on the library path.

## Quick start

```
python quickstart.py --activation gelu     # simulate SGD, estimate kappa, compare with Algorithm 1
python reproduce.py paper                  # rebuild all figures and tables from the stored raw results
python reproduce.py check                  # the same, and compare the tables with the stored ones
```

More commands:

```
python reproduce.py list                   # which script makes which figure or table
python reproduce.py quick                  # simulate the central claims again (about 8 minutes on an RTX 3070)
python reproduce.py full gaussian          # run one experiment again from scratch, into a new folder
pytest -q                                  # tests (CPU, below 2 minutes)
```

`full` accepts `gaussian`, `data`, `constants`, `deep` and `rare_events`. It writes to `rerun/<name>` or to the folder given by `--out` and never changes the stored results.

## Which script makes which figure or table?

Table I and Fig. 1 of the paper contain no experimental results.

| number in the paper | content | file | script | stored results |
|---|---|---|---|---|
| Table II | measured and predicted index, 12 activations, Gaussian inputs | `tab_e1_main.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E1` |
| Table III | largest learning rate of deep networks | `tab_d_lr.tex` | `experiments/deep/make_tab_lr.py` | `experiments/deep/runs/d1` |
| Fig. 2 | universality of the tail | `fig_tails` | `figures/make_figures.py tails` | `experiments/gaussian/results/E1` |
| Fig. 3 | range of the power law | `fig_range` | `figures/make_figures.py range` | `experiments/gaussian/results/E5` and `experiments/rare_events/results` |
| Fig. 4 | the trichotomy | `fig_trichotomy` | `figures/make_figures.py trichotomy` | `experiments/gaussian/results/E2` |
| Fig. 5 | design space of the tail index | `fig_design` | `figures/make_figures.py design` | `experiments/gaussian/results/E3` |
| Fig. 6 | escape times and sharp minima | `fig_escape` | `figures/make_figures.py escape` | `experiments/gaussian/results/E4` and `experiments/data/results/e9.json` |
| Fig. 7 | universality beyond Gaussian data | `fig_b_universality` | `experiments/data/make_figs_b.py universality` | `experiments/data/results/e6a` |
| Fig. 8 | counting rule | `fig_b_count` | `experiments/data/make_figs_b.py degree` | `experiments/data/results/e7` |
| Fig. 9 | learning-rate limits predicted from unlabeled inputs | `fig_b_lr` | `experiments/data/report_e10_fine.py` | `experiments/data/results/e10_fine` |
| Table S2 | other dimensions, batch sizes and weight decays | `tab_e1_grid.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E1` |
| Table S3 | the labels do not change the index | `tab_e1_nuisance.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E1` |
| Table S4 | rare-event simulation of the deep tail | `tab_w_deep_body.tex` | `experiments/rare_events/make_tab.py` | `experiments/rare_events/results/we` |
| Table S5 | constant of the power law | `tab_constants.tex` | `experiments/constants/verify.py --report` | `experiments/constants/results_c.json` |
| Table S6 | explosion of supercritical activations | `tab_e2_explosion.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E2` |
| Table S7 | tail-index programming | `tab_e3_design.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E3` |
| Table S8 | exponent of the mean escape time | `tab_e4_escape.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E4` |
| Table S9 | exit from a sharp minimum | `tab_e9.tex` | `experiments/data/report_e9.py` | `experiments/data/results/e9.json` |
| Table S10 | universality for arbitrary data (one unit) | `tab_e6a.tex` | `experiments/data/report_e6a.py` | `experiments/data/results/e6a` |
| Table S11 | two-layer networks | `tab_e6b.tex` | `experiments/data/report_e6b.py` | `experiments/data/results/e6b` |
| Table S12 | learning-rate limits predicted from unlabeled inputs | `tab_e10.tex` | `experiments/data/report_e10_fine.py` | `experiments/data/results/e10_fine` |
| Table S13 | tail index of the weight fluctuations in deep networks | `tab_d_alpha.tex` | `experiments/deep/make_tab_extra.py` | `experiments/deep/runs/d1` |
| Table S14 | counting rule for deeper networks | `tab_e7.tex` | `experiments/data/report_e7.py` | `experiments/data/results/e7` |
| Table S15 | memorized wrong labels | `tab_d_noise.tex` | `experiments/deep/make_tab_extra.py` | `experiments/deep/runs/d2` |
| not in the paper | quantiles and local slopes of the tails | `tab_e2_tails.tex` | `experiments/gaussian/make_tables.py` | `experiments/gaussian/results/E2` |

Stored tables are in `experiments/*/tables/`, stored figures in `figures/`.

## Names of the experiments

| name in the code | content |
|---|---|
| E0 | checks of Algorithm 1 and of the simulator |
| E1 | index of SGD for twelve activations, Gaussian inputs |
| E2 | subcritical and supercritical activations |
| E3 | closed forms, phase diagrams, tail-index programming |
| E4 | escape times |
| E5 | tempered activations |
| E6a, E6b | arbitrary data: one unit, two-layer networks |
| E7 | counting rule for deeper networks |
| E9 | loss with a sharp and a flat minimum |
| E10 | learning-rate limits predicted from unlabeled inputs |
| D1, D2 | deep networks: learning rates, label noise |
| WE | rare-event simulation (weighted ensemble) |

## Hardware and run times

All stored results were produced on one computer with Windows 10, an NVIDIA GeForce RTX 3070 (8 GB), 32 GB of memory, PyTorch 2.7.1 (CUDA 11.8), NumPy 2.3.5 and SciPy 1.16.3. The GPU was shared with other jobs, so the times are upper bounds: Gaussian inputs 1.5 hours, real data and small networks about 3.5 hours, deep networks about 2 hours, rare-event simulation about 3 hours, constants 30 minutes on 7 CPU processes. All figures and tables are rebuilt from the stored results in a few minutes.

## Data sets

`python experiments/get_data.py` downloads the data sets into `datasets/` (or into the folder given by the environment variable `DATASETS_DIR`). They are needed only to run the experiments on real data again.

| name | used by | source |
|---|---|---|
| diabetes, breast cancer, digits, wine | E6a, E6b | included in scikit-learn, no download |
| SARCOS (inverse dynamics of a robot arm) | E10 | http://gaussianprocess.org/gpml/data/ |
| Combined Cycle Power Plant | E10 | UCI Machine Learning Repository, id 294 |
| Kin8nm | E10 | OpenML, id 189 |
| Airfoil Self-Noise | E10 | UCI Machine Learning Repository, id 291 |
| MNIST, CIFAR-10 | D1, D2 | torchvision |

## Predictions were stored before the simulations

For E6a, E6b and E10 the predictions were computed from the unlabeled inputs alone and written to a file before the first SGD run. The file was hashed, and the simulation scripts refuse to run if it has changed. The files are `experiments/data/results/*_predictions*.json`, the hashes are next to them (`.sha`), and `tests/test_stored.py` checks them again. E7 also stores its predictions, but without a hash. The prediction for Gaussian inputs needs no data at all.

## How exactly can the results be reproduced?

All random seeds are fixed. On the same GPU and software a run gives the same numbers up to the last digits. On another GPU the results agree statistically: expect differences of the size of the standard errors that are printed in the tables. Algorithm 1 and the scripts for figures and tables are deterministic.

## Known deviations

Not everything agrees perfectly. These are the points we know of.

1. **High dimension.** For d = 50 and b = 8, direct simulation does not reach the power law for activations with slopes (0, 1): the tail begins at probabilities between 1e-6 and 1e-30. The rare-event simulation reaches it and confirms the index. For Softplus it determines the slope but not the probability.
2. **Fit for large indices.** The fit over the prescribed range is too low when kappa is above 2 (by up to 13 % at eta = 0.6).
3. **Daggers.** The rule that marks runs whose local slope has not settled was defined after the first runs. It does not use the prediction.
4. **Escape times.** The measured exponents are above kappa at finite radii and decrease towards it. Two fit windows are reported.
5. **Tempering.** The exponent of the cut-off is 0.99 for T between 10 and 1000, and 0.88 if smaller T are included.
6. **Supercritical activations** do not always explode: chains can be absorbed at the origin if s'(0) = 0.
7. **Arbitrary data.** Two configurations with a predicted index below 0.15 cannot be measured, because the tail leaves the range of the histograms. Eleven configurations are predicted to be unstable; in ten of them more than 99 % of the chains overflowed, in the one closest to the boundary 5 % did.
8. **Two-layer networks.** Softplus deviates by up to 12 %, the other activations by at most 2.3 %.
9. **Counting rule.** Two of eight runs (ReLU, weight decay 0.05) have indices of 2.24 and 2.76 instead of 1.50 and 2.51. In half of their chains at least one unit had died, which explains the sign of the deviation but not its size.
10. **Learning-rate limits.** The measured limit is within 5 % of the stored prediction in 45 of 60 cases and within 10 % in 54. The largest deviation is 17 %. For networks the burn-in of Algorithm 2 was too short. With a longer burn-in (`e10_long.py`), which was run after the measurement, 59 cases are within 10 %. The limits are upper bounds, not recommended learning rates.
11. **Subcritical tails.** A Weibull law that we had conjectured for subcritical activations is not confirmed by the data. It is not part of the paper.

## License

MIT, see `LICENSE`.
