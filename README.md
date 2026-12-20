# Selective Financial Text Distillation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25390376.svg)](https://doi.org/10.5281/zenodo.25390376)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**When a classifier asks for review, does it detect difficult sentences or difficult markets?**

On held-out financial news, the reviewed group contains **1.97×** the share of non-unanimous labels seen among direct answers. On 177 FOMC statements, referrals **decrease** in selected historical stress windows. The conditional link does not carry over to real-time financial stress indices or reliable out-of-sample risk forecasts.

[中文机制报告](docs/abstention-crisis-mechanism-study.md) · [Offline explorer](docs/explorer.html) · [Benchmark methods](docs/benchmark-methods.md) · [Statistical guide](docs/inference-guide.md) · [Data and licenses](docs/data-and-licenses.md) · [Related work](docs/related-work.md) · [Design record](PROTOCOL.md)

Open `docs/explorer.html` in a local browser for a bilingual, offline view. Moving the slider switches among 46 measured policies. The separate primary table stays fixed at the original 80% target.

[Local replication audit](docs/reproduction.md) · Two complete training runs reproduced all 56 non-timing model output files and all 200 epoch losses. An independent CPU replay reproduced 54 tables, 18 graphics files, the viewer and five market intermediates byte for byte. Measured latencies vary by run.

![Three routes and measured out-of-fold traffic](docs/figures/01-cascade.png)

## Reproduce locally

Use a 64-bit **Python 3.13** interpreter from the repository root. The launcher builds an isolated environment, installs the pinned dependencies and runs each stage. The default command is the full experiment.

```powershell
python reproduce.py
```

| Command | What it does |
|---|---|
| `python reproduce.py verify` | Check the supplied numerical receipts, splits, metrics, source allowlist, figures and time alignment. No model or financial data downloads. |
| `python reproduce.py benchmark` | Refit temperatures and thresholds and reconstruct classification and routing results from saved model outputs on CPU. |
| `python reproduce.py replay` | Recompute benchmark tables, download public Cboe and ALFRED histories, refit the market study, draw figures and run tests on CPU. |
| `python reproduce.py study` | Refit the market study from the saved numerical signals and public market histories. |
| `python reproduce.py figures` | Render all figures and the standalone HTML viewer from the tables without model inference. |
| `python reproduce.py package` | Run tests and build a local allowlisted ZIP with `SHA256SUMS`. No publishing step. |

All modes accept `--current-env` to skip installation and use the invoking interpreter. In a provisioned CPU environment, `python reproduce.py verify --current-env` runs offline. The full run needs a BF16-capable CUDA GPU, a driver for CUDA 12.8, several GB of downloads and sufficient local disk for checkpoints, the environment and caches. Measured here on [Windows, RTX 5060, 8 GB](results/hardware.json). GPU mode additionally installs Transformers 4.57.6 and PyTorch 2.8.0+cu128. See [source rights](docs/data-and-licenses.md) before downloading or redistributing data.

Full runs download frozen snapshots, extract and audit the text, build the grouped splits, train 50 students, run generative, option and frozen baselines, benchmark live inference and perform statistical tests. A repeated run reuses cached fits. For an independent training run start from a fresh copy of the release. GPU implementations and timing may vary across systems. CPU replay uses the supplied logits, generated label/confidence pairs and prior-only novelty scores. Hidden-state geometry, raw-text prefix checks, model training time and live latency require a full run to measure again. Public providers can revise historical files. A changed canonical input fails verification.

## What was measured

- **4,836** unique Financial PhraseBank sentences with consistent labels. Five outer test folds keep 4,682 groups together. Each fold has its own separate calibration set. The agreement tier is used only to evaluate routing.
- **2,388** posts in the Twitter Financial News Sentiment validation split. No retraining or threshold updates.
- **320** [original direction pairs](data/minimal_pairs_fin.jsonl) from 40 financial metrics × 8 frames. Each pair changes one word. Twenty metrics benefit from an increase, twenty from a decrease.
- **177** dated policy releases from January 2006 through December 2026, comprising **2,547** sentences and **753** paragraphs. A further 24 earlier releases initialize text history.
- **5,525** market sessions beginning in 2005 for prior history and ending December 17, 2026. SPX and VIX close data come from Cboe. ALFRED supplies 1,686 historical publication updates for the St. Louis Fed Financial Stress Index and Chicago Fed National Financial Conditions Index.

## Four levels of classification

Results below are percentages except AURC. News results are out of fold. “Top 80%” ranks a test batch by confidence and keeps the first $\lceil0.8n\rceil$ rows. “Both” requires the two directed sentences of a pair to be classified correctly. Post accuracy uses the frozen fold-zero model. See [all metrics](results/tables/metrics.csv), [pair scores](results/tables/pairs.csv), [prompt variants](results/tables/prompts.csv) and [calibration fits](results/tables/calibration_fits.csv).

| System | News accuracy | Macro-F1 | ECE ↓ | AURC ↓ | Top 80% | Both | Post accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 · Qwen, strict JSON | 0.00 | 0.00 | undefined | 1.0000 | 0.00 | 0.00 | 0.00 |
| L1 · same output, remove one fence | 70.08 | 52.24 | 25.24 | .2909 | 70.90 | 10.625 | 72.19 |
| L2 · Qwen, single-token options | 65.78 | 65.48 | 3.42 | .2170 | 70.10 | 47.81 | 50.63 |
| L3 · frozen BGE | 79.49 | 77.01 | 1.18 | .0906 | 85.47 | 47.50 | 71.69 |
| L3 · tangent residual | 72.93 | 63.81 | 2.97 | .1966 | 74.80 | 49.69 | 69.89 |
| L3 · BGE + residual | 79.65 | 77.13 | 1.30 | .0850 | 86.15 | 49.38 | 70.81 |
| L3 · frozen RoBERTa | 79.78 | 76.42 | 1.76 | .0848 | 85.84 | 37.81 | 71.86 |
| L4 · gold labels | 86.93 | 86.09 | 4.01 | .0368 | 93.43 | 70.94 | 78.31 |
| L4 · distilled | 86.54 | 85.69 | 2.80 | .0469 | 92.71 | 77.50 | 78.31 |
| L4 · gold, five seeds | 87.22 | 86.34 | 4.00 | .0332 | 94.06 | 84.06 | 78.18 |
| L4 · distilled, five seeds | 86.89 | 86.25 | 1.49 | .0410 | 93.33 | 87.81 | 77.64 |

**Formatting matters.** The default generative prompt returned zero bare JSON objects on news. Removing one enclosing Markdown fence made every news output parseable. Consequently the strict row measures interface failure and its ECE has no valid denominator. Moving the instruction changed 24.11% of the unwrapped news predictions. Rotating the single-token label mapping changed up to 31.74%. Generative ECE uses valid self-reported confidences. Other rows use maximum class probabilities after temperature scaling.

**An edit can be visible yet misinterpreted.** In frozen BGE, the metric accounts for 27.0% of centered energy, the frame for 54.6%, and the within-pair edit for 16.2%. The static metric alone does not dominate. The tangent residual raises edit energy to 64.7%, yet both frozen probes fail every pair in which an increase is adverse. Distilled training raises that subset's pass rate to 55.0%. The 6.56 percentage point gain over gold training on all pairs has a topic-bootstrap interval of [3.12, 10.31] and Holm-adjusted $p=.0018$. [Geometry](results/tables/geometry.csv) · [Paired contrasts](results/tables/pair_tests.csv)

![News accuracy, pair success and representation geometry](docs/figures/02-polarity.png)

## Selection, calibration and cost

The 124.65M-parameter RoBERTa student uses 75% gold and 25% soft targets from three cyclic mappings of Qwen2.5-1.5B-Instruct. Every student has an independent calibration temperature. Seed 17 is the single-pass model. The five-seed model averages calibrated probabilities. The two thresholds are the 5th and 20th percentiles of the calibration probability gap. The resulting **fixed-policy coverage** can differ from the ranked 80% diagnostic.

| Distilled single-pass route | News items | Share | Observed performance |
|---|---:|---:|---|
| Direct encoder | 3,855 | 79.71% | 92.74% accuracy |
| Qwen arbitration | 741 | 15.32% | 49.39% accuracy, versus 65.32% for the encoder on those items |
| Human referral | 240 | 4.96% | Human accuracy and response time unobserved |

The two review bands together capture 56.99% of encoder mistakes. Non-unanimity rises from 44.54% to 87.67% across the direct and review groups, a **1.97×** ratio [1.88, 2.05]. The weakest agreement tier rises from 9.03% to 28.44%, **3.15×** [2.74, 3.63]. Both Holm-adjusted $p=.0038$. These are group prevalences from nested agreement files. Individual votes are unavailable.

**The tested arbiter hurts.** At 95.04% automated coverage, routed accuracy is 85.75% versus 88.32% for the encoder alone on the same rows. Separate gold training also produces lower AURC than single-model distillation by .01002, adjusted $p=.0038$. Temperature scaling moves the gold ECE from 7.21% to 4.01% and the distilled ECE from 2.67% to 2.80%. A log-loss fit does not guarantee lower binned ECE. [Routes](results/tables/cascade.csv) · [Disagreement](results/tables/disagreement.csv) · [Paired tests](results/tables/paired_tests.csv)

On the same 741 middle-band cases Qwen corrected 114 errors but changed 232 correct answers to errors. Even averaging all three teacher prompts reduced middle-band accuracy. A five-seed gold-label arbiter corrected 53 and spoiled 37, a gain of 2.16 percentage points [−0.41, 4.87] with adjusted $p=.573$. No alternative produced a statistically reliable improvement on either labeled corpus. See [fixed-route arbitration](results/tables/arbiters.csv).

![Full risk curves, reliability and human disagreement](docs/figures/03-selective.png)

In [256 randomized paired requests](results/online_latency.json) with both models resident on one card, the cascade averaged **17.59 ms** versus **40.21 ms** for calling Qwen every time. Mean elapsed time fell 56.24% [52.05%, 60.21%]. The 95th percentile rose from 47.81 to 51.51 ms. One live routing result differed from batched replay. The timing excludes human review, queues, training and startup. It does not measure total business cost. [Timing rows](results/tables/online_latency.csv) · [Training receipts](results/tables/training.csv)

## Do referrals detect a crisis?

Review rates rise from **20.29%** on held-out news to **30.65%** on financial posts, **38.20%** on FOMC sentences and **57.10%** on FOMC paragraphs. Model and thresholds are fixed on transfer. Policy sentences lack sentiment labels. A change in workload alone cannot identify an accuracy change.

The primary unit is one policy release. Adjust for length, neural and dictionary sentiment means and variances, rolling trigram cross-entropy and TF-IDF distance, prior-close VIX, trailing volatility and time. The 24 main tests use 4,999 paired moving-block draws with eight releases per block. In the 36 observations in dated stress windows, the adjusted referral difference is **−9.48 percentage points** [−14.07, −4.41]. Association with the window indicator survives the input-novelty controls. Its interpretation depends on the stress definition, nonlinear controls and training split.

| Conditional exposure | Partial correlation with dated windows | 95% interval | Holm p |
|---|---:|---:|---:|
| Referral rate | −.268 | [−.385, −.133] | .0048 |
| Predictive entropy | −.237 | [−.372, −.089] | .0220 |
| Average within-seed entropy | −.253 | [−.390, −.107] | .0184 |
| Between-seed mutual information | −.073 | [−.207, +.097] | 1.0000 |

The paired contrast between the last two correlations has adjusted $p=.054$ and gives $p=.06876$ in an [independently seeded 99,999-draw audit](results/tables/precision.csv). On labeled news, seed disagreement predicts non-unanimity better than within-seed entropy. That result does not generalize to crisis detection. None of the four signals passes correction for either real-time stress index, subsequent volatility or future stress. No lead–lag or expanding-window forecast gain survives correction. We would not use the referral rule as a crisis alarm.

![Primary conditional associations and staged controls](docs/figures/06-increment.png)

Read the [mechanism study](docs/abstention-crisis-mechanism-study.md) for changed novelty histories, a diagnostic excluding the routing seed, quarterly strata, event timing, and daily out-of-sample tests. [Primary results](results/tables/increment.csv) · [Stress definitions](results/tables/definitions.csv) · [Lead–lag](results/tables/timing.csv) · [Event forecasts](results/tables/event_oos.csv) · [Daily forecasts](results/tables/daily_oos.csv) · [Time audit](results/tables/prefix.csv)

## Repository map and reuse

| Path | Contents |
|---|---|
| [src/](src/) | Public downloads, preparation, model fitting, routing, statistical estimation and figures |
| [tests/](tests/) | Offline numerical, timing, leakage and release tests |
| [data/](data/) | Public URL and checksum locks, corpus counts and original synthetic pairs |
| [results/replay/](results/replay/) | Compact numerical predictions and model receipts, without text, tokens or hidden states |
| [results/tables/](results/tables/) | CSV tables and full compressed risk curves |
| [docs/figures/](docs/figures/) | Vector PDFs and 300 dpi PNGs |

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`, source-available: MIT-style permissive terms for everyone except Anthropic, PBC) covers the original code, documentation and direction-pair corpus. Source-derived data have separate terms, including **CC BY-NC-SA 3.0** for PhraseBank derivatives. [Data and licenses](docs/data-and-licenses.md) lists attribution and reuse constraints. Raw news, posts, policy documents, financial histories, word lists and pretrained weights stay local. No external inference or publication is required.

## Contact and citation

For questions, feedback, or academic collaboration, please open an issue on GitHub or contact **Jun Huang** (`junhuang1729@gmail.com`). Citation metadata is provided in [CITATION.cff](CITATION.cff).

