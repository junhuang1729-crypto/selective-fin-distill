# How to read the numerical results

The [design record](../PROTOCOL.md) separates the primary questions from the checks added after seeing results. All references below point to the local [tables directory](../results/tables). All intervals are marginal 95% percentile intervals. The fixed statistical seed schedules are in [inference.py](../src/inference.py), [benchmark.py](../src/benchmark.py) and [forecast.py](../src/forecast.py).

## Estimands

Each dated release receives unit weight, irrespective of sentence count. $R$ is the fraction referred under the fixed seed-17 decision rule. $H$ is the average sentence entropy of a five-seed mixture. $A$ is the mean of the individual entropies. $I=H-A$ is the mutual information between a uniform seed index and a categorical draw from the corresponding model. Entropies are divided by $\log(3)$. For release $d$, the entropy of the mean distribution over sentences equals $A_d+I_d+J_d$, where $J_d$ measures disagreement between sentence distributions.

Seed differences include optimization noise and calibration uncertainty. The split, documents and pretrained checkpoint are shared. A model can assign high probability to the same wrong answer on every seed. The terms “aleatoric” and “epistemic” indicate proxy interpretations only.

Main estimates are partial Pearson correlations. Residualize both the signal and the outcome on an intercept and the listed columns. A binary state uses a linear projection. The signed result measures an adjusted association, with no causal interpretation. The target-specific control list in every row of [increment.csv](../results/tables/increment.csv) is authoritative.

| Control block | Columns |
|---|---|
| Size | Log words and log sentences |
| Tone | Mean and population variance of sentence-level positive minus negative probability, and of the signed dictionary count per token |
| Input novelty | Word-trigram negative log probability and mean TF-IDF cosine distance against 24 strictly earlier statements |
| Market | Log VIX and log annualized 20-session realized volatility at the preceding close |
| Time | Calendar time in decades since 2006 |
| Target-specific | STLFSI series-version indicators, plus the current value for each forward stress target |

[novelty.py](../src/novelty.py) uses a fixed hash alphabet, prior mass 50 for unigrams, and mass 5 for interpolating each higher order with its backoff distribution. The TF-IDF vocabulary, term weights and document frequencies are fit on historical statements only. The first 24 statements start in 2003 and initialize the model. A short history uses the last eight. An expanding history starts at the beginning of the warm-up sample. These are operational proxies for the input distribution, separate from entropy of the three output labels.

## Resampling and multiplicity

For a given target, align complete cases once, in date order. Draw starting positions uniformly with replacement among valid starts. Concatenate contiguous blocks, truncating the last to the original length. Refit nuisance projections in each resample using weighted cross-products and a pseudoinverse. All contrasts on a common sample reuse their row draws. Small crisis samples can produce degenerate resamples. The tables give valid draw counts when relevant. Forecast inference resamples paired losses after the chronological forecasts have been made. News inference resamples near-duplicate groups and conditions on fitted classifiers.

With $B=4{,}999$ draws in the main run, the two-sided centered test for a zero null uses

$$p=\frac{1+\sum_{b=1}^B \mathbf 1\{|t_b^*-t|\ge |t|\}}{1+B}.$$

For a ratio, test its logarithm against zero and transform the endpoints back. For AUC use a null of 0.5. For forecasts test paired loss differences, reporting intervals for their percentage of baseline mean squared error. Holm step-down adjustment uses the full family in the table below. Intervals are unadjusted and use percentile endpoints. A confidence interval excluding zero and a corrected test above .05 can occur together.

| File stem | Family and count | Resampling |
|---|---|---|
| `paired_tests` | 19 news contrasts | Near-duplicate groups |
| `arbiters` | Five replacement rules on two labeled datasets, ten tests | Occupied groups in the fixed middle band |
| `pair_tests` | 9 contrasts with the distilled single model | 40 metric names retaining eight frames each |
| `annotation_alignment` | 12 AUC levels, 3 paired AUC differences | News groups |
| `increment` | 24 single-signal tests, 6 paired $A-I$ contrasts, 12 jointly conditioned tests | 8 releases |
| `precision` | Same three families, independent Monte Carlo precision audit | 99,999 draws of 8 releases |
| `ce_increment`, `block_sensitivity` | Repeat the same families separately for gold training or each block length | 4, 8 or 12 releases |
| `timing` | 3 changes × 4 markets × 3 intervals = 36 | 8 releases |
| `quarters`, `ce_quarters` | 3 original and 3 decomposition outcomes, by method | Kruskal–Wallis, cyclic shifts, high-minus-low with 4-quarter blocks |
| `event_oos` | 6 additions × 3 targets = 18 | 8 releases |
| `daily_oos` | 12 price-only or 24 full-baseline tests, separately for each starting year | 63 trading days |
| `stages`, `novelty_delta` | 24 within each adjustment stage, 24 paired changes | 8 releases |
| `input_controls`, `grid_average` | 42 single-input checks, 48 model-average checks | 8 releases |
| `crisis_means`, `crisis_slopes` | 13 mean differences, 4 adjusted slopes | 8 releases |
| `definitions`, `additional_controls` | 28 state-definition checks, 32 control and threshold checks | 8 releases |
| `rotation` | 4 signal contrasts | 252 circular shifts of the monthly schedule, including identity |
| `coverage_sweep` | 46 nominal direct-coverage targets | Same 8-release draws and prior controls for each target |
| `aggregation`, `novelty_horizons`, `channel_adjustment` | 12 document-level, 16 history-length and 18 nested channel tests | 8 releases |

An estimate repeated in another sensitivity table can have a different adjusted value because that table asks a different family of questions. The 24-test primary family is the reference. Exploratory families give sensitivity information. They do not confer experiment-wide error control across all analyses. Blocks allow local dependence. A seven-episode panel, shared training data and persistent policy regimes limit inference even with thousands of draws.

The [precision audit](../results/tables/precision.csv) was added because one paired contrast was close to the 5% decision boundary. It repeats the full 42-row analysis using seed 92044 instead of 294. It leaves the primary estimates intact. For each row, compute a two-sided exact binomial interval around the exceedance probability with Bonferroni tail probability $0.025/42$ and apply Holm within each family to the lower and upper bounds separately. Monotonicity of the Holm map gives a conservative simultaneous Monte Carlo bracket. These bounds concern the randomness of the resampling procedure. They are distinct from sampling uncertainty across announcements.

## Time and outcomes

- **Release characteristics.** A release enters at its dated publication. All conditioning prices end at the strictly preceding NYSE close. Stress controls use the last vintage issued strictly before that date, with a 21-day maximum age since release. A weekly observation date is never substituted for its publication date. STLFSI comparisons spanning a version change are censored.
- **Release forecasts.** Wait until the first market close strictly after publication. Measure annualized realized volatility over the next 20 log returns and take its log. Four-week stress uses the last public vintage strictly before day 28. Censor the right edge. Signed lead–lag tests instead use differences at days −42, −14, +14 and +42 relative to publication. Adjacent statements may have overlapping windows.
- **Daily forecasts.** For the first return dated $t$, features stop at the previous close and the document date must strictly precede that close's calendar date. Annualized realized volatility is $\sqrt{252\,\mathrm{mean}(r^2)}$. Maximum drawdown is the largest fall from an earlier running close high, starting with the last known close. These daily targets are in levels. The price baseline has VIX, 1/5/20/63-session returns, 5/20/63-session log volatility, current loss from a 20-session high and report age. The full baseline adds length, tone and novelty. An annual expanding ridge fit uses only labels mature before the first forecast origin of the year. It standardizes predictors on that training history and uses a fixed 0.05 penalty on standardized slopes with mean squared loss. Nonnegative level forecasts are clipped at zero.
- **Provenance.** The vintage check is specific to ALFRED. Historical Cboe closes and Fed websites are snapshots. The 2025 subset reduces model-release anachronism but cannot restore old webpage versions or old dictionaries. The output of a modern text model is a retrospective measurement. The elapsed-time study is a separate paired experiment.

## Exploratory explanations

The [threshold explorer](explorer.html) varies nominal direct coverage from 50% to 95% in one-point steps. For each target, fit only the margin cutoff on each fold's held-out calibration cases. Use the same fold-zero deployment on transfer. Report out-of-fold accuracy only on direct cases. The market estimand always gives each release unit weight. To construct a simultaneous band across the grid, compute the maximum over targets of the absolute difference between each bootstrap estimate and its own full-sample estimate. Add and subtract the 95th percentile of these maxima at every target, clipped to the range of a correlation. The corresponding centered maximum test is `p_max`. Also report unadjusted intervals and 46-test Holm values. Neither changes the 24-test family used in the primary study.

The symmetric composition identity is $\Delta R=\sum_g \Delta w_g\,\bar r_g+\sum_g\bar w_g\,\Delta r_g$, with bars denoting two-group means. Sentence weights sum to one in each release. The class categories are predicted by the same model that supplies confidence. Reuse means the exact sentence hash had appeared on an earlier date.

For the channel diagnostic, remove the common controls from $R,A,I$ and regress residual $R$ on residual $A,I$. If $v(S)$ denotes the explained fraction for a regressor set, the share assigned to $A$ is $[v(A)+v(A,I)-v(I)]/2$. Reverse the roles for $I$. These account for the joint residual $R^2$. The second specification excludes the routing seed from both uncertainty measures and the neural tone controls. The gate itself remains unchanged. This can expose mechanical overlap. It cannot isolate a causal mediator.

The [mechanism report](abstention-crisis-mechanism-study.md) interprets the results. The [benchmark methods](benchmark-methods.md) define the two selection denominators, classifier calibration and representation geometry.

