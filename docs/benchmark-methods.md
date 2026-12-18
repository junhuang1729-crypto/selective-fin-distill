# Benchmark and inference notes

## Selection has two denominators

The ranked diagnostic sorts by margin and retains exactly $\lceil0.8n\rceil$ examples. It describes a batch with known scores. The prospective policy fits the fifth and twentieth margin percentiles on an inner calibration subset. Those two constants stay fixed on test and transfer data. Consequently a roughly 80% policy can have a different realized coverage, especially after a genre change.

For class probabilities $p$ and true label $y$, the default confidence for selection is $p_{(1)}-p_{(2)}$. The entropy alternative orders by decreasing $-H(p)$. For a prefix of size $k$ ordered from most to least confident, $r_k$ is its empirical error fraction. AURC is the arithmetic mean of $r_1,\ldots,r_n$. Each tied block contributes its own mean error at every position, the exact expectation over uniform tie breaking. Smaller values are preferable.

The reliability diagram and ECE use the largest class probability with 15 equal-width bins, closed on the left and including 1 in the last bin. ECE is the sample-size weighted mean absolute difference between confidence and empirical accuracy. Log loss and the unnormalized three-class Brier score are also reported. Temperature scaling minimizes calibration-set log loss over $T\in[0.05,20]$. It cannot change the within-row argmax. In a multiclass task it can reorder two different rows by margin. Each fold and seed fits its own temperature. An ensemble averages the resulting distributions, without another fit.

## Models

**L1.** Greedy JSON generation with a limit of 28 new tokens, no repair and two placements of the same instruction. Missing keys, extra keys, invalid labels or invalid confidence count as an incorrect answer. Classwise F1 treats rejection as a false negative for the correct class. Its ECE uses valid self-reports only. Ranking puts invalid responses last. The secondary parser was added after seeing a Markdown wrapper in pilot generations. It removes exactly one enclosing JSON or untagged code fence and applies the same validator to the inner bytes. Both scores come from the same completions. A self-reported number and a classifier probability measure different things.

**L2.** Qwen2.5-1.5B-Instruct receives the same investor-perspective question. Three single-token letters are scored at the next position. Restrict the softmax to those options. The first prompt maps A, B and C to negative, neutral and positive. Two cyclic permutations expose positional sensitivity. The benchmark also saves the change rate relative to the first prompt. The referee uses that first prompt. No supervised prompt search is performed.

**L3.** Normalize frozen CLS vectors. Form a topic anchor $u$ by masking directional words and re-encoding the same sentence. With unit embedding $z$, use the tangent displacement $z-(z^\top u)u$, normalized if nonzero. An unmatched text contributes zero residual. Compare a probe on $z$, the residual alone, the concatenation and a separate frozen RoBERTa control. All standardizers and L2-regularized multinomial probes fit on the training split only. The mask list is fixed in the source. It covers the constructed direction words, favoring the diagnostic. It is not a learned topic model.

**L4.** Use a fresh RoBERTa-base three-way head and update all weights for four epochs. AdamW uses a peak rate of $2\times10^{-5}$, weight decay 0.01 excluding one-dimensional parameters, linear decay after a 6% warm-up, gradient norm clipping at 1, batches of 32 and BF16 autocast. The training length cap is 128 tokens and evaluation allows 512. The hard-label model and distillation model use identical seeds, classification head initialization procedure, training splits and batch ordering.

For teacher prompt $j$, undo the option permutation before applying softmax. Let $q$ be the average of the three teacher distributions at temperature 1.5. The target is $0.75 e_y + 0.25q$. This is soft-label distillation at student temperature one. It does not use test labels or tune the loss weight on held-out outcomes. Pretraining contamination of publicly known datasets cannot be excluded. Our code does not load any classifier fine-tuned on this benchmark.

## Direction pairs and geometry

The 320 pairs cross 40 metric names with eight frames. Twenty metrics treat increases as favorable, twenty as adverse. The benchmark records directional financial interpretation holding other quantities fixed. It does not measure realized equity returns. For each pair the model must predict positive on the favorable version and negative on its counterpart. Both neutral and equal-polarity answers fail. The strict pass rate is distinct from sentence accuracy and from simply changing a prediction. The full Cartesian design is intentionally synthetic. The 320 rows are not 320 independent experiments.

Geometry uses unit CLS representations. Subtract the grand mean, then partition squared energy orthogonally into the metric main effect, frame main effect, their interaction and within-pair deviation. The last component includes all interactions with the changed word. This measures sensitivity in this design. A small directional component may still be linearly decodable. These shares alone do not identify a causal bottleneck. The geometric control with the same frozen backbone separates a change of encoder from a change of training.

## Three routes and costs

With calibrated margin $m$ and fitted cutoffs $t_5,t_{20}$, use the small model when $m\geq t_{20}$, one Qwen call for $t_5\le m<t_{20}$, and leave $m<t_5$ for a person. Human labels, accuracy, time and cost are not simulated. Automated accuracy is measured on the union of the top and middle bands. A fair comparison uses the encoder on exactly that union. Referral means either review band, not just the human band. Labels are never used to determine an inference route.

The latency audit runs both checkpoints on one GPU, with 24 warm-up items and 256 fixed test examples. Batch size is one. Order inside each paired request is randomized. The timer includes tokenization, device transfers, forward passes, temperature scaling, routing and synchronization, but excludes startup, training, queueing and human handling. The separate component-timing file is an estimate from isolated runs. The co-resident experiment is the primary timing comparison. Neither measures energy, training cost, or end-to-end business savings.

## Inference and limitations

We also hold the distilled model's middle band fixed and compare five alternatives. They are the first Qwen prompt, the three-prompt teacher distribution used for training, the single gold-label model, the five-seed gold-label model and the five-seed distilled model. A correction and a spoiled answer are counted separately. Changing an error to another error has zero benefit. On news, resample the near-duplicate groups represented in the middle band. On posts, use exact text hashes after removing links. This secondary test conditions on occupied groups and corrects over ten comparisons. The original 19-contrast analysis resamples all news groups, so the two sets of intervals and adjusted values need not match. The co-resident latency benchmark applies only to single-prompt Qwen.

Classification comparisons use a paired bootstrap of near-duplicate groups, with 4,999 draws. Pair pass-rate contrasts resample the 40 metric names while retaining all frames and both signs. The paired news family and the paired intervention family each use Holm correction. Paired resampling is conditional on the fitted models. Seed and split sensitivity are reported separately. Shared training examples make folds statistically dependent.

Market models use event-level or quarterly aggregation for state comparisons and explicitly time-ordered rolling-origin forecasts. The [mechanism study](abstention-crisis-mechanism-study.md) describes all main families. A threshold shift is a routing observation. It is not an error rate without labels. 
