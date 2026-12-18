# Related work and scope

## Finance and language

[Malo, Sinha, Korhonen, Wallenius and Takala (2014)](https://doi.org/10.1002/asi.23062) describe investor-oriented economic polarity. Financial PhraseBank's nested agreement files let us evaluate who is referred using external labels. [Araci (2019)](https://arxiv.org/abs/1908.10063) provides the FinBERT sentiment baseline in the literature. We avoid importing sentiment checkpoints that may already have seen these labels. [Bybee, Kelly, Manela and Xiu (2024)](https://doi.org/10.1111/jofi.13377) connect business news to macroeconomic activity. Our transfer corpus is policy communication by one institution, a more limited source.

[Glasserman and Mamaysky (2019), *Does Unusual News Forecast Market Stress?*](https://doi.org/10.1017/S0022109019000127) appeared in the *Journal of Financial and Quantitative Analysis* 54(5), 1937–1974. [Glasserman, Mamaysky and Qin, *New News is Bad News*](https://arxiv.org/abs/2309.05560) measure changes in the distribution of news language with a recurrent model. The two papers motivate controls for the probability of the **input words**. Here we estimate the probability of the next word from earlier FOMC statements and also measure lexical distance. A decision classifier assigns probabilities to three **output labels**. A new policy expression can be unambiguous to that classifier.

## Selection, representation and calibration

- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) motivate held-out temperature scaling. A low calibration error alone does not determine which cases should go to review.
- [Geifman and El-Yaniv, NeurIPS 2017](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) study selective classification. Our fitted quantile rule targets workload. We do not claim a distribution-free risk certificate.
- [Hinton, Vinyals and Dean (2015)](https://arxiv.org/abs/1503.02531) motivate transfer through soft targets. We keep a separate gold-label fit with identical architecture and folds.
- [Ribeiro et al., ACL 2020](https://aclanthology.org/2020.acl-main.442/) motivate behavioral tests beyond aggregate accuracy. Our balanced direction edits are synthetic counterfactuals. They have no associated market returns.
- [Wimmer et al., UAI 2023](https://proceedings.mlr.press/v216/wimmer23a.html) question whether conditional entropy and mutual information uniquely identify different kinds of uncertainty. We report them as measurable properties of a fitted ensemble.
- [Liu et al. (2019)](https://arxiv.org/abs/1907.11692) introduce RoBERTa. See the [data manifest](data-and-licenses.md) for the exact BGE, RoBERTa and Qwen snapshots used here.

## Recent comparisons

[FinAbstain](https://arxiv.org/abs/2607.24875) addresses selective multimodal forecasting. [Zheng et al.](https://arxiv.org/abs/2608.19558) study confidence in financial entity recognition under domain shift. [Sanderink](https://arxiv.org/abs/2611.27992) analyzes when uncertainty in cross-sectional ranking can detect a regime change. [Luo and Li](https://arxiv.org/abs/2612.23047) separate calibration, ranking and execution in financial news. These are preprints. The present experiment asks whether a **sentence-level** referral rule that enriches for human disagreement also identifies unusually stressed **dates**. No common leaderboard is implied.

## Industry context

NVIDIA's [December 15, 2026 announcement](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/) and [model documentation](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision) describe Nemotron 3.5 Decision. The documentation lists 8.49 billion parameters and approximately 17 GB for BF16 weights. That representation alone exceeds the local card's available memory. Quantization and offloading change the comparison.

The [December 17 tutorial](https://developer.nvidia.com/blog/fine-tune-nvidia-nemotron-3-5-decision-with-pytorch/) reports 0.48% ECE after full tuning and 0.54% after LoRA on a 35-event synthetic FinHeadlineMix task using four Blackwell GPUs on a GB200 NVL72 tray. These are vendor-reported measurements. We did not execute Nemotron or reproduce those figures. Different labels, calibration bins, data quality and evaluation hardware preclude a direct performance or cost ratio. The measured routing comparison in this repository uses the same 1.54B Qwen checkpoint, on the same card and inputs, for both reference calls and middle-band calls.

