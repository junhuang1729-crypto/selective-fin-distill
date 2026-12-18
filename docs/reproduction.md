# Replication notes for v1

The local comparison used two independent checks on the same Windows workstation. These results describe this release. They do not promise identical floating-point outputs across drivers or hardware. No new financial observations are created by a second execution.

## Numerical replay

A clean extraction built its own CPU environment and requested the public Cboe and ALFRED histories again. The session and vintage digests matched. A second clean replay used those freshly retrieved inputs, the packaged logits and the prior-only text scores. Before starting, we set aside all regenerable tables, plots and the HTML viewer.

The CPU run recomputed **54 tables, 18 graphics files, one standalone viewer and five local market intermediates** with matching SHA-256 digests. Three table inputs remain fixed on a CPU replay. Geometry requires encoder states, the novelty prefix audit requires the original historical text and the online timing experiment requires live devices. Replay can reconstruct the recorded training table and isolated component latencies from the numeric receipts.

## Independent fitting

The training copy started with pinned public source files and public pretrained weights. We set aside the shipped result directory and figures and supplied no learned student checkpoint, cached teacher prediction, generated-label chunk or probe state. The primary run used the launcher. During training the threshold sweep, precision audit, alternative-arbiter diagnostic and viewer were added to the analysis. We subsequently ran the completed analysis on the independently generated outputs. The model, prompt, data, feature and fitting code was identical across the two training runs.

The comparison covered the 25 gold fits, 25 distilled fits, L1 parsed generations, L2 option scores and four probes. All **56 non-timing model arrays** were byte-identical, including the saved minimal-pair representations where present. All **200 epoch losses** and all **124,647,939 parameters** in the saved routing encoder were equal. The full comparison excludes the three timing-dependent tables. It covers 54 analytical tables, 18 graphics files, the viewer, six text and partition files, and five market intermediates. No raw licensed inputs, source sentences or model weights are needed to read the [verification receipt](../results/verification.json).

## Timing repeatability

Each pass used the same 256 warm, paired requests. Times include tokenization and synchronization. Each request can exit into human review without completing that review. Intervals resample requests in pairs. They describe uncertainty in the measured request mix within a run.

| Run | Mean cascade | Mean Qwen | Reduction [95% interval] | Cascade p95 | Qwen p95 |
|---|---:|---:|---:|---:|---:|
| First | 17.59 ms | 40.21 ms | 56.24% [52.05%, 60.21%] | 51.51 ms | 47.81 ms |
| Independent fit | 16.71 ms | 38.62 ms | 56.74% [52.56%, 60.78%] | 50.04 ms | 43.88 ms |

The average decreased and the tail increased in both runs. The [first request log](../results/tables/online_latency.csv) and `repeat_request_timings` in the [second receipt](../results/verification.json) retain the inputs to these summaries. Neither experiment estimates a labor budget or an energy bill.

## Compare another run

Run the [launcher](../README.md) in your working copy, then extract a separate copy under `.cache/replica` and run the same mode there. From the first root, with the analysis dependencies installed, choose one of these commands.

```powershell
python -m src.compare .cache/replica --mode replay
python -m src.compare .cache/replica --mode full
```

The first command compares CPU outputs. The second additionally compares local GPU-stage arrays and raw-text processing results. A missing file, digest difference or attempt to compare a directory with itself fails the check. Each group digest is SHA-256 over the sorted JSON map from relative names to SHA-256 values. The release archive contains a separate per-file `SHA256SUMS` list. Do not confuse the group fingerprints with an archive hash.

