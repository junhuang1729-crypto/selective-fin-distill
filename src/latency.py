"""Co-resident local cascade. Randomized within-item order, no request batching."""

from __future__ import annotations
import numpy as np
from src.neural import MODELS, CACHE, environment, seed_everything, rows, bench_indices, tokenizer, now
from src.language import chat, prompt, codes, option_scores
from src.predict import fold
from src.metrics import thresholds, route
from src.download import RESULTS, dump
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM
import pandas as pd


def main():
    environment()
    seed_everything(17)
    frame, split = rows()
    fitted = fold("kd", 0, frame, split)
    temp = fitted.temperatures[0]
    cutoff = thresholds(fitted.scaled[0, fitted.cal])
    teacher = fold("l2", 0, frame, split)
    qt = teacher.temperatures[0]
    ids = bench_indices(frame, split)
    texts = frame.text.tolist()
    ro = tokenizer("roberta")
    qw = tokenizer("qwen")
    tokens = codes(qw)
    torch.cuda.reset_peak_memory_stats()
    small = (
        AutoModelForSequenceClassification.from_pretrained(
            CACHE / "deployment" / "kd",
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    large = (
        AutoModelForCausalLM.from_pretrained(
            MODELS / "qwen",
            use_safetensors=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )

    @torch.inference_mode()
    def referee(text):
        inp = chat(qw, prompt(text, "l2"))
        data = qw(inp, return_tensors="pt", add_special_tokens=False).to("cuda")
        q = softmax(option_scores(large, data, tokens, 0)[0].astype(float) / qt)
        return int(q.argmax())

    @torch.inference_mode()
    def cascade(text):
        batch = ro(text, return_tensors="pt", max_length=512, truncation=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = small(**batch).logits[0].float().cpu().numpy()
        p = softmax(z.astype(float) / temp)
        band = int(route(p, cutoff))
        if band == 1:
            return band, referee(text)
        return band, (int(p.argmax()) if band == 0 else -1)

    for i in ids[:24]:
        cascade(texts[i])
        referee(texts[i])
    rng = np.random.default_rng(245)
    measurements = []
    for i in ids:
        row = {"id": i}
        names = ["cascade", "referee"]
        rng.shuffle(names)
        for name in names:
            begin = now()
            if name == "cascade":
                band, label = cascade(texts[i])
            else:
                q = referee(texts[i])
            ms = 1000 * (now() - begin)
            row[name + "_ms"] = ms
        row.update(gate=band, automated_label=label, referee_label=q)
        measurements.append(row)
    df = pd.DataFrame(measurements)
    paired = rng.integers(0, len(ids), size=(4999, len(ids)))
    saving = 1 - df.cascade_ms.mean() / df.referee_ms.mean()
    boot = 1 - df.cascade_ms.to_numpy()[paired].mean(1) / df.referee_ms.to_numpy()[paired].mean(1)
    batched = route(fitted.scaled[0, ids], cutoff)
    record = dict(
        n=len(ids),
        peak_bytes=int(torch.cuda.max_memory_allocated()),
        middle=int((df.gate == 1).sum()),
        human=int((df.gate == 2).sum()),
        batch_gate_differences=int((batched != df.gate.to_numpy()).sum()),
        paired_time_reduction=saving,
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        **{
            c: dict(
                mean=float(df[c].mean()), median=float(df[c].median()), p95=float(df[c].quantile(0.95))
            )
            for c in ["cascade_ms", "referee_ms"]
        },
    )
    df.to_csv(RESULTS / "tables" / "online_latency.csv", index=False, lineterminator="\n")
    dump(RESULTS / "online_latency.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
