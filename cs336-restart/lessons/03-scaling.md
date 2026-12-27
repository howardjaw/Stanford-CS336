# 03 · Budget training and inference

[Course map](../README.md) · [Study record](../PROGRESS.md) · [Assignment 3 PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/03e9372992e913061b9e78b5cfcb62ad8a87de35/cs336_assignment3_scaling.pdf) · [Official starter](https://github.com/stanford-cs336/assignment3-scaling/tree/03e9372992e913061b9e78b5cfcb62ad8a87de35)

Choose a model size under a compute budget, then ask if that choice still makes sense when serving it.

[16 · Scaling at fixed compute](#16-scaling-at-fixed-compute)  ·  [17 · Serving one token at a time](#17-serving-one-token-at-a-time)  ·  [18 · Forecasting a training run](#18-forecasting-a-training-run)

## 16 Scaling at fixed compute

[Lecture 9](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf) · [Recording](https://www.youtube.com/watch?v=Q15rhEWZPQ4)

A larger model can learn more complicated patterns. With a fixed training budget, it may also see fewer examples. For a dense Transformer, a useful first approximation is **C ≈ 6ND**, with C in training FLOPs, N the parameter count under the chosen convention and D the number of training tokens. Long contexts and architecture details can change this approximation.

```text
One compute budget, three illustrative allocations
                      parameters × tokens
small model              ▮      × ▮▮▮▮
medium model             ▮▮     × ▮▮
large model              ▮▮▮▮   × ▮
```

These bars describe cost. They say nothing yet about loss. The observed minimum for each budget gives evidence about how to trade model size for data. Fitting a power law connects those minima across budgets. On log axes a power law is a straight line, so systematic curvature is a warning that the extrapolation may be fragile.

**Explain back.** If your largest measured model wins at every budget, what has the sweep actually established about where the optimum lies? How could repeated data alter your interpretation?

**Lab.** Reproduce the IsoFLOPs exercise with the supplied synthetic data. Produce the two requested fits and forecasts at 10²³ and 10²⁴ FLOPs. Identify units on both axes, plot observations and predictions distinctly, and retain your fitting procedure.

**A3 homework** · [Handout](https://github.com/stanford-cs336/assignment3-scaling/blob/03e9372992e913061b9e78b5cfcb62ad8a87de35/cs336_assignment3_scaling.pdf)

- [ ] `chinchilla_isoflops` · p. 2

## 17 Serving one token at a time

[Lecture 10](https://cs336.stanford.edu/lectures/?trace=lecture_10) · [Recording](https://www.youtube.com/watch?v=EfM546A79aM)

During **prefill**, a known prompt supplies many input positions at once. During **decode**, each active request typically contributes one new input token per step. A key–value (KV) cache retains earlier attention keys and values so the system need not recompute the entire prefix. Longer contexts still require storage and reads.

```text
time →        prefill       decode steps
request A    [a b c d]      [e] [f] [g] [h]
request B                   [u v w] [x] [y]
cache A        4 slots       5   6   7   8
```

The rows are schematic, with a slot counted when a token enters the model. A batch can reuse weight reads across requests. A single stream may spend most of its time moving weights. Continuous batching admits new requests as others finish. Paging manages the cache in blocks. Quantization changes the bytes per value. Speculative decoding proposes multiple tokens for verification.

**Explain back.** For one layer with 4 KV heads of width 64, how many bytes of new K and V state appear per cached token in 16-bit precision? What happens to total cache size when the context doubles?

**Practice · prepares for A5.** Draw a short and a long request sharing one worker. Mark time to first token, the gaps between later tokens and total tokens per second. Give one change that might improve throughput while worsening a user's latency. A3 has no separate graded inference problem.

## 18 Forecasting a training run

[Lecture 11](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_11.pdf) · [Recording](https://www.youtube.com/watch?v=vTfEyOyzV9E)

FLOPs and GPU hours answer different questions. A configuration can use the same nominal FLOPs and take longer if its matrix shapes, memory traffic or batch size reduce utilization. Cost models should reflect the resource you actually have.

```text
small runs → fit → forecast ───────────→ proposed large run
                 ↘ compare to unseen run ↗
```

A good prediction needs a test the fit has never seen. Learning rates, depth, width, batch and token count can all shift the minimum. Maximum update parametrization (μP) studies how to preserve useful update scales as width changes. Its assumptions deserve a check when you change the optimizer or architecture.

**Explain back.** If one model processes twice as many tokens per second, does that make it the better use of 48 GPU hours? What observation would decide?

**Lab.** Plan A3's 12 B200-hour exploration and predict a configuration and validation loss for 48 B200-hours. Document choices, fit quality and enough detail to reproduce the forecast. The [non-student instructions](../SOURCES.md#compute-and-access) describe how to work without Stanford's hosted service. Distinguish a proposed budget, completed runs, a prediction and a measured outcome.

**A3 homework** · [Handout](https://github.com/stanford-cs336/assignment3-scaling/blob/03e9372992e913061b9e78b5cfcb62ad8a87de35/cs336_assignment3_scaling.pdf)

- [ ] `scaling_laws` · p. 7

[Continue to Build a pretraining dataset](04-data.md)
