# CS336 study record

**Current section · [02 — Learning a vocabulary](lessons/01-basics.md#02-learning-a-vocabulary)**

**[Homework 02](homework/02.md) · First merge.** Work through the two merges in the lesson. In [Desk](desk/README.md), start at BPE 1a. Change the word counts and predict the most frequent pair, its count and the remaining positions. Check the reasoning before moving on to a second merge. The native trainer, official tests and corpus experiments are still ahead.

**[Homework 01](homework/01.md) · Written review open.** The opening practice is complete. The token and causal pair counts were correct after regrouping. Revisit why the grid is triangular and how to measure the actual speedup. For `unicode2(c)`, the proposed second byte produced the predicted decoding error when Python checked the complete pair.

We discussed encoding sizes in `unicode2(a)`. The explanation and counterexample for `unicode2(b)` were correct. The script produced the expected bytes, and a separate decoding check confirmed the failure. The written worksheet still needs the example and one-sentence explanation.

The character identification in `unicode1(a)` and output comparison in `unicode1(b)` were correct in discussion. The revised `unicode1(c)` script ran successfully in [Desk](desk/README.md). All three observations were verified. The written answers still need review.

## Review guide

Keep the answer drafts in `work/answers/`. Record a short finding here only after review. For each section check the explanation on a new example, review all assigned deliverables, then revisit one idea from a previous section. For sections with only practice, use the practice result as the evidence. Leave incomplete hardware experiments open.

| Section | Lecture | Explain back | Work reviewed | Revisit |
| --- | --- | --- | --- | --- |
| [01 · Text, bytes and tokens](lessons/01-basics.md#01-text-bytes-and-tokens) | 1 | Token and pair counts | `unicode1(c)`, `unicode2(b)` and `unicode2(c)` experiments verified, written review pending | — |
| [02 · Learning a vocabulary](lessons/01-basics.md#02-learning-a-vocabulary) | 1 | First merge in progress | — | — |
| [03 · Encoding a corpus](lessons/01-basics.md#03-encoding-a-corpus) | 1 | — | — | — |
| [04 · Tensor shapes and hardware costs](lessons/01-basics.md#04-tensor-shapes-and-hardware-costs) | 2 | — | — | — |
| [05 · Residuals, normalization and gates](lessons/01-basics.md#05-residuals-normalization-and-gates) | 3 | — | — | — |
| [06 · Position and causal attention](lessons/01-basics.md#06-position-and-causal-attention) | 3 | — | — | — |
| [07 · Loss and optimizer state](lessons/01-basics.md#07-loss-and-optimizer-state) | 2 | — | — | — |
| [08 · Training, recovery and generation](lessons/01-basics.md#08-training-recovery-and-generation) | 2 | — | — | — |
| [09 · Ablations and alternative architectures](lessons/01-basics.md#09-ablations-and-alternative-architectures) | 4 | — | — | — |
| [10 · Timing a training step](lessons/02-systems.md#10-timing-a-training-step) | 5 | — | — | — |
| [11 · Precision and activation memory](lessons/02-systems.md#11-precision-and-activation-memory) | 5 | — | — | — |
| [12 · Kernels and FlashAttention](lessons/02-systems.md#12-kernels-and-flashattention) | 6 | — | — | — |
| [13 · Communicating gradients](lessons/02-systems.md#13-communicating-gradients) | 7 | — | — | — |
| [14 · Sharding model state](lessons/02-systems.md#14-sharding-model-state) | 8 | — | — | — |
| [15 · Parallelism under a bandwidth budget](lessons/02-systems.md#15-parallelism-under-a-bandwidth-budget) | 8 | — | — | — |
| [16 · Scaling at fixed compute](lessons/03-scaling.md#16-scaling-at-fixed-compute) | 9 | — | — | — |
| [17 · Serving one token at a time](lessons/03-scaling.md#17-serving-one-token-at-a-time) | 10 | — | — | — |
| [18 · Forecasting a training run](lessons/03-scaling.md#18-forecasting-a-training-run) | 11 | — | — | — |
| [19 · Designing an evaluation](lessons/04-data.md#19-designing-an-evaluation) | 12 | — | — | — |
| [20 · From a crawl to text](lessons/04-data.md#20-from-a-crawl-to-text) | 13 | — | — | — |
| [21 · Choosing what to keep](lessons/04-data.md#21-choosing-what-to-keep) | 14 | — | — | — |
| [22 · Detecting duplicates](lessons/04-data.md#22-detecting-duplicates) | 14 | — | — | — |
| [23 · Measuring the value of data](lessons/04-data.md#23-measuring-the-value-of-data) | 14 | — | — | — |
| [24 · Instruction tuning and baselines](lessons/05-post-training.md#24-instruction-tuning-and-baselines) | 15 | — | — | — |
| [25 · From rewards to a gradient](lessons/05-post-training.md#25-from-rewards-to-a-gradient) | 16 | — | — | — |
| [26 · Comparing on-policy estimators](lessons/05-post-training.md#26-comparing-on-policy-estimators) | 16 | — | — | — |
| [27 · Reusing older rollouts](lessons/05-post-training.md#27-reusing-older-rollouts) | 16 | — | — | — |
| [28 · Testing a new estimator](lessons/05-post-training.md#28-testing-a-new-estimator) | 16 | — | — | — |
| [29 · Images as model inputs](lessons/05-post-training.md#29-images-as-model-inputs) | 17 | — | — | — |
| [30 · Guest sessions and systems review](lessons/05-post-training.md#30-guest-sessions-and-systems-review) | 18–19 | — | — | — |

## For the next lesson

Use the current section above. Begin with the learner's prediction, draw one worked example, then change a single assumption and ask for an explanation. Give graduated hints on the first gap. Assign only the current section's work and use the handout to review it. Record what the learner demonstrated, which measurement is still missing and what to ask next. Keep solutions out of this public record.

[Course map](README.md) · [Official sources](SOURCES.md)
