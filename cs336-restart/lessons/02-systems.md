# 02 · Make training efficient

[Course map](../README.md) · [Study record](../PROGRESS.md) · [Assignment 2 PDF](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) · [Official starter](https://github.com/stanford-cs336/assignment2-systems/tree/ca8bc81a59b70516f7ebb2da4808daade877c736)

Predict which resource limits a training step. Use traces, custom kernels and distributed runs to test the prediction.

[10 · Timing a training step](#10-timing-a-training-step)  ·  [11 · Precision and activation memory](#11-precision-and-activation-memory)  ·  [12 · Kernels and FlashAttention](#12-kernels-and-flashattention)  ·  [13 · Communicating gradients](#13-communicating-gradients)  ·  [14 · Sharding model state](#14-sharding-model-state)  ·  [15 · Parallelism under a bandwidth budget](#15-parallelism-under-a-bandwidth-budget)

## 10 Timing a training step

[Lecture 5](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf) · [Recording](https://www.youtube.com/watch?v=izZba4UA7iY)

A GPU can execute many similar operations in parallel. Threads run in groups and share limited on-chip storage. High-bandwidth memory (HBM) holds much larger arrays, at a higher cost per access. A TPU also specializes in dense matrix work, with different hardware and a different programming model. On either device, useful throughput depends on supplying data fast enough.

```text
time →   0             1             2             3 ms
CPU      [launch][launch]                         [done]
GPU         [ matrix multiply ][  activation   ]
```

Host code can return while the device is busy. An interval that ends after the second launch might measure only the time to queue work. A profiler can show which events span the gap. For a rough lower bound, compare time for arithmetic at peak compute with time for memory traffic at peak bandwidth. The slower limit wins even with ideal overlap.

**Explain back.** A kernel needs 12 GFLOPs and moves 2 GB. A hypothetical device offers 24 TFLOP/s and 1 TB/s. Which resource sets the tighter limit, and why might actual time be worse?

**Lab.** Read §2. Import the A1 model allowed by A2. Benchmark the prescribed phases and sizes, show how warmup changes the distribution, then use Nsight Systems to connect your timings to actual kernels. Include synchronization boundaries, variation and failed sizes.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `benchmarking_script` · p. 3
- [ ] `nsys_profile` · p. 6

## 11 Precision and activation memory

[Lecture 5](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf) · [Recording](https://www.youtube.com/watch?v=izZba4UA7iY)

A lower-precision tensor can mean fewer bytes moved and more arithmetic per second. Accumulation is a separate decision. With too few significant digits, a small increment to a large running total can round away.

```text
Memory during training
always live      [weights][grad buffers*][optimizer state]
forward pass     [activations growing →→→→→→→→→→→→→→→→ ]
backward pass                              [← released]
* gradient lifetime depends on how the loop clears buffers
```

Peak memory depends on which allocations overlap in time. Activation checkpointing lets you discard some intermediate values and recompute them later. This is different from writing a recovery checkpoint to disk. Profiling a forward pass alone can miss a peak during backward or the optimizer step.

**Explain back.** If activation memory halves, is it possible for peak memory to fall by only 10%? Draw a concrete example.

**Lab.** Run the accumulation and mixed-precision studies, inspect memory snapshots, and justify your checkpointing analysis under both recomputation budgets. Measure nearby settings so a single lucky result cannot settle the comparison.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `mixed_precision_accumulation` · p. 7
- [ ] `benchmarking_mixed_precision` · p. 8
- [ ] `memory_profiling` · p. 9
- [ ] `gradient_checkpointing` · p. 15

## 12 Kernels and FlashAttention

[Lecture 6](https://cs336.stanford.edu/lectures/?trace=lecture_06) · [Recording](https://www.youtube.com/watch?v=xnDHaNUvHBg)

A GPU kernel is a program executed across many parallel work units. A tile is a piece of a tensor processed together. Reusing one tile on chip can save repeated trips to HBM. Coalescing neighboring accesses helps use each memory transaction well. Fusing consecutive operations can avoid writing a temporary array just to read it again.

```text
large matrix in HBM         one tile on chip
┌───┬───┬───┐
│   │ ▧ │   │       →       [ ▧ ] → reuse → partial result
├───┼───┼───┤
│   │   │   │
└───┴───┴───┘
```

An attention score matrix grows with T². FlashAttention changes the schedule and storage of the work while preserving the dense attention operation up to numerical precision. It is still responsible for the same allowed interactions you counted in Section 01. A faster kernel must also give correct gradients.

**Explain back.** A method reports a major drop in peak memory and almost no change in FLOPs. Why are both plausible? What would you inspect if the largest tile lost to a smaller one?

**Lab.** Benchmark ordinary and compiled attention. Follow §4 for the PyTorch forward reference, Triton forward including causal mode, required compiled PyTorch backward, and latency comparisons. The Triton backward extension is optional. Compare forward, backward and the combined path separately.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `pytorch_attention` · p. 16
- [ ] `torch_compile` · p. 16
- [ ] `flash_forward` · p. 26
- [ ] `flash_backward` · p. 28
- [ ] `flash_benchmarking` · p. 28

## 13 Communicating gradients

[Lecture 7](https://cs336.stanford.edu/lectures/?trace=lecture_07) · [Recording](https://www.youtube.com/watch?v=SzpOcwdIL0Y)

In data parallel training each rank processes a different part of a batch with a replica of the model. Ranks must agree on the update. An all-reduce combines values and returns the result to every rank. A reduce-scatter distributes different parts of the reduction. An all-gather lets every rank receive all the pieces.

```text
                    time →
serial     compute  [ layer C ][ layer B ][ layer A ]
           network                                   [ transfers ]
overlap    compute  [ layer C ][ layer B ][ layer A ]
           network             [ C ]      [ B ]      [ A ]
```

Overlap only helps to the extent that communication leaves the critical path. Tiny messages carry a fixed startup cost. Very large groups may postpone the first transfer. Collective order and the point where results are consumed matter for correctness.

**Explain back.** If the network is busy for the same total time in both traces, how could a step finish earlier? How would unequal sample counts affect the interpretation of rank averages?

**Lab.** Compare collectives on one node, naïve DDP, flat gradients and per-parameter overlap as in §5. Use a trace to defend what overlapped and compare the update against a reference.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `distributed_communication_single_node` · p. 32
- [ ] `naive_ddp` · p. 33
- [ ] `naive_ddp_benchmarking` · p. 33
- [ ] `minimal_ddp_flat_benchmarking` · p. 34
- [ ] `ddp_overlap_individual_parameters` · p. 35
- [ ] `ddp_overlap_individual_parameters_benchmarking` · p. 36

## 14 Sharding model state

[Lecture 8](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf) · [Recording](https://www.youtube.com/watch?v=6-cXp-aOmdg)

A GPU can own a slice of a tensor while temporarily requiring more than that slice for a computation. ZeRO stages progressively partition optimizer state, gradients and parameters. Fully sharded data parallelism (FSDP) shifts the memory question from “what do I own?” to “what must be live together right now?”

```text
                    rank 0       rank 1
replicated weights  [ A | B ]    [ A | B ]
sharded at rest     [ A ]        [ B ]
temporary full use  [ A | B ]    [ A | B ]
```

A static ownership table understates peak memory if a gathered layer, a prefetched layer and activations coexist. Prefetching can make communication less visible in elapsed time while increasing the working set.

**Explain back.** Doubling the number of ranks cuts each permanent shard in half. Name two allocations that might stay the same size. Where would a late all-gather appear on a trace?

**Lab.** Complete the optimizer-state sharding and FSDP implementations, check equivalence and reconcile your memory model with measurements. Use the requested profiler evidence to discuss whether communication finished in time.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `optimizer_state_sharding` · p. 37
- [ ] `optimizer_state_sharding_accounting` · p. 38
- [ ] `fsdp` · p. 38
- [ ] `fsdp_accounting` · p. 39

## 15 Parallelism under a bandwidth budget

[Lecture 8](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf) · [Recording](https://www.youtube.com/watch?v=6-cXp-aOmdg)

There are several distinct ways to share work. Tensor parallelism divides an operation. Pipeline parallelism assigns stages to devices. Sequence parallelism distributes parts of the sequence, and expert parallelism places experts on different ranks. The choice of partition also determines which messages cross a slow link.

```text
pipeline         time →
stage 1          [a][b][c][d] ·  ·
stage 2           · [a][b][c][d] ·
stage 3           ·  · [a][b][c][d]
```

Letters represent microbatches. Empty slots cost time even when each occupied slot runs at peak throughput. Adding microbatches can fill more slots, but each microbatch may become too small to use the hardware efficiently. For a communication estimate, keep track of message count, bytes per message, latency and effective bandwidth.

**Explain back.** If two candidate layouts move the same number of bytes, could one incur twice the communication time? Draw a topology and a message pattern that make this plausible.

**Lab.** Work through §§8–9, including ring, data, fully sharded, tensor and combined parallelism. Finish with the full-step benchmark under its two-B200 specification. Include optimizer time and distinguish cold-start constraints from steady-state speed.

**A2 homework** · [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf)

- [ ] `alternate_ring_all_reduce` · p. 41
- [ ] `data_parallel_calcs` · p. 42
- [ ] `fsdp_calcs` · p. 43
- [ ] `tp_calcs` · p. 44
- [ ] `fsdp_tp_calcs` · p. 46
- [ ] `leaderboard` · p. 48

[Continue to Budget training and inference](03-scaling.md)
