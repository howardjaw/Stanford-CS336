# 01 · Build a language model

[Course map](../README.md) · [Study record](../PROGRESS.md) · [Assignment 1 PDF](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf) · [Official starter](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712)

Start with text. Finish with a Transformer you trained and a set of experiments that explain its behavior.

[01 · Text, bytes and tokens](#01-text-bytes-and-tokens)  ·  [02 · Learning a vocabulary](#02-learning-a-vocabulary)  ·  [03 · Encoding a corpus](#03-encoding-a-corpus)  ·  [04 · Tensor shapes and hardware costs](#04-tensor-shapes-and-hardware-costs)  ·  [05 · Residuals, normalization and gates](#05-residuals-normalization-and-gates)  ·  [06 · Position and causal attention](#06-position-and-causal-attention)  ·  [07 · Loss and optimizer state](#07-loss-and-optimizer-state)  ·  [08 · Training, recovery and generation](#08-training-recovery-and-generation)  ·  [09 · Ablations and alternative architectures](#09-ablations-and-alternative-architectures)

## 01 Text, bytes and tokens

[Lecture 1](https://cs336.stanford.edu/lectures/?trace=lecture_01) · [Recording](https://www.youtube.com/watch?v=JuoVZkPBiKk)

**Explore** · [Open the attention lab](attention-lab.html) in a browser from your local folder. Switch vocabularies and drag the query position. The diagrams below also work directly in GitHub.

### Why does a tokenizer belong in an infrastructure course?

Imagine two models reading the same message on identical hardware. They see the same bytes on disk. One has to process eight positions and the other only three. That decision happened **before the GPU ran a single layer**.

A language model assigns probabilities to token sequences. During training, each position learns to predict what follows from the prefix it can see. Suppose the tokens are `rain`, ` is`, ` coming`, `.`. The leading spaces belong to the pieces.

```text
Model sees              Target
[rain]                → [ is]
[rain][ is]           → [ coming]
[rain][ is][ coming]  → [.]
```

During training we already have the targets. We can evaluate these rows together if we block each position from looking ahead. At generation time the next token has yet to be chosen. The choice becomes part of the next prefix. This difference will come back in the inference lesson.

### Three ways to count one message

Take `go🚀go`. Count the symbols you see, then predict how many bytes a file will contain if saved in UTF-8 without a header or newline.

| Layer | First part | Middle | Last part | What it counts |
| --- | --- | --- | --- | --- |
| Text | g o | 🚀 | g o | 5 visible symbols here |
| Unicode code points | U+0067 U+006F | U+1F680 | U+0067 U+006F | 5 code points |
| UTF-8, in hex | 67 6F | F0 9F 9A 80 | 67 6F | 8 bytes |
| One token per byte, decimal IDs | 103 111 | 240 159 154 128 | 103 111 | 8 positions |
| Toy vocabulary, decimal IDs | 256 | 259 | 256 | 3 positions |

A **code point** is a number in the Unicode system. A visible symbol can contain several code points. A **byte** stores eight bits, so it has 256 possible values. UTF-8 uses one to four bytes to encode a Unicode scalar value. The `67` in the byte row is hexadecimal. It equals six groups of sixteen plus seven, or 103 in decimal. Those two labels describe the same value.

### Reading the byte row

Each hexadecimal digit stands for four bits. The two digits in `F0` stand for `1111` and `0000`. UTF-8 uses patterns at the beginning of a byte to describe its role. Read the left side of each binary group below.

```text
g       67              01100111
🚀      F0 9F 9A 80     11110000  10011111  10011010  10000000
                        └───┘     └┘        └┘        └┘
                        start     continuation bytes
```

A leading zero marks a one-byte character. A four-byte sequence starts with `11110` and each continuation starts with `10`. Two- and three-byte starts use `110` and `1110`. These patterns give the structure. Valid UTF-8 also restricts the values that can appear in those slots. A decoder needs to know where it is in the sequence.

In the homework, distinguish the stored text from how your terminal displays it. Python's `repr` shows a representation useful for inspection. `print` asks the output stream to display text. Try a tab character between two letters to see how those views can differ. When comparing UTF encodings, record byte counts for the same string and check whether the encoder included a byte-order mark.

### From bytes to model positions

A **token** is one entry in a model's vocabulary. A token ID names the entry. The magnitude of an ID carries no meaning about size or importance. In this example our toy vocabulary keeps the byte entries and adds `go` as 256 and a complete rocket as 259. IDs 257 and 258 stand for intermediate pieces. These are made-up IDs for a lesson. A real tokenizer's learned vocabulary and rules determine the boundaries.

The test for lossless tokenization is an exact round trip. After encoding and decoding valid text, the original string must come back, including whitespace. A screen can hide differences. Two versions of `é` can look identical while one contains a single code point and the other contains a letter and a combining mark.

### Why positions matter

In one head of ordinary causal attention, a position can read itself and earlier positions. A filled square marks an allowed query–key pair. The model predicts the **next** token at each row, so reading its own input is allowed.

```text
8 byte tokens                3 tokens with learned pieces
    keys →                       keys →
    ■ · · · · · · ·              ■ · ·
    ■ ■ · · · · · ·              ■ ■ ·
    ■ ■ ■ · · · · ·              ■ ■ ■
    ■ ■ ■ ■ · · · ·
    ■ ■ ■ ■ ■ · · ·
    ■ ■ ■ ■ ■ ■ · ·
    ■ ■ ■ ■ ■ ■ ■ ·
    ■ ■ ■ ■ ■ ■ ■ ■
    36 allowed pairs             6 allowed pairs
```

For a sequence of length **T**, the rows have 1, 2, …, T allowed pairs. Their sum is **T(T + 1)/2**. The full dense square has **T²** slots. Implementations differ in how many of those slots they compute or store. Neither count predicts end-to-end latency on its own.

Why keep the byte entries? A fixed word list can miss a new name or spelling. Byte entries give us coverage, while frequent chunks can save positions. The trade-off is that a larger vocabulary needs more embedding rows and more possible output scores. We will put numbers on those costs in Sections 04 and 06.

**Explain back.** Keep the same eight bytes but make only `go` a single token wherever it occurs. The rocket still uses four byte tokens. How many input positions and allowed pairs are left? Why could the real speedup differ from the pair-count ratio?

**After we review your prediction**, use the [first worksheet](../homework/01.md). Read §§2.1–2.2, pp. 3–5. You can do both problems in a Python interpreter without installing training dependencies. See [Python's Unicode guide](https://docs.python.org/3/howto/unicode.html) and [UTF-8, §3](https://www.rfc-editor.org/rfc/rfc3629#section-3) for reference.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `unicode1` · p. 3
- [ ] `unicode2` · p. 4

## 02 Learning a vocabulary

[Lecture 1](https://cs336.stanford.edu/lectures/?trace=lecture_01) · [Recording](https://www.youtube.com/watch?v=JuoVZkPBiKk) · [Homework 02](../homework/02.md)

### Who decided that `go` could have one ID?

In Lesson 1 we gave the tokenizer a shortcut for `go`. Where should that shortcut come from? Imagine spending one new vocabulary entry on your training data. A pair appearing a million times is usually a better investment than a pair appearing once.

**Byte-pair encoding (BPE)** starts with one entry for each of the 256 byte values. Training counts neighboring token pairs and makes a new token for the most frequent pair. The old tokens stay available. A rare name or spelling can still fall back to bytes. A token can also contain only part of a UTF-8 character. Recall what happened when we tried to decode part of the emoji in Lesson 1.

### A first merge by hand

Take four separate pieces of text, already split for us. Each row below is a **pre-token**, a span within which we allow merges. We see `tap` twice. Count each neighboring pair twice on that row. There are no spaces or separators in this toy input, and pairs cannot span rows.

```text
Copies    Start           After merge 1     After merge 2
  2       [t][a][p]       [ta][p]           [tap]
  1       [t][a][g]       [ta][g]           [ta][g]
  1       [l][a][g]       [l][a][g]         [l][a][g]
          12 positions    9 positions       7 positions
          256 entries     257 entries       258 entries
```

**Round 1.** The pair `(t, a)` appears three times, twice in `tap` and once in `tag`. The other counts are `(a, p)` twice, `(a, g)` twice and `(l, a)` once. The three occurrences of the winning pair each save one position. Assign `ta` the next free ID, 256 in this example.

**Round 2.** Look at the middle column. The two occurrences of `(a, p)` have disappeared. Their left neighbor is now the token `ta`. The pair `(ta, p)` occurs twice while `(ta, g)`, `(l, a)` and `(a, g)` each occur once. The next new entry is `tap`, ID 257. The vocabulary grew by two entries while the original 12 bytes now take seven positions. Concatenate the bytes inside the boxes to recover the inputs.

**What did training learn?** The vocabulary tells us what each ID contains. The ordered merges record which pairs were joined first. We keep both. Applying the learned merges to unseen text is the subject of Section 03.

**Your turn.** Start again with only the byte tokens. Now `tap` occurs once, `tag` once and `lag` twice. Which pair wins, how often does it occur, and how many positions remain after one merge? Draw the new rows before our next step.

### What changes at corpus scale?

- **Boundaries.** The assignment specifies a regular expression to find real pre-tokens. A space may belong to the following piece. Dropping spaces changes the data. Special markers such as `<|endoftext|>` separate documents. They consume vocabulary entries and stay out of ordinary pair counts.
- **Ties.** At equal frequency Stanford chooses the lexicographically greatest pair of byte strings. Compare the first components, then the second if needed. In the rightmost column above, three pairs tie. Can you identify the next merge?
- **Overlaps.** Slide a two-token window along `[a][a][a]`. You can count two matching windows, yet the middle token can only be used in one replacement. Distinguish the pair count from the positions saved.
- **Cost.** The same original bytes can occupy fewer model positions. A larger vocabulary also costs more embedding rows and output scores. Measure runtime before claiming a speedup. For BPE training itself, consider how much work a full scan of a large corpus would require for each new entry.

**Explain back.** If two workers read disjoint sets of whole documents, what should stay the same about the global pair frequencies and learned merge order? What could go wrong if one worker stops in the middle of a pre-token?

**Lab.** Read §§2.3–2.5. Train from scratch, exercise the official tests, then document the TinyStories and OpenWebText runs with the required timing, memory, profiling and vocabulary observations. Keep the two vocabularies and merge orders separate.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `train_bpe` · p. 9
- [ ] `train_bpe_tinystories` · p. 9
- [ ] `train_bpe_expts_owt` · p. 10

## 03 Encoding a corpus

[Lecture 1](https://cs336.stanford.edu/lectures/?trace=lecture_01) · [Recording](https://www.youtube.com/watch?v=JuoVZkPBiKk)

Learning a vocabulary and using it are separate operations. Once a model has been trained, changing which ID means what also changes which embedding it reads. Even when two encodings decode to the same text, they can present different inputs to a model.

```text
same text     → [s][u][n]     → 3 positions
              → [su][n]       → 2 positions
bytes on disk → tokenizer → token file → batches → accelerator
```

Bytes per token measures compression. Bytes per second measures throughput. A tokenizer that compresses better may run more slowly. At 2 MB/s, 20 MB takes about 10 seconds before overhead. A useful benchmark states which stages and units it includes.

**Explain back.** Why could an arbitrary file read boundary change token IDs? Which tests would catch that even if the text round-trips?

**Lab.** Cover special markers, streaming, persistence and decoding. Compare compression across domains, estimate throughput and justify the storage type you choose for the training and validation streams.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `tokenizer` · p. 11
- [ ] `tokenizer_experiments` · p. 12

## 04 Tensor shapes and hardware costs

[Lecture 2](https://cs336.stanford.edu/lectures/?trace=lecture_02) · [Recording](https://www.youtube.com/watch?v=kuYAsz7zspQ)

A token ID selects a learned row. A linear transformation mixes features. Label every axis before thinking about code. B counts sequences, T counts positions per sequence, D is the model width and H is a new feature width.

```text
IDs          embeddings         linear output
[B,T]   →    [B,T,D]       →    [B,T,H]
 2×3           2×3×4              2×3×5
```

The middle tensor holds 24 values. With two bytes per value its payload is 48 bytes. A view can change how the same storage is indexed. A copy allocates more storage. For a dense multiply, every output mixes D inputs, with roughly two floating-point operations per multiply-add. FLOPs count work. FLOP/s measures a rate. Arithmetic intensity divides work by bytes moved across a specified memory boundary.

**Explain back.** Double T while keeping B, D, H and the vocabulary fixed. Which tensor sizes, parameter counts and multiply costs change? Where could a seemingly free rearrangement lead to a copy?

**Lab.** Read the A1 library restrictions on p. 1 and §§3.1–3.3 before implementing the two modules. Check extra batch dimensions and distinguish the parameters you store from the activations a batch creates.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `linear` · p. 18
- [ ] `embedding` · p. 18

## 05 Residuals, normalization and gates

[Lecture 3](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) · [Recording](https://www.youtube.com/watch?v=lVynu4bo1rY)

A residual stream carries a vector for each token. A block learns an update and adds it to this stream. In a pre-norm block the branch receives a normalized input. The skip path still carries the original signal.

```text
x ──────┬──────────────────────────────→ + → y
        └→ normalize → learned update ──↗
```

Root mean square measures typical magnitude. Scaling all features changes that magnitude. A gated feed-forward layer also learns which transformed features should pass through at each position. A wider branch gives you more capacity but costs more parameters and activations.

**Explain back.** If a branch outputs zero everywhere, what arrives at the next block? Would moving normalization after the addition preserve that reasoning?

**Lab.** Follow §3.4 for RMSNorm and a gated feed-forward layer. Verify shapes, numerical behavior and parameter counts against the handout. Save your predicted effect of moving the normalization for Section 09.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `rmsnorm` · p. 20
- [ ] `positionwise_feedforward` · p. 22

## 06 Position and causal attention

[Lecture 3](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) · [Recording](https://www.youtube.com/watch?v=lVynu4bo1rY)

Attention lets an output depend on other positions. A query asks which positions are useful, a key describes what a position offers and a value supplies the content. Each head builds a weighted combination. Rotary position embeddings (RoPE) rotate feature pairs so relative offsets can influence query–key scores.

```text
             key position
              1  2  3
query 1       ■  ·  ·      Each row distributes its weight
query 2       ■  ■  ·      among the permitted columns.
query 3       ■  ■  ■
```

Softmax turns scores into weights. Giving all allowed scores in a row the same offset leaves their relative weights unchanged. At fixed width, projections grow linearly with T. Dense token-to-token interactions grow quadratically. The output layer asks another question, how much score should each of V vocabulary entries receive?

**Explain back.** Suppose you perturb only the final input token. Which earlier predictions should remain unchanged? Which operations could violate that property?

**Lab.** Complete the remainder of §3. Compare your shapes to the model diagram. Defend the accounting by separating embeddings, projections, feed-forward layers, attention scores and the output head.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `rope` · p. 23
- [ ] `softmax` · p. 24
- [ ] `scaled_dot_product_attention` · p. 24
- [ ] `multihead_self_attention` · p. 25
- [ ] `transformer_block` · p. 26
- [ ] `transformer_lm` · p. 26
- [ ] `transformer_accounting` · p. 27

## 07 Loss and optimizer state

[Lecture 2](https://cs336.stanford.edu/lectures/?trace=lecture_02) · [Recording](https://www.youtube.com/watch?v=kuYAsz7zspQ)

A target with predicted probability 1/2 contributes about 0.693 nats of negative log likelihood. A target at 1/4 contributes about 1.386. Equal multiplicative drops in probability add equal penalties. Averaging the penalties gives the training loss.

```text
scores → loss → gradients → optimizer → new weights
                                ↑            │
                           running state     └→ next step
```

A gradient describes a local direction. An optimizer also controls step size and may retain a history. AdamW keeps moving estimates and applies decoupled weight decay. Those persistent arrays occupy memory even between batches. Precision, warmup and clipping influence stability in different ways.

**Explain back.** Two runs have identical weights and see the same next minibatch. Can their next updates still differ? Identify a state variable that could explain why.

**Lab.** Do the loss, SGD study, AdamW, resource accounting, cosine schedule and clipping tasks in §4. Separate persistent memory from peak temporary memory in your explanation.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `cross_entropy` · p. 29
- [ ] `learning_rate_tuning` · p. 31
- [ ] `adamw` · p. 32
- [ ] `adamw_accounting` · p. 32
- [ ] `learning_rate_schedule` · p. 33
- [ ] `gradient_clipping` · p. 34

## 08 Training, recovery and generation

[Lecture 2](https://cs336.stanford.edu/lectures/?trace=lecture_02) · [Recording](https://www.youtube.com/watch?v=kuYAsz7zspQ)

A training batch turns consecutive tokens into many prediction tasks. The model has to predict a target that comes one position later. A shifted batch makes this easy to inspect.

```text
stream         river   runs   to    sea    .
inputs         river   runs   to    sea
targets                runs   to    sea    .
```

A checkpoint governs what survives an interruption. A sampling policy governs what happens after training. Temperature changes the relative preference among tokens, while nucleus sampling restricts choices by cumulative probability. Changing the sampler can change the output without changing any learned weight.

**Explain back.** A restarted run has the same validation loss immediately after loading but then drifts. What would you compare at the next step? Which variables would you hold fixed to compare two samplers?

**Lab.** Build the training and sampling paths in §§5–6. Begin the experiment log in §7.1 before the first sweep. Test on a tiny batch and inspect a resume before planning a long run.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `data_loading` · p. 34
- [ ] `checkpointing` · p. 36
- [ ] `training_together` · p. 36
- [ ] `decoding` · p. 38
- [ ] `experiment_log` · p. 38

## 09 Ablations and alternative architectures

[Lecture 4](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_04.pdf) · [Recording](https://www.youtube.com/watch?v=cKSwj_qZ8Jg)

An ablation changes one modeling decision and checks what happens. A useful comparison states what stayed fixed. A better final loss at twice the compute can be interesting, but it answers a different question from a win at equal compute.

```text
same initialization policy, data and budget
          ├→ baseline      → learning curve A
          └→ one change    → learning curve B
```

[Lecture 3](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) motivates the architectural controls. Lecture 4 asks whether every token needs every past key or every feed-forward parameter. Local, sparse and recurrent attention change how a position gets context. A mixture of experts routes tokens to a subset of networks. A model can have many stored parameters and use relatively few per token. Uneven routing or communication can still dominate elapsed time.

**Explain back.** If one expert receives almost every token, why might a cluster of otherwise identical GPUs run slowly? What would falsify that diagnosis?

**Lab.** Complete §7.2 onward, including the TinyStories loss target (at most 1.45 per token under the stated setup), samples, ablations, OpenWebText comparison and timed improvement. Report the workload and hardware alongside the curves. Treat any demonstration of reduced scope as a rehearsal. MoE implementation is outside the A1 requirements.

**A1 homework** · [Handout](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf)

- [ ] `learning_rate` · p. 40
- [ ] `batch_size_experiment` · p. 41
- [ ] `generate` · p. 42
- [ ] `layer_norm_ablation` · p. 42
- [ ] `pre_norm_ablation` · p. 43
- [ ] `no_pos_emb` · p. 43
- [ ] `swiglu_ablation` · p. 43
- [ ] `main_experiment` · p. 45
- [ ] `leaderboard` · p. 45

[Continue to Make training efficient](02-systems.md)
