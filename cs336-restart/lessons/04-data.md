# 04 · Build a pretraining dataset

[Course map](../README.md) · [Study record](../PROGRESS.md) · [Assignment 4 PDF](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf) · [Official starter](https://github.com/stanford-cs336/assignment4-data/tree/0555bea66369872d912652debf10b115ca0688c8)

Follow a web page into the training set and measure how each data decision affects a held-out model.

[19 · Designing an evaluation](#19-designing-an-evaluation)  ·  [20 · From a crawl to text](#20-from-a-crawl-to-text)  ·  [21 · Choosing what to keep](#21-choosing-what-to-keep)  ·  [22 · Detecting duplicates](#22-detecting-duplicates)  ·  [23 · Measuring the value of data](#23-measuring-the-value-of-data)

## 19 Designing an evaluation

[Lecture 12](https://cs336.stanford.edu/lectures/?trace=lecture_12) · [Recording](https://www.youtube.com/watch?v=JpAxdTWQJxM)

An evaluation measures a particular behavior on a particular distribution. Suppose two models assign the same total probability to a message. One uses two tokens and the other four. The average loss per token changes even when the message probability agrees. For tokenizer comparisons over the same underlying text, a shared unit such as bits per byte can be more informative.

```text
documents → split → training set → fit model
                └→ held-out set → score model
                    ↑
            shared copies can leak across the split
```

Perplexity exponentiates mean negative log probability in nats. Benchmark accuracy asks if an answer was judged correct. A task runner may measure tool use, formatting or persistence as well as reasoning. An average can hide a failure on a smaller slice of the data.

**Explain back.** Can two systems swap rank when you move from overall accuracy to the mean of per-domain accuracies? Construct a tiny example with unequal domain sizes.

**Practice · prepares for A4.** Before processing the crawl, name the required evaluation set, metric, fixed training conditions and one way the comparison could be misleading. Return to this plan in Section 23. This is a class exercise, without its own handout problem.

## 20 From a crawl to text

[Lecture 13](https://cs336.stanford.edu/lectures/?trace=lecture_13) · [Recording](https://www.youtube.com/watch?v=-qm0ln33G24)

The decision to collect a source already changes the training distribution. Compare a book, a technical forum and a crawl of the open web. The same topic may appear in all three, but their formatting, repetition, language and permissions differ. Document how a source was collected and what might be missing.

```text
web response → archived record → HTML → extracted text
                                       ├→ article
                                       └→ repeated site navigation
```

Common Crawl offers different representations. WARC can preserve a web response, including markup. WET contains extracted text. An extractor can accidentally discard a table or preserve a cookie banner. The error becomes a training signal if repeated at scale.

**Explain back.** If a rare character disappears from a page, which intermediate representations would you compare before blaming the tokenizer?

**Lab.** Inspect real records, describe content and extraction artifacts, and implement the requested HTML conversion. Report observations without copying sensitive raw pages into a public repository.

**A4 homework** · [Handout](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf)

- [ ] `look_at_cc` · p. 3
- [ ] `extract_text` · p. 4

## 21 Choosing what to keep

[Lecture 14](https://cs336.stanford.edu/lectures/?trace=lecture_14) · [Recording](https://www.youtube.com/watch?v=5sxHosTLPF8)

Every filter trades useful documents lost against unwanted documents kept. A language classifier, a personal-information masker and a quality classifier make different kinds of decisions. Masking can preserve surrounding context. Dropping a whole document changes the training mixture.

```text
                         true document type
                       useful          unwanted
filter keeps           retained        leakage
filter drops           lost signal     removed
```

A score learned from curated examples can reflect source-specific cues. An exceptionally accurate classifier might simply recognize a website's navigation. Examine errors by domain and language before trusting the output distribution.

**Explain back.** A threshold keeps 90% of pages but only 50% of bytes. What might that reveal about the rejected pages? What would you sample next?

**Lab.** Complete language ID, masking, harmful-content checks, quality rules and classifier training. Include the required human inspections, confidence scores and error discussion. Test on the supplied examples and inspect samples on both sides of decisions.

**A4 homework** · [Handout](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf)

- [ ] `language_identification` · p. 5
- [ ] `mask_pii` · p. 5
- [ ] `harmful_content` · p. 7
- [ ] `gopher_quality_filters` · p. 8
- [ ] `quality_classifier` · p. 9

## 22 Detecting duplicates

[Lecture 14](https://cs336.stanford.edu/lectures/?trace=lecture_14) · [Recording](https://www.youtube.com/watch?v=5sxHosTLPF8)

An exact duplicate line and a near-duplicate page are different units of repetition. Removing a recurring footer might help even if the articles are unrelated. A mirrored article can retain nearly all its text while a few edits defeat exact equality.

```text
page A     [header A] [paragraph 1] [paragraph 2] [footer]
page B     [header B] [paragraph 1] [paragraph 2] [footer]
page C     [header C] [paragraph 9]               [footer]
```

Jaccard similarity measures the size of an intersection divided by the size of the union. MinHash provides a compact estimate for sets of text fragments. Locality-sensitive hashing makes promising pairs easier to find without comparing every document pair. Approximate candidate generation can miss real matches.

**Explain back.** Why can matching exactly on a single repeated line give a very different grouping from comparing complete documents? How would you measure missed matches on a manageable sample?

**Lab.** Complete both deduplication tasks and their tests. Defend the unit of comparison, the similarity threshold, and the trade-off between computation and detection quality.

**A4 homework** · [Handout](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf)

- [ ] `exact_deduplication` · p. 10
- [ ] `minhash_deduplication` · p. 11

## 23 Measuring the value of data

[Lecture 14](https://cs336.stanford.edu/lectures/?trace=lecture_14) · [Recording](https://www.youtube.com/watch?v=5sxHosTLPF8)

Two datasets of equal size need not contain equal amounts of useful information. Sampling proportion, duplication, source quality and synthetic transformations change what the model sees. A larger retained dataset could perform worse if it shifts the mix away from the target domain.

```text
source        raw bytes    retained bytes     model tokens
articles      ▮▮▮▮▮        ▮▮▮▮               ?
forums        ▮▮▮▮▮        ▮▮                 ?
```

The same share of bytes can yield a different share of tokens. Section 03 gave us the missing conversion. A controlled training comparison uses a fixed tokenizer, model, evaluation set and budget. Track how much source data survives and how often the training loop revisits it.

**Explain back.** If the filtered corpus halves but the training token budget is unchanged, what might happen to repetition? How would you disentangle repetition from quality?

**Lab.** Complete §4. Inspect the filtered corpus, tokenize and serialize it in the requested format, then use Stanford's training setup and evaluate on the C4 100 domains split. Report best validation loss and the learning curve. The full reference setup uses eight B200s and 16,384 steps. Keep smaller experiments labeled separately.

**A4 homework** · [Handout](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf)

- [ ] `filter_data` · p. 13
- [ ] `inspect_filtered_data` · p. 14
- [ ] `tokenize_data` · p. 15
- [ ] `train_model` · p. 16

[Continue to Teach and evaluate reasoning](05-post-training.md)
