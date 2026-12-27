# CS336 · Language Modeling from Scratch

**Start with [01 · Text, bytes and tokens](lessons/01-basics.md#01-text-bytes-and-tokens)**  ·  [Unicode homework](homework/01.md)  ·  [BPE homework](homework/02.md)  ·  [Progress](PROGRESS.md)  ·  [Recordings and handouts](SOURCES.md)

Use [CS336 Desk](desk/README.md) to try Python expressions and write answers alongside the lesson. Once it is running, [open the editor](http://127.0.0.1:6336/).

Open the [interactive attention lab](lessons/attention-lab.html) locally in your browser. GitHub shows the source. All the section notes include diagrams you can read directly on GitHub.

A self-study path through [Stanford CS336, Spring 2026](https://cs336.stanford.edu/). One question connects the course. **What does it cost to turn a piece of text into a useful prediction, and how would you know?**

```text
raw text → token IDs → Transformer → next-token scores → loss
                           ↑                              │
                           └── updated weights ← gradients ┘
```

A training step follows the loop. Generating a response follows the top line up to the scores, picks a token, and repeats with the new context. We will measure the work in both directions.

## Course map

| Sections | Lessons | Stanford lectures | Assignment |
| --- | --- | --- | --- |
| 01–09 | [Build a language model](lessons/01-basics.md) | 1–4 | [A1 · Basics](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf) |
| 10–15 | [Make training efficient](lessons/02-systems.md) | 5–8 | [A2 · Systems](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) |
| 16–18 | [Budget training and inference](lessons/03-scaling.md) | 9–11 | [A3 · Scaling](https://github.com/stanford-cs336/assignment3-scaling/blob/03e9372992e913061b9e78b5cfcb62ad8a87de35/cs336_assignment3_scaling.pdf) |
| 19–23 | [Build a pretraining dataset](lessons/04-data.md) | 12–14 | [A4 · Data](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf) |
| 24–30 | [Teach and evaluate reasoning](lessons/05-post-training.md) | 15–19 | [A5 · Alignment and reasoning RL](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf) |

The 30 sections are our teaching sequence. Stanford's schedule overlaps lectures and assignments. We split dense lectures, connect the pieces by assignment, and revisit topics when you need them. The [section checklist](PROGRESS.md) links straight to each lesson. The five handouts set the work, including their subparts, restrictions, written answers, plots, tests and experimental budgets. Coaching exercises are labeled **Practice**. The [safety supplement](lessons/05-post-training.md#optional-safety-supplement) is optional.

## How we will work

1. **Predict.** Start with a question or a small trace. Commit to an answer before running anything. Include the units, even for a rough guess.
2. **See it.** I will draw the data movement, walk through a different example and explain the math. If a step is unclear, we'll change the representation and try again.
3. **Explain it back.** Apply the idea to an unfamiliar case. I'll identify where your reasoning holds, ask a follow-up about the first gap and help you test your revision.
4. **Do the homework.** You write the code and answers. Bring your reasoning, test output, a trace or a plot. I'll review it against the handout and ask you to explain any surprising result.
5. **Revisit.** We'll start the next section by recalling a previous result. A section is complete when you can explain it independently and defend your evidence. A passing test alone can miss a broken assumption.

Stanford expects Python, PyTorch, basic ML, probability, calculus, linear algebra and familiarity with memory hierarchies. We'll check those as they arise. If a prerequisite is rusty, we'll work a smaller example and return to the same problem.

## Your workspace

- **This folder** contains the study material. The earlier attempt lives outside it.
- **`work/assignment1-basics/`** is the clean Stanford starter on the original machine. The official handout is `cs336_assignment1_basics.pdf`. Its title page says Spring 2026, version 26.0.3. The starter README still says 2025.
- **`work/answers/`** holds your local answers and experiments. Desk creates missing worksheets from the tracked [Unicode](homework/01.md) and [BPE](homework/02.md) templates. The entire `work/` directory is ignored so drafts, code and experiment files stay local. On another machine, unpack the [same starter archive](https://codeload.github.com/stanford-cs336/assignment1-basics/tar.gz/a158843b20107949f1a8d7df1b05cd33b9166712) under `work/` with the version suffix removed from the folder name.
- You only need a Python interpreter for the first homework. When we reach the corpus experiments, use raw TinyStories and OpenWebText files if available. Keep new tokenizers, tokens and runs separate from previous work.

## What counts as evidence

Use the [course policy](https://cs336.stanford.edu/) and the starter's agent guidance. I can explain concepts, discuss API behavior, review your attempts and suggest diagnostics. You own each solution. Keep the original tests intact, write your own checks separately, and avoid looking at earlier solutions. Some later starters include staff implementations of earlier work.

For each assignment, assemble the requested typeset write-up and code bundle locally. For experiments, log the question, hardware, configuration, seed, measurement units, result and interpretation. Mark a CPU rehearsal, a smaller run and a full specification run distinctly. GPU traces, distributed results, and validation targets need real measurements. See [compute and access](SOURCES.md#compute-and-access) before planning those runs. This track has no Stanford deadlines, grades or automatic submissions.

To resume, say **“Continue CS336 from PROGRESS.md”** and include your latest attempt if you have one.
