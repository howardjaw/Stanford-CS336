# 05 · Teach and evaluate reasoning

[Course map](../README.md) · [Study record](../PROGRESS.md) · [Assignment 5 PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf) · [Official starter](https://github.com/stanford-cs336/assignment5-alignment/tree/c2734a26308710949fe13226960a1e8cece94b7e)

Connect the reward for one answer to model updates, then compare accuracy, reliability and serving cost.

[24 · Instruction tuning and baselines](#24-instruction-tuning-and-baselines)  ·  [25 · From rewards to a gradient](#25-from-rewards-to-a-gradient)  ·  [26 · Comparing on-policy estimators](#26-comparing-on-policy-estimators)  ·  [27 · Reusing older rollouts](#27-reusing-older-rollouts)  ·  [28 · Testing a new estimator](#28-testing-a-new-estimator)  ·  [29 · Images as model inputs](#29-images-as-model-inputs)  ·  [30 · Guest sessions and systems review](#30-guest-sessions-and-systems-review)

## 24 Instruction tuning and baselines

[Lecture 15](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_15.pdf) · [Recording](https://www.youtube.com/watch?v=2oH6PWPrYFo)

A base model learns to predict text. A mid-training phase can change the distribution of text it sees. Supervised fine-tuning (SFT) teaches from demonstrations. Preference-based training uses judgments between outputs. Reinforcement learning with verifiable rewards uses a checker, such as an answer grader, to score what the model generated.

```text
same question → answer A → parser → grading rule → score
              → answer B → parser → grading rule → score
```

If the parser misses an answer, the reported score can fall even when the model has the right result. First establish what the starting model can do with different prompts. Human preferences and automatic graders each have failure modes. A preference model might overvalue length, while a parser might mostly reward formatting.

**Explain back.** A change raises the fraction of parseable answers from 50% to 80% while accuracy among parseable answers stays at 60%. What can you conclude about the model's reasoning?

**Lab.** Compare the three specified prompts on OLMo-2-0425-1B and GSM8K. Inspect actual generations, separate formatting and correctness, and report the requested error categories. The optional supplement below covers the SFT and preference experiments.

**A5 homework** · [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

- [ ] `prompting_baselines` · p. 7

## 25 From rewards to a gradient

[Lecture 16](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_16.pdf) · [Recording](https://www.youtube.com/watch?v=dIFAi87Ws4E)

Think of the model as a policy. At each step the prefix is the state, the next token is the action and the new prefix is the next state. A rollout is one complete sampled trajectory. A final reward can arrive many decisions after the token that mattered.

```text
                    ┌→ response A → score
one prompt → policy ├→ response B → score
                    └→ response C → score
```

A policy gradient connects rewards to the probabilities assigned to sampled actions. A baseline gives a reference for judging an outcome. Group Relative Policy Optimization (GRPO) compares responses to the same prompt. Each group provides information about relative success. The definition of the baseline matters for variance and can also affect bias.

**Explain back.** Two prompts have the same mean reward. One has a mix of excellent and poor responses, while all responses to the other get the same score. What information can a within-group comparison recover from each?

**Lab.** Work through §4.1 and the on-policy components in §4.2. Defend how positions, masks, probabilities and rewards align on a tiny batch. Use the core GRPO tests. Keep the derivation and implementation in your own words and code.

**A5 homework** · [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

- [ ] `baseline_calcs` · p. 10
- [ ] `tokenize_prompt_and_output` · p. 14
- [ ] `get_response_log_probs` · p. 15
- [ ] `compute_rollout_rewards` · p. 16
- [ ] `compute_group_normalized_rewards_grpo` · p. 17
- [ ] `compute_policy_gradient_loss_on_policy` · p. 19
- [ ] `aggregate_loss_across_microbatch_sequence` · p. 20
- [ ] `grpo_train_step_standard_on_policy` · p. 22

## 26 Comparing on-policy estimators

[Lecture 16](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_16.pdf) · [Recording](https://www.youtube.com/watch?v=dIFAi87Ws4E)

Sampling responses and updating weights compete for the same compute budget. An on-policy run uses samples from the policy being evaluated for the update. The generator and trainer must agree on which parameter version produced the responses.

```text
version k  → sampled responses → scores → update → version k+1
                 ↓
      length, entropy, correctness, time
```

Changing the way a loss is averaged changes which examples carry more influence. A two-token answer and a two-hundred-token answer illustrate the difference between weighting each token equally and weighting each response equally. Reward normalization can similarly change how much a difficult prompt matters.

**Explain back.** Two estimators reach the same mean score. One uses twice as many generated tokens and varies more across seeds. What would you need to choose between them?

**Lab.** Run the standard on-policy check and full baseline, then the learning-rate and prompt studies. Complete §5, including the derivations and the specified comparisons of constant normalization, Dr. GRPO, rejection fine-tuning and MaxRL. Keep the prescribed four seeds for the baseline and variant comparisons. Include uncertainty and representative outputs.

**A5 homework** · [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

- [ ] `grpo_experiments_standard_on_policy` · p. 25
- [ ] `grpo_learning_rate` · p. 26
- [ ] `grpo_prompt_ablation` · p. 26
- [ ] `think_about_length_normalization` · p. 27
- [ ] `compute_group_normalized_rewards_drgrpo` · p. 27
- [ ] `aggregate_loss_across_microbatch_constant` · p. 27
- [ ] `think_about_rft` · p. 28
- [ ] `derive_difficulty_reweightings` · p. 29
- [ ] `think_about_advantage_normalization` · p. 29
- [ ] `compute_group_normalized_rewards_maxrl` · p. 30
- [ ] `grpo_train_step_variants_on_policy` · p. 30
- [ ] `grpo_experiments_variants_on_policy` · p. 31

## 27 Reusing older rollouts

[Lecture 16](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_16.pdf) · [Recording](https://www.youtube.com/watch?v=dIFAi87Ws4E)

An inference worker can generate a large batch while a trainer makes several updates. Later updates then see data produced by older weights. This improves reuse, but the sampling probabilities and current probabilities can drift apart.

```text
generation   policy k → [          batch          ]
training                 update 1 → update 2 → update 3
weights                  k → k+1    k+1 → k+2  k+2 → k+3
```

Importance weighting adjusts how samples count when the distribution changes. Extreme weights can make a few samples dominate. Clipping limits the influence of some changes and can introduce bias. Individual-token and sequence-level comparisons can disagree sharply on a long trajectory.

**Explain back.** A training job gets faster in updates per second after increasing reuse. Validation accuracy per hour gets worse. Give one statistical and one systems measurement that would help explain the discrepancy.

**Lab.** Complete the derivations, token-level and sequence-level objectives, training step and off-policy comparisons in §6. Keep the specified four seeds and log the clipping fraction, stability and variation alongside rewards.

**A5 homework** · [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

- [ ] `derive_surrogate_objectives` · p. 34
- [ ] `compute_policy_gradient_loss_off_policy` · p. 35
- [ ] `think_about_importance_reweighting` · p. 36
- [ ] `compute_policy_gradient_loss_off_policy_gspo` · p. 37
- [ ] `grpo_train_step_off_policy` · p. 37
- [ ] `grpo_experiments_off_policy` · p. 38

## 28 Testing a new estimator

[Lecture 16](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_16.pdf) · [Recording](https://www.youtube.com/watch?v=dIFAi87Ws4E)

A useful experiment isolates a decision. A change in estimator, prompt, sampling temperature and batch size at once makes it hard to tell which factor caused an effect. A result that contradicts a prediction is still evidence when the comparison was controlled.

```text
                     ┌→ unchanged baseline → distribution of outcomes
matched conditions ──┤
                     └→ one changed factor → distribution of outcomes
```

**Explain back.** Your new run wins on one seed and loses on three. What would you report if its average were higher because of a single large gain? Which claim would that evidence leave uncertain?

**Lab.** Propose your own estimator under §7, write the mechanism and falsifiable prediction first, then compare it with a named baseline under matched conditions and multiple seeds. Include plots and preserve negative findings.

**A5 homework** · [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

- [ ] `try_your_own` · p. 38

## 29 Images as model inputs

[Lecture 17](https://cs336.stanford.edu/lectures/?trace=lecture_17) · [Recording](https://www.youtube.com/watch?v=26FtD08ZpOU)

A contrastive model learns a shared representation for images and text. A generative multimodal model can present visual features to a language model alongside text. An image therefore has a cost in positions, much as a string does.

```text
image → patches → vision encoder → projected features ─┐
                                                        ├→ decoder
text  → tokens  → token embeddings ────────────────────┘
```

The diagram describes one design. Other designs use cross-attention or discrete image tokens. With fixed-size non-overlapping patches and no pooling, doubling both image dimensions gives four times as many patches. The increase in total context depends on how many text positions were there to begin with.

**Explain back.** If text occupied most of the original prompt, why would the total number of positions grow by less than four times?

**Practice · connects L17 to A1 and A5.** Sketch a 32×32 image divided into 8×8 patches. Append 12 text tokens. Predict the context change for a 64×64 image with the same patches and text. State how you treat separators and whether all positions share one attention pattern. Stanford does not assign a multimodal implementation in A5.

## 30 Guest sessions and systems review

[Schedule](https://cs336.stanford.edu/) · [Dan Fu recording](https://www.youtube.com/watch?v=9EEm4iMAF5s)

The course ends by bringing the decisions back together. One request passes through a queue, prefill, repeated decoding and response delivery. Accelerating one kernel changes user-visible latency only to the extent that kernel was on the critical path.

```text
arrival → queue → prefill → first token → decode → … → last token
          └──── time to first token ───┘
          └────────── end-to-end latency ─────────────────┘
```

**L18 · Daniel Selsam.** The schedule names the speaker. A public recording or handout could not be verified. The following is an independent review exercise, with no claim about the content of that talk.

**Practice.** Take a verifiable task from A5. Draw the boundary between generation and verification. Describe a case where a high score would fail to establish the capability you care about.

**L19 · Dan Fu.** Use the linked recording to revisit serving from the request down to GPU execution. Pick one performance claim and identify the workload, baseline, hardware and measured quantity behind it.

**Practice.** Return to Section 01. Trace one request from bytes through tokenization, GPU memory, scheduling and generation. Mark one training bottleneck and one serving bottleneck. Defend a change to each with evidence from the course. If evidence is missing, propose a measurement.

**Final review.** Audit all five handouts and close any open subparts or experiments. Keep the code, plots and write-ups together locally. This discussion is our synthesis, separate from Stanford's five assignments.

## Optional safety supplement

[Spring 2026 supplement](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [Lecture 15](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_15.pdf)

A demonstration tells a model what one desired response looks like. A preference pair says which of two responses a judge favors. Direct Preference Optimization (DPO) uses relative probabilities against a reference model to learn from that comparison. A single score cannot describe accuracy, helpfulness and safety equally well.

```text
base model → instruction tuning → preference training
     ↓               ↓                     ↓
  evaluate        evaluate              evaluate
```

**Explain back.** If preference wins rise while factual accuracy falls, which examples would help tell whether the judge rewards style?

**Optional lab.** Follow the supplement's Llama 3.1 8B evaluations and training protocol. Keep these baselines distinct from the required OLMo reasoning runs.

- [ ] `mmlu_baseline` · p. 4
- [ ] `gsm8k_baseline` · p. 5
- [ ] `alpaca_eval_baseline` · p. 6
- [ ] `sst_baseline` · p. 7
- [ ] `look_at_sft` · p. 8
- [ ] `data_loading` · p. 9
- [ ] `sft_script` · p. 11
- [ ] `sft` · p. 11
- [ ] `mmlu_sft` · p. 12
- [ ] `gsm8k_sft` · p. 12
- [ ] `alpaca_eval_sft` · p. 13
- [ ] `sst_sft` · p. 13
- [ ] `red_teaming` · p. 14
- [ ] `look_at_hh` · p. 16
- [ ] `dpo_loss` · p. 17
- [ ] `dpo_training` · p. 17

[Return to the study record](../PROGRESS.md)
