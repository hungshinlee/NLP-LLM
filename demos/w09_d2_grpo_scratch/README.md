<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W9 · Demo 2 — GRPO by hand: the advantage, the identity, and how large $G$ should be (slides p53–p58)

GRPO replaces the critic with the other $G - 1$ answers to the same prompt. This demo writes that out in full, with no RL library: the pinned version of `mlx-lm` has no reinforcement-learning command, and the few lines that make up the method are the point.

- **(a), live.** Five lines compute the advantage of each of $G$ answers to one prompt: the group mean, the group standard deviation (dividing by $G$), subtract, divide. Then the update direction is computed in two ways from the same per-answer gradients — the definition, $\frac{1}{G}\sum_i \hat{A}_i\,\nabla\log\pi_{\boldsymbol{\theta}}(y_i \mid x)$, and the identity derived on the slide for binary rewards, $s_r\,(\overline{\nabla}_{+} - \overline{\nabla}_{-})$ — and the norm of the difference is printed.
- **(b), rehearsed and replayed.** A hand-written loop — sample, verify, advantage, **one** update per batch of rollouts — is run at $G \in \{2, 4, 8, 16\}$ with the number of rollouts per step held fixed at 64, and then once more for each of four switches.

## What is being measured

| | |
|---|---|
| Task | Integer arithmetic generated on the spot (`grpo.make_problem`). The rehearsal used level L3: three two-digit numbers joined by $+$, $-$, $\times$, with a single digit (2–9) on the right of each $\times$. Every step draws new problems from a seed derived from the step number, so nothing can have been memorised; a fixed set of 128 evaluation problems is excluded from training. The level was meant to make the starting model right three to five times in ten; at L3 it was right 54% of the time on 512 probe answers and 63% on the evaluation set. |
| Verifier | `reward_strict`: 1 if the **last number** in the answer equals the result, otherwise 0. |
| Model | `Qwen/Qwen3-1.7B-Base` (bf16, Apache-2.0) with last week's adapter C from demo 1 — the adapter that taught the base model the chat format and to stop. This is $\pi_{\text{ref}}$. |
| What is trained | A new LoRA bypass (`grpo.Bypass`, rank 16, `scale 20`) stacked on the seven linear layers of every block. Its $\mathbf{B}$ starts at zero, so the policy at step 0 is exactly $\pi_{\text{ref}}$; everything else is frozen. |
| Sampling | $G$ answers per prompt at temperature 1, at most 96 new tokens (with 48, 28% of the answers at this level were cut off), 64 sequences at a time through `mlx-lm`'s `BatchGenerator`. Each of the $G$ copies of a prompt is prefilled separately. |
| The update | $\hat{A}_i = (r_i - \bar{r})/s_r$ with $s_r$ the standard deviation dividing by $G$. Loss $= -\frac{1}{P}\sum_{\text{prompts}}\frac{1}{G}\sum_i \frac{\hat{A}_i}{\lvert y_i \rvert}\log\pi_{\boldsymbol{\theta}}(y_i \mid x)$, one forward and backward pass over the batch, one Adam step, constant learning rate. One update per batch of rollouts means the ratio is 1 and the clip never acts; there is no KL term ($\beta = 0$) and no gradient clipping. |
| The $G$ sweep | 64 rollouts per step in every run, so $G = 2, 4, 8, 16$ means 32, 16, 8, 4 prompts per step. |
| The switches | Each once, at $G = 8$: do not divide by $s_r$; divide each answer's log-probability by a constant instead of by its own length; drop silent groups and draw new prompts to replace them; LoRA rank 1 instead of 16. |
| Silent groups | A group is silent when all $G$ answers are right or all are wrong: its advantages are all zero. Measured over every group sampled, next to $p^{G} + (1-p)^{G}$ with $p$ each step's measured training accuracy, averaged over steps. The formula assumes every prompt has the same $p$. If every group in a step is silent, the step does no forward or backward pass at all. |
| Accuracy | On the fixed evaluation problems, two sampled answers each (256 rollouts, fixed sampling seed), before training, every 25 steps and at the end. The standard error of one such number is about 0.03 near 0.5 and smaller near 1; with one seed, differences of a few hundredths are not read as differences. |
| Time | Seconds per step spent sampling and spent updating, measured separately. |

Every replay prints the caveat: one 1.7B model, one kind of problem, one seed, a few hundred steps. The demo shows what the switches are, how often a group is silent and where the time goes. **It cannot confirm or refute published results on how to choose $G$**, which were obtained with far larger models and budgets.

## What came out

Rehearsed on 2026-12-01 on an Apple M5 Max (64 GB) with mlx 0.32.2, `mlx-lm` at commit 872ae88 and Python 3.12. The records are in `runs/rehearsal/`.

**Settings fixed by `probe`.** Level L3, at most 96 new tokens, learning rate $5 \times 10^{-6}$. All four learning rates in the probe moved the training accuracy from about 0.6 to above 0.9 within 45 steps.

**(a).** The first seed (20261114) gave a usable prompt at once: 80 + 85 + 71 = 236, with $k = 6$ of $G = 8$ answers right. One of the two wrong answers had computed 236 and then ended with *The final number is 6*: the verifier reads only the last number.

| | value |
|---|---|
| $\bar{r}$, $s_r$ (dividing by $G$) | 0.75, 0.433 |
| `std` dividing by $G - 1$ | 0.463 (ratio 1.069, which is $\sqrt{8/7}$) |
| advantage of a right answer, of a wrong one | +0.577, −1.732 |
| norm of the update, way 1 and way 2 | 234.92 and 234.92 |
| norm of the difference | $2.4 \times 10^{-5}$ (relative $1.0 \times 10^{-7}$) |
| the training loop's single batched pass against way 1 | relative difference 0.021 — bf16 rounding, not the identity failing |

**(b). The task turned out too easy for the comparison it was built for.** At every $G$, accuracy on the fresh problems rose from 0.63 to 0.94–1.00 within the first 25 steps (1,600 rollouts) and stayed there. After that, nine groups in ten or more were silent, and on most steps no group had anything to update.

| $G$ | prompts per step | silent groups, measured | $p^{G} + (1-p)^{G}$ | steps (of 200) with nothing to update | accuracy, start → end | seconds per step: sampling / update (on the steps that had one) |
|---|---|---|---|---|---|---|
| 2 | 32 | 97.4% | 96.2% | 128 | 0.63 → 0.98 | 6.0 / 11.4 |
| 4 | 16 | 95.2% | 92.7% | 132 | 0.63 → 1.00 | 3.8 / 8.1 |
| 8 | 8 | 91.9% | 88.1% | 130 | 0.63 → 1.00 | 4.0 / 6.7 |
| 16 | 4 | 90.8% | 86.9% | 149 | 0.63 → 1.00 | 3.7 / 5.3 |

The measured share of silent groups is above the formula in every row, as it should be when prompts differ in difficulty: the formula is convex in $p$, so spreading $p$ across prompts raises the average.

| switch, each at $G = 8$ | off | on |
|---|---|---|
| divide by $s_r$ — accuracy at the end | 0.992 | 1.000 |
| divide by own length vs. by a constant — length of wrong answers at the end | constant: 57 tokens (4 wrong of 256) | own length: no wrong answers left to measure |
| drop silent groups and draw new prompts — rollouts sampled, accuracy at the end | 12,800, 1.000 | 50,240, 0.996 |
| LoRA rank 1 vs. 16 — training accuracy over steps 1–25, accuracy at the end | rank 1: 0.75, 0.988 | rank 16: 0.91, 1.000 |

What differed was cost and speed, not the end point: drawing replacements for silent groups took 3.9 times the rollouts for the same accuracy, and rank 1 learned more slowly at first. One seed each.

**Along the way.** The answers changed from short statements (*The answer is −103.*) to step-by-step arithmetic (*First, subtract 17 from 54: 54 − 17 = 37. Next, …*), and right answers grew from 37 to 62 tokens on average at $G = 8$. Nothing rewarded the steps; the reward checked only the last number. This is one model on one task — an observation, not evidence for a general claim. At step 200 most answers also began with `</think>` instead of `<think>`: the verifier never looks there.

**What would make the sweep informative**: a harder level (at L6 the starting model is right 12% of the time), a smaller learning rate, or fewer steps. That has not been run.

## Requirements

| | |
|---|---|
| Packages | `mlx`, `mlx-lm` (git commit pinned in `../versions.lock`), `numpy`, `transformers` (tokenizer), `huggingface_hub`. Python 3.11+ for `tomllib` (3.10 works with `tomli`). `replay` and `replay-a` need none of the MLX packages. |
| Model | W8 demo 1 must have been run first (`../w08_d1_sft_base_to_assistant`): its `fetch` downloads the model (about 3.4 GB) and its rehearsal trains adapter C. The adapter weights are not distributed. |
| Device | **Apple silicon** for the real model (MLX on Metal). `./present.sh tiny` runs the whole flow on a small random model without downloading anything, also on Linux with the CPU build of MLX. |
| Time and memory | On the M5 Max, the eight runs took 4.8 hours (20–43 minutes each; the run that draws replacements for silent groups took 94). Sampling took 3.5–6.0 s per step (64 answers at once); an update, on the steps that had one, 5–11 s. MLX reported a peak of 68.4 GB in every run: updating on 64 answers at once is at the limit of a 64 GB machine. (a) peaked at 13 GB. |

## Run it

```bash
cd demos                              # see ../README.md for creating .venv
cd w09_d2_grpo_scratch
./present.sh test                     # no model: the advantage, the identity on random vectors, the verifier
./present.sh tiny                     # the whole flow on a tiny random model (numbers mean nothing)
./present.sh inspect                  # versions, chat template, stop tokens, bypass parameters
./present.sh probe                    # accuracy of the starting model per difficulty level, seconds per step, a small learning-rate probe
./present.sh rehearse                 # (a) with the reference implementation, then the eight runs, then summary.json
./present.sh replay                   # print the tables of (b) from runs/rehearsal/summary.json
./present.sh live --ref               # (a) with the reference implementation
```

To do (a) yourself, fill in the five lines of `advantage()` in `advantage_live.py` and run `./present.sh live`.

## Files

| | |
|---|---|
| `grpo.py` | The hand-written parts: problem generator, verifier, `Bypass`, sampling, `advantages`, `rollout_weights` (four ways of aggregating over tokens), `grpo_loss`. |
| `advantage_live.py` | The skeleton for (a): `advantage()` is empty. |
| `advantage_final.py` | The reference implementation of `advantage()`. |
| `demo.py` | The commands above; `train_run` is the loop. |
| `demo_config.toml` | Model, bypass, difficulty levels, the eight runs, which run fills which table cell. |
| `present.sh` | Entry point; offline by default. |
| `runs/rehearsal/` | The rehearsal (2026-12-01): `inspect.json` and `probe.json`; `identity.json` for (a); one JSON per run with per-step accuracy, the number of right answers in every group, timings, evaluations and the answers to one prompt at the first and last step; `summary.json` with the two tables and the curves. |
