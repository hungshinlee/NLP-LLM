<!--
網站英文片段的來源檔（手寫）。scripts/build_weeks.py 依 `<!-- file: X -->` 切段，
寫成 _includes/X，供 syllabus.qmd 與 resources.qmd 引用。

中文原文仍留在 docs/course-outline.md（離線閱讀用的完整大綱，不上網站）；兩邊各自維護。
改了大綱的對應區塊（使用說明、算力帳本、主要教科書、附錄 A、附錄 B、附錄 C、附錄 D）
記得回來同步這裡。首頁的英文課程地圖另存 docs/course-map-en.md（ASCII 對齊敏感，單獨一檔）。
-->

<!-- file: ledger.md -->
## The Compute Ledger: The Course's Shared Coordinate System

You get this in week 1, and each week adds the layer it is responsible for. It is what lets an abstract argument fall back onto a number at any point.

::: {.ledger}

| Where the cost falls | Formula | What actually binds it |
|:---------------------|:-------:|:-----------------------|
| **Training** — one run | $C_{\text{train}} \approx 6ND$ FLOPs; LoRA $\approx 4ND$ | **Compute.** The $6$ is $2$ forward $+\ 4$ backward, per parameter per token. LoRA still runs the backward pass through every layer, but the frozen weights need no gradient of their own (W8) |
| **Optimizer state** — bytes per parameter while training | full fine-tuning $16$ → LoRA $2 + 16N_{\text{LoRA}}/N$ → QLoRA $b_{\text{q}} + 16N_{\text{LoRA}}/N$ | **Capacity.** The $16$ is the textbook account: a bf16 weight and gradient, an fp32 master copy and Adam's two moments (W4). LoRA and QLoRA shrink the trainable part, not the frozen weights or the activations (W8) |
| **Prefill** — once per request | $C_{\text{pre}} \approx 2NL_{\text{in}} + 2\,n_{\text{layer}}L_{\text{in}}^2 d$ FLOPs | **Compute.** The whole prompt goes through together, so the matrices are large enough to keep the GPU busy. The second term is attention's own bill; it matters once $L_{\text{in}} > 12d$ (W3) |
| **Decode** — per generated token | $C_{\text{dec}} \approx 2N + 4\,n_{\text{layer}}Ld$ FLOPs | **Memory bandwidth.** One token's worth of arithmetic against a full read of all $N$ weights and the whole KV cache out of HBM — about one FLOP per byte on either road, at any $L$ (W3) |
| **KV cache** — state carried, not FLOPs | $M_{\text{KV}} = 2\,n_{\text{layer}}\,n_{\text{kv}}\,d_{\text{head}}\,L\,b$ bytes | **Capacity first, then bandwidth.** The leading $2$ is key $+$ value; the whole thing is re-read at every decode step |
| **Long context** — as $L$ grows | KV $\propto L$ · decode's attention side $\propto L$ · prefill's attention side $\propto L^2$ | **All three, in that order.** Past $L \approx 12d$ the $L^2$ term is prefill's main term; the KV cache and the decode step grow linearly with every token kept (W5) |
| **MoE** — the two columns come apart | memory $\propto N_{\text{total}}$, FLOPs $\propto N_{\text{active}}$ | Both, but separately — which is the entire point of the architecture (W6) |
| **Fixed state** — a memory that does not grow | per layer $n_{\text{head}}\,d_{\text{head}}^2\,b$ bytes, with no $L$ in it | **State capacity.** Linear attention and SSMs replace the KV cache with a fixed-size state: smaller than the cache past $L^{\star} = n_{\text{head}}d_{\text{head}}/2n_{\text{kv}}$, but able to hold at most about $d_{\text{head}}$ key–value pairs per head (W6) |
| **Training budget** — how $C$ is split | $N^{*} \propto C^{\beta/(\alpha+\beta)}$, $D^{*} \propto C^{\alpha/(\alpha+\beta)}$ — a fit, not a law | **The loss surface, then the bill.** Compute-optimal is where the two marginal returns are equal; counting inference ($+\,2ND_{\text{inf}}$) moves the optimum to a smaller $N$ and a larger $D$ (W7) |
| **RL** — per prompt, $G$ samples | $2N(L_{\text{in}} + GL_{\text{out}}) + 6NG(L_{\text{in}} + L_{\text{out}})$ FLOPs | **All three.** The first half is sampling, which is decoding and bound by bandwidth; the second is the update, which is training and bound by compute; the group size $G$ multiplies both (W9) |
| **Test time** — per question, $k$ chains | $2N(L_{\text{in}} + L_{\text{out}}) + 4\,n_{\text{layer}}d\,L_{\text{in}}L_{\text{out}} + 2\,n_{\text{layer}}d\,L_{\text{out}}^2/k$ FLOPs; bytes per token $\geq Nb/k + M_{\text{KV}}$ when the $k$ chains share a batch | **Bandwidth, then the examiner.** One long chain costs more than $k$ short ones of the same total length, because it cannot be batched; and extra samples help only as far as something can pick the right one (W10) |
| **Roofline** — which of the two binds | $I = \text{FLOPs}/\text{bytes}$; $I^{*} = F_{\max}/\text{BW}$; $t \geq \max(\text{bytes}/\text{BW},\ \text{FLOPs}/F_{\max})$ | **Decides between compute and bandwidth.** At short context, decoding $B$ sequences together has $I \approx 2B/b_{\text{w}}$, so it stays bandwidth-bound up to $B^{*} = I^{*}b_{\text{w}}/2$; past a context length $L_c$ no batch size gets it out (W11) |
| **Retrieval** — which tokens enter the context | reading $L_{\text{r}}$ retrieved tokens $\approx 2NL_{\text{r}}(1 + L_{\text{r}}/12d)$ FLOPs; index $n\,d_{\text{e}}\,b$ bytes at one vector per passage | **Compute to read, then bandwidth for every token written.** Putting all $L_{\text{all}}$ tokens in instead takes about $(L_{\text{all}}/L_{\text{r}})(1 + L_{\text{all}}/12d)$ times as long to read and $L_{\text{all}}/L_{\text{r}}$ times the KV cache, paid by every sequence separately; retrieval keeps each sequence near $L_c$ (W12) |
| **Agent loop** — $T$ rounds, each adding the tokens the model writes ($\Delta_{\text{a}}$) and the tool returns ($\Delta_{\text{o}}$) | tokens read: $TL_0 + \tfrac{1}{2}T(T-1)(\Delta_{\text{a}} + \Delta_{\text{o}})$ without prefix reuse, $L_0 + (T-1)\Delta_{\text{o}}$ with it; bytes per token written: $Nb_{\text{w}} + M_{\text{KV}}(L_t)$ | **Compute to read, bandwidth to write.** Reusing the prefix turns the reading bill from quadratic in $T$ into linear; nothing removes the cost of writing, which grows with the context. Beside the cost sits reliability: $n$ steps succeed with probability $p^{n}$, and a check that catches a share $\delta$ of the errors raises each step to $p/(p + (1-p)(1-\delta))$ (W13) |
| **Evaluation** — $n$ items, $K$ settings, $R$ repeats | $nKR$ runs, each one prefill and one decode | **The size of the difference you want to resolve.** Halving it takes four times as many items: $n$ grows as one over the square of the difference (W14) |

:::

$N$ parameters · $D$ training tokens · $L_{\text{in}}$ prompt length · $L$ context length so far · $b$ bytes per element ($2$ at FP16) · $n_{\text{kv}}$ key/value heads ($=n_{\text{head}}$ for MHA, $1$ for MQA) · $\alpha, \beta$ the fitted exponents of a loss-vs-$N$, loss-vs-$D$ law (W7) · $N_{\text{LoRA}}$ the trainable LoRA parameters, $b_{\text{q}}$ bytes per quantized weight (W8) · $G$ samples per prompt, $L_{\text{out}}$ output length (W9; in W10 the total over $k$ chains) · $I$ arithmetic intensity, $F_{\max}$ and $\text{BW}$ the machine's two ceilings, $B$ sequences decoded together, $b_{\text{w}}$ bytes per weight (W11) · $L_{\text{r}}$ retrieved tokens read, $d_{\text{e}}$ the embedding width, $n$ passages in the index (W12) · $L_0$ the context before an agent's first round, $L_t$ at round $t$, $n$ steps in a task, $p$ the chance one step is right, $\delta$ the chance a check catches an error (W13) · $n$ items in an evaluation (W14).

**The line worth memorising.** Training and prefill are arithmetic problems; decode and the KV cache are traffic problems. Decode is not short of FLOPs — it is short of bandwidth, and the KV cache is what fills the road. The roofline row is the test that tells the two kinds apart, and most of Part III is an attempt to make the traffic rows cheaper.

Two numbers to work out for yourself, and to revisit as the course goes:

1. **In week 1:** the training FLOPs for a 7B dense model at Chinchilla-optimal ($D \approx 20N$), and how many years that is on a single consumer GPU — an RTX 5070 Ti, say, which is the compute a term project actually has.
2. **At the start of W3:** the KV cache for that model at batch 1, 32k context, FP16 — in GB, against two real ceilings: the 16 GB on that same card, which cannot hold it, and the 64 GB of unified memory the classroom demos run on, which can, at a fraction of a datacenter GPU's bandwidth. **Capacity and bandwidth are two separate limits, and 64 GB relieves only the first — which is the first hint of the roofline in W11.** That number is the shared motivation for W5, W6 and W11. It waits until W3 because the formula only means something once you know what an attention head is; in week 1 the ledger simply lists it.

A third number, working backwards from the MoE activation ratio to why a 2026 flagship is rational at roughly a trillion total parameters and tens of billions active, opens W6 instead — it needs the idea of an active parameter, which arrives that week.

<!-- file: reading-questions.md -->
## Four Questions for Reading a Paper

Handed out in week 1 and used every week after. They are short on purpose — they have to be usable in the ten minutes before a seminar.

1. **Was the baseline actually tuned?** The most common source of illusory progress in this field. W8 (LoRA variants) and W9 (DPO against PPO) both have concrete cases where the improvement shrinks or disappears once the baseline is tuned.
2. **Is the comparison at equal compute?** Iso-FLOPs, iso-parameter and iso-latency are three different comparisons, and they frequently give opposite answers. W6 is built around this.
3. **What is the metric rewarding?** The gap between a metric and the capability it stands for is the subject of W14, but it comes up every week — most sharply in W11, where a quantized model keeps its accuracy while a different set of questions is answered correctly, and where evicting part of the KV cache leaves the task score in place while some instructions are silently ignored.
4. **Is the claim mechanistic or correlational?** "The attention weight is high", "the chain of thought wrote this step", "the reward went up" are all correlational. W3, W10 and W14 are the same error three times over, and the answer is the same each time: ask for an intervention, and ask what the strong baseline does.

<!-- file: textbooks.md -->
## Core Textbooks

| Code | Source | Used for |
|:--|:------------------------------|:------------------|
| **JM3** | Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. **online draft, 2026-08-19 release** (<https://web.stanford.edu/~jurafsky/slp3/>) | The teaching baseline for the whole course. **This release is reorganized into three volumes and 26 chapters**, with Volume I devoted to LLMs |
| **RAS** | Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 (a Traditional Chinese edition exists) | **The primary text for building components by hand.** The labs in W3, W4 and W8 take their skeletons from it |
| **RAS-R** | Raschka, *Build a Reasoning Model (From Scratch)*, Manning | Hand-built material for W9 (GRPO, ch 6–7) and W10 (a verifier, ch 3; chain-of-thought prompting and self-consistency, ch 4; best-of-$N$ and self-refinement, ch 5; distillation, ch 8). It does not cover DPO or budget forcing |
| **XZ** | Xiao & Zhu, *Foundations of Large Language Models*, arXiv:2501.09223 (2025-01, last revised 2025-06) | **An arXiv monograph, not a published book.** Treat it as free lecture notes rather than as a textbook |
| **LLMBook** | 趙鑫、李軍毅、周昆、唐天一、文繼榮, *大語言模型*, 高等教育出版社, 2024 (13 chapters) | The Chinese companion. Its site carries lecture PDFs, code and the original slides on request |
| **BB** | Bishop & Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024 | Prerequisite mathematics and deep-learning background; free online edition |
| **UDL** | Prince, *Understanding Deep Learning*, MIT Press; GitHub **v5.0.3, 2026-02-09**, ch 1–21, CC BY-NC-ND | **The best catch-up text for a class with no prerequisites**: free PDF, notebooks, slides and an answer booklet, and still maintained. The Week 1 handout [*Mathematical Prerequisites* (PDF)](handouts/w01-math-prerequisites.pdf) says which parts of it this course needs |
| **HOLLM** | Alammar & Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 (12 chapters) | A hands-on companion. The visualizations in ch 2 (tokens and embeddings) and ch 8 (RAG) are unusually good. **Its notebooks are written for Colab**, so the backend has to be swapped on the demo machine |
| **ZZM** | Zong, Zhao & Ma, *Natural Language Processing and Large Language Models: Theory, Hands-on Codes, and Case Studies*, Springer Nature Singapore / Tsinghua University Press, **2026** (ISBN 978-981-92-0681-0; **open access**, 400 pages) | **The English companion for W1–W3.** Ch 5 (n-grams, smoothing, perplexity, FNN- and LSTM-based LMs), ch 3 (word2vec, ELMo) and ch 4 (seq2seq through Transformer) line up almost section by section with W1 and W3; ch 2 is the shortest catch-up chapter for anyone arriving without the prerequisites; ch 7 is the only treatment of Chinese word segmentation on this list. **Read it, do not run it** — see the note below |
| **LLMSurvey** | Zhao et al., *A Survey of Large Language Models*, arXiv:2303.18223 (**last revised 2026-03-18**, 144 pages, 1081 references, marked ongoing) | A reference, not a textbook |

### Three things to know about JM3

Checked directly against the Stanford page.

1. **It is still a draft with no print edition** (the site's own answer to "when will the book be finished?" is "don't ask"). **Download and keep the `2026-08-19` release**, because chapter numbers move between releases and this course cites that one.
2. **The structure of the 2026-08-19 release** — the largest improvement since the 2024 version, since pretraining and post-training finally have separate chapters:
   - **Vol I — Large Language Models**: 1 Introduction (rewritten for this release) / 2 **Words and Tokens** / 3 N-gram LM / 4 Logistic Regression & Text Classification / 5 Embeddings / 6 Neural Networks / 7 **Transformers and Pretraining** / 8 **Post-training**
   - **Vol II — Advanced LLM Topics and Tools**: 9 Masked LM / 10 **Interpretability** (incomplete) / 11 **Information Retrieval and RAG** / 12 **Agents "[not written yet]"** / 13 MT / 14 RNNs & LSTMs / 15–17 speech
   - **Vol III — Annotating Linguistic Structure**: 18–26 (POS/NER, parsing, IE, SRL, coreference, discourse, conversation)
3. **W13 has no textbook** — ch 12 *Agents* is unwritten, so that week runs entirely on papers and lecture notes. Ch 10 *Interpretability* is also incomplete; use it with care in W14.

### Two limits on ZZM

1. **The code is on a different stack.** Chapters 7–15 are written entirely in PaddlePaddle / PaddleNLP against Baidu's ERNIE models and AI Studio: the book mentions `paddle` 474 times and `paddlenlp` 123 times, and `torch` and `pytorch` exactly zero times. This course runs on Hugging Face `transformers` with Qwen3, so **ZZM is reading, not lab material**.
2. **Coverage stops around 2023.** Ch 6 compresses instruction tuning and RLHF into a section each, and the substance of W5–W14 — RoPE and long context, MoE and state-space models, scaling laws, DPO and GRPO, reasoning and test-time compute, inference efficiency, RAG, agents, evaluation and interpretability — is simply not in the book.

The authors are candid about the application chapters themselves: ch 1.2 says they demonstrate "the implementation process of the task through a specific example, rather than getting a practical system with the best performance." Read the application chapters in that spirit.

### Deliberately not assigned

Goldberg, *Neural Network Methods for NLP* (2017) and Paaß & Giesselbach, *Foundation Models for NLP* (2023) have both dated badly, and appear only as historical context in W1. Raaijmakers, *Large Language Models* (MIT Press, 2025) is conceptual and social rather than technical — not deep enough for a graduate course. Burkov, *The Hundred-Page Language Models Book* (2025) is too thin to carry the course, but works as pre-reading before week 1.

<!-- file: reading-table.md -->
## One Paper per Week

| Week | Topic | If you read only one |
|:--|:---------------------|:---------------------------------------|
| W1 | From n-grams to seq2seq | Bahdanau et al., *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015 |
| W2 | Tokenization | Tao et al., *Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies*, NeurIPS 2024 (pair with Limisiewicz et al., *Compute Optimal Tokenization*, arXiv:2605.01188) |
| W3 | Attention | Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 — with Jain & Wallace, *Attention is not Explanation* |
| W4 | The full block | Wortsman et al., *Small-scale proxies for large-scale Transformer training instabilities*, arXiv:2309.14322 |
| W5 | Position and long context | Liu et al., *Lost in the Middle*, TACL 12 (2024) |
| W6 | Architecture routes | Du et al., *Kimi Linear*, arXiv:2510.26692 — with Dao & Gu, *Mamba-2* |
| W7 | Pre-training and scaling | Hoffmann et al., *Chinchilla*, NeurIPS 2022 (arXiv:2203.15556), §3 — the three ways of estimating the optimum — with Besiroglu et al.'s replication, in full |
| W8 | SFT and PEFT | Lee et al., *Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning*, arXiv:2602.04998 (an ICML 2026 workshop paper), in full, read as a methodological review, with Def. 3.1, Alg. 1 and the section on reducing intruder dimensions in Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, NeurIPS 2025 |
| W9 | Alignment and RL | Shao et al., *Spurious Rewards: Rethinking Training Signals in RLVR*, ICML 2026 (arXiv:2506.10947), in full, with §4.1 and §4.3 of Wu et al., *Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination*, AAAI 2026 — two explanations of the same result |
| W10 | Reasoning and test-time compute | Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, NeurIPS 2025 (oral; arXiv:2504.13837), in full, with §3 and Appendices A.3–A.4 of Wen et al., *Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs*, ICLR 2026 (arXiv:2506.14245; section numbers are those of v2) — two readings of the same crossing pass@k curves |
| W11 | Inference efficiency | Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 (oral; arXiv:2211.17192), in full, with §3–§4 of Chen et al., *The Pitfalls of KV Cache Compression*, ACL 2026 — one paper proves a speed-up that leaves the distribution unchanged, the other shows a speed-up after which the score holds and the behaviour does not |
| W12 | RAG | Weller et al., *On the Theoretical Limitations of Embedding-Based Retrieval*, ICLR 2026 (arXiv:2508.21038), in full, with §4–§5 of Wallat et al., *Correctness is not Faithfulness in RAG Attributions*, ICTIR 2025 — one paper computes a limit on *finding*, the other shows an illusion in *using*: a correct citation is not evidence that the source was used |
| W13 | Agentic systems | Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, NeurIPS 2025 Datasets and Benchmarks Track (arXiv:2503.13657), in full, with §1–§5 of Debenedetti et al., *Defeating Prompt Injections by Design*, arXiv:2503.18813 (a preprint) |
| W14 | Evaluation and interpretability | Korznikov et al., *Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?*, NeurIPS 2026 Evaluations and Datasets Track (arXiv:2602.14111; read v2) — with Miller, *Adding Error Bars to Evals*, arXiv:2411.00640, §2–§4 (a preprint) |

> **Why these.** The table leans deliberately towards critical work and negative results rather than the paper that first proposed each method. The originals are largely in the textbook — JM3 Vol I covers the spine of W1–W9 — while "here is where this method breaks" has no textbook and is worth far more to a graduate student. If you read one paper for a week, read the critical one.

<!-- file: derivations.md -->
## Derivations and Hand-Built Components

One board derivation and one component per week. Everything is demonstrated in class. The last column says **what each component needs to run on**, not how long it takes: the demo machine has no CUDA. Measured run times for the rehearsed demos — W1–W9, demos 1 and 3 of W10, and W11 (one Apple M5 Max, 64 GB) — are in each demo's README under `demos/`, next to the rehearsal records; nothing here is an estimate.

| Week | At the board | Built by hand | Runs on |
|:--|:--------------------------------|:----------------------------|:------|
| W1 | Cross-entropy as compression; the power-law decay of unseen mass under Zipf–Heaps; the BPTT product and its singular-value bound | — (demos only) | CPU |
| W2 | Vocabulary size inside the scaling law | **BPE training, encoding, decoding** | CPU — tokenizers are hardware-independent |
| W3 | The variance of $q^\top k$ → $1/\sqrt{d_k}$; the KV-cache formula | **Scaled dot-product attention + KV cache** | **CPU** — the gradient check needs `float64`, which Metal does not have |
| W4 | Parameter accounting → $N \approx 12 n_{\text{layer}}d^2$; $C \approx 6ND$ | **A full GPT block, and a tiny model trained** | MPS or CPU. **SDPA on MPS refuses attention dropout** |
| W5 | **RoPE's relative property** in complex form; the phase argument for extrapolation | RoPE and its extrapolation variants | MPS; the long-context demo uses a quantized mid-size model |
| W6 | **The linear-attention associativity identity** → recurrent form; the SSD skeleton | Both algorithms for linear attention | MPS. SSM and hybrid models run on MLX's own Metal kernels |
| W7 | **Chinchilla's first-order condition** (one of the course's three peaks) | A scaling law fitted at small scale | MPS — four or five tiny transformers |
| W8 | LoRA's parameter and memory accounting; the SVD behind intruder dimensions | **LoRA SFT with `mlx_lm.lora`** | MLX. Pointing it at a quantized model gives QLoRA — with MLX's affine 4-bit format, not NF4 |
| W9 | **DPO in four steps** (one of the three peaks): the one-line proof of the closed form, and why $Z(x)$ cancels; policy gradient in three lines, with a baseline; GRPO's identity under a binary reward | **The DPO loss, with five tests; GRPO's advantage, and a numerical check of the identity** | CPU for the tests; MLX for the training runs |
| W10 | **One question sampled $k$ times: three quantities and their three limits** (pass@1; the majority vote, which tends to the mode; pass@k, which tends to the share of questions the model can solve at all); why two pass@k curves cross; serial depth and $q^m$; Snell et al.'s conversion between test-time and pre-training compute | **Budget forcing as two logit actions**; the unbiased pass@k estimator and the majority vote (demo 2, not built yet) | MLX — Qwen3-8B with its thinking mode |
| W11 | **The two roofs of the demo machine and the intensity of decode**, with its two boundaries (batch size and context length); the memory argument of PagedAttention; **the three-line proof that speculative sampling leaves the distribution unchanged**, and the optimal draft length; the error of uniform quantization; the arithmetic of answer flips | **The acceptance rule of speculative sampling** (ten lines and five tests, written live); a measured roofline | MLX (`mlx-lm`); plain numpy for the acceptance rule |
| W12 | **The three parts of BM25**; the optimum of InfoNCE as a probability ratio (with in-batch negatives, a PMI); **a lower bound on the dimension of single-vector retrieval** (sphere packing, three lines); **the three-term decomposition $P(C) = r\,a_{+} + (1 - r)\,a_{0}$**; the probability that chunking cuts an answer; everything-in-context against retrieval on the demo machine | **BM25** (ten lines and five tests, written live); four scorers on one question set; the three terms measured; "edit the cited passage — does the answer follow?" (demos 1 and 2 rehearsed, demo 3 built but not rehearsed yet) | MLX for generation (Qwen3-8B); plain numpy for BM25 and the index |
| W13 | **$p^n$, and what a verifier's miss rate does to it** ($p_{\text{eff}} = p/(p + (1-p)(1-\delta))$); the bill of one agent loop (tokens read are quadratic in the number of rounds without prefix reuse, linear with it); step-by-step masking against the conditional distribution; $1 - (1-\beta)^k$ for an attacker who tries $k$ times | **The constrained-decoding mask** (about fifteen lines, written live); an agent led away by one sentence; the bill of the loop and chained tasks (demos built, not rehearsed yet) | MLX — Qwen3-8B 4-bit, with 0.6B and 1.7B for comparing sizes; the mask's tests in plain Python |
| W14 | **Standard errors and paired differences** ($n_{10}$, $n_{01}$; McNemar; how many items are needed); reporting the best of several runs ($c_K\sigma$); the correction for an LLM judge, $p = (q - r_{-})/(r_{+} - r_{-})$; the recovery score of activation patching; the rule of three | **McNemar and the paired bootstrap**, and **an activation-patching hook** (about a dozen lines each, written live); one model, several scores; an LLM judge's position effect and the correction; a probe against a control task, and a sparse autoencoder against one whose decoder is frozen at random (demos built, not rehearsed yet) | MLX — Qwen3-8B for demos 1 and 2; demo 3 hooks a `transformers` model (Qwen3-0.6B / 1.7B) on MPS or CPU, without TransformerLens |

<!-- file: toolchain.md -->
## Toolchain

**Students need no compute for this course.** It is lectures throughout, and every demo is run live in class on an Apple-silicon laptop with 64 GB of unified memory and **no CUDA** — which is what decides most of this table.

| Purpose | First choice | Notes |
|:------------|:----------------|:--------------|
| Inference for in-class demos | **MLX (`mlx-lm`)**, or llama.cpp / Ollama (GGUF) | Native to Apple silicon. **Unified memory is the real advantage here**: models far larger than 16 GB load comfortably |
| Building components by hand | Plain `torch` (MPS backend, or CPU) | The hand-built labs in W3, W4, W6 and W9 are small enough that MPS — or even CPU — finishes them in minutes |
| Tokenizer experiments | `tokenizers`, `sentencepiece`, `tiktoken` | Pure CPU, hardware-independent. The W2 fertility table |
| Fine-tuning demos | **`mlx_lm.lora`** | W8. QLoRA is not a flag: point `--model` at an already-quantized model and that *is* QLoRA. Adapters are merged back with `mlx_lm.fuse` |
| Evaluation | A small apparatus of our own (plain Python) on top of MLX | W14. Every setting stores a 0 or 1 per item, so two scores can be compared item by item, and the apparatus — prompt, answer extraction, item order — is changed one piece at a time. `lm-evaluation-harness` has **no MLX backend**; the integration lives on the MLX side (`mlx_lm.evaluate`), and the demos do not need it |
| RAG | BM25 written by hand (`bm25s` as the reference in the tests); Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B through `transformers`; plain numpy for the index | W12. The corpus is a few thousand passages — the course's own published slides and pages — so brute-force search is enough: no approximate index and no vector database |
| Interpretability | Plain `torch` forward hooks on a `transformers` model | W14: probes and activation patching on Qwen3-0.6B / 1.7B (probes and sparse autoencoders on MPS, patching on CPU); the hook is written live in about a dozen lines. `transformer-lens` is not used: it declines to auto-select MPS unless `TRANSFORMERLENS_ALLOW_MPS=1`, and currently marks no torch version as MPS-safe |

### What cannot be demonstrated on this hardware

| Not available | Why | What stands in for it |
|:-----------------|:--------|:---------------------|
| `bitsandbytes` 4/8-bit, QLoRA | CUDA only | `mlx_lm.lora` against a quantized model. **But "you cannot do 4-bit in transformers on a Mac" stopped being true in 2026**: transformers now ships a Metal quantization backend built on MLX's kernels |
| `vLLM`'s PagedAttention and continuous batching | Not usable on Apple silicon | W11 teaches the argument and cites the SOSP 2023 numbers. PagedAttention's memory argument was always clearest on a whiteboard |
| **FP8 / NVFP4 measurements** | Apple silicon has no such tensor formats | W7 and W11 cite the figures from the Quartet and NVFP4-pretraining reports |
| FlashAttention, custom Triton kernels | CUDA only | The IO argument in W3 is a board derivation, not an implementation exercise |
| `auto-gptq`, `autoawq` | CUDA | mlx-lm's own AWQ / GPTQ / DWQ / dynamic-quant tools for the "what quantization changes besides perplexity" comparison |
| **`float64`** — finite-difference gradient checks, ill-conditioned linalg | **Metal has no double type.** Not slow; absent | Pin those exercises to the CPU |
| Attention dropout through `scaled_dot_product_attention` | MPS's SDPA refuses `dropout_p > 0.0`, and has no dedicated backward kernel | The hand-built version writes its own dropout — which is one more argument for building it by hand |
| Multi-process `accelerate launch`, DDP | `gloo` and `nccl` do not work with `mps` | Single device only. In-class demos never needed it |
| CPU offload via `device_map="auto"` | **MPS requires the whole model to fit in unified memory** | This is where 64 GB becomes a hard edge: too big is too big, with no automatic fallback |

### Models used in the demos

The demos are not limited to models that fit a 16 GB card, so the sizes are chosen for what each point needs rather than for what is cheap to run:

| Used for | Suggested size | Why it is worth scaling up |
|:-------------|:-------------------|:-------------------------------|
| Hand-built components (W3, W4, W6, W9) | Qwen3-0.6B / 1.7B | Small is the right choice here — the run finishes while the class is still watching |
| **Long-context behaviour (W5)** | A quantized mid-size model | The lost-in-the-middle curve is far more convincing on a real model than on 0.6B |
| **MoE routing (W6)** | A genuine open-weight MoE | No need to simulate with a tiny model plus four experts |
| **Reasoning (W10)** | A mid-size model with a thinking mode | Budget forcing and overthinking only show up on a real reasoning model |
| The 2026 flagships | Read the paper's table | DeepSeek-V4, Kimi K3 and the rest are still out of reach — that has not changed |
