# LLM RL: a memory-efficient language-model post-training pipeline (SFT · Reward · DPO · GRPO)

A complete, memory-efficient pipeline for training language models with supervised fine-tuning and
reinforcement learning, built on [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl)
from Hugging Face and developed on a single **8 GB laptop GPU**. One command runs four standard
post-training stages: supervised fine-tuning (SFT), reward modeling, Direct Preference Optimization
(DPO) and Group Relative Policy Optimization (GRPO). Every run is logged, and every number,
table and figure below is regenerated from the committed logs by one CPU-only command.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![TRL](https://img.shields.io/badge/TRL-0.26.0+-green.svg)

**Interactive results:** <https://burnycoder.github.io/large-language-model-reinforcement-learning-pipeline/>
(zoomable charts, example browser) · **Poster:** [`docs/figures/poster.png`](docs/figures/poster.png)

![Summary card: what works and what doesn't, with SFT loss and GRPO reward curves](docs/figures/summary_card_x.png)

<p align="center"><img src="docs/figures/training_curves.gif" alt="Animated SFT training loss and GRPO accuracy reward over optimizer steps" width="720"></p>

<!-- AUTO:tldr -->
**Status in one line:** the 4-stage smoke test passes (4/4 stages, 3.3 min); production SFT ran 17.6% of its plan and its training loss went down; production GRPO ran 0.35% of its plan with a reward that stayed near zero. No held-out evaluation, baseline, control or ablation has been run yet, so no claim of improvement over the base models is made.
<!-- /AUTO:tldr -->

**Why this exists.** The recipe behind instruction-tuned chat models is SFT, then a reward model,
then preference optimization (RLHF with PPO in [InstructGPT](https://arxiv.org/abs/2203.02155),
or [DPO](https://arxiv.org/abs/2305.18290)), and, for reasoning, RL with verifiable rewards such as
[GRPO](https://arxiv.org/abs/2402.03300). This repo asks a practical question: *how much of that
recipe can be run end to end on one consumer laptop GPU, and what breaks?* It wires the four TRL
trainers into one pipeline with memory optimizations ([Liger Kernel](https://github.com/linkedin/Liger-Kernel),
gradient checkpointing, bf16), runs a fast smoke test on SmolLM2-135M and production runs on
Qwen2.5-0.5B, and reports what happened, failures included.

**What is new here (and what is not).** The algorithms, trainers, models and datasets are existing
work (cited throughout). The contributions are (1) a working, modular four-stage pipeline with
rich logging for an 8 GB GPU, (2) a log-to-results toolchain that turns console logs into
reproducible tables and figures, and (3) a diagnosis, from the logs, of why GRPO on
`trl-lib/DeepMath-103K` with TRL's `accuracy_reward` gets almost no learning signal at this scale.
In a quick search (2026-12-08) we did not find the Boolean-answer problem documented in the TRL
docs or the DeepMath paper; treat that as unverified rather than as a novelty claim.

---

## Highlights: what works and what doesn't

<!-- AUTO:highlights -->
| ✅ What works | ❌ What doesn't (yet) |
|---|---|
| All 4 stages (SFT, reward model, DPO, GRPO) run end to end: smoke test 4/4 passed in 3.3 min. | No production run finished: SFT reached 17.6% and GRPO 0.35% of planned steps (303 s and 151 s per step; PyTorch reserved up to 10.84 GB on a 8 GB GPU). |
| Production SFT training loss fell from 1.526 ± 0.036 (first quarter of logged steps) to 1.416 ± 0.030 (last quarter). | GRPO reward 0.049 → 0.088 (95% CIs overlap); 74% of steps had exactly zero gradient. |
| The logs pinpoint a reward bug: all 138 unscorable GRPO gold answers are 'Yes' (92), 'No' (24), 'True' (12), 'False' (10). | 64% of GRPO completions hit the 512-token cap; no held-out evaluation, baseline or ablation has been run yet. |

*Evidence type: observations from single training runs (one seed, training batches), not controlled comparisons. Numbers: [`results/summary.json`](results/summary.json).*
<!-- /AUTO:highlights -->

### Scores: method stages vs baselines, controls and ablations

<!-- AUTO:scores -->
| Run | Role | Initial checkpoint | Training data | Steps done / planned | Training-batch metric: first → last quarter of logged steps (mean ± 95% CI) | Held-out eval |
|---|---|---|---|---|---|---|
| SFT, production | method stage | Qwen2.5-0.5B | trl-lib/Capybara | 261 / 1,482 (17.6%) | loss 1.526 ± 0.036 → **1.416 ± 0.030**; token accuracy 0.640 ± 0.006 → 0.657 ± 0.005 | not run |
| Reward model, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/ultrafeedback_binarized | 0 (not reached) | — | not run |
| DPO, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/ultrafeedback_binarized | 0 (not reached) | — | not run |
| GRPO, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/DeepMath-103K | 257 / 73,401 (0.35%) | accuracy reward 0.049 ± 0.024 → 0.088 ± 0.027 (CIs overlap) | not run |
| SFT, smoke test | pipeline check | SmolLM2-135M-Instruct | 10 samples | 10 / 10, PASSED | final train_loss 1.838 | n/a |
| Reward model, smoke test | pipeline check | SmolLM2-135M-Instruct | 10 samples | 10 / 10, PASSED | final train_loss 0.892 | n/a |
| DPO, smoke test | pipeline check | SmolLM2-135M-Instruct | 10 samples | 10 / 10, PASSED | final train_loss 0.690 | n/a |
| GRPO, smoke test | pipeline check | SmolLM2-135M-Instruct | 10 samples | 10 / 10, PASSED | final train_loss 0.000 (placeholder length reward) | n/a |
| Untrained Qwen2.5-0.5B-Instruct | baseline | — | — | — | — | **not run** |
| GRPO with random reward | control | — | — | — | — | **not run** |
| GRPO ablations (Liger off, more generations, longer completions) | ablation | — | — | — | — | **not run** |
<!-- /AUTO:scores -->

**In plain words:** the pipeline *runs*. The SFT loss went down on the data it was training on,
which shows the optimizer works but not that the model got better at anything we measured on
held-out data. GRPO did not visibly learn, and the logs show why (next sections). Nothing here is
better or worse than a baseline yet, because **no baseline, control, ablation or held-out
evaluation has been run**. Those runs are the first items of the [to-do list](#to-do).

### Training curves

![SFT training loss and token accuracy per optimizer step](docs/figures/sft_loss_accuracy.png)

![GRPO reward, zero-signal fraction, clipped fraction and completion length](docs/figures/grpo_reward.png)

![Fraction of planned steps completed and seconds per step for the two production runs](docs/figures/progress_vs_plan.png)

### Why GRPO barely learns: three causes visible in the logs

1. **Tiny groups.** GRPO scores each completion against the other completions *for the same
   prompt*: advantage = (reward − group mean) / group std
   ([Shao et al., 2024, §4.1](https://arxiv.org/abs/2402.03300)). With binary rewards and G
   completions per prompt, a group has zero spread, hence zero advantage and zero gradient,
   whenever all G completions are wrong or all are right. Under independent per-completion success
   probability p that happens with probability p^G + (1 − p)^G.
   <!-- AUTO:signal -->
   Plugging in the mean training reward p̂ = 0.0625 and G = 2 predicts that 88.3% of groups carry no signal; the logs show 92.6% (TRL's `frac_reward_zero_std`). The observed value is higher, as expected when prompts differ in difficulty (most prompts are never solved, a few often are). With G = 8 completions the same p̂ would leave 59.7% of groups without signal.
   <!-- /AUTO:signal -->
2. **Truncation.** Most completions are cut off at `max_completion_length`, before a final answer
   (panel c/d above), and a cut-off answer cannot be graded correct.
3. **Unscorable ground truths.** Some gold answers cannot be parsed by
   [math-verify](https://github.com/huggingface/Math-Verify), so TRL's
   [`accuracy_reward`](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py)
   returns `None`. In TRL v0.26.2 (the version the logs match, see [Methodology](#methodology))
   an all-`None` sample is summed to reward 0
   ([`grpo_trainer.py`](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/grpo_trainer.py#L1940)),
   so even a correct "Yes" counts as wrong. Every unscorable gold answer in the run was Boolean:

<!-- AUTO:unscorable -->
| Gold answer | Warnings | Share |
|---|---|---|
| `Yes` | 92 | 66.7% |
| `No` | 24 | 17.4% |
| `True` | 12 | 8.7% |
| `False` | 10 | 7.2% |
| **Total** | **138** | 100% |

135 of the 138 warnings were recovered with full prompt and completion ([`results/grpo_unscorable_samples.json`](results/grpo_unscorable_samples.json)); the other 3 only with the gold answer. TRL prints one unscorable sample per generation batch, so these counts are a lower bound on unscorable samples.
<!-- /AUTO:unscorable -->

### Concrete input, model output and ground truth

<details open>
<summary>One GRPO training sample, verbatim from the log</summary>

<!-- AUTO:example -->
Input prompt (from `trl-lib/DeepMath-103K`, GRPO step 1):

```text
Determine whether there exists an invertible matrix $P$ such that for the quadratic form $Q(v) = v'Av$, where $v = \begin{pmatrix} x & y & z & w \end{pmatrix}$ and $A = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix}$, the expression $Q(Pv)$ equals $x^2 + y^2 - zw$. Assume all terms are in $\mathbb{R}$. Provide a justification for your answer.
```

Ground-truth `solution` column: **`Yes`**

Model output (Qwen2.5-0.5B-Instruct policy, sampled during training):

```text
To determine whether there exists an invertible matrix \( P \) such that \( Q(Pv) = x^2 + y^2 - zw \) for the given quadratic form \( Q(v) = v'Av \) where \( v = \begin{pmatrix} x & y & z & w \end{pmatrix} \) and \( A = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix} \), we need to show that there exists an invertible matrix \( P \) such that \( P^{-1}AP = I \).

Let's start by writing out the expression for \( v'Av \):
\[ v'Av = \begin{pmatrix} x & y & z & w \end{pmatrix} \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix} \begin{pmatrix} x \\ y \\ z \\ w \end{pmatrix} = \begin{pmatrix} xy + zw & yw & zw & wx \end{pmatrix} \begin{pmatrix} x \\ y \\ z \\ w \end{pmatrix} = (xy + zw)x + (yw + zw)z + (zw + zw)w + (wx + zw) \]
This can be simplified to:
\[ v'Av = (xy + zw)x + (yw + zw)z + (zw + zw)w + (wx + zw) = x^2y + xzw + wy^2 + wwz + wyzw + wzw^2 + wxzw + wxz + zwx + zw^2 = x^2(y + 1) + yz(y + 1) + wz(w + 1) + w^2(x + 1) \]
Using the fact that \( v = \begin{pmatrix} x & y & z & w \end{pmatrix} \) implies \( xv = y \), \( yv = z \), \( zv = w \), we have:
\[
```

Reward: TRL's `accuracy_reward` parses the gold answer with math-verify's default LaTeX and expression extractors and returns `None` if nothing is found ([source](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py#L57-L75)). A bare word such as `Yes` contains no mathematical expression, so the parse is empty ([`tests/test_reward_root_cause.py`](tests/test_reward_root_cause.py) checks this for Yes/No/True/False, with numeric answers as a control). TRL v0.26.2 then sums the all-`None` row to a reward of 0, so the sample counts as wrong whatever the model wrote. This is not a one-off: across the run, 138 generation batches (138 of 256 logged steps) contained such a sample.
<!-- /AUTO:example -->

**Checking the ground truth by hand.** With v = (x, y, z, w), Q(v) = vᵀAv = x² + y² + 2zw. The
target x² + y² − zw is congruent to it: both quadratic forms are non-degenerate with signature
(3 positive, 1 negative), because the zw-blocks [[0, 1], [1, 0]] and [[0, −½], [−½, 0]] each have
one positive and one negative eigenvalue. By [Sylvester's law of inertia](https://en.wikipedia.org/wiki/Sylvester%27s_law_of_inertia)
an invertible P exists, so the dataset's answer **Yes** is correct. The model's expansion of vᵀAv
is wrong from its first step, and its output stops mid-formula. So the sample *should* have been
scored 0 even with a working grader. The grader still failed, because it could not read the
gold answer at all.

</details>

More samples: [`results/grpo_unscorable_samples.json`](results/grpo_unscorable_samples.json) and the
example browser on the [interactive page](https://burnycoder.github.io/large-language-model-reinforcement-learning-pipeline/).

---

## Explained two ways

**For everyone.** A language model is first taught to follow instructions by imitating good answers
(SFT). Then a second model learns to score answers the way people would (reward model). The chat
model is then nudged toward answers people prefer (DPO), and finally it practises math problems,
getting a point when its final answer is right (GRPO). This repo does all four on a laptop
graphics card. The plumbing works. The full-size runs were far too slow to finish. And the math
practice mostly failed: the model rarely got answers right, it often ran out of space before
answering, and the automatic grader could not read "Yes"/"No" answers.

**For experts.** Four independent TRL trainers (`SFTTrainer`, `RewardTrainer`, `DPOTrainer`,
`GRPOTrainer`) are run in sequence from pretrained Hub checkpoints (no stage consumes another's
output). GRPO keeps TRL v0.26's defaults: the DAPO loss (token-level normalization over the
global batch, [Yu et al., 2025](https://arxiv.org/abs/2503.14476)), no KL term (`beta` = 0),
group-standardized rewards and PPO-style ratio clipping, with a rule-based math-verify reward and
`transformers` generation (no vLLM); exact values are in [Hyperparameters as run](#hyperparameters-as-run).
All reported metrics are training-batch statistics from single runs with the default seed;
the uncertainty intervals are normal-approximation 95% CIs over logged steps, which ignore the
autocorrelation between steps and are therefore optimistic.

### Glossary

| Term | Plain explanation | Expert explanation | Source |
|---|---|---|---|
| SFT (supervised fine-tuning) | Teach the model by showing it good example answers. | Next-token cross-entropy on (prompt, response) conversations; TRL `SFTTrainer` with `loss_type="nll"`. | [TRL SFT](https://huggingface.co/docs/trl/main/en/sft_trainer) |
| Reward model | A model that gives an answer a score for how good it is. | Sequence classifier with one output, trained with a Bradley-Terry pairwise loss on chosen/rejected pairs. | [InstructGPT](https://arxiv.org/abs/2203.02155), [TRL Reward](https://huggingface.co/docs/trl/main/en/reward_trainer) |
| DPO | Nudge the model toward preferred answers without a separate reward model. | Closed-form RLHF objective: logistic loss on the policy/reference log-ratio margin between chosen and rejected responses. | [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) |
| GRPO | Let the model try several answers per question and reinforce the better ones. | PPO-style clipped policy gradient whose advantage is the reward standardized within the group of completions for one prompt; no value network. | [Shao et al., 2024](https://arxiv.org/abs/2402.03300), [TRL GRPO](https://huggingface.co/docs/trl/main/en/grpo_trainer) |
| `loss_type="dapo"` | A way of averaging the loss so long answers aren't under-weighted. | Token-level loss normalized by active tokens in the global accumulated batch (DAPO). | [Yu et al., 2025](https://arxiv.org/abs/2503.14476) |
| Accuracy reward / math-verify | An automatic grader that checks whether the final answer matches. | `trl.rewards.accuracy_reward`: parses gold and completion with math-verify and returns 1.0/0.0, or `None` if the gold answer is unparseable. | [TRL source](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py), [Math-Verify](https://github.com/huggingface/Math-Verify) |
| `frac_reward_zero_std` | How often all tries at a question got the same score (nothing to learn). | Fraction of generation-batch samples whose group reward std is 0. | [TRL GRPO metrics](https://huggingface.co/docs/trl/main/en/grpo_trainer) |
| `completions/clipped_ratio` | How often the answer was cut off for being too long. | Fraction of completions truncated at `max_completion_length` without EOS. | [TRL GRPO metrics](https://huggingface.co/docs/trl/main/en/grpo_trainer) |
| Mean token accuracy | How often the model's top guess for the next word was right. | Argmax next-token accuracy over non-padded target tokens, logged by `SFTTrainer`. | [TRL SFT](https://huggingface.co/docs/trl/main/en/sft_trainer) |
| Liger Kernel | Faster, leaner building blocks for training. | Fused Triton kernels (RMSNorm, RoPE, SwiGLU, fused linear cross-entropy). | [Hsu et al., 2024](https://arxiv.org/abs/2410.10989) |
| Gradient checkpointing | Save memory by recomputing some steps instead of storing them. | Store a subset of activations and recompute the rest in the backward pass. | [Chen et al., 2016](https://arxiv.org/abs/1604.06174) |
| bf16 | Use smaller numbers to save memory and time. | bfloat16 mixed precision (8-bit exponent, 7-bit mantissa). | [transformers guide](https://huggingface.co/docs/transformers/perf_train_gpu_one) |
| 95% CI | The range the true average probably lies in. | mean ± 1.96·s/√n over logged steps (normal approximation; ignores autocorrelation). | — |

---

## Architecture

```mermaid
flowchart LR
    A["run_all.py<br/>--test | --prod | --grpo"] --> B["smollm2_135m.py<br/>smoke test: 10 steps, 10 samples"]
    A --> C["qwen2.5_0.5b.py<br/>production: full datasets<br/>(--stage sft|reward|dpo|grpo)"]
    B --> P["pipeline.run_pipeline()<br/>run ID, runs/RUN_ID/, run_info.json"]
    C --> P
    P --> S["algorithms/sft.py<br/>trl.SFTTrainer"]
    P --> R["algorithms/reward.py<br/>trl.RewardTrainer"]
    P --> D["algorithms/dpo.py<br/>trl.DPOTrainer"]
    P --> G["algorithms/grpo.py<br/>trl.GRPOTrainer + accuracy_reward"]
    S & R & D & G --> O["runs/RUN_ID/STAGE/<br/>weights, checkpoints,<br/>training_metrics.jsonl, console_output.log"]
    S & R & D & G --> W["W&B / Neptune / TensorBoard<br/>(REPORT_TO)"]
    A --> L["logs/run_all_TIME/*.log<br/>(committed)"]
    L --> AN["python -m analysis.regenerate<br/>(CPU only)"]
    AN --> RES["results/*.csv, summary.json"]
    AN --> FIG["docs/figures/*.png, *.gif"]
    AN --> RM["README AUTO blocks,<br/>docs/data/site_data.json"]
```

**Data flow per stage.** The four stages are run one after another, but each starts from a pretrained
Hugging Face checkpoint. The trained SFT model is *not* the starting point of DPO or GRPO, and the
trained reward model is *not* used by DPO or GRPO:

```mermaid
flowchart TB
    HUB[("Hugging Face Hub")]
    HUB -- "Qwen2.5-0.5B (base) + trl-lib/Capybara" --> SFT["SFT"]
    HUB -- "Qwen2.5-0.5B-Instruct + trl-lib/ultrafeedback_binarized" --> RW["Reward model"]
    HUB -- "Qwen2.5-0.5B-Instruct + trl-lib/ultrafeedback_binarized" --> DPO["DPO"]
    HUB -- "Qwen2.5-0.5B-Instruct + trl-lib/DeepMath-103K" --> GRPO["GRPO"]
    MV["math-verify accuracy_reward<br/>(rule-based, no learned reward)"] --> GRPO
    SFT --> O1["Qwen2.5-0.5B-SFT/"]
    RW --> O2["Qwen2.5-0.5B-Reward/"]
    DPO --> O3["Qwen2.5-0.5B-DPO/"]
    GRPO --> O4["Qwen2.5-0.5B-GRPO/"]
```

Static rendering of the same architecture (also used in the poster):

![Architecture diagram](docs/figures/architecture.png)

Conference-poster summary of the whole project:

![Poster](docs/figures/poster.png)

---

## Methodology

### Training stages

1. **SFT (Supervised Fine-Tuning)**: teaches the base model to follow instructions on multi-turn conversations.
2. **Reward Model**: trains a model to score response quality from preference pairs.
3. **DPO (Direct Preference Optimization)**: aligns the instruct model with preference pairs, without a reward model.
4. **GRPO (Group Relative Policy Optimization)**: RL with a rule-based correctness reward on math problems.

### Models

| Model | Parameters | `model.safetensors` | License | Used for |
|-------|------------|---------------------|---------|----------|
| [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | 0.49B (494,032,768) | 988 MB | Apache-2.0 | production SFT (base model) |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0.49B (494,032,768) | 988 MB | Apache-2.0 | production Reward / DPO / GRPO |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 135M (134,515,008) | 269 MB | Apache-2.0 | smoke test, all four stages |

Sizes from the Hub model cards and safetensors metadata (checked 2026-12-08). Papers:
[Qwen2.5](https://arxiv.org/abs/2412.15115), [SmolLM2](https://arxiv.org/abs/2502.02737).
SmolLM2's base model lacks a chat template, so the smoke test uses the Instruct model for SFT too
([`smollm2_135m.py`](smollm2_135m.py)).

### Datasets

| Dataset | Train rows | Format | Used by | Source paper |
|---------|-----------|--------|---------|--------------|
| [trl-lib/Capybara](https://huggingface.co/datasets/trl-lib/Capybara) | 15,806 (+200 test) | multi-turn `messages` | SFT | — |
| [trl-lib/ultrafeedback_binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) | 62,135 (+1,000 test) | `chosen` / `rejected` pairs | Reward, DPO | [Cui et al., 2023](https://arxiv.org/abs/2310.01377) |
| [trl-lib/DeepMath-103K](https://huggingface.co/datasets/trl-lib/DeepMath-103K) | 97,870 (+5,152 test) | `prompt` + `solution` | GRPO | [He et al., 2025](https://arxiv.org/abs/2504.11456) (upstream [zwhe99/DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K), MIT) |

Row counts from the [datasets-server size API](https://datasets-server.huggingface.co/size?dataset=trl-lib/DeepMath-103K)
(checked 2026-12-08). Only the `train` splits are used; the `test` splits are untouched and are the
natural held-out sets for the planned evaluations.

### Hyperparameters as run

Read from the TRL argument tables printed at the start of each production log (so they reflect
what actually ran, not what the code says today):

<!-- AUTO:hyperparams -->
| Argument (as logged) | SFT, production | GRPO, production |
|---|---|---|
| `learning_rate` | 2e-05 | 1e-06 |
| `per_device_train_batch_size` | 8 | 2 |
| `gradient_accumulation_steps` | 4 | 4 |
| `num_train_epochs` | 3.0 | 3.0 |
| `lr_scheduler_type` | linear | linear |
| `max_length` | 1024 | — |
| `loss_type` | nll | dapo |
| `seed` | 42 | 42 |
| `bf16` | Yes | Yes |
| `gradient_checkpointing` | Yes | Yes |
| `use_liger_kernel` | Yes | Yes |
| `optim` | adamw_torch_fused | adamw_torch_fused |
| `num_generations` | — | 2 |
| `generation_batch_size` | — | 8 |
| `max_completion_length` | — | 512 |
| `temperature` | — | 1.0 |
| `beta` | — | 0.0 |
| `epsilon` | — | 0.2 |
| `scale_rewards` | — | group |
| `use_vllm` | — | No |
| sequences per optimizer step | 32 | 8 completions (4 prompts × 2) |
| training rows (logged) | 15,806 | 97,870 |
| planned steps: logged / rows × epochs ÷ prompts per step | 1,482 / 1,482 | 73,401 / 73,402 |
| model `generation_config` printed before sampling | — | repetition_penalty=1.1, temperature=0.7, top_k=20, top_p=0.8 |
<!-- /AUTO:hyperparams -->

`num_train_epochs` comes from the transformers default because `max_steps=-1`; the planned-steps
row checks that the logged step totals equal rows × epochs ÷ prompts per step. The GRPO log also
prints the model's own `generation_config` (Qwen2.5-Instruct's sampling defaults, last row), which
differs from the `temperature` in `GRPOConfig`. Which sampling settings actually applied was not
verified. The TRL version is not printed, but
the log locates its warning at `grpo_trainer.py:1216`, which matches the `logger.warning` call in
[TRL v0.26.2](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/grpo_trainer.py#L1216)
and not v0.26.0, v0.26.1 or v0.27.0.

### Hardware and memory

<!-- AUTO:hardware -->
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU (8.0 GB), CUDA 12.8; host: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39; Python 3.12.3; RAM 15.3 GB; 16 CPU cores (from the system table each log starts with).
- Peak GPU memory printed during training: SFT 5.54 GB allocated / 10.84 GB reserved; GRPO 5.54 GB allocated / 10.23 GB reserved; physical VRAM 8.0 GB.
<!-- /AUTO:hardware -->

Reserved memory above physical VRAM suggests the driver backed allocations with system memory,
a plausible (untested) cause of the slow steps; see [troubleshooting](docs/troubleshooting.md#slow-training).
Details of the three memory optimizations: [docs/memory-optimizations.md](docs/memory-optimizations.md).

### Smoke test (SmolLM2-135M-Instruct, 10 steps per stage)

![Smoke test wall time per stage](docs/figures/smoke_test_durations.png)

<!-- AUTO:smoke -->
| Stage | Status | Wall time (s) | Trainer runtime (s) | Final train_loss |
|---|---|---|---|---|
| SFT | PASSED | 35.2 | 26.1 | 1.838 |
| REWARD | PASSED | 22.7 | 15.2 | 0.892 |
| DPO | PASSED | 93.5 | 86.2 | 0.690 |
| GRPO | PASSED | 46.6 | 39.0 | 0.000 |
| **Total** | 4/4 passed | 198.0 | | |

Source: [`run_all_20260111_064032`](logs/run_all_20260111_064032/smollm2_135m_output.log). The smoke-test GRPO stage uses a placeholder reward (completion length / 100, [`algorithms/grpo.py`](algorithms/grpo.py)), so its loss says nothing about math ability.
<!-- /AUTO:smoke -->

### Evaluation

No evaluation beyond training-batch metrics exists yet. Planned (see [to-do](#to-do)): accuracy
on the held-out `trl-lib/DeepMath-103K` test split for the untrained Instruct model (baseline),
GRPO checkpoints (method) and a random-reward GRPO run (control), with confidence intervals
across seeds. Excluding Boolean-answer items, or grading them by string match, has to be decided
before those runs.

---

## What happens when you run it

1. `run_all.py` parses the flags, creates `logs/run_all_<time>/`, prints a system table (OS, Python,
   GPU, CUDA, RAM) and launches the model script(s) as subprocesses, mirroring their output to
   the terminal, `master_output.log` and `<script>_output.log`.
2. The model script (`smollm2_135m.py` or `qwen2.5_0.5b.py`) imports `cache_config` (Hugging Face
   cache in `./cache/`), builds one `TrainingConfig` per stage and calls `run_pipeline`.
3. `run_pipeline` creates `runs/<YYYYMMDD_HHMMSS_xxxx>/`, writes `run_info.json`, prints every
   config and runs the stages in order (SFT, Reward, DPO, GRPO), catching and reporting a failing
   stage without stopping the rest.
4. Each stage downloads its model and dataset from the Hub (first run only), loads the model (as a
   one-label sequence classifier for the reward model), builds the TRL config from
   `TrainingConfig` and trains. Every step it prints loss, learning rate, gradient norm and GPU
   memory, and appends to `training_metrics.jsonl`. It saves a checkpoint every `save_steps` and
   the final model at the end.
5. GRPO additionally samples completions per prompt, scores them with the reward function and
   logs reward statistics. TRL warns when a sample cannot be scored.
6. A results table with pass/fail and duration per stage closes the run.
7. Afterwards, `python -m analysis.regenerate` (CPU only) parses the committed console logs into
   `results/`, redraws `docs/figures/`, rewrites the AUTO blocks of this README and refreshes the
   data behind the interactive page.

---

## Features

- **Four post-training stages in one pipeline**: SFT, reward modeling, DPO and GRPO via TRL trainers.
- **Memory efficient**: Liger Kernel, gradient checkpointing and bf16 on by default (effect not ablated here; see [docs](docs/memory-optimizations.md)).
- **Modular architecture**: algorithms (`algorithms/`), model configs (one file per model) and the pipeline runner are separate.
- **Test pipeline**: fast validation of all four stages with SmolLM2-135M-Instruct.
- **Single-stage runs**: `--grpo` or `qwen2.5_0.5b.py --stage <name>`.
- **Experiment tracking**: TensorBoard, Weights & Biases and Neptune via `REPORT_TO` (Neptune's [hosted service discontinued 2026-03-05](https://docs.neptune.ai/transition_hub) after its acquisition by OpenAI; the `neptune` option needs an existing self-hosted Neptune server).
- **Rich console output**: progress bars, tables and color-coded messages via [Rich](https://rich.readthedocs.io/).
- **GPU memory monitoring**: allocated/reserved/total GPU memory printed every step.
- **Unique run IDs**: timestamped IDs (`YYYYMMDD_HHMMSS_xxxx`) prevent overwrites.
- **Comprehensive logging**: metrics to JSONL, an events log, full console capture, and per-run logs committed to git.
- **Reproducible reporting**: `python -m analysis.regenerate` rebuilds every results file, figure, README table and the website data from the logs; tested with pytest.
- **Interactive results page**: Plotly site on GitHub Pages (`docs/index.html`).

### Technologies

[PyTorch](https://pytorch.org/) · [TRL](https://github.com/huggingface/trl) ·
[Transformers](https://github.com/huggingface/transformers) · [Datasets](https://github.com/huggingface/datasets) ·
[Accelerate](https://github.com/huggingface/accelerate) · [PEFT](https://github.com/huggingface/peft) ·
[Liger Kernel](https://github.com/linkedin/Liger-Kernel) · [Math-Verify](https://github.com/huggingface/Math-Verify) ·
[Rich](https://github.com/Textualize/rich) · [psutil](https://github.com/giampaolo/psutil) ·
[TensorBoard](https://www.tensorflow.org/tensorboard) · [Weights & Biases](https://wandb.ai/) ·
[Neptune](https://docs.neptune.ai/) ([hosted service discontinued 2026-03-05](https://docs.neptune.ai/transition_hub)) · [python-dotenv](https://github.com/theskumar/python-dotenv) ·
[matplotlib](https://matplotlib.org/) · [Plotly.js](https://plotly.com/javascript/) ·
[pytest](https://pytest.org/) · [uv](https://github.com/astral-sh/uv) · Mermaid diagrams
([rendered natively by GitHub](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams)).

---

## Requirements

### Hardware

- NVIDIA GPU. Developed on an 8 GB laptop GPU (the earlier claim of "6 GB+" has not been verified: peak *allocated* memory in the logs is below 6 GB, but *reserved* memory exceeded the card, see [Hardware and memory](#hardware-and-memory))
- 8GB+ system RAM recommended
- 20GB+ disk space for models and checkpoints (production config keeps up to 12 checkpoints per stage, `SAVE_TOTAL_LIMIT` in [`qwen2.5_0.5b.py`](qwen2.5_0.5b.py))
- The analysis/figures step needs **no GPU**.

### Software

- Python 3.10+
- CUDA 11.8+ or CUDA 12.x
- Linux or WSL2 recommended (the logged machine is listed under [Hardware and memory](#hardware-and-memory))

### Dependencies

trl, transformers, datasets, accelerate, peft, torch, tensorboard, liger-kernel, math_verify, rich,
psutil, wandb, neptune, python-dotenv; for the analysis: matplotlib, pytest
([`requirements.txt`](requirements.txt); versions are lower bounds, not pins).

## Installation

### Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/BurnyCoder/large-language-model-reinforcement-learning-pipeline.git
cd large-language-model-reinforcement-learning-pipeline

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/BurnyCoder/large-language-model-reinforcement-learning-pipeline.git
cd large-language-model-reinforcement-learning-pipeline

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Analysis only (CPU, no CUDA needed)

```bash
uv venv && uv pip install matplotlib pytest
python -m analysis.regenerate   # rebuild results/, docs/figures/, README tables, site data
python -m pytest tests          # parser tests on the committed logs
```

### System Dependencies

Install CUDA toolkit (required for Liger Kernel):

```bash
sudo apt install nvidia-cuda-toolkit
```

### Environment

Copy `.env.example` to `.env` for experiment-tracking keys and `REPORT_TO` (default without `.env`:
`wandb` only; use `REPORT_TO=none` to train without accounts). Details: [docs/configuration.md](docs/configuration.md#environment-variables).

## Quick Start

### Run Test Pipeline (Fast Validation)

Test the entire pipeline with SmolLM2-135M-Instruct (10 steps per stage; the logged run's duration is in the [smoke-test table](#smoke-test-smollm2-135m-instruct-10-steps-per-stage)):

```bash
python run_all.py --test
```

### Run Production Pipeline

Train with Qwen 2.5 0.5B models (expect days per stage on an 8 GB laptop GPU; see [Highlights](#highlights-what-works-and-what-doesnt)):

```bash
python run_all.py --prod
```

### Run Both Pipelines

```bash
python run_all.py
```

### Run GRPO Only

Skip SFT/Reward/DPO and run only the GRPO stage on Qwen 2.5 0.5B:

```bash
python run_all.py --grpo
```

### Run Individual Model Pipelines

```bash
# Test pipeline (SmolLM2-135M)
python smollm2_135m.py

# Production pipeline (Qwen 2.5 0.5B), optionally a single stage
python qwen2.5_0.5b.py
python qwen2.5_0.5b.py --stage dpo
```

## Configuration, monitoring and outputs

- **Configuration** ([docs/configuration.md](docs/configuration.md)): adding a model config, custom datasets, `GRPOExtraConfig` (defaults `num_generations=2`, `max_completion_length=512`, custom reward functions), environment variables.
- **Monitoring and outputs** ([docs/outputs-and-monitoring.md](docs/outputs-and-monitoring.md)): console dashboard, TensorBoard (`tensorboard --logdir runs`, only if `REPORT_TO` includes `tensorboard`), W&B/Neptune, the `runs/<id>/` layout and the files each stage writes.
- **Troubleshooting** ([docs/troubleshooting.md](docs/troubleshooting.md)): OOM, slow training, import errors, GRPO reward stuck at 0.

## Project Structure

```
.
├── algorithms/              # Training algorithm implementations
│   ├── __init__.py          # Module exports
│   ├── base.py              # TrainingConfig dataclass + shared utilities
│   ├── sft.py               # Supervised Fine-Tuning
│   ├── reward.py            # Reward Model Training
│   ├── dpo.py               # Direct Preference Optimization
│   └── grpo.py              # Group Relative Policy Optimization (+ GRPOExtraConfig)
├── utils/                   # Logging and visualization utilities
│   ├── __init__.py          # Module exports
│   ├── logging.py           # Rich console output, callbacks, progress tracking
│   └── run_id.py            # Run ID generation and directory management
├── analysis/                # CPU-only: logs -> results, figures, README tables, site data
│   ├── regenerate.py        # One command: python -m analysis.regenerate
│   ├── parse_logs.py        # Parse console logs (metrics, configs, warnings)
│   ├── summary.py           # Statistics + results/*.csv|json
│   ├── figures.py           # docs/figures/*.png|gif (incl. summary card, poster)
│   └── readme_tables.py     # README AUTO blocks + docs/data/site_data.json
├── tests/                   # pytest tests for the analysis
├── logs/                    # Committed console logs of every run (source of all numbers)
├── results/                 # Generated: per-step CSVs, summary.json, unscorable samples
├── docs/                    # Documentation, figures and the GitHub Pages site (index.html)
├── reports/reviews/         # Fact-check / audit notes
├── LICENSE                  # MIT
├── cache_config.py          # HuggingFace cache directory configuration
├── pipeline.py              # Runs all algorithms for a given config
├── qwen2.5_0.5b.py          # Qwen 2.5 0.5B production configs
├── smollm2_135m.py          # SmolLM2-135M test configs (fast validation)
├── run_all.py               # Main entry point
├── requirements.txt         # Python dependencies
└── .env.example             # Environment variable template
```

---

## Run matrix

### Completed runs (from `logs/`)

<!-- AUTO:runs -->
| Log | Script / stages | Model | Steps | Wall time | Outcome |
|---|---|---|---|---|---|
| [`run_all_20260111_064032`](logs/run_all_20260111_064032/smollm2_135m_output.log) | `run_all.py --test`: SFT, Reward, DPO, GRPO | SmolLM2-135M-Instruct | 10 per stage | 3.3 min | 4/4 passed |
| [`run_all_20260111_215028`](logs/run_all_20260111_215028/qwen2.5_0.5b_output.log) | `run_all.py --prod`: SFT (then Reward, DPO, GRPO) | Qwen2.5-0.5B | 261 / 1,482 | 22.0 h | stopped by hand during SFT |
| [`run_all_20260113_063151`](logs/run_all_20260113_063151/qwen2.5_0.5b_output.log) | `run_all.py --grpo`: GRPO only | Qwen2.5-0.5B-Instruct | 257 / 73,401 | 10.8 h | stopped by hand |
<!-- /AUTO:runs -->

### GRPO configurations tried before the long run

![Seconds per step of each GRPO configuration tried](docs/figures/grpo_attempts.png)

<!-- AUTO:attempts -->
| Run (`logs/run_all_…`) | `num_generations` | `max_completion_length` | per-device batch | Liger | Last step | s/step (last tqdm reading) |
|---|---|---|---|---|---|---|
| `20260112_233145` | 4 | 256 | 4 | No | 5 | 66.52 |
| `20260113_050321` | 4 | 256 | 4 | No | 4 | 68.07 |
| `20260113_050954` | 4 | 256 | 4 | No | 19 | 70.52 |
| `20260113_053536` | 8 | 2560 | 8 | No | 0 | — |
| `20260113_053743` | 4 | 512 | 4 | No | 1 | 79.45 |
| `20260113_054943` | 4 | 2048 | 4 | Yes | 1 | 180.96 |
| `20260113_060505` | 3 | 2048 | 3 | Yes | 1 | 203.85 |
| `20260113_061433` | 3 | 1024 | 3 | Yes | 1 | 124.33 |
| `20260113_062016` | 3 | 512 | 3 | Yes | 1 | 64.72 |
| `20260113_062432` | 2 | 512 | 2 | Yes | 2 | 100.1 |
| `20260113_062951` | — | — | — | — | 0 | stopped before the config was printed |
| `20260113_063151` | 2 | 512 | 2 | Yes | 257 | 140.45 |
<!-- /AUTO:attempts -->

The sequence matches the commits that lowered GRPO memory (`num_generations` 4 → 3 → 2,
`max_completion_length` 2048 → 512, Liger enabled). The logs do not record why each attempt was
stopped.

### Planned runs

<!-- AUTO:planned -->
| # | Run | Role | Model / init | Data | Differs from completed runs by | Eval |
|---|---|---|---|---|---|---|
| 1 | Untrained Qwen2.5-0.5B-Instruct | baseline | Hub checkpoint | DeepMath-103K test split | no training | accuracy (math-verify + Boolean string match), 95% CI |
| 2 | GRPO, fixed reward | method | Qwen2.5-0.5B-Instruct | DeepMath train, Boolean items filtered or string-graded | reward fix, G ≥ 4, longer completions, fixed step budget | same as 1, ≥ 3 seeds |
| 3 | GRPO, random reward | control | as 2 | as 2 | reward replaced by Bernoulli(p̂) | same as 1 |
| 4 | GRPO ablations | ablation | as 2 | as 2 | Liger off; G ∈ {2, 4, 8}; `max_completion_length` ∈ {512, 1024} | same as 1 |
| 5 | Chained SFT → DPO | method variant | SFT output | UltraFeedback | DPO initialized from the SFT checkpoint | reward-model win rate on UltraFeedback test |
<!-- /AUTO:planned -->

## To-do

- [ ] Evaluate the untrained Instruct model on the held-out DeepMath test split (baseline row of the scores table).
- [ ] Fix the GRPO reward for Boolean gold answers (filter them, or grade them with math-verify 0.9.0's `StringExtractionConfig(strings=("Yes", "No", "True", "False"))`; in a CPU check it graded "the final answer is Yes" correctly but extracted nothing from `oxed{Yes}`, so boxed answers need extra handling), then rerun GRPO with more completions per prompt and a fixed step budget.
- [ ] Add a random-reward GRPO control and the ablations in the planned-runs table; ≥ 3 seeds for confidence intervals.
- [ ] Find out why steps take minutes (test the sysmem-fallback hypothesis; try vLLM generation; profile).
- [ ] Add `resume_from_checkpoint` so long runs survive restarts.
- [ ] Optionally chain stages (SFT → DPO/GRPO) and use the trained reward model.
- [ ] Pin dependency versions (the logs match TRL v0.26.2, but `requirements.txt` only gives lower bounds).
- [ ] Upload trained checkpoints to one Hugging Face collection.

## Reproducibility and limitations

- **Single runs, one seed, training metrics only.** No result here generalizes beyond these runs;
  nothing is a held-out or controlled comparison.
- **Incomplete runs.** Both production runs were stopped by hand long before their planned end.
- **No checkpoint resume.** The trainers are called without `resume_from_checkpoint`, so an interrupted
  run restarts from step 0 ([docs](docs/outputs-and-monitoring.md#output-structure)).
- **Seed not set in code.** The logged `seed` is the transformers default; no run varied it, so seed
  sensitivity is unknown.
- **Unpinned dependencies.** The logged GRPO run matches TRL v0.26.2; other versions handle
  `None` rewards differently: current TRL main (checked 2026-12-08) marks an all-`None` sample as
  NaN, leaves it out of the group baseline and sets its advantage to 0
  ([`grpo_trainer.py` on main](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py)).
- **Approximate CIs.** Consecutive steps are autocorrelated, so the ±95% intervals are too narrow.
- **Regeneration.** `python -m analysis.regenerate` is deterministic: on unchanged logs it
  reproduces `results/`, `docs/figures/`, the README AUTO blocks and `docs/data/site_data.json` byte for byte.

## References

- [TRL Documentation](https://huggingface.co/docs/trl/index)
- [TRL GitHub Repository](https://github.com/huggingface/trl)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [GRPO Paper (DeepSeekMath)](https://huggingface.co/papers/2402.03300): Shao et al., 2024, arXiv:2402.03300
- [DPO Paper](https://huggingface.co/papers/2305.18290): Rafailov et al., 2023, arXiv:2305.18290
- [DAPO](https://arxiv.org/abs/2503.14476): Yu et al., 2025, arXiv:2503.14476
- [InstructGPT / RLHF](https://arxiv.org/abs/2203.02155): Ouyang et al., 2022, arXiv:2203.02155
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel): Hsu et al., 2024, [arXiv:2410.10989](https://arxiv.org/abs/2410.10989)
- [Gradient checkpointing](https://arxiv.org/abs/1604.06174): Chen et al., 2016, arXiv:1604.06174
- [UltraFeedback](https://arxiv.org/abs/2310.01377): Cui et al., 2023, arXiv:2310.01377
- [DeepMath-103K](https://arxiv.org/abs/2504.11456): He et al., 2025, arXiv:2504.11456
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115): Qwen team, 2024, arXiv:2412.15115
- [SmolLM2](https://arxiv.org/abs/2502.02737): Ben Allal et al., 2025, arXiv:2502.02737
- [Math-Verify](https://github.com/huggingface/Math-Verify)

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the TRL library, transformers ecosystem, and [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) models
- [Qwen Team](https://huggingface.co/Qwen) for the Qwen model family
- [LinkedIn](https://github.com/linkedin/Liger-Kernel) for the Liger Kernel

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
