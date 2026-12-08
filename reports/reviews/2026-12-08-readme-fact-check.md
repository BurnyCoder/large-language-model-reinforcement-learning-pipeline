# README fact-check and restructure audit (2026-12-08)

Independent audit of the README before and after restructuring it to the research-README format.
Scope: README.md, docs/*.md, code comments that repeat README claims. No GPU was used. Every
run-derived number in the README is produced by `python -m analysis.regenerate` from the committed
logs in `logs/`, so this file quotes result values only by their key in
[`results/summary.json`](../../results/summary.json).

## 1. Claims checked

| # | Claim (old README or code) | Source checked | Verdict | Action |
|---|---|---|---|---|
| 1 | Diagram `SFT → Reward → DPO → GRPO` (stages chained) | `qwen2.5_0.5b.py`, `smollm2_135m.py`: each stage sets its own Hub `model_name`; `algorithms/grpo.py` uses `trl.rewards.accuracy_reward`, not the trained reward model | **Wrong** | Replaced by an independent-stage Mermaid graph; stated in README and docs/configuration.md |
| 2 | Smoke test takes "~1-2 minutes" | smoke log results table, `summary.json → smoke_test.total_s` | **Wrong** (over 3 min) | Value now generated (AUTO:smoke, AUTO:runs) |
| 3 | "Optimized for 6GB VRAM GPUs" (README + `qwen2.5_0.5b.py` docstring) | Log system table: 8 GB GPU; per-step GPU memory lines: peak reserved above physical VRAM (`summary.json → sft_prod.gpu_memory`, `grpo_prod.gpu_memory`) | **Unverified / contradicted** | Reworded in README, docs and the docstring; reserved > VRAM stated as a hypothesis for slow steps |
| 4 | Liger "60% memory reduction" stated as fact (README + code comment) | [Liger-Kernel README](https://github.com/linkedin/Liger-Kernel): "increase multi-GPU training throughput by 20% and reduces memory usage by 60%" | **Unattributed** vendor claim; not measured here | Attributed with link in docs/memory-optimizations.md and the code comment |
| 5 | GRPO config block `num_generations=4, max_completion_length=256` shown as the config | `algorithms/grpo.py` `GRPOExtraConfig`: defaults 2 / 512 | **Misleading** | Labeled as an example override; real defaults stated |
| 6 | Smoke-test GRPO measures math reward (implicit) | `algorithms/grpo.py`: models containing `tiny`/`smollm` get `len(completion) / 100` | **Undisclosed** | Disclosed in AUTO:smoke, scores table and docs/configuration.md |
| 7 | `git clone <repository-url>`, `cd llmrl` | `git remote -v` | **Placeholder** | Real URL and folder name |
| 8 | Dependency list | `requirements.txt` | `math_verify` missing from README; trailing space in requirements | Fixed both; added analysis deps |
| 9 | Environment variables (keys only) | `algorithms/base.py`: `report_to` from `REPORT_TO`, default `wandb` | **Incomplete** | `REPORT_TO` documented; TensorBoard only receives data if listed |
| 10 | `LICENSE` link | repo tree | **Broken** (no file) | Added MIT text from the [GitHub licenses API](https://api.github.com/licenses/mit) |
| 11 | Comment `# Must match num_generations=3` | `algorithms/grpo.py` default 2; divisibility check resets batch | **Stale** | Comment fixed |
| 12 | SmolLM2-135M-Instruct "~724 MB" | Hub `model.safetensors` metadata | **Wrong** (269 MB, 134.5M params) | Corrected |
| 13 | Qwen2.5-0.5B(-Instruct) "0.5B" / size | Hub safetensors metadata: 494,032,768 params, 988 MB | Correct (rounded) | Exact values added |
| 14 | Dataset sizes | [datasets-server size API](https://datasets-server.huggingface.co/size?dataset=trl-lib/DeepMath-103K): Capybara 15,806/200; ultrafeedback_binarized 62,135/1,000; DeepMath-103K 97,870/5,152 | Old README gave no train/test split | Exact split sizes added; the logs' "Samples" rows match the train splits |
| 15 | "All training scripts log to TensorBoard", `tensorboard --logdir .` | `algorithms/*.py`: `logging_dir = f"{output_dir}/logs"`; `report_to` defaults to `wandb` only | **Conditional**: only with `REPORT_TO` containing `tensorboard` | Condition stated; `--logdir runs` suggested |
| 15b | "NVIDIA GPU with 6GB+ VRAM (RTX 3050, RTX 2060, etc.)" | No log from such a GPU | **Unverified** example list | Dropped; the GPU actually used is listed (AUTO:hardware) |
| 16 | Output structure lists `training_metrics.jsonl`, `training_events.log`, `console_output.log` | `utils/logging.py` (`DetailedLoggingCallback`, `setup_rich_logging`) | Correct | Kept, with source links |
| 17 | Checkpoints are kept / runs resumable (implicit) | `algorithms/*.py`: `trainer.train()` without `resume_from_checkpoint` | **No resume** | Stated as a limitation and to-do |
| 18 | Seeds | Logged `seed` = 42 (transformers default; not set in code) | Not documented | Logged value shown in AUTO:hyperparams |
| 19 | TRL version | Log warning location `grpo_trainer.py:1216` matches `logger.warning` only in [v0.26.2](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/grpo_trainer.py#L1216) | Not documented; requirements give lower bounds only | Inferred version stated with the evidence |
| 20 | (new) All-`None` reward rows become reward 0 | v0.26.2 [L1940](https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/grpo_trainer.py#L1940) `nansum`; main marks them NaN and forces advantage 0 | Verified in source | Stated with links |
| 20b | (new) math-verify cannot parse Boolean gold answers | TRL v0.26.2 [`accuracy_rewards.py` L57-75](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py#L57-L75) returns `None` on an empty gold parse; math-verify 0.9.0 `parse()` with default extractors returns `[]` for Yes/No/True/False and parses `3`, `rac{1}{2}` (control) | Verified by execution (CPU) | [`tests/test_reward_root_cause.py`](../../tests/test_reward_root_cause.py); README example explains the mechanism |
| 20c | (new) `StringExtractionConfig` as a fix | math-verify 0.9.0 with `strings=("Yes","No","True","False")`: grades "the final answer is Yes" correct, extracts nothing from `oxed{Yes}` | Partial fix | To-do states the boxed-answer caveat |
| 21 | (new) Dataset gold answer "Yes" in the shown example is correct | Sylvester's law of inertia: x²+y²+2zw and x²+y²−zw both have signature (3,1) | Verified by hand | Derivation in README |
| 22 | (new) Glossary definitions of `frac_reward_zero_std`, `completions/clipped_ratio`, DAPO normalization | [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer) | Verified (wording checked against the page) | — |
| 23 | (new) vLLM speeds up generation | [TRL vLLM docs](https://huggingface.co/docs/trl/main/en/vllm_integration): `generate` is "the bottleneck" | Verified as TRL's statement; not tested here | Stated as untried |
| 24 | (new) Zero-advantage probability p^G + (1−p)^G | GRPO advantage (r − mean)/std ([Shao et al., 2024, §4.1.2](https://arxiv.org/abs/2402.03300)); i.i.d. binary rewards | Derivation; prediction vs observed in AUTO:signal | Heterogeneity caveat stated |
| 24b | Neptune as a working tracker | [Neptune transition hub](https://docs.neptune.ai/transition_hub): hosted service wound down after 2026-03-05 (OpenAI acquisition); neptune.ai fails TLS verification from this machine | **Outdated** | Shutdown noted in README and docs; example `REPORT_TO` no longer lists `neptune`; code unchanged |
| 25 | arXiv IDs in references | arxiv.org abstract pages | All 10 IDs resolve to the named papers | — |

Also checked: `GenerationConfig` printed in the GRPO log (Qwen defaults: temperature 0.7, top-p 0.8,
top-k 20, repetition penalty 1.1) differs from `GRPOConfig.temperature = 1.0`. Which one applied
was **not** resolved from the logs; the README says so.

## 2. Old README section → new location (nothing dropped)

| Old heading | New location |
|---|---|
| Title, badges | README title, badges (unchanged) |
| Overview | README intro + "Why this exists" (6 GB claim corrected) |
| Project Structure | README "Project Structure" (+ analysis/, tests/, results/, docs/, reports/) |
| Training Pipeline (ASCII diagram) | README "Architecture" (two Mermaid graphs + static PNG; chaining corrected) |
| Training Stages | README "Methodology → Training stages" |
| Features | README "Features" (+ reproducible reporting, interactive page) |
| Requirements: Hardware / Software / Dependencies | README "Requirements" (corrected, + analysis needs no GPU) |
| Installation: uv / pip / System Dependencies | README "Installation" (real URL; + analysis-only install) |
| Quick Start (test / prod / both / GRPO / individual) | README "Quick Start" (+ `--stage`) |
| Models & Datasets | README "Methodology → Models / Datasets" (verified sizes, licenses, papers) |
| Memory Optimizations (Liger / checkpointing / bf16) | docs/memory-optimizations.md (attributed, cited); README links it |
| Configuration (new model / custom datasets / GRPO / env vars) | docs/configuration.md; README summary + link |
| Monitoring Training (TensorBoard / Training Logs) | docs/outputs-and-monitoring.md; README summary + link |
| Output Structure | docs/outputs-and-monitoring.md |
| Troubleshooting (OOM / slow / imports) | docs/troubleshooting.md (+ VRAM-spill and None-reward entries) |
| References | README "References" (+ DAPO, InstructGPT, Liger, UltraFeedback, DeepMath, Qwen2.5, SmolLM2, Math-Verify, checkpointing) |
| Acknowledgments | README "Acknowledgments" (unchanged) |
| License | README "License" + new LICENSE file |

## 3. Statistical and presentation checks

- Every number in README tables, figures, the summary card, poster and the interactive page is read
  from the logs by `analysis/`; `python -m analysis.regenerate` run twice gives byte-identical outputs.
- Figures: one y-axis per panel (no dual axes), axes labeled with units, training-batch metrics
  labeled as such, raw series shown with rolling means, the length-cap line drawn on the
  completion-length panel. Log scales are labeled where used.
- CIs are normal-approximation intervals over logged steps; steps are autocorrelated, so the
  intervals are too narrow. Stated next to every use.
- No baseline, control, ablation or held-out evaluation exists; the scores table shows them as
  "not run" instead of omitting them, and no improvement claim is made.

## 3b. Plan-completion check (2026-12-09)

A second pass against the approved plan found and closed: the example now explains *why* math-verify fails (row 20b); the website gained the run matrix and the ablation row of the scores table; README limitations now state the missing checkpoint resume and the unset seed; tests now assert the last logged steps (SFT 261, GRPO 257); the project-structure listing includes LICENSE. The plan's `results/examples.json` exists as `results/grpo_unscorable_samples.json`.

## 4. Open issues (not fixable without GPU runs)

1. Held-out evaluation of base vs trained models (DeepMath test split).
2. Random-reward control and ablations (Liger, G, completion length), ≥ 3 seeds.
3. Which sampling settings GRPO actually used (GenerationConfig vs GRPOConfig).
4. Cause of the multi-minute steps (sysmem-fallback hypothesis untested).
5. Why each tuning attempt was stopped (not recorded in logs).
