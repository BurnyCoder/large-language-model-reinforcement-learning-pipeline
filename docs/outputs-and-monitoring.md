# Outputs and monitoring

Where each run writes its files and how to watch training live. Back to the [README](../README.md).

## Monitoring training

### Console

Every stage prints a Rich dashboard: system table, config tables, a progress bar, one line
per optimizer step (loss, learning rate, gradient norm, epoch, GPU memory) and the raw
metric dict that transformers prints. `run_all.py` mirrors the whole console into
`logs/run_all_<timestamp>/master_output.log` and one `<script>_output.log` per script.

### TensorBoard

The trainers write TensorBoard event files to `<output_dir>/logs` **only when `REPORT_TO`
contains `tensorboard`** (the default without a `.env` file is `wandb` only; see
[configuration](configuration.md#environment-variables)):

```bash
# Start TensorBoard on all runs
tensorboard --logdir runs

# View in browser
# http://localhost:6006
```

### Weights & Biases and Neptune

With `wandb` / `neptune` in `REPORT_TO` and the API keys in `.env`, metrics stream to those
dashboards in real time through the
[transformers integrations](https://huggingface.co/docs/transformers/main_classes/callback).
Neptune's [hosted service discontinued 2026-03-05](https://docs.neptune.ai/transition_hub) after its acquisition by OpenAI, so `neptune` needs an existing self-hosted Neptune server.

### Training logs

Each pipeline run creates a directory in `runs/` named by a unique run ID
(`YYYYMMDD_HHMMSS_xxxx`, [`utils/run_id.py`](../utils/run_id.py)):

```
runs/
└── 20250111_143052_ab12/     # Unique run ID
    ├── run_info.json         # Run metadata (run_id, started_at, algorithms)
    ├── Qwen2.5-0.5B-SFT/     # SFT output
    ├── Qwen2.5-0.5B-Reward/  # Reward output
    ├── Qwen2.5-0.5B-DPO/     # DPO output
    └── Qwen2.5-0.5B-GRPO/    # GRPO output
```

[`.gitignore`](../.gitignore) excludes every `Qwen*` output folder and every `checkpoint-*`
folder under `runs/` and `logs/`; nothing under `runs/` is committed. The console logs under
`logs/` are committed and are the source of every number in the README
(`python -m analysis.regenerate`).

## Output structure

After training, each algorithm creates:

```
<output_dir>/
├── training.log           # Standard training log
├── console_output.log     # Full Rich console output (tables, progress bars)
├── training_metrics.jsonl # Step-by-step metrics in JSON Lines format
├── training_events.log    # Human-readable event log (start, checkpoints, end)
├── logs/                  # TensorBoard logs (if enabled)
├── checkpoint-<step>/     # Every save_steps, at most save_total_limit kept
├── config.json            # Model config
├── model.safetensors      # Model weights
├── tokenizer.json         # Tokenizer
└── ...                    # Other model files
```

`training_metrics.jsonl` and `training_events.log` come from `DetailedLoggingCallback` in
[`utils/logging.py`](../utils/logging.py); `console_output.log` and `training.log` from
`setup_rich_logging` in the same file.

Resuming: the trainers are called without `resume_from_checkpoint`, so an interrupted run
restarts from step 0. To resume by hand, pass `resume_from_checkpoint=True` to
`trainer.train()` ([transformers docs](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.Trainer.train)).
