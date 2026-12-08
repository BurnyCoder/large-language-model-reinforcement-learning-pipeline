# Configuration

How to point the pipeline at other models, datasets and GRPO reward functions, and how to
configure experiment tracking. Back to the [README](../README.md).

## The config dictionary

Each model script (`smollm2_135m.py`, `qwen2.5_0.5b.py`) defines a dict that maps a stage
name (`"sft"`, `"reward"`, `"dpo"`, `"grpo"`) to a
[`TrainingConfig`](../algorithms/base.py) and passes it to
[`run_pipeline`](../pipeline.py). `run_pipeline` runs the stages in dict order. Each stage
loads its own `model_name` from the Hugging Face Hub: **stages do not hand their trained
weights to the next stage**. To chain stages (e.g. DPO on top of the SFT checkpoint), set
the later stage's `model_name` to the earlier stage's output directory.

`TrainingConfig` defaults ([`algorithms/base.py`](../algorithms/base.py)):
`per_device_train_batch_size=8`, `gradient_accumulation_steps=4`, `max_steps=-1` (full
dataset; TRL's `num_train_epochs` default of 3 then applies), `gradient_checkpointing=True`,
`bf16=True`, `use_liger_kernel=True`, `logging_steps=1`, `save_steps=500`,
`save_total_limit=3`, `report_to` from the `REPORT_TO` environment variable (default `wandb`).

## Adding a new model configuration

Create a new file (e.g., `llama_1b.py`):

```python
from algorithms import TrainingConfig
from pipeline import run_pipeline

MODEL = "meta-llama/Llama-3.2-1B"

configs = {
    "sft": TrainingConfig(
        model_name=MODEL,
        output_dir="Llama-1B-SFT",
        dataset_name="trl-lib/Capybara",
        per_device_train_batch_size=4,
        save_steps=500,
        save_total_limit=3,
    ),
    # ... add other algorithms
}

if __name__ == "__main__":
    run_pipeline(configs)
```

Add `import cache_config` at the top (as the existing scripts do) if the Hugging Face cache
should live in `./cache/` ([`cache_config.py`](../cache_config.py) sets `HF_HOME`).

## Using custom datasets

```python
TrainingConfig(
    model_name="your-model",
    output_dir="output",
    dataset_name="your-username/your-dataset",
    # ...
)
```

The dataset must be in the format the stage's TRL trainer expects (see the
[TRL dataset formats guide](https://huggingface.co/docs/trl/main/en/dataset_formats)):
conversational `messages` or `text` for SFT, `chosen`/`rejected` preference pairs for the
reward model and DPO, and a `prompt` column (plus any columns the reward function reads,
such as `solution` for `accuracy_reward`) for GRPO. `max_samples` limits the number of
rows; `dataset_split` selects the split (default `train`).

## GRPO configuration

GRPO supports custom reward functions and generation parameters through
[`GRPOExtraConfig`](../algorithms/grpo.py). Its defaults are `reward_func=None`,
`num_generations=2` and `max_completion_length=512`. The block below is an example
override, not the defaults:

```python
from algorithms.grpo import GRPOExtraConfig

grpo_extra = GRPOExtraConfig(
    reward_func=None,           # None -> trl.rewards.accuracy_reward (math-verify) for real models
    num_generations=4,          # Completions per prompt
    max_completion_length=256,  # Max tokens per completion
)

run_pipeline(configs, grpo_extra=grpo_extra)
```

Reward selection in [`algorithms/grpo.py`](../algorithms/grpo.py): a custom `reward_func`
wins; otherwise models whose name contains `tiny` or `smollm` get a placeholder reward
(`len(completion) / 100`, only for testing the plumbing), and every other model gets
[`trl.rewards.accuracy_reward`](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py).
A custom reward function follows TRL's signature `f(completions, **kwargs) -> list[float | None]`
([TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)). If
`per_device_train_batch_size` is not divisible by `num_generations`, the batch size is
reset to `num_generations`.

Known issue: `accuracy_reward` returns `None` when math-verify cannot parse the dataset's
gold answer. In `trl-lib/DeepMath-103K` this happens for every Yes/No/True/False answer seen
in the logged run (see the README section *Unscorable ground truths*).

## Environment variables

Copy `.env.example` to `.env` (loaded by `python-dotenv` in
[`algorithms/base.py`](../algorithms/base.py)) and configure your API keys for experiment tracking:

```bash
# Weights & Biases
WANDB_API_KEY=your-key
WANDB_PROJECT=llmrl

# Neptune.ai (hosted service discontinued 2026-03-05: https://docs.neptune.ai/transition_hub)
NEPTUNE_API_TOKEN=your-token
NEPTUNE_PROJECT=your-workspace/llmrl

# Which integrations receive metrics (comma-separated). Without .env the default is wandb only.
REPORT_TO=wandb,tensorboard
```

`REPORT_TO` is passed to the trainers' `report_to` argument
([transformers `TrainingArguments`](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments)).
Set `REPORT_TO=none` to train without any tracking account.
