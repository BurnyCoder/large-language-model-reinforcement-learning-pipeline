"""Summary statistics and results files computed from the parsed logs.

Local: turns ``parse_logs.parse_all`` output into ``results/*.csv``/``*.json`` with
deterministic rounding, plus the summary dict that README/figures/site read.
Global: phase 2 of ``python -m analysis.regenerate``. Statistics are descriptive
(training-batch metrics from single runs, one seed); no held-out evaluation exists yet.
"""

import csv
import json
from collections import Counter
import math
import statistics
from pathlib import Path

# Hyperparameters reported "as run" (values come from the TRL config tables in the logs).
SFT_KEYS = ["learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
            "num_train_epochs", "lr_scheduler_type", "max_length", "loss_type", "seed",
            "bf16", "gradient_checkpointing", "use_liger_kernel", "optim"]
GRPO_KEYS = ["learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
             "num_train_epochs", "lr_scheduler_type", "num_generations", "generation_batch_size",
             "max_completion_length", "temperature", "beta", "epsilon", "loss_type",
             "scale_rewards", "seed", "bf16", "gradient_checkpointing", "use_liger_kernel",
             "use_vllm", "optim"]
SFT_COLUMNS = ["loss", "mean_token_accuracy", "grad_norm", "learning_rate", "num_tokens", "epoch"]
GRPO_COLUMNS = ["reward", "reward_std", "frac_reward_zero_std", "loss", "grad_norm",
                "completions/mean_length", "completions/clipped_ratio",
                "rewards/accuracy_reward/mean", "learning_rate", "num_tokens", "step_time", "epoch"]


def r6(x):
    """Round floats to 6 significant digits so regenerated files are byte-stable."""
    return float(f"{x:.6g}") if isinstance(x, float) and math.isfinite(x) else x


def mean_ci(values: list[float]) -> dict:
    """Mean with a normal-approximation 95% CI half-width, 1.96*s/sqrt(n).

    Approximate: consecutive training steps are not independent samples.
    """
    n = len(values)
    mean = statistics.fmean(values)
    half = 1.96 * statistics.stdev(values) / math.sqrt(n) if n > 1 else float("nan")
    return {"mean": r6(mean), "ci95": r6(half), "n": n}


def quarters(values: list[float]) -> tuple[dict, dict]:
    """Mean/CI of the first and the last quarter of the logged steps."""
    q = max(1, len(values) // 4)
    return mean_ci(values[:q]), mean_ci(values[-q:])


def cis_overlap(a: dict, b: dict) -> bool:
    """True if two mean +/- ci95 intervals overlap."""
    return a["mean"] - a["ci95"] <= b["mean"] + b["ci95"] and b["mean"] - b["ci95"] <= a["mean"] + a["ci95"]


def signal_model(p: float, g: int, observed: float) -> dict:
    """Zero-advantage probability of a GRPO group under i.i.d. binary rewards.

    With per-completion success probability p and G completions per prompt, the group's
    rewards have zero spread (so every advantage (r - mean) / std is 0, DeepSeekMath eq. for
    outcome supervision, arXiv:2402.03300 Sec. 4.1.2) iff all G succeed or all fail:
    P = p**G + (1 - p)**G. Heterogeneous prompt difficulty raises the true value above this
    (Jensen's inequality: the map is convex in p).
    """
    zero = lambda k: p ** k + (1 - p) ** k
    return {"p_hat": r6(p), "G": g, "predicted_zero_std": r6(zero(g)),
            "predicted_zero_std_G8": r6(zero(8)), "observed_zero_std": r6(observed)}


def rows(run: dict) -> int:
    """Training rows printed in the log's Dataset Information table."""
    return int(run["config"]["Samples"].replace(",", ""))


def planned_steps(run: dict, completions_per_prompt: int) -> int:
    """Expected optimizer steps = rows x epochs / prompts per step (rounded to nearest)."""
    prompts_per_step = sequences_per_step(run["config"]) // completions_per_prompt
    return round(rows(run) * float(run["config"]["num_train_epochs"]) / prompts_per_step)


def throughput(run: dict) -> dict:
    """Wall-clock progress from the last tqdm reading: elapsed, s/step, projected total."""
    p = run["progress"]
    s_per_step = p["elapsed_s"] / p["steps_done"]
    return {"steps_logged": len(run["metrics"]), "steps_progress": p["steps_done"],
            "steps_total": p["steps_total"], "elapsed_h": r6(p["elapsed_s"] / 3600),
            "s_per_step": r6(s_per_step), "pct_done": r6(100 * p["steps_done"] / p["steps_total"]),
            "projected_total_h": r6(s_per_step * p["steps_total"] / 3600)}


def summarize(parsed: dict) -> dict:
    """All headline numbers used by README, figures and the website."""
    sft, grpo, smoke = parsed["sft_prod"], parsed["grpo_prod"], parsed["smoke_test"]
    loss_q1, loss_q4 = quarters([m["loss"] for m in sft["metrics"]])
    acc_q1, acc_q4 = quarters([m["mean_token_accuracy"] for m in sft["metrics"]])
    rewards = [m["reward"] for m in grpo["metrics"]]
    rew_q1, rew_q4 = quarters(rewards)
    gm = grpo["metrics"]
    hw = grpo["config"]
    unscorable = grpo["none_reward"]
    complete = [u for u in unscorable if u["complete"]]
    return {
        "hardware": {k: hw.get(k, "") for k in ["GPU 0", "CUDA Version", "Platform", "Python", "RAM", "CPU Cores"]},
        "smoke_test": {
            "log": smoke["log"], "total_s": smoke["total_s"],
            "n_passed": sum(s["status"] == "PASSED" for s in smoke["stages"]),
            "stages": [{**s, "train_runtime_s": e["train_runtime"], "train_loss": r6(e["train_loss"])}
                       for s, e in zip(smoke["stages"], smoke["train_end"])],
        },
        "sft_prod": {
            "log": sft["log"], **throughput(sft), "alignment_mismatches": sft["alignment_mismatches"],
            "loss_first_quarter": loss_q1, "loss_last_quarter": loss_q4,
            "acc_first_quarter": acc_q1, "acc_last_quarter": acc_q4,
            "train_rows": rows(sft), "planned_steps_check": planned_steps(sft, 1),
            "gpu_memory": sft["gpu_memory"],
            "config": {k: sft["config"].get(k, "") for k in SFT_KEYS},
        },
        "grpo_prod": {
            "log": grpo["log"], **throughput(grpo), "alignment_mismatches": grpo["alignment_mismatches"],
            "reward_first_quarter": rew_q1, "reward_last_quarter": rew_q4,
            "train_rows": rows(grpo), "planned_steps_check": planned_steps(grpo, int(grpo["config"]["num_generations"])),
            "model_generation_config": {k: v for k, v in grpo["generation_config"].items()
                                        if k in ("temperature", "top_p", "top_k", "repetition_penalty")},
            "frac_steps_reward_positive": r6(sum(r > 0 for r in rewards) / len(rewards)),
            "frac_steps_zero_grad": r6(sum(m["grad_norm"] == 0 for m in gm) / len(gm)),
            "mean_frac_reward_zero_std": r6(statistics.fmean(m["frac_reward_zero_std"] for m in gm)),
            "mean_clipped_ratio": r6(statistics.fmean(m["completions/clipped_ratio"] for m in gm)),
            "mean_completion_length": r6(statistics.fmean(m["completions/mean_length"] for m in gm)),
            "reward_cis_overlap": cis_overlap(rew_q1, rew_q4),
            "signal_model": signal_model(statistics.fmean(rewards), int(grpo["config"]["num_generations"]),
                                         statistics.fmean(m["frac_reward_zero_std"] for m in gm)),
            "none_reward_warnings": len(unscorable),
            "none_reward_recovered": len(complete),
            "none_reward_steps": len({u["step"] for u in unscorable}),
            "none_reward_gold_answers": dict(Counter(u["solution"] for u in unscorable).most_common()),
            "gpu_memory": grpo["gpu_memory"],
            "config": {k: grpo["config"].get(k, "") for k in GRPO_KEYS},
        },
        "grpo_attempts": parsed["grpo_attempts"],
        "example": complete[0] if complete else None,
    }


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write rows with a fixed column order (missing keys -> empty cell)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([r6(row.get(c, "")) for c in columns])


def write_results(parsed: dict, summary: dict, results_dir: Path) -> None:
    """Persist raw per-step series and the summary under results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, cols in [("sft_prod", SFT_COLUMNS), ("grpo_prod", GRPO_COLUMNS)]:
        rows = [{"step": i, **m} for i, m in enumerate(parsed[name]["metrics"], start=1)]
        write_csv(results_dir / f"{name}.csv", rows, ["step", *cols])
    write_csv(results_dir / "smoke_test.csv", summary["smoke_test"]["stages"],
              ["stage", "status", "wall_s", "train_runtime_s", "train_loss"])
    write_csv(results_dir / "grpo_attempts.csv", summary["grpo_attempts"],
              list(summary["grpo_attempts"][0].keys()))
    dump = lambda obj, p: p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dump(parsed["grpo_prod"]["none_reward"], results_dir / "grpo_unscorable_samples.json")
    dump(summary, results_dir / "summary.json")


def sequences_per_step(config: dict) -> int:
    """Sequences per optimizer step = per-device batch x gradient accumulation (single GPU)."""
    return int(config["per_device_train_batch_size"]) * int(config["gradient_accumulation_steps"])


def findings(s):
    """Headline findings as short strings (shared by README, card, poster and website)."""
    sft, g, sm = s["sft_prod"], s["grpo_prod"], s["smoke_test"]
    gold = g["none_reward_gold_answers"]
    overlap = "95% CIs overlap" if g["reward_cis_overlap"] else "95% CIs do not overlap"
    works = [
        f"All {len(sm['stages'])} stages (SFT, reward model, DPO, GRPO) run end to end: smoke test "
        f"{sm['n_passed']}/{len(sm['stages'])} passed in {sm['total_s'] / 60:.1f} min.",
        f"Production SFT training loss fell from {sft['loss_first_quarter']['mean']:.3f} ± {sft['loss_first_quarter']['ci95']:.3f} "
        f"(first quarter of logged steps) to {sft['loss_last_quarter']['mean']:.3f} ± {sft['loss_last_quarter']['ci95']:.3f} (last quarter).",
        f"The logs pinpoint a reward bug: all {g['none_reward_warnings']} unscorable GRPO gold answers are "
        + ", ".join(f"'{k}' ({v})" for k, v in gold.items()) + ".",
    ]
    fails = [
        f"No production run finished: SFT reached {sft['pct_done']:.1f}% and GRPO {g['pct_done']:.2f}% of planned steps "
        f"({sft['s_per_step']:.0f} s and {g['s_per_step']:.0f} s per step; PyTorch reserved up to "
        f"{sft['gpu_memory']['reserved_gb_max']:.2f} GB on a {sft['gpu_memory']['total_gb']:.0f} GB GPU).",
        f"GRPO reward {g['reward_first_quarter']['mean']:.3f} → {g['reward_last_quarter']['mean']:.3f} ({overlap}); "
        f"{100 * g['frac_steps_zero_grad']:.0f}% of steps had exactly zero gradient.",
        f"{100 * g['mean_clipped_ratio']:.0f}% of GRPO completions hit the {g['config']['max_completion_length']}-token cap; "
        "no held-out evaluation, baseline or ablation has been run yet.",
    ]
    return works, fails
