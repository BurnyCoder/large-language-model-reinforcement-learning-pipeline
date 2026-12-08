"""Render the auto-generated README blocks and the website data from the summary.

Local: only text between ``<!-- AUTO:name -->`` and ``<!-- /AUTO:name -->`` markers is
rewritten; everything else in README.md is left byte-identical.
Global: phase 4 of ``python -m analysis.regenerate``; this is what keeps every number in
README.md traceable to ``results/summary.json`` (and from there to a log line).
"""

import json
import re
from pathlib import Path

from analysis.summary import findings, sequences_per_step

LOG_URL = "logs/{}"  # relative links work on GitHub and in a local checkout


def replace_block(text: str, name: str, content: str) -> str:
    """Replace the body of the AUTO block ``name``; raise KeyError if its markers are absent.

    Markers may be indented (e.g. inside a list item); the content is then indented the same
    way so it stays inside that Markdown block.
    """
    n = re.escape(name)
    pattern = re.compile(rf"^(?P<indent>[ \t]*)(?P<open><!-- AUTO:{n} -->).*?(?P<close>\n[ \t]*<!-- /AUTO:{n} -->)", re.S | re.M)
    if not pattern.search(text):
        raise KeyError(f"README has no AUTO block named {name!r}")

    def fill(m):
        body = "\n".join(m["indent"] + line if line else line for line in content.split("\n"))
        return m["indent"] + m["open"] + "\n" + body + m["close"]

    return pattern.sub(fill, text, count=1)


def ci(d: dict, nd: int = 3) -> str:
    """'mean ± ci95' with ``nd`` decimals."""
    return f"{d['mean']:.{nd}f} ± {d['ci95']:.{nd}f}"


def plain(value: str) -> str:
    """Show logged enum reprs like ``SchedulerType.LINEAR`` as the config string ``linear``."""
    return m[1].lower() if (m := re.fullmatch(r"[A-Z]\w+\.([A-Z0-9_]+)", value)) else value


def link(path: str) -> str:
    return f"[`{Path(path).parent.name}`]({path})"


def block_tldr(s: dict) -> str:
    sft, g, sm = s["sft_prod"], s["grpo_prod"], s["smoke_test"]
    return (f"**Status in one line:** the {len(sm['stages'])}-stage smoke test passes "
            f"({sm['n_passed']}/{len(sm['stages'])} stages, {sm['total_s'] / 60:.1f} min); production SFT ran "
            f"{sft['pct_done']:.1f}% of its plan and its training loss went down; production GRPO ran "
            f"{g['pct_done']:.2f}% of its plan with a reward that stayed near zero. No held-out evaluation, "
            "baseline, control or ablation has been run yet, so no claim of improvement over the base models is made.")


def block_highlights(s: dict) -> str:
    works, fails = findings(s)
    lines = ["| ✅ What works | ❌ What doesn't (yet) |", "|---|---|"]
    lines += [f"| {w} | {f} |" for w, f in zip(works, fails)]
    lines.append("")
    lines.append("*Evidence type: observations from single training runs (one seed, training batches), "
                 "not controlled comparisons. Numbers: [`results/summary.json`](results/summary.json).*")
    return "\n".join(lines)


def block_scores(s: dict) -> str:
    sft, g, sm = s["sft_prod"], s["grpo_prod"], s["smoke_test"]
    st = {r["stage"]: r for r in sm["stages"]}
    rows = [
        "| Run | Role | Initial checkpoint | Training data | Steps done / planned | Training-batch metric: first → last quarter of logged steps (mean ± 95% CI) | Held-out eval |",
        "|---|---|---|---|---|---|---|",
        f"| SFT, production | method stage | Qwen2.5-0.5B | trl-lib/Capybara | {sft['steps_progress']:,} / {sft['steps_total']:,} ({sft['pct_done']:.1f}%) "
        f"| loss {ci(sft['loss_first_quarter'])} → **{ci(sft['loss_last_quarter'])}**; token accuracy {ci(sft['acc_first_quarter'])} → {ci(sft['acc_last_quarter'])} | not run |",
        "| Reward model, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/ultrafeedback_binarized | 0 (not reached) | — | not run |",
        "| DPO, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/ultrafeedback_binarized | 0 (not reached) | — | not run |",
        f"| GRPO, production | method stage | Qwen2.5-0.5B-Instruct | trl-lib/DeepMath-103K | {g['steps_progress']:,} / {g['steps_total']:,} ({g['pct_done']:.2f}%) "
        f"| accuracy reward {ci(g['reward_first_quarter'])} → {ci(g['reward_last_quarter'])} ({'CIs overlap' if g['reward_cis_overlap'] else 'CIs separate'}) | not run |",
    ]
    for stage, name in [("SFT", "SFT"), ("REWARD", "Reward model"), ("DPO", "DPO"), ("GRPO", "GRPO")]:
        r = st[stage]
        note = " (placeholder length reward)" if stage == "GRPO" else ""
        rows.append(f"| {name}, smoke test | pipeline check | SmolLM2-135M-Instruct | 10 samples | 10 / 10, {r['status']} "
                    f"| final train_loss {r['train_loss']:.3f}{note} | n/a |")
    rows += [
        "| Untrained Qwen2.5-0.5B-Instruct | baseline | — | — | — | — | **not run** |",
        "| GRPO with random reward | control | — | — | — | — | **not run** |",
        "| GRPO ablations (Liger off, more generations, longer completions) | ablation | — | — | — | — | **not run** |",
    ]
    return "\n".join(rows)


def block_smoke(s: dict) -> str:
    sm = s["smoke_test"]
    rows = ["| Stage | Status | Wall time (s) | Trainer runtime (s) | Final train_loss |", "|---|---|---|---|---|"]
    rows += [f"| {r['stage']} | {r['status']} | {r['wall_s']:.1f} | {r['train_runtime_s']:.1f} | {r['train_loss']:.3f} |" for r in sm["stages"]]
    rows.append(f"| **Total** | {sm['n_passed']}/{len(sm['stages'])} passed | {sm['total_s']:.1f} | | |")
    rows.append("")
    rows.append(f"Source: {link(sm['log'])}. The smoke-test GRPO stage uses a placeholder reward "
                "(completion length / 100, [`algorithms/grpo.py`](algorithms/grpo.py)), so its loss says nothing about math ability.")
    return "\n".join(rows)


def block_example(s: dict) -> str:
    ex, g = s["example"], s["grpo_prod"]
    return "\n".join([
        f"Input prompt (from `trl-lib/DeepMath-103K`, GRPO step {ex['step']}):",
        "", "```text", ex["prompt"], "```", "",
        f"Ground-truth `solution` column: **`{ex['solution']}`**", "",
        "Model output (Qwen2.5-0.5B-Instruct policy, sampled during training):",
        "", "```text", ex["completion"], "```", "",
        f"Reward: TRL's `accuracy_reward` parses the gold answer with math-verify's default LaTeX and expression "
        f"extractors and returns `None` if nothing is found ([source](https://github.com/huggingface/trl/blob/v0.26.2/trl/rewards/accuracy_rewards.py#L57-L75)). "
        f"A bare word such as `{ex['solution']}` contains no mathematical expression, so the parse is empty "
        "([`tests/test_reward_root_cause.py`](tests/test_reward_root_cause.py) checks this for Yes/No/True/False, with numeric answers as a control). "
        "TRL v0.26.2 then sums the all-`None` row to a reward of 0, so the sample counts as wrong whatever the model wrote. "
        f"This is not a one-off: across the run, {g['none_reward_warnings']} generation batches "
        f"({g['none_reward_steps']} of {g['steps_logged']} logged steps) contained such a sample.",
    ])


def block_unscorable(s: dict) -> str:
    g = s["grpo_prod"]
    total = g["none_reward_warnings"]
    rows = ["| Gold answer | Warnings | Share |", "|---|---|---|"]
    rows += [f"| `{k}` | {v} | {100 * v / total:.1f}% |" for k, v in g["none_reward_gold_answers"].items()]
    rows.append(f"| **Total** | **{total}** | 100% |")
    rows.append("")
    rows.append(f"{g['none_reward_recovered']} of the {total} warnings were recovered with full prompt and completion "
                "([`results/grpo_unscorable_samples.json`](results/grpo_unscorable_samples.json)); the other "
                f"{total - g['none_reward_recovered']} only with the gold answer. TRL prints one unscorable sample per "
                "generation batch, so these counts are a lower bound on unscorable samples.")
    return "\n".join(rows)


def block_hyperparams(s: dict) -> str:
    sft, g = s["sft_prod"]["config"], s["grpo_prod"]["config"]
    keys = list(dict.fromkeys([*sft.keys(), *g.keys()]))
    rows = ["| Argument (as logged) | SFT, production | GRPO, production |", "|---|---|---|"]
    rows += [f"| `{k}` | {plain(sft.get(k, '—') or '—')} | {plain(g.get(k, '—') or '—')} |" for k in keys]
    rows.append(f"| sequences per optimizer step | {sequences_per_step(sft)} | {sequences_per_step(g)} completions "
                f"({sequences_per_step(g) // int(g['num_generations'])} prompts × {g['num_generations']}) |")
    S, G = s["sft_prod"], s["grpo_prod"]
    rows.append(f"| training rows (logged) | {S['train_rows']:,} | {G['train_rows']:,} |")
    rows.append(f"| planned steps: logged / rows × epochs ÷ prompts per step | {S['steps_total']:,} / {S['planned_steps_check']:,} "
                f"| {G['steps_total']:,} / {G['planned_steps_check']:,} |")
    gen = ", ".join(f"{k}={v}" for k, v in G["model_generation_config"].items())
    rows.append(f"| model `generation_config` printed before sampling | — | {gen} |")
    return "\n".join(rows)


COMPLETED_HEADER = ["Log", "Script / stages", "Model", "Steps", "Wall time", "Outcome"]
PLANNED_HEADER = ["#", "Run", "Role", "Model / init", "Data", "Differs from completed runs by", "Eval"]
# Planned runs (none executed yet); one source for the README table and the website.
PLANNED_RUNS = [
    ["1", "Untrained Qwen2.5-0.5B-Instruct", "baseline", "Hub checkpoint", "DeepMath-103K test split", "no training",
     "accuracy (math-verify + Boolean string match), 95% CI"],
    ["2", "GRPO, fixed reward", "method", "Qwen2.5-0.5B-Instruct", "DeepMath train, Boolean items filtered or string-graded",
     "reward fix, G ≥ 4, longer completions, fixed step budget", "same as 1, ≥ 3 seeds"],
    ["3", "GRPO, random reward", "control", "as 2", "as 2", "reward replaced by Bernoulli(p̂)", "same as 1"],
    ["4", "GRPO ablations", "ablation", "as 2", "as 2", "Liger off; G ∈ {2, 4, 8}; `max_completion_length` ∈ {512, 1024}", "same as 1"],
    ["5", "Chained SFT → DPO", "method variant", "SFT output", "UltraFeedback", "DPO initialized from the SFT checkpoint",
     "reward-model win rate on UltraFeedback test"],
]


def md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def completed_runs(s: dict) -> list[list[str]]:
    """One row per canonical run; the first cell is the repo-relative log path."""
    sft, g, sm = s["sft_prod"], s["grpo_prod"], s["smoke_test"]
    return [[sm["log"], "`run_all.py --test`: SFT, Reward, DPO, GRPO", "SmolLM2-135M-Instruct", "10 per stage",
             f"{sm['total_s'] / 60:.1f} min", f"{sm['n_passed']}/{len(sm['stages'])} passed"],
            [sft["log"], "`run_all.py --prod`: SFT (then Reward, DPO, GRPO)", "Qwen2.5-0.5B",
             f"{sft['steps_progress']:,} / {sft['steps_total']:,}", f"{sft['elapsed_h']:.1f} h", "stopped by hand during SFT"],
            [g["log"], "`run_all.py --grpo`: GRPO only", "Qwen2.5-0.5B-Instruct",
             f"{g['steps_progress']:,} / {g['steps_total']:,}", f"{g['elapsed_h']:.1f} h", "stopped by hand"]]


def block_runs(s: dict) -> str:
    return md_table(COMPLETED_HEADER, [[link(r[0]), *r[1:]] for r in completed_runs(s)])


def block_planned(s: dict) -> str:
    return md_table(PLANNED_HEADER, PLANNED_RUNS)


def block_attempts(s: dict) -> str:
    rows = ["| Run (`logs/run_all_…`) | `num_generations` | `max_completion_length` | per-device batch | Liger | Last step | s/step (last tqdm reading) |",
            "|---|---|---|---|---|---|---|"]
    for a in s["grpo_attempts"]:
        if not a["num_generations"]:
            rows.append(f"| `{a['run']}` | — | — | — | — | 0 | stopped before the config was printed |")
            continue
        rows.append(f"| `{a['run']}` | {a['num_generations']} | {a['max_completion_length']} | {a['per_device_train_batch_size']} "
                    f"| {a['use_liger_kernel']} | {a['last_step']} | {a['s_per_step'] if a['s_per_step'] != '' else '—'} |")
    return "\n".join(rows)


def block_hardware(s: dict) -> str:
    hw, sft, g = s["hardware"], s["sft_prod"], s["grpo_prod"]
    return "\n".join([
        f"- GPU: {hw['GPU 0']}, CUDA {hw['CUDA Version']}; host: {hw['Platform']}; Python {hw['Python']}; "
        f"RAM {hw['RAM'].split(' (')[0]}; {hw['CPU Cores']} CPU cores (from the system table each log starts with).",
        f"- Peak GPU memory printed during training: SFT {sft['gpu_memory']['allocated_gb_max']:.2f} GB allocated / "
        f"{sft['gpu_memory']['reserved_gb_max']:.2f} GB reserved; GRPO {g['gpu_memory']['allocated_gb_max']:.2f} GB allocated / "
        f"{g['gpu_memory']['reserved_gb_max']:.2f} GB reserved; physical VRAM {g['gpu_memory']['total_gb']:.1f} GB.",
    ])


def block_signal(s: dict) -> str:
    m = s["grpo_prod"]["signal_model"]
    return (f"Plugging in the mean training reward p̂ = {m['p_hat']:.4f} and G = {m['G']} predicts that "
            f"{100 * m['predicted_zero_std']:.1f}% of groups carry no signal; the logs show "
            f"{100 * m['observed_zero_std']:.1f}% (TRL's `frac_reward_zero_std`). The observed value is higher, as expected "
            "when prompts differ in difficulty (most prompts are never solved, a few often are). "
            f"With G = 8 completions the same p̂ would leave {100 * m['predicted_zero_std_G8']:.1f}% of groups without signal.")


BLOCKS = {"signal": block_signal, "tldr": block_tldr, "highlights": block_highlights, "scores": block_scores, "smoke": block_smoke,
          "example": block_example, "unscorable": block_unscorable, "hyperparams": block_hyperparams,
          "runs": block_runs, "planned": block_planned, "attempts": block_attempts, "hardware": block_hardware}


def render_readme(summary: dict, readme: Path) -> None:
    """Rewrite every AUTO block of README.md in place."""
    text = readme.read_text(encoding="utf-8")
    for name, fn in BLOCKS.items():
        text = replace_block(text, name, fn(summary))
    readme.write_text(text, encoding="utf-8", newline="\n")


def write_site_data(parsed: dict, summary: dict, path: Path) -> None:
    """Compact JSON for docs/index.html: per-step series, tables, examples and findings."""
    keep = lambda run, keys: [{"step": i, **{k: m.get(k) for k in keys}} for i, m in enumerate(parsed[run]["metrics"], 1)]
    works, fails = findings(summary)
    data = {
        "summary": summary, "works": works, "fails": fails,
        "sft": keep("sft_prod", ["loss", "mean_token_accuracy", "grad_norm", "learning_rate"]),
        "grpo": keep("grpo_prod", ["reward", "frac_reward_zero_std", "grad_norm", "completions/clipped_ratio", "completions/mean_length"]),
        "examples": [u for u in parsed["grpo_prod"]["none_reward"] if u["complete"]][:20],
        "run_matrix": {"completed_header": COMPLETED_HEADER, "completed": completed_runs(summary),
                       "planned_header": PLANNED_HEADER, "planned": PLANNED_RUNS},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
