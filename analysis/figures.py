"""Figures, animated GIF, X/Twitter card and poster, drawn from the parsed logs.

Local: matplotlib with the non-interactive Agg backend (CPU only; no GPU, no torch),
https://matplotlib.org/stable/users/explain/figure/backends.html . The animation uses
matplotlib.animation.PillowWriter (https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html).
Global: phase 3 of ``python -m analysis.regenerate``. Every number drawn or printed here
is read from the parsed logs / summary dict; nothing is typed by hand.
Style: one hue per run (blue = SFT, orange = GRPO), single y-axis per panel, raw series
light + rolling mean bold, axes labeled with units, no truncated bar axes.
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic raster output
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from analysis.summary import findings, sequences_per_step  # noqa: E402

# Validated categorical palette (dataviz skill reference palette, light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, BAD = "#0aac23", "#dc3c3d"
REPO = "github.com/BurnyCoder/large-language-model-reinforcement-learning-pipeline"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "savefig.dpi": 120, "svg.hashsalt": "fixed",
})


def rolling(values, window):
    """Trailing rolling mean (shorter window at the start, so no points are dropped)."""
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


def series(parsed, run, key):
    """(steps, values) for one metric of one canonical run."""
    metrics = parsed[run]["metrics"]
    return list(range(1, len(metrics) + 1)), [m[key] for m in metrics]


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _raw_and_smooth(ax, x, y, color, window, label):
    ax.plot(x, y, color=color, alpha=0.25, linewidth=1)
    ax.plot(x, rolling(y, window), color=color, linewidth=2, label=f"{label} (rolling mean, {window} steps)")


def fig_sft(parsed, s, out):
    """SFT training loss and token accuracy per optimizer step."""
    sft = s["sft_prod"]
    xlabel = f"optimizer step ({sequences_per_step(sft['config'])} sequences/step)"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title, ylabel in [
        (axes[0], "loss", "SFT training loss", "cross-entropy loss (nats/token)"),
        (axes[1], "mean_token_accuracy", "SFT mean token accuracy", "next-token accuracy"),
    ]:
        x, y = series(parsed, "sft_prod", key)
        _raw_and_smooth(ax, x, y, BLUE, 20, key)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.suptitle(f"Qwen2.5-0.5B SFT on trl-lib/Capybara: {sft['steps_logged']} logged steps of "
                 f"{sft['steps_total']:,} planned ({sft['pct_done']:.1f}%)", color=INK, fontsize=12, y=1.04)
    fig.text(0.01, -0.04, "Training-batch metrics from one run (seed 42); not a held-out evaluation. "
             "Light line = per step, bold = rolling mean.", color=INK2, fontsize=9)
    _save(fig, out / "sft_loss_accuracy.png")


def fig_grpo(parsed, s, out):
    """GRPO reward and the three diagnostics that explain the weak learning signal."""
    g = s["grpo_prod"]
    x, reward = series(parsed, "grpo_prod", "reward")
    _, zero_std = series(parsed, "grpo_prod", "frac_reward_zero_std")
    _, grad = series(parsed, "grpo_prod", "grad_norm")
    _, clipped = series(parsed, "grpo_prod", "completions/clipped_ratio")
    _, length = series(parsed, "grpo_prod", "completions/mean_length")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.scatter(x, reward, s=10, color=ORANGE, alpha=0.35, linewidths=0)
    ax.plot(x, rolling(reward, 25), color=ORANGE, linewidth=2, label="rolling mean (25 steps)")
    ax.set(title="(a) Mean accuracy reward per step", xlabel="optimizer step", ylabel="reward (0 = wrong, 1 = correct)", ylim=(-0.03, 1.03))
    ax.legend(frameon=False, loc="upper left")
    ax = axes[0, 1]
    ax.plot(x, rolling(zero_std, 25), color=ORANGE, linewidth=2, label="groups with zero reward std")
    ax.plot(x, rolling([float(v == 0) for v in grad], 25), color=AQUA, linewidth=2, label="steps with grad_norm = 0")
    ax.set(title="(b) No learning signal (rolling mean, 25 steps)", xlabel="optimizer step", ylabel="fraction", ylim=(0, 1.03))
    ax.legend(frameon=False, loc="lower left")
    ax = axes[1, 0]
    ax.plot(x, clipped, color=ORANGE, alpha=0.25, linewidth=1)
    ax.plot(x, rolling(clipped, 25), color=ORANGE, linewidth=2)
    ax.set(title="(c) Completions cut off at the length limit", xlabel="optimizer step", ylabel="clipped fraction", ylim=(0, 1.03))
    ax = axes[1, 1]
    limit = int(g["config"]["max_completion_length"])
    ax.plot(x, length, color=ORANGE, alpha=0.25, linewidth=1)
    ax.plot(x, rolling(length, 25), color=ORANGE, linewidth=2)
    ax.axhline(limit, color=INK2, linestyle="--", linewidth=1)
    ax.text(x[-1], limit, f"max_completion_length = {limit}", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set(title="(d) Mean completion length", xlabel="optimizer step", ylabel="tokens", ylim=(0, limit * 1.12))
    fig.suptitle(f"Qwen2.5-0.5B-Instruct GRPO on trl-lib/DeepMath-103K: {g['steps_logged']} logged steps of "
                 f"{g['steps_total']:,} planned ({g['pct_done']:.2f}%)", color=INK, fontsize=12)
    fig.tight_layout()
    fig.text(0.01, -0.02, f"One run, seed 42, {g['config']['num_generations']} completions per prompt. "
             "Training-batch rewards, not a held-out evaluation.", color=INK2, fontsize=9)
    _save(fig, out / "grpo_reward.png")


def fig_progress(s, out):
    """How much of each planned production run finished, and why (seconds per step)."""
    runs = [("SFT (Qwen2.5-0.5B)", s["sft_prod"], BLUE), ("GRPO (Qwen2.5-0.5B-Instruct)", s["grpo_prod"], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8))
    for i, (name, r, color) in enumerate(runs):
        axes[0].barh(i, r["pct_done"], color=color, height=0.5)
        axes[0].text(min(r["pct_done"], 100) + 1.5, i,
                     f"{r['steps_progress']:,} / {r['steps_total']:,} steps · {r['elapsed_h']:.1f} h elapsed · "
                     f"~{r['projected_total_h']:,.0f} h projected", va="center", color=INK, fontsize=9)
        axes[1].barh(i, r["s_per_step"], color=color, height=0.5)
        axes[1].text(r["s_per_step"] + 4, i, f"{r['s_per_step']:.0f} s", va="center", color=INK, fontsize=9)
    for ax in axes:
        ax.set_yticks(range(len(runs)), [n for n, _, _ in runs])
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[0].set(xlim=(0, 100), xlabel="% of planned optimizer steps completed", title="Production runs stopped early")
    axes[1].set(xlim=(0, max(r["s_per_step"] for _, r, _ in runs) * 1.25), xlabel="wall-clock seconds per optimizer step", title="Throughput")
    axes[1].set_yticklabels([])
    _save(fig, out / "progress_vs_plan.png")


def fig_smoke(s, out):
    """Wall time per stage of the SmolLM2-135M smoke test."""
    st = s["smoke_test"]["stages"]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(range(len(st)), [r["wall_s"] for r in st], color=BLUE, height=0.55)
    for i, r in enumerate(st):
        ax.text(r["wall_s"] + 1.5, i, f"{r['wall_s']:.1f} s  {r['status']}", va="center",
                color=GOOD if r["status"] == "PASSED" else BAD, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(st)), [r["stage"] for r in st])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, max(r["wall_s"] for r in st) * 1.35), xlabel="wall-clock seconds",
           title=f"Smoke test (SmolLM2-135M-Instruct, 10 steps/stage): {s['smoke_test']['n_passed']}/{len(st)} passed")
    _save(fig, out / "smoke_test_durations.png")


def fig_attempts(s, out):
    """Seconds per step of each GRPO configuration tried on 2026-01-12/13."""
    rows = [a for a in s["grpo_attempts"] if a["s_per_step"] != ""]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    labels = [f"{a['run'][4:8]}-{a['run'][9:13]}  G={a['num_generations']}  L={a['max_completion_length']}  "
              f"bs={a['per_device_train_batch_size']}  Liger {'on' if a['use_liger_kernel'] == 'Yes' else 'off'}" for a in rows]
    ax.barh(range(len(rows)), [a["s_per_step"] for a in rows], color=ORANGE, height=0.6)
    for i, a in enumerate(rows):
        ax.text(a["s_per_step"] + 3, i, f"{a['s_per_step']:.0f} s/step · reached step {a['last_step']}",
                va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(len(rows)), labels, fontsize=8.5, family="DejaVu Sans Mono")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, max(a["s_per_step"] for a in rows) * 1.6), xlabel="seconds per optimizer step (last tqdm reading)",
           title="GRPO configurations tried, in run order (MMDD-HHMM)")
    skipped = len(s["grpo_attempts"]) - len(rows)  # runs stopped before tqdm printed a step time
    fig.text(0.01, -0.10, "G = num_generations, L = max_completion_length, bs = per-device batch size (after grpo.py's "
             f"divisibility adjustment).\nAll runs were stopped by hand; the logs record no error. {skipped} runs stopped "
             "before their first timed step are not drawn (README table lists them).", color=INK2, fontsize=8.5)
    _save(fig, out / "grpo_attempts.png")


def fig_gif(parsed, out):
    """Animated reveal of the two production curves (rolling means)."""
    xs, loss = series(parsed, "sft_prod", "loss")
    xg, reward = series(parsed, "grpo_prod", "reward")
    loss_s, rew_s = rolling(loss, 20), rolling(reward, 25)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=80)
    l1, = a1.plot([], [], color=BLUE, linewidth=2)
    l2, = a2.plot([], [], color=ORANGE, linewidth=2)
    a1.set(xlim=(0, len(xs)), ylim=(min(loss_s) * 0.95, max(loss_s) * 1.03), title="SFT training loss (rolling mean)", xlabel="optimizer step", ylabel="loss")
    a2.set(xlim=(0, len(xg)), ylim=(0, max(0.3, max(rew_s) * 1.2)), title="GRPO accuracy reward (rolling mean)", xlabel="optimizer step", ylabel="reward")
    fig.tight_layout()
    frames = 40

    def draw(k):
        n1, n2 = int(len(xs) * (k + 1) / frames), int(len(xg) * (k + 1) / frames)
        l1.set_data(xs[:n1], loss_s[:n1])
        l2.set_data(xg[:n2], rew_s[:n2])
        return l1, l2

    FuncAnimation(fig, draw, frames=frames, blit=True).save(out / "training_curves.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


# ---- Architecture diagram (shared by architecture.png and the poster) -------------

def _box(ax, x, y, w, h, text, color, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor=color + "22", edgecolor=color, linewidth=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)


def _arrow(ax, p, q, color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, linewidth=1.1))


def draw_architecture(ax, size=8.5):
    """Code/data flow: entry point -> config -> pipeline -> four independent TRL stages -> outputs."""
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    _box(ax, 0.01, 0.42, 0.13, 0.16, "run_all.py\n--test | --prod\n| --grpo", INK2, size)
    _box(ax, 0.18, 0.60, 0.15, 0.14, "smollm2_135m.py\n(test: 10 steps,\n10 samples)", INK2, size)
    _box(ax, 0.18, 0.26, 0.15, 0.14, "qwen2.5_0.5b.py\n(production,\nfull datasets)", INK2, size)
    _box(ax, 0.37, 0.42, 0.13, 0.16, "pipeline.py\nrun_pipeline()\nrun ID + runs/<id>/", INK2, size)
    stages = [("SFT  ·  algorithms/sft.py\ntrl.SFTTrainer\nbase model + Capybara", BLUE),
              ("Reward  ·  reward.py\ntrl.RewardTrainer\ninstruct + UltraFeedback", AQUA),
              ("DPO  ·  dpo.py\ntrl.DPOTrainer\ninstruct + UltraFeedback", "#6a4ce2"),
              ("GRPO  ·  grpo.py\ntrl.GRPOTrainer + accuracy_reward\ninstruct + DeepMath-103K", ORANGE)]
    for i, (text, color) in enumerate(stages):
        y = 0.66 - i * 0.19
        _box(ax, 0.55, y, 0.22, 0.15, text, color, size)
        _arrow(ax, (0.50, 0.5), (0.55, y + 0.075))
        _arrow(ax, (0.77, y + 0.075), (0.81, 0.5))
    _box(ax, 0.81, 0.36, 0.18, 0.28, "Outputs per stage\nweights + tokenizer\ntraining_metrics.jsonl\nconsole_output.log\nTensorBoard / W&B /\nNeptune", INK2, size)
    _box(ax, 0.50, 0.88, 0.32, 0.09, "Hugging Face Hub\npretrained checkpoints + datasets", INK2, size)
    _arrow(ax, (0.66, 0.88), (0.66, 0.81))
    _arrow(ax, (0.14, 0.5), (0.18, 0.67))
    _arrow(ax, (0.14, 0.5), (0.18, 0.33))
    _arrow(ax, (0.33, 0.67), (0.37, 0.5))
    _arrow(ax, (0.33, 0.33), (0.37, 0.5))
    ax.text(0.66, 0.0, "Stages run one after another but are independent: no stage loads another stage's output.",
            ha="center", fontsize=size, color=INK2, style="italic")


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(13, 5.2))
    draw_architecture(ax)
    _save(fig, out / "architecture.png")


# ---- X/Twitter card and poster -----------------------------------------------------

def _mini_curves(fig, parsed, rect_sft, rect_grpo):
    for rect, run, key, color, window, title in [
        (rect_sft, "sft_prod", "loss", BLUE, 20, "SFT training loss"),
        (rect_grpo, "grpo_prod", "reward", ORANGE, 25, "GRPO accuracy reward"),
    ]:
        ax = fig.add_axes(rect)
        x, y = series(parsed, run, key)
        _raw_and_smooth(ax, x, y, color, window, key)
        ax.set(title=title, xlabel="optimizer step")


def _text_list(fig, x, y, header, items, color, width, size):
    """Header plus wrapped bullets; returns the y (figure fraction) below the last bullet.

    Line height in figure fraction = font size (pt) * 1.25 / 72 (pt per inch) / figure height (in).
    """
    line = size * 1.25 / 72 / fig.get_figheight()
    fig.text(x, y, header, fontsize=size * 1.25, fontweight="bold", color=color, va="top")
    y -= line * 2.0
    for item in items:
        wrapped = textwrap.fill(item, width)
        # parse_math=False: prompts contain LaTeX ($P$, \begin{pmatrix}) that mathtext cannot render.
        fig.text(x, y, "• " + wrapped.replace("\n", "\n   "), fontsize=size, color=INK, va="top",
                 linespacing=1.15, parse_math=False)
        y -= line * (wrapped.count("\n") + 1) * 0.95 + line * 0.7
    return y


def fig_card(parsed, s, out):
    """1600x900 summary image sized for an X/Twitter post."""
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.text(0.03, 0.94, "LLM post-training pipeline on one 8 GB laptop GPU", fontsize=28, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.875, "SFT → reward model → DPO → GRPO with Hugging Face TRL, Qwen2.5-0.5B and SmolLM2-135M. "
             "What ran, what didn't, and why.", fontsize=15, color=INK2, va="top")
    works, fails = findings(s)
    y = _text_list(fig, 0.03, 0.80, "What works", works, GOOD, 62, 13)
    _text_list(fig, 0.03, y - 0.02, "What doesn't (yet)", fails, BAD, 62, 13)
    _mini_curves(fig, parsed, [0.60, 0.53, 0.37, 0.30], [0.60, 0.12, 0.37, 0.30])
    fig.text(0.03, 0.03, REPO, fontsize=12, color=INK2)
    fig.savefig(out / "summary_card_x.png", dpi=100, metadata={"Software": None})
    plt.close(fig)


def fig_poster(parsed, s, out):
    """Landscape conference-poster summary (3:2), numbers from the summary dict."""
    fig = plt.figure(figsize=(36, 24), dpi=50)
    fig.patches.append(Rectangle((0, 0.9), 1, 0.1, transform=fig.transFigure, facecolor=BLUE, edgecolor="none"))
    fig.text(0.02, 0.965, "A memory-constrained SFT / Reward / DPO / GRPO pipeline with TRL: an honest status report",
             fontsize=44, fontweight="bold", color="white", va="center")
    fig.text(0.02, 0.92, "Libor “Burny” Burian · Hypercurious Lab · " + REPO, fontsize=26, color="white", va="center")
    sft, g, sm = s["sft_prod"], s["grpo_prod"], s["smoke_test"]
    cols = [
        ("Motivation", [
            "Can the standard post-training recipe (supervised fine-tuning, reward modeling, DPO, GRPO) be run on a single consumer laptop GPU with 8 GB of VRAM?",
            "This repo wires the four Hugging Face TRL trainers into one pipeline with memory optimizations (Liger kernels, gradient checkpointing, bf16) and records every run in committed logs.",
        ]),
        ("Setup", [
            f"Hardware: {s['hardware']['GPU 0']}, {s['hardware']['Platform'].split('-with')[0]}, Python {s['hardware']['Python']}.",
            f"SFT: Qwen2.5-0.5B on trl-lib/Capybara, lr {sft['config']['learning_rate']}, {sft['config']['per_device_train_batch_size']}×{sft['config']['gradient_accumulation_steps']} sequences/step.",
            f"GRPO: Qwen2.5-0.5B-Instruct on trl-lib/DeepMath-103K, rule-based accuracy reward (math-verify), {g['config']['num_generations']} completions/prompt, loss_type={g['config']['loss_type']}.",
            "Smoke test: SmolLM2-135M-Instruct, 10 steps per stage.",
        ]),
    ]
    y = 0.86
    for header, items in cols:
        y = _text_list(fig, 0.02, y, header, items, INK, 52, 20) - 0.02
    ex = s["example"]
    if ex:
        _text_list(fig, 0.02, y, "Example from GRPO training (step 1)", [
            "Prompt: " + textwrap.shorten(ex["prompt"], 230, placeholder=" …"),
            "Gold answer: " + ex["solution"],
            "Model output (cut at the token limit): " + textwrap.shorten(ex["completion"], 190, placeholder=" …"),
            "Reward: math-verify cannot parse the gold answer, so accuracy_reward returns None; TRL v0.26.2 sums it to 0.",
        ], ORANGE, 52, 17)
    ax = fig.add_axes([0.30, 0.50, 0.40, 0.36])
    draw_architecture(ax, size=13)
    ax.set_title("Pipeline architecture", fontsize=24)
    _mini_curves(fig, parsed, [0.32, 0.08, 0.17, 0.30], [0.53, 0.08, 0.17, 0.30])
    for a in fig.axes[-2:]:
        a.title.set_fontsize(22)
        a.tick_params(labelsize=16)
        a.xaxis.label.set_fontsize(16)
    works, fails = findings(s)
    y = _text_list(fig, 0.73, 0.86, "What works", works, GOOD, 40, 20)
    y = _text_list(fig, 0.73, y - 0.02, "What doesn't (yet)", fails, BAD, 40, 20)
    _text_list(fig, 0.73, y - 0.02, "Next", [
        "Held-out math eval of the untrained vs trained policy, with a random-reward control.",
        "Filter DeepMath to answers math-verify can parse; raise completions per prompt.",
        "Faster generation (vLLM) and checkpoint resume.",
    ], INK, 40, 20)
    fig.savefig(out / "poster.png", dpi=50, metadata={"Software": None})
    plt.close(fig)


def make_all(parsed, summary, out_dir: Path):
    """Write every figure into ``out_dir`` (docs/figures)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_sft(parsed, summary, out_dir)
    fig_grpo(parsed, summary, out_dir)
    fig_progress(summary, out_dir)
    fig_smoke(summary, out_dir)
    fig_attempts(summary, out_dir)
    fig_gif(parsed, out_dir)
    fig_architecture(out_dir)
    fig_card(parsed, summary, out_dir)
    fig_poster(parsed, summary, out_dir)
