"""Parse the committed training logs into tidy, machine-readable results.

Local: pure-stdlib text parsing (``re`` + ``ast.literal_eval``) of the console logs that
``run_all.py`` writes to ``logs/run_all_<timestamp>/``. CPU only: no torch/trl import.
Global: phase 1 of ``python -m analysis.regenerate``. Every number in README.md, the
figures and the website is computed from the dicts this module returns, so nothing is
hand-typed (see tests/test_parse_logs.py).

Log anatomy (verified by the tests on the committed logs):
- TRL/transformers print one Python-dict line per optimizer step via the Trainer's
  ProgressCallback (``{'loss': ..., 'grad_norm': ..., ...}``), see
  https://huggingface.co/docs/transformers/main_classes/callback#transformers.ProgressCallback
- ``utils/logging.py`` prints a ``Step N: loss: X | lr: Y | grad: G`` line per step; the
  k-th unique dict belongs to ``Step k`` (checked by ``alignment_mismatches``).
- tqdm progress bars carry ``done/total [elapsed<remaining, s/it]``
  (format: https://tqdm.github.io/docs/tqdm/).
"""

import ast
import json
import re
import warnings
from pathlib import Path

# Canonical runs referenced in README (log path relative to logs/).
CANONICAL_RUNS = {
    "smoke_test": "run_all_20260111_064032/smollm2_135m_output.log",
    "sft_prod": "run_all_20260111_215028/qwen2.5_0.5b_output.log",
    "grpo_prod": "run_all_20260113_063151/qwen2.5_0.5b_output.log",
}

# A per-step metrics dict printed by transformers' ProgressCallback (no nested braces).
DICT_RE = re.compile(r"\{'loss': [^{}]*\}")
# The end-of-training summary dict transformers prints after the last step.
TRAIN_END_RE = re.compile(r"\{'train_runtime': [^{}]*\}")
# "Step 7: loss: 0.0011 | lr: 1.00e-06 | grad: 1.26" from utils/logging.py.
STEP_RE = re.compile(r"Step (\d+): loss: (-?[\d.]+) \| lr: [\d.e+-]+ \| grad: ([\d.]+)")
# tqdm bar "8/73401 [17:20<2922:28:56, 143.35s/it]" -> done, total, elapsed, s/it.
PROGRESS_RE = re.compile(r"(\d+)/(\d+) \[([\d:]+)<[^,\]]*, *([\d.]+)s/it\]")
# Rich table row "│ key │ value │" (keys are identifiers; values may contain spaces).
ROW_RE = re.compile(r"^│ ([A-Za-z_][\w]*|GPU \d|CUDA Version|CPU Cores) +│ (.+?) *│", re.M)
# Smoke-test results row "│ DPO       │  PASSED  │ 1m 33.5s │".
SMOKE_ROW_RE = re.compile(r"^│ (SFT|REWARD|DPO|GRPO|TOTAL) +│ +([\w ]+?) +│ +([\dhms. ]+?) +│", re.M)
# GPU memory line "GPU 0: 5.54GB allocated / 10.84GB reserved / 8.0GB total".
GPU_MEM_RE = re.compile(r"GPU 0: ([\d.]+)GB allocated / ([\d.]+)GB reserved / ([\d.]+)GB")


def read_log(path: Path) -> str:
    """Read a log as UTF-8; ``errors='replace'`` keeps partially-written bytes readable."""
    return Path(path).read_text(encoding="utf-8", errors="replace")


def parse_duration(text: str) -> float:
    """Convert '35.2s', '1m 33.5s', '2h 3m 4s' or tqdm 'H:MM:SS'/'MM:SS' into seconds."""
    text = text.strip()
    if ":" in text:  # tqdm elapsed format, most significant field first
        seconds = 0
        for field in text.split(":"):
            seconds = seconds * 60 + int(field)
        return float(seconds)
    units = {"h": 3600, "m": 60, "s": 1}
    return sum(float(v) * units[u] for v, u in re.findall(r"([\d.]+)([hms])", text))


def parse_metric_dicts(text: str) -> list[dict]:
    """Return per-step metric dicts in log order, dropping exact duplicate lines.

    ``ast.literal_eval`` safely evaluates the printed Python literal
    (https://docs.python.org/3/library/ast.html#ast.literal_eval).
    """
    seen, out = set(), []
    for match in DICT_RE.findall(text):
        if match not in seen:
            seen.add(match)
            out.append(ast.literal_eval(match))
    return out


def parse_step_lines(text: str) -> dict[int, tuple[float, float]]:
    """Map step number -> (loss, grad_norm) as rounded by the ``Step N:`` console line."""
    return {int(s): (float(l), float(g)) for s, l, g in STEP_RE.findall(text)}


def alignment_mismatches(metrics: list[dict], steps: dict[int, tuple[float, float]]) -> int:
    """Count steps where the k-th dict disagrees with the ``Step k`` line (rounding-aware)."""
    bad = 0
    for k, m in enumerate(metrics, start=1):
        if k in steps:
            loss, grad = steps[k]
            if abs(m["loss"] - loss) > 6e-5 or abs(m["grad_norm"] - grad) > 6e-3:
                bad += 1
    return bad


def parse_progress(text: str) -> dict:
    """Last tqdm reading in s/it form: steps done/total, elapsed seconds, seconds per step."""
    matches = PROGRESS_RE.findall(text)
    if not matches:
        return {}
    done, total, elapsed, s_per_it = matches[-1]
    return {"steps_done": int(done), "steps_total": int(total),
            "elapsed_s": parse_duration(elapsed), "s_per_it": float(s_per_it)}


def parse_config(text: str) -> dict:
    """First value of every ``│ key │ value │`` row (pipeline config, TRL args, system info)."""
    config = {}
    for key, value in ROW_RE.findall(text):
        config.setdefault(key, value.strip())
    return config


def parse_gpu_memory(text: str) -> dict:
    """Peak allocated/reserved GPU memory (GB) printed by the per-step callback."""
    rows = [tuple(map(float, r)) for r in GPU_MEM_RE.findall(text)]
    if not rows:
        return {}
    return {"allocated_gb_max": max(r[0] for r in rows),
            "reserved_gb_max": max(r[1] for r in rows), "total_gb": rows[0][2]}


def parse_smoke_table(text: str) -> tuple[list[dict], float]:
    """Stage rows (stage, status, wall seconds) and the TOTAL wall time of the results table."""
    rows, total = [], 0.0
    for stage, status, duration in SMOKE_ROW_RE.findall(text):
        if stage == "TOTAL":
            total = parse_duration(duration)
        else:
            rows.append({"stage": stage, "status": status, "wall_s": parse_duration(duration)})
    return rows, total


# grpo.py raises the batch size to a multiple of num_generations and logs the effective value.
ADJUST_RE = re.compile(r"Adjusting per_device_train_batch_size from \d+ to (\d+)")
# Generation settings transformers prints before sampling ("Generate config GenerationConfig {...}").
GENCFG_RE = re.compile(r"GenerationConfig (\{.*?\n\})", re.S)
SOLUTION_RE = re.compile(r"\{'solution': (['\"])(.*?)\1, 'prompt'")


def parse_none_reward_warnings(text: str) -> list[dict]:
    """Recover every sample TRL printed in its all-rewards-None warning.

    TRL v0.26.2 prints the first unscorable sample of a generation batch
    (https://github.com/huggingface/trl/blob/v0.26.2/trl/trainer/grpo_trainer.py#L1205-L1219).
    Rich wraps the message on spaces at the terminal width behind a 20-character gutter, so
    re-joining the wrapped lines with single spaces restores the printed dict. When the
    joined text evaluates as a Python literal we keep prompt and completion ("complete");
    otherwise only the gold ``solution`` is taken with a regex. ``step`` is the optimizer
    step whose generation produced the sample (one more than the last finished step).
    """
    out, lines, last_step = [], text.splitlines(), 0
    for i, line in enumerate(lines):
        step_match = STEP_RE.search(line)
        if step_match:
            last_step = max(last_step, int(step_match.group(1)))
        if "WARNING" not in line or "grpo_trainer.py:1216" not in line:
            continue
        parts = []
        for nxt in lines[i + 1:i + 400]:
            parts.append(nxt[20:].strip())
            if "valid reward." in nxt:
                break
        joined = " ".join(p for p in parts if p)
        body = joined[joined.find("{'solution'"):joined.rfind(" Please ensure")]
        row = {"step": last_step + 1, "solution": None, "prompt": None, "completion": None, "complete": False}
        try:
            # LaTeX such as "\[" is an invalid Python escape; literal_eval keeps the
            # backslash but emits SyntaxWarning, which is expected here and silenced.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                kwargs = ast.literal_eval(body)
            row.update(solution=kwargs["solution"], prompt=kwargs["prompt"][0]["content"],
                       completion=kwargs["completion"][0]["content"], complete=True)
        except (ValueError, SyntaxError, KeyError, IndexError, TypeError):
            match = SOLUTION_RE.search(body)
            row["solution"] = match.group(2) if match else None
        out.append(row)
    return out


def parse_run(path: Path) -> dict:
    """Everything the report needs from one per-script log."""
    text = read_log(path)
    metrics = parse_metric_dicts(text)
    return {
        "log": path.as_posix(),
        "metrics": metrics,
        "train_end": [ast.literal_eval(m) for m in TRAIN_END_RE.findall(text)],
        "alignment_mismatches": alignment_mismatches(metrics, parse_step_lines(text)),
        "progress": parse_progress(text),
        "config": parse_config(text),
        "gpu_memory": parse_gpu_memory(text),
        "generation_config": json.loads(m.group(1)) if (m := GENCFG_RE.search(text)) else {},
        "none_reward": parse_none_reward_warnings(text),
    }


def parse_grpo_attempts(log_root: Path) -> list[dict]:
    """One row per GRPO-only run (``run_all.py --grpo``) with its config and how far it got."""
    rows = []
    for log in sorted(log_root.glob("run_all_*/qwen2.5_0.5b_output.log")):
        text = read_log(log)
        if "Running 1 algorithm(s): grpo" not in text and "Running 1" not in text:
            continue
        cfg, steps = parse_config(text), parse_step_lines(text)
        progress = parse_progress(text)
        rows.append({
            "run": log.parent.name.removeprefix("run_all_"),
            "num_generations": cfg.get("num_generations", ""),
            "max_completion_length": cfg.get("max_completion_length", ""),
            # effective value after grpo.py's divisibility adjustment, else the configured one
            "per_device_train_batch_size": (m[1] if (m := ADJUST_RE.search(text))
                                            else cfg.get("per_device_train_batch_size", "")),
            "use_liger_kernel": cfg.get("use_liger_kernel", ""),
            "last_step": max(steps) if steps else 0,
            "s_per_step": progress.get("s_per_it", ""),
            "traceback": "Traceback (most recent call last)" in text,
        })
    return rows


def parse_all(log_root: Path) -> dict:
    """Parse the three canonical runs plus all GRPO tuning attempts."""
    out = {name: parse_run(Path(log_root) / rel) for name, rel in CANONICAL_RUNS.items()}
    for name, rel in CANONICAL_RUNS.items():  # repo-relative, so links work on GitHub and leak no local path
        out[name]["log"] = f"{Path(log_root).name}/{rel}"
    smoke_text = read_log(Path(log_root) / CANONICAL_RUNS["smoke_test"])
    out["smoke_test"]["stages"], out["smoke_test"]["total_s"] = parse_smoke_table(smoke_text)
    out["grpo_attempts"] = parse_grpo_attempts(Path(log_root))
    return out
