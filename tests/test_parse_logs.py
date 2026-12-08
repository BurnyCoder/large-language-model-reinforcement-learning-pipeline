"""Tests for the CPU-only log analysis in ``analysis/``.

Local: unit tests run on snippets copied verbatim from the committed logs; integration
tests run on the committed log files themselves.
Global: every number in README.md and the website comes from these parsers, so these
tests guard the claims (pytest docs: https://docs.pytest.org/en/stable/getting-started.html).
"""

from pathlib import Path

import pytest

from analysis import parse_logs as pl
from analysis.readme_tables import replace_block

ROOT = Path(__file__).resolve().parent.parent

# Two metric dicts and their "Step N:" lines, copied from
# logs/run_all_20260113_063151/qwen2.5_0.5b_output.log (dict order = step order).
GRPO_SNIPPET = """\
  0%|          | 6/73401 [12:20<2774:44:37, 136.10s/it]    Step 6: loss: 0.0000 | lr: 1.00e-06 | grad: 0.00 |
  0%|          | 7/73401 [14:53<2887:50:16, 141.65s/it]{'loss': 0.0, 'grad_norm': 0.0, 'learning_rate': 9.999318810370432e-07, 'num_tokens': 27895.0, 'reward': 0.0, 'epoch': 0.0}
    Step 7: loss: 0.0011 | lr: 1.00e-06 | grad: 1.26 |
  0%|          | 8/73401 [17:20<2922:28:56, 143.35s/it]{'loss': 0.0011, 'grad_norm': 1.2626193761825562, 'learning_rate': 9.999182572444516e-07, 'num_tokens': 32000.0, 'reward': 0.5, 'epoch': 0.0}
  0%|          | 8/73401 [17:20<2922:28:56, 143.35s/it]{'loss': 0.0011, 'grad_norm': 1.2626193761825562, 'learning_rate': 9.999182572444516e-07, 'num_tokens': 32000.0, 'reward': 0.5, 'epoch': 0.0}
"""

# The smoke-test results table, copied from logs/run_all_20260111_064032/smollm2_135m_output.log.
SMOKE_TABLE = """\
│ SFT       │  PASSED  │    35.2s │
│ REWARD    │  PASSED  │    22.7s │
│ DPO       │  PASSED  │ 1m 33.5s │
│ GRPO      │  PASSED  │    46.6s │
│ TOTAL     │ 4 passed │ 3m 18.0s │
"""


def test_metric_dicts_are_parsed_in_order_and_deduplicated():
    dicts = pl.parse_metric_dicts(GRPO_SNIPPET)
    assert [d["num_tokens"] for d in dicts] == [27895.0, 32000.0]  # duplicate line dropped
    assert dicts[1]["grad_norm"] == pytest.approx(1.2626193761825562)


def test_step_lines_and_progress_bar():
    steps = pl.parse_step_lines(GRPO_SNIPPET)
    assert steps[7] == pytest.approx((0.0011, 1.26))
    progress = pl.parse_progress(GRPO_SNIPPET)
    assert progress["steps_total"] == 73401
    assert progress["elapsed_s"] == 17 * 60 + 20


def test_duration_strings():
    assert pl.parse_duration("35.2s") == pytest.approx(35.2)
    assert pl.parse_duration("1m 33.5s") == pytest.approx(93.5)
    assert pl.parse_duration("21:57:22") == 21 * 3600 + 57 * 60 + 22


def test_smoke_table():
    rows, total = pl.parse_smoke_table(SMOKE_TABLE)
    assert [r["stage"] for r in rows] == ["SFT", "REWARD", "DPO", "GRPO"]
    assert all(r["status"] == "PASSED" for r in rows)
    assert total == pytest.approx(198.0)


def test_replace_block_only_touches_marked_region():
    text = "intro\n<!-- AUTO:x -->\nold\n<!-- /AUTO:x -->\noutro 42\n"
    out = replace_block(text, "x", "new")
    assert out == "intro\n<!-- AUTO:x -->\nnew\n<!-- /AUTO:x -->\noutro 42\n"
    with pytest.raises(KeyError):
        replace_block(text, "missing", "new")
    indented = "1. item\n   <!-- AUTO:y -->\n   old\n   <!-- /AUTO:y -->\n"
    assert replace_block(indented, "y", "a\nb") == "1. item\n   <!-- AUTO:y -->\n   a\n   b\n   <!-- /AUTO:y -->\n"


# ---- Integration tests on the committed logs -------------------------------------

@pytest.fixture(scope="module")
def results():
    return pl.parse_all(ROOT / "logs")


def test_sft_production_run(results):
    sft = results["sft_prod"]
    assert sft["metrics"][0]["loss"] == pytest.approx(1.903)  # first logged SFT step
    assert len(sft["metrics"]) == 260
    assert sft["progress"]["steps_total"] == 1482
    assert sft["progress"]["steps_done"] == 261  # last tqdm reading before the run was stopped
    assert sft["alignment_mismatches"] == 0  # every dict agrees with its "Step N:" line


def test_grpo_production_run(results):
    grpo = results["grpo_prod"]
    assert len(grpo["metrics"]) == 256
    assert grpo["progress"]["steps_total"] == 73401
    assert grpo["progress"]["steps_done"] == 257
    assert grpo["alignment_mismatches"] == 0
    assert grpo["config"]["loss_type"] == "dapo"
    assert grpo["config"]["num_generations"] == "2"


def test_smoke_run(results):
    smoke = results["smoke_test"]
    assert [r["status"] for r in smoke["stages"]] == ["PASSED"] * 4
    assert smoke["total_s"] == pytest.approx(198.0)


def test_none_reward_warnings(results):
    rows = results["grpo_prod"]["none_reward"]
    assert len(rows) == 138  # one TRL warning per generation batch with an unscorable sample
    assert {r["solution"] for r in rows} == {"Yes", "No", "True", "False"}
    ex = next(r for r in rows if r["complete"])
    assert ex["step"] == 1 and ex["solution"] == "Yes"
    assert ex["prompt"].startswith("Determine whether there exists an invertible matrix")
    assert ex["completion"].startswith("To determine whether there exists")


def test_grpo_tuning_attempts(results):
    attempts = results["grpo_attempts"]
    assert len(attempts) >= 10
    assert {a["num_generations"] for a in attempts if a["num_generations"]} >= {"2", "3", "4"}
    # grpo.py raised the batch from 2 to 8 to make it divisible by num_generations=8; report the effective value
    by_run = {a["run"]: a for a in attempts}
    assert by_run["20260113_053536"]["per_device_train_batch_size"] == "8"
    # canonical-run paths are repo-relative (clickable on GitHub, no local path leaked)
    assert results["grpo_prod"]["log"] == "logs/run_all_20260113_063151/qwen2.5_0.5b_output.log"
