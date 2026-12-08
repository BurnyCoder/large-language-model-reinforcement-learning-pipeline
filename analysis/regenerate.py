"""One command that regenerates every result, figure and README/website table from the logs.

Usage (CPU only, no GPU needed):
    python -m analysis.regenerate

Phases (each in its own module):
    1. parse_logs.parse_all     logs/run_all_*/...log -> Python dicts
    2. summary.write_results    -> results/*.csv, results/*.json
    3. figures.make_all         -> docs/figures/*.png, training_curves.gif
    4. readme_tables            -> AUTO blocks in README.md, docs/data/site_data.json
Outputs are deterministic, so re-running on unchanged logs leaves ``git status`` clean.
A timestamped run log goes to logs/analysis/ (git-ignored) and the terminal.
"""

import logging
import time
from pathlib import Path

from analysis import figures, parse_logs, readme_tables, summary

ROOT = Path(__file__).resolve().parent.parent


def setup_logging() -> logging.Logger:
    """Timestamped logging to terminal and logs/analysis/regenerate_<time>.log."""
    log_dir = ROOT / "logs" / "analysis"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(log_dir / f"regenerate_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8")],
    )
    return logging.getLogger("regenerate")


def main() -> None:
    log = setup_logging()
    log.info("phase 1/4: parsing logs in %s", ROOT / "logs")
    parsed = parse_logs.parse_all(ROOT / "logs")
    for name in ("sft_prod", "grpo_prod"):  # single-stage logs; the smoke log restarts steps per stage
        log.info("  %s: %d metric steps, %d dict/step mismatches", name,
                 len(parsed[name]["metrics"]), parsed[name]["alignment_mismatches"])
    log.info("phase 2/4: writing results/")
    stats = summary.summarize(parsed)
    summary.write_results(parsed, stats, ROOT / "results")
    log.info("phase 3/4: drawing figures into docs/figures/")
    figures.make_all(parsed, stats, ROOT / "docs" / "figures")
    log.info("phase 4/4: rendering README AUTO blocks and docs/data/site_data.json")
    readme_tables.render_readme(stats, ROOT / "README.md")
    readme_tables.write_site_data(parsed, stats, ROOT / "docs" / "data" / "site_data.json")
    log.info("done")


if __name__ == "__main__":
    main()
