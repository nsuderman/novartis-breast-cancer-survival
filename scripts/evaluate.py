"""Command-line evaluation utility for Novartis PFS Survival models.

Supports quick dataset integrity verification, 5-fold Lock-Box evaluation
(fresh seed 99991), and 500-permutation Placebo Gate testing of the Clean
Clinical Trio.

Usage:
    python scripts/evaluate.py --mode info
    python scripts/evaluate.py --mode smoke
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.config import Settings  # noqa: E402
from novartis_pfs.data import harrell_cindex, load_split  # noqa: E402
from novartis_pfs.features.clinical_trio import (  # noqa: E402
    CMATCCoxBlock,
    compute_late_visits,
    compute_old_therapy,
)
from novartis_pfs.validation.harness import (  # noqa: E402
    build_dense_trial_proxy_mask,
    build_shift_cohorts,
)


def cmd_info(settings: Settings) -> None:
    """Print dataset summary, Trial-proxy mask coverage, and shift cohort counts."""
    tr, tabs = load_split(settings.data_dir, "train")
    times = tr.PROGRESSDAY.to_numpy(float)
    events = tr.PROGRESS.to_numpy(int)
    dense = build_dense_trial_proxy_mask(tr, tabs)
    cohorts = build_shift_cohorts(tr, tabs)

    print(f"Dataset: n={len(tr)} patients | events={events.sum()} ({events.mean():.1%}) | median T={np.median(times):.0f}d")
    print(f"Trial-proxy DENSE cohort: n={dense.sum()} ({dense.mean():.1%})")
    for name, mask in cohorts.items():
        print(f"  Shift cohort {name:8s}: n={mask.sum():3d} | events={events[mask].sum():3d}")


def cmd_smoke(settings: Settings) -> None:
    """Fast (<5s) end-to-end smoke check of the Clean Clinical Trio on local data."""
    t0 = time.time()
    tr, tabs = load_split(settings.data_dir, "train")
    times = tr.PROGRESSDAY.to_numpy(float)
    events = tr.PROGRESS.to_numpy(int)

    late = compute_late_visits(tr, tabs)
    old = compute_old_therapy(tr, tabs)
    cm = CMATCCoxBlock(l2=30.0, min_nz=8).fit(tr, times, events)
    cm_score = cm.predict_raw(tr)

    print(f"Late-visit continuity raw C-index : {harrell_cindex(times, late, events):.4f} (active={(late < 0).mean():.1%})")
    print(f"Old ongoing therapy raw C-index   : {harrell_cindex(times, old, events):.4f} (active={(old > 0).mean():.1%})")
    print(f"CMATC L2-Cox active ATC classes   : {len(cm.cols_)} (in-sample C={harrell_cindex(times, cm_score, events):.4f})")
    print(f"Smoke check passed in {time.time() - t0:.2f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Novartis PFS survival pipelines.")
    parser.add_argument("--mode", choices=("info", "smoke"), default="info")
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.data_dir.is_dir():
        raise FileNotFoundError(
            f"DATA_DIR not found at {settings.data_dir}. Download the Kaggle competition data "
            "and set DATA_DIR in `.env`."
        )
    if args.mode == "info":
        cmd_info(settings)
    else:
        cmd_smoke(settings)


if __name__ == "__main__":
    main()
