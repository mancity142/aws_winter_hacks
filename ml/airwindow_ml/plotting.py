"""Calibration plots for the evaluation report (matplotlib, headless)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .spatial import Calibration


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def calibration_plot(
    aligned: pd.DataFrame,
    unaligned: pd.DataFrame,
    calibration: Calibration,
    path: str | Path,
    nominal: float = 0.80,
) -> Path:
    """Write a two-panel PNG: interval reliability and ablation by data age."""
    plt = _import_pyplot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    unique_ts = np.sort(aligned["ts"].unique())
    split_ts = unique_ts[min(len(unique_ts) - 1, int(len(unique_ts) * 0.7))]
    holdout = aligned[aligned["ts"] >= split_ts].copy()
    if holdout.empty:
        holdout = aligned.copy()
    bins = pd.qcut(holdout["interval_width"], q=5, duplicates="drop")
    grouped = holdout.groupby(bins, observed=True)
    coverage = grouped["covered"].mean()
    centres = [f"{interval.left:.0f}-{interval.right:.0f}" for interval in coverage.index]
    positions = np.arange(len(coverage))
    ax1.bar(positions, coverage.to_numpy(), color="#3b82f6", alpha=0.85,
            label="empirical coverage")
    ax1.axhline(nominal, color="#dc2626", linestyle="--", label=f"nominal {nominal:.0%}")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(centres, rotation=30, ha="right", fontsize=8)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Calibrated 80% interval width (ug/m3)")
    ax1.set_ylabel("Share of held-out errors covered")
    ax1.set_title(
        f"Interval honesty (LOSO holdout, n={len(holdout)}, "
        f"coverage={holdout['covered'].mean():.1%})"
    )
    ax1.legend(loc="upper right", fontsize=8)

    edges = [0.0, 30.0, 60.0, 120.0, 240.0, 100000.0]
    labels = ["0-30", "30-60", "60-120", "120-240", "240+"]
    aligned_bins = pd.cut(aligned["age_eff_min"], bins=edges, right=False, labels=labels)
    unaligned_bins = pd.cut(unaligned["age_eff_min"], bins=edges, right=False, labels=labels)
    aligned_mae = aligned.groupby(aligned_bins, observed=False)["abs_err"].mean().to_numpy()
    unaligned_mae = unaligned.groupby(unaligned_bins, observed=False)["abs_err"].mean().to_numpy()
    x = np.arange(len(labels))
    width = 0.38
    ax2.bar(x - width / 2, aligned_mae, width, color="#059669", label="time-aligned IDW")
    ax2.bar(x + width / 2, unaligned_mae, width, color="#9ca3af", label="unaligned IDW")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_xlabel("Effective age of contributing data (minutes)")
    ax2.set_ylabel("LOSO MAE (ug/m3)")
    ax2.set_title("Ablation: time alignment on versus off")
    ax2.legend(fontsize=8)

    fig.suptitle(
        f"Clear Air Window calibration (model {calibration.model_version}, "
        f"q80={calibration.q80:.3f})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output, dpi=130)
    plt.close(fig)
    return output
