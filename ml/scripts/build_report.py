"""Render docs/eval_report.md from docs/reports/*.json.

Usage:
    python ml/scripts/build_report.py --reports-dir docs/reports --out docs/eval_report.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwindow_ml.config import REPO_ROOT  # noqa: E402
from airwindow_ml.report import build_eval_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", default=str(REPO_ROOT / "docs" / "reports"))
    parser.add_argument("--out", default=str(REPO_ROOT / "docs" / "eval_report.md"))
    args = parser.parse_args(argv)
    markdown = build_eval_report(args.reports_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"wrote {out_path} ({len(markdown.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
