"""Regenerate data/firm_survey_sample.csv (synthetic, fixed seed).

Usage:  python scripts/generate_sample_data.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsqca.simulate import simulate_firms  # noqa: E402

out = ROOT / "data" / "firm_survey_sample.csv"
out.parent.mkdir(exist_ok=True)
simulate_firms().to_csv(out, index=False)
print(f"Wrote {out}")
