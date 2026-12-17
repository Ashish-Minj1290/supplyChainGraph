"""Inference only: score every supplier for one week with a trained temporal model.

    python scripts/predict.py --week 48 [--model artifacts/temporal/hgt_gru/seed_0/model.pt] [--top 15]

Writes reports/risk_week_<week>.csv (supplier_id, week, snapshot_date, risk_h*, flag_h*), highest risk first.
Uses only snapshots up to --week. No training code is imported.
"""
import argparse
from pathlib import Path

from supplygraph.graph import load_processed
from supplygraph.inference import load_model, risk_table

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--week", type=int, required=True)
p.add_argument("--model", default="artifacts/temporal/hgt_gru/seed_0/model.pt")
p.add_argument("--processed", default="data/processed")
p.add_argument("--out", default="reports")
p.add_argument("--top", type=int, default=15)
a = p.parse_args()

snaps, meta = load_processed(a.processed)
if not Path(a.model).exists():
    raise SystemExit(f"{a.model} not found: run scripts/train.py --models temporal first")
model, ckpt = load_model(a.model)
if ckpt["raw_sha256"] != meta["raw_sha256"]:
    raise SystemExit(f"{a.model} was trained on different data than {a.processed}")
if not 0 <= a.week < meta["n_weeks"]:
    raise SystemExit(f"--week must be in 0..{meta['n_weeks'] - 1}")
try:
    tab = risk_table(model, ckpt, snaps, a.week)
except ValueError as e:
    raise SystemExit(str(e))
out = Path(a.out) / f"risk_week_{a.week}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
tab.to_csv(out, index=False)
print(f"{ckpt['model']} (seed {ckpt['info']['seed']}), week {a.week} ({tab['snapshot_date'][0]}); "
      f"thresholds {dict(zip(ckpt['horizons'], [round(t, 3) for t in ckpt['thresholds']]))}")
print(tab.head(a.top).to_string(index=False))
print(f"flagged: " + ", ".join(f"h={h}: {int(tab[f'flag_h{h}'].sum())}" for h in ckpt["horizons"]) + f"  -> {out}")
