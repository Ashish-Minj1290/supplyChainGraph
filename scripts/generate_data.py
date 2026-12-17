"""Generate the raw synthetic dataset.

    python scripts/generate_data.py                      # configs/default.toml -> data/raw
    python scripts/generate_data.py --seed 7 --out data/raw_seed7
"""
import argparse
import time

from supplygraph.generator import generate, load_config, save

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--config", default="configs/default.toml")
p.add_argument("--seed", type=int, help="override the config seed")
p.add_argument("--out", default="data/raw")
a = p.parse_args()

cfg = load_config(a.config, a.seed)
t0 = time.perf_counter()
tables = generate(cfg)
out = save(tables, cfg, a.out)
print(f"seed={cfg['seed']}  generated in {time.perf_counter() - t0:.1f}s -> {out}")
for name, df in tables.items():
    print(f"  {name:<26} {len(df):>7} rows  {df.shape[1]:>2} cols")
