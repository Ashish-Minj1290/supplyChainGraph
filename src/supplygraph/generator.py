"""Reproducible synthetic supply chain generator (Phase 1).

Network (directed, 5 tiers):
    supplier --supplies--> factory --ships_to--> warehouse
             --distributes_to--> distributor --delivers_to--> customer
    supplier --alternative_supplier_for--> supplier

Each simulated week:
  1. Hidden drivers move: regional shocks switch on/off, supplier financial health random-walks.
  2. Customers place demand; every stocked tier orders upstream (order-up-to policy).
  3. Each supplier may START a disruption with probability sigmoid(hidden hazard).
  4. Goods flow downstream with lead times; inventory, deliveries and indicators are recorded.

Leakage rule: everything recorded for week t is computed from state at or before t.
Labels ("a disruption starts in t+1..t+H") are attached only after the simulation.
Random draws happen in a fixed order per week, so simulating fewer weeks reproduces an
identical prefix; tests/test_generator.py uses this to prove no feature sees the future.
"""
from __future__ import annotations

import hashlib
import json
import re
import tomllib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from supplygraph import schema

TYPES = ("supplier", "factory", "warehouse", "distributor", "customer")
PLURAL = {"supplier": "suppliers", "factory": "factories", "warehouse": "warehouses",
          "distributor": "distributors", "customer": "customers"}
PREFIX = {"supplier": "SUP", "factory": "FAC", "warehouse": "WH", "distributor": "DIS", "customer": "CUS"}
FLOW = (("supplier", "supplies", "factory", "suppliers_per_factory"),
        ("factory", "ships_to", "warehouse", "factories_per_warehouse"),
        ("warehouse", "distributes_to", "distributor", "warehouses_per_distributor"),
        ("distributor", "delivers_to", "customer", "distributors_per_customer"))
STOCKED = ("factory", "warehouse", "distributor")
CAUSES = np.array(["financial", "utilization", "regional_shock", "contagion"], dtype=object)
MAX_LEAD_DAYS = 70
PROMISE_BUFFER = 1.4   # promised lead time = base lead x buffer
ORDER_GAIN = 0.2       # how fast a facility corrects its inventory position (higher = more bullwhip)
ORDER_CAP = 1.5        # max order = 1.5 x planned demand; without it shortages snowball tier by tier
EMA_ALPHA = 0.3        # demand forecast smoothing
COVER_CAP_WEEKS = 52


# ----------------------------------------------------------------------------- config
def load_config(path: str | Path, seed: int | None = None) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if seed is not None:
        cfg["seed"] = seed
    check_config(cfg)
    return cfg


def check_config(cfg: dict) -> None:
    """Raise ValueError listing every problem, so a bad config fails before generating."""
    err = []
    try:
        E, D, G, I = cfg["entities"], cfg["disruption"], cfg["edges"], cfg["inventory"]
        int(cfg["seed"])
        date.fromisoformat(cfg["start_date"])
        for k in TYPES:
            if E[PLURAL[k]] < 1:
                err.append(f"entities.{PLURAL[k]} must be >= 1")
        if E["suppliers"] < 3:
            err.append("entities.suppliers must be >= 3")
        if not E["regions"]:
            err.append("entities.regions must not be empty")
        if not 1 <= cfg["label_horizon_weeks"] <= cfg["n_weeks"] - 2:
            err.append("label_horizon_weeks must be in [1, n_weeks-2]")
        if I["burn_in_weeks"] < 0:
            err.append("inventory.burn_in_weeks must be >= 0")
        for _, _, _, key in FLOW:
            lo, hi = G[key]
            if not 1 <= lo <= hi:
                err.append(f"edges.{key} must satisfy 1 <= min <= max")
        for key in ("target_cover_weeks", "capacity_headroom"):
            lo, hi = I[key]
            if not 0 < lo <= hi:
                err.append(f"inventory.{key} must satisfy 0 < min <= max")
        lo, hi = D["duration_weeks"]
        if not 1 <= lo <= hi:
            err.append("disruption.duration_weeks must satisfy 1 <= min <= max")
        lo, hi = D["severity"]
        if not 0 < lo <= hi <= 1:
            err.append("disruption.severity must satisfy 0 < min <= max <= 1")
        for key in ("shock_start_prob", "shock_end_prob", "shock_capacity_loss", "alternative_supplier_prob"):
            v = D.get(key, G.get(key))
            if not 0 <= v <= 1:
                err.append(f"{key} must be in [0, 1]")
        for ev in D.get("scheduled", []):
            m = re.fullmatch(r"SUP_(\d{4})", str(ev["supplier_id"]))
            if not m or int(m.group(1)) >= E["suppliers"]:
                err.append(f"scheduled event: unknown supplier_id {ev['supplier_id']!r}")
            if ev["week"] < 0 or ev["duration_weeks"] < 1 or not 0 < ev["severity"] <= 1:
                err.append(f"scheduled event {ev}: need week>=0, duration_weeks>=1, 0<severity<=1")
    except KeyError as e:
        err.append(f"missing config key {e}")
    except (TypeError, ValueError) as e:
        err.append(f"bad config value: {e}")
    if err:
        raise ValueError("Invalid config:\n  " + "\n  ".join(err))


# ----------------------------------------------------------------------------- helpers
def _connect(rng, src_reg, dst_reg, k_lo, k_hi, bias):
    """Each destination picks k upstream sources (same region preferred); orphans get one destination."""
    n_src, pairs = len(src_reg), set()
    for d in range(len(dst_reg)):
        w = np.where(src_reg == dst_reg[d], bias, 1.0)
        k = min(int(rng.integers(k_lo, k_hi + 1)), n_src)
        pairs.update((int(s), d) for s in rng.choice(n_src, k, replace=False, p=w / w.sum()))
    used = {s for s, _ in pairs}
    for s in range(n_src):
        if s not in used:
            w = np.where(dst_reg == src_reg[s], bias, 1.0)
            pairs.add((s, int(rng.choice(len(dst_reg), p=w / w.sum()))))
    return np.array(sorted(pairs))


def _ratio(a, b):
    return np.divide(a, b, out=np.ones_like(a, dtype=float), where=b > 0)


def _day(d0: date, weeks: int, days: int = 0) -> str:
    return (d0 + timedelta(weeks=weeks, days=days)).isoformat()


# ----------------------------------------------------------------------------- generator
def generate(cfg: dict) -> dict[str, pd.DataFrame]:
    """Return all raw tables as DataFrames keyed by CSV file name."""
    check_config(cfg)
    rng = np.random.default_rng(int(cfg["seed"]))
    E, D, G, I = cfg["entities"], cfg["disruption"], cfg["edges"], cfg["inventory"]
    regions = list(E["regions"])
    T, H, B = cfg["n_weeks"], cfg["label_horizon_weeks"], I["burn_in_weeks"]
    W = B + T
    d0 = date.fromisoformat(cfg["start_date"])
    n = {k: E[PLURAL[k]] for k in TYPES}
    ids = {k: np.array([f"{PREFIX[k]}_{i:04d}" for i in range(n[k])]) for k in TYPES}
    reg = {k: rng.integers(0, len(regions), n[k]) for k in TYPES}
    S, sreg = n["supplier"], reg["supplier"]

    # --- static network: every draw here is independent of n_weeks
    rels = []
    for s_kind, name, d_kind, key in FLOW:
        pairs = _connect(rng, reg[s_kind], reg[d_kind], *G[key], G["same_region_bias"])
        src, dst = pairs[:, 0], pairs[:, 1]
        share = rng.gamma(2.0, 1.0, len(pairs))
        share /= np.bincount(dst, weights=share, minlength=n[d_kind])[dst]
        rels.append({"name": name, "s": s_kind, "d": d_kind, "src": src, "dst": dst, "share": share})
    cust_base = rng.lognormal(np.log(100), 0.5, n["customer"])
    cust_vol = rng.uniform(0.05, 0.2, n["customer"])
    exp_dem = {"customer": cust_base}
    for r in reversed(rels):
        exp_dem[r["s"]] = np.bincount(r["src"], weights=r["share"] * exp_dem[r["d"]][r["dst"]], minlength=n[r["s"]])
    capacity = exp_dem["supplier"] * rng.uniform(*I["capacity_headroom"], S)
    sup_lead = rng.uniform(5, 21, S)
    sup_defect = rng.uniform(0.005, 0.03, S)
    cover = {k: rng.uniform(*I["target_cover_weeks"], n[k]) for k in STOCKED}
    for r in rels:
        r["lead"] = sup_lead[r["src"]] if r["s"] == "supplier" else rng.uniform(1, 5, len(r["src"]))
    # weeks of pipeline stock each facility needs on order, from its inbound lead times
    exp_lag = {r["d"]: np.bincount(r["dst"], weights=r["share"] * r["lead"] / 7, minlength=n[r["d"]]) for r in rels}

    supplies = np.zeros((S, n["factory"]), bool)
    supplies[rels[0]["src"], rels[0]["dst"]] = True
    co = (supplies.astype(float) @ supplies.T.astype(float)) > 0   # suppliers sharing a factory
    np.fill_diagonal(co, False)
    co_norm = co / np.maximum(co.sum(1, keepdims=True), 1)
    alt = []
    for s in range(S):
        if rng.random() < G["alternative_supplier_prob"]:
            w = 0.2 + 5.0 * co[s] + 2.0 * (sreg == sreg[s])
            w[s] = 0
            alt += [(int(a), s) for a in rng.choice(S, int(rng.integers(1, 3)), replace=False, p=w / w.sum())]
    fh0 = rng.beta(6, 2, S)  # hidden long-run financial health

    # --- static tables
    tables = {}
    for k in TYPES:
        df = pd.DataFrame({f"{k}_id": ids[k], "region": np.array(regions)[reg[k]], "region_code": reg[k]})
        if k in STOCKED:
            df["target_cover_weeks"] = cover[k]
        tables[f"{PLURAL[k]}.csv"] = df
    tables["suppliers.csv"] = tables["suppliers.csv"].assign(
        capacity_units_per_week=capacity, base_lead_time_days=sup_lead, base_defect_rate=sup_defect)
    tables["customers.csv"] = tables["customers.csv"].assign(base_weekly_demand=cust_base, demand_volatility=cust_vol)

    edge_frames, offset = [], 0
    for r in rels:
        m = len(r["src"])
        r["eid"] = np.arange(offset, offset + m)
        offset += m
        edge_frames.append(pd.DataFrame({
            "src_id": ids[r["s"]][r["src"]], "src_type": r["s"], "relation": r["name"],
            "dst_id": ids[r["d"]][r["dst"]], "dst_type": r["d"], "share": r["share"],
            "base_lead_time_days": r["lead"], "promised_lead_time_days": r["lead"] * PROMISE_BUFFER}))
    alt = np.array(alt, dtype=int).reshape(-1, 2)
    edge_frames.append(pd.DataFrame({
        "src_id": ids["supplier"][alt[:, 0]], "src_type": "supplier", "relation": "alternative_supplier_for",
        "dst_id": ids["supplier"][alt[:, 1]], "dst_type": "supplier"}))
    edges = pd.concat(edge_frames, ignore_index=True)
    edges.insert(0, "edge_id", [f"EDG_{i:05d}" for i in range(len(edges))])
    tables["edges.csv"] = edges

    # --- dynamic state
    sched: dict[int, list] = {}
    for ev in D.get("scheduled", []):
        sched.setdefault(ev["week"] + B, []).append(ev)
    fh = fh0.copy()
    shock = np.zeros(len(regions), bool)
    remaining = np.zeros(S, int)        # weeks left in the current disruption, incl. this week
    sev = np.zeros(S)
    active_prev = np.zeros(S, bool)
    last_active = np.full(S, -10**6)
    n_starts = np.zeros(S, int)
    # start at the target position (pipeline stock held on hand) so week 0 is near steady state
    on_hand = {k: (cover[k] + exp_lag[k] + 1) * exp_dem[k] for k in STOCKED}
    ema = {k: exp_dem[k].copy() for k in STOCKED}
    horizon_rows = W + MAX_LEAD_DAYS // 7 + 2
    pending = {k: np.zeros((horizon_rows, n[k])) for k in ("factory", "warehouse", "distributor", "customer")}
    arr_lead, arr_cnt, arr_ontime = (np.zeros((horizon_rows, S)) for _ in range(3))
    events, sup_rows, inv_rows, del_rows = [], [], [], []

    for w in range(W):
        t, rec = w - B, w >= B
        # 1. hidden drivers
        u = rng.random(len(regions))
        shock = np.where(shock, u >= D["shock_end_prob"], u < D["shock_start_prob"])
        fh = np.clip(fh + 0.1 * (fh0 - fh) + rng.normal(0, D["financial_noise"], S) - 0.03 * active_prev, 0.02, 1.0)

        # 2. demand and upstream orders
        placed = {"customer": cust_base * (1 + 0.1 * np.sin(2 * np.pi * w / 52)) * rng.lognormal(0, cust_vol)}
        recv, edge_orders = {}, {}
        for r in reversed(rels):
            eo = r["share"] * placed[r["d"]][r["dst"]]
            edge_orders[r["name"]] = eo
            k = r["s"]
            recv[k] = np.bincount(r["src"], weights=eo, minlength=n[k])
            if k in STOCKED:
                ema[k] = (1 - EMA_ALPHA) * ema[k] + EMA_ALPHA * recv[k]
                position = on_hand[k] + pending[k][w:].sum(0)
                target = (cover[k] + exp_lag[k] + 1) * ema[k]
                placed[k] = np.clip(ema[k] + ORDER_GAIN * (target - position), 0.0, ORDER_CAP * exp_dem[k])

        # 3. disruption starts from the hidden hazard
        load = recv["supplier"] / capacity
        contrib = np.stack([
            D["w_financial"] * (1 - fh),
            D["w_utilization"] * np.maximum(0, load - D["utilization_threshold"]),
            D["w_regional_shock"] * shock[sreg],
            D["w_contagion"] * (co_norm @ active_prev),
        ])
        p = 1 / (1 + np.exp(-(D["base_logit"] + contrib.sum(0))))
        u, dur = rng.random(S), rng.integers(D["duration_weeks"][0], D["duration_weeks"][1] + 1, S)
        sev_draw = rng.uniform(*D["severity"], S)
        start_now = (remaining == 0) & (u < p)
        cause = CAUSES[contrib.argmax(0)]
        for ev in sched.get(w, []):
            i = int(ev["supplier_id"][4:])
            if remaining[i] == 0:
                start_now[i], dur[i], sev_draw[i], cause[i] = True, ev["duration_weeks"], ev["severity"], "scheduled"
        remaining = np.where(start_now, dur, remaining)
        sev = np.where(start_now, sev_draw, sev)
        active = remaining > 0
        events += [(w, i, int(dur[i]), float(sev[i]), cause[i]) for i in np.flatnonzero(start_now)]
        n_starts += start_now
        last_active[active] = w

        # 4. supplier output and observable indicators
        stress, shk = 1 - fh, shock[sreg]
        cap_eff = capacity * (1 - sev * active) * (1 - D["shock_capacity_loss"] * shk)
        ratio = {"supplier": _ratio(np.minimum(recv["supplier"], cap_eff), recv["supplier"])}
        prec = D["precursor_strength"]
        lead_now = sup_lead * (1 + prec * (0.5 * shk + 0.6 * stress) + sev * active)
        defect = np.clip(sup_defect + prec * 0.04 * stress + 0.02 * shk + 0.05 * sev * active
                         + rng.normal(0, 0.003, S), 0, 1)
        fh_obs = np.clip(fh + rng.normal(0, 0.03, S), 0, 1)

        # 5. downstream flow, tier by tier
        for r in rels:
            m = len(r["src"])
            shipped = edge_orders[r["name"]] * ratio[r["s"]][r["src"]]
            base = lead_now[r["src"]] if r["s"] == "supplier" else r["lead"]
            actual = np.minimum(base * rng.lognormal(0, 0.1, m), MAX_LEAD_DAYS)
            lag = (actual // 7).astype(int)
            np.add.at(pending[r["d"]], (w + lag, r["dst"]), shipped)
            promised = r["lead"] * PROMISE_BUFFER
            on_time = actual <= promised
            if r["s"] == "supplier":
                np.add.at(arr_lead, (w + lag, r["src"]), actual)
                np.add.at(arr_cnt, (w + lag, r["src"]), 1)
                np.add.at(arr_ontime, (w + lag, r["src"]), on_time)
            if rec:
                del_rows.append(pd.DataFrame({
                    "delivery_id": [f"DLV_{t:03d}_{e:05d}" for e in r["eid"]],
                    "edge_id": [f"EDG_{e:05d}" for e in r["eid"]], "relation": r["name"],
                    "src_id": ids[r["s"]][r["src"]], "dst_id": ids[r["d"]][r["dst"]],
                    "order_week": t, "order_date": _day(d0, t), "qty_ordered": edge_orders[r["name"]],
                    "qty_shipped": shipped, "promised_lead_days": promised, "actual_lead_days": actual,
                    "arrival_week": t + lag,
                    "arrival_date": [_day(d0, t, int(a)) for a in actual], "on_time": on_time.astype(int)}))
            k = r["d"]
            if k in STOCKED:
                inbound = pending[k][w]   # complete: same-week arrivals from upstream were added above
                avail = on_hand[k] + inbound
                out = np.minimum(recv[k], avail)
                ratio[k] = _ratio(out, recv[k])
                if rec:
                    inv_rows.append(pd.DataFrame({
                        "week": t, "snapshot_date": _day(d0, t, 6), "entity_id": ids[k], "entity_type": k,
                        "on_hand_start_units": on_hand[k], "inbound_units": inbound, "demand_units": recv[k],
                        "shipped_units": out, "on_hand_end_units": avail - out, "fill_rate": ratio[k],
                        "avg_daily_demand_units": ema[k] / 7,
                        "days_of_cover": _ratio(avail - out, ema[k] / 7)}))
                on_hand[k] = avail - out

        # 6. supplier snapshot: only deliveries that have ARRIVED by week w are used
        lo = max(0, w - 3)
        cnt = arr_cnt[lo:w + 1].sum(0)
        if rec:
            sup_rows.append(pd.DataFrame({
                "week": t, "snapshot_date": _day(d0, t, 6), "supplier_id": ids["supplier"],
                "financial_health_score": fh_obs, "capacity_load": load,
                "orders_received_units": recv["supplier"], "fill_rate": ratio["supplier"],
                "recent_lead_time_days": np.where(cnt > 0, arr_lead[lo:w + 1].sum(0) / np.maximum(cnt, 1), sup_lead),
                "recent_on_time_rate": np.where(cnt > 0, arr_ontime[lo:w + 1].sum(0) / np.maximum(cnt, 1), 1.0),
                "defect_rate": defect, "active_disruption": active.astype(int),
                "weeks_since_last_disruption": np.minimum(w - last_active, COVER_CAP_WEEKS),
                "past_disruption_count": n_starts.copy()}))
        active_prev = active
        remaining = np.maximum(remaining - 1, 0)

    # --- events (re-indexed to recorded weeks) and labels
    ev = pd.DataFrame(events, columns=["w", "i", "duration_weeks", "severity", "cause"])
    ev["start_week"] = ev["w"] - B
    ev["end_week"] = ev["start_week"] + ev["duration_weeks"] - 1
    ev = ev[ev["end_week"] >= 0].sort_values(["start_week", "i"]).reset_index(drop=True)
    tables["disruption_events.csv"] = pd.DataFrame({
        "event_id": [f"EVT_{j:05d}" for j in range(len(ev))],
        "supplier_id": ids["supplier"][ev["i"]], "start_week": ev["start_week"], "end_week": ev["end_week"],
        "start_date": [_day(d0, s) for s in ev["start_week"]],
        "end_date": [_day(d0, e, 6) for e in ev["end_week"]],
        "duration_weeks": ev["duration_weeks"], "severity": ev["severity"], "cause": ev["cause"]})

    snaps = pd.concat(sup_rows, ignore_index=True)
    snaps["label_disruption_within_h"] = make_labels(tables["disruption_events.csv"], snaps, T, H)
    tables["supplier_snapshots.csv"] = snaps
    tables["inventory_snapshots.csv"] = pd.concat(inv_rows, ignore_index=True)
    tables["deliveries.csv"] = pd.concat(del_rows, ignore_index=True)
    return {f: tables[f].round(4) for f in schema.FILES}


def make_labels(events: pd.DataFrame, snaps: pd.DataFrame, n_weeks: int, horizon: int) -> pd.Series:
    """label[s, t] = 1 if an event for s starts in t+1..t+horizon; NA where t+horizon is past the data."""
    starts = set(zip(events["supplier_id"], events["start_week"]))
    vals = [
        pd.NA if t + horizon > n_weeks - 1 else int(any((s, t + k) in starts for k in range(1, horizon + 1)))
        for s, t in zip(snaps["supplier_id"], snaps["week"])
    ]
    return pd.Series(vals, index=snaps.index, dtype="Int8")


# ----------------------------------------------------------------------------- output
def save(tables: dict[str, pd.DataFrame], cfg: dict, out_dir: str | Path) -> Path:
    """Write CSVs, data_dictionary.csv and manifest.json (with SHA-256 per file) to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(schema.DATA_DICTIONARY).to_csv(out / "data_dictionary.csv", index=False, lineterminator="\n")
    files = {}
    for name, df in tables.items():
        df.to_csv(out / name, index=False, lineterminator="\n")
        files[name] = {"rows": len(df), "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()}
    manifest = {"seed": cfg["seed"], "n_weeks": cfg["n_weeks"], "label_horizon_weeks": cfg["label_horizon_weeks"],
                "start_date": cfg["start_date"], "config": cfg, "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out
